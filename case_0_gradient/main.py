# ruff: noqa: I001
import os
from pdb import set_trace as st

import domain  # puts the folder of src and utils on the path
import numpy as np
from src import fdtd, solver
from utils import preprocess
from utils.grid import Grid

# problem setup and data: ---------------------------------------------------

speed_of_light = 299792458  # m/s
vacuum_permeability = 4 * np.pi * 1e-7  # H/m
vacuum_permittivity = 1 / speed_of_light**2 / vacuum_permeability  # F/m
relative_permittivity = (1, 1, 1)

# time
time_step = 0.99 * domain.cell_size / (np.sqrt(3) * speed_of_light)  # s
step_count = 300_000

# PML
pml_alpha_max = 0.08
pml_grading_order = 3
pml_alpha_grading_order = 1
pml_kappa_max = 1
pml_sigma_max_factor = 0.8

# coordinates (m) of the sources: x, y from the low faces of the domain, z from the ground surface
# line current along x
line_start_x = -90_000  # m
line_end_x = 2_400_000  # m
line_y = 1_290_000  # m
line_z = 100_000  # m above the ground

# ground: the layers k < ground_layer_count, the surface plane is k = ground_layer_count
# x nodes before gradient_first_node: left_conductivity; from gradient_end_node on:
# right_conductivity; in between left_conductivity divided by gradient_factor per node
ground_layer_count = 16
left_conductivity = 0.01586  # S/m
right_conductivity = 0.001  # S/m
gradient_first_node = 108
gradient_end_node = 135
gradient_factor = 1.1
air_conductivity = 0.0  # S/m

# GPU
threads_per_block = 1024  # GPU threads per block, speed only

# output
steps_between_output_saves = 1000  # steps


def create_ground_conductivity(
    grid: Grid,
    ground_layer_count: int,
    left_conductivity: float,
    right_conductivity: float,
    gradient_first_node: int,
    gradient_end_node: int,
    gradient_factor: float,
) -> np.ndarray:
    """Conductivity (S/m) of the ground layers.

    Shape (nodes along x, nodes along y, layers).
    """
    ground_conductivity = np.zeros((*grid.shape[:2], ground_layer_count))
    ground_conductivity[:gradient_first_node] = left_conductivity
    ground_conductivity[gradient_end_node:] = right_conductivity
    factor = gradient_factor
    for node in range(gradient_first_node, gradient_end_node):
        ground_conductivity[node] = left_conductivity / factor
        factor = factor * gradient_factor
    return ground_conductivity


def create_full_grid_conductivity(
    ground_conductivity: np.ndarray, air_conductivity: float, grid: Grid
) -> np.ndarray:
    """Conductivity (S/m) of the x, y and z edges on the whole grid.

    Shape (3, nodes along x, nodes along y, nodes along z). Air above the ground; the x
    and y edges on the surface plane lie between the top layer and the air and get their
    mean. The ground covers the whole grid along x and y, PML included.
    """
    ground_layer_count = ground_conductivity.shape[2]
    air_layer_count = grid.shape[2] - ground_layer_count

    air_layers = np.full((*grid.shape[:2], air_layer_count), air_conductivity)
    grid_layers = np.concatenate([ground_conductivity, air_layers], axis=2)
    conductivity = np.stack([grid_layers] * 3)
    x_edges, y_edges = conductivity[:2]
    surface_conductivity = (ground_conductivity[:, :, -1] + air_conductivity) / 2
    x_edges[:, :, ground_layer_count] = surface_conductivity
    y_edges[:, :, ground_layer_count] = surface_conductivity
    return conductivity


# source current
def line_current(time: float | np.ndarray) -> float | np.ndarray:
    """Gaussian line current (A) at time."""
    current_peak = 100e3  # A
    current_peak_time = 5  # s
    current_fwhm = 10  # s
    fwhm_per_standard_deviation = 2.355  # of a Gaussian: 2 sqrt(2 ln 2)
    standard_deviation = current_fwhm / 4 / fwhm_per_standard_deviation  # s
    return current_peak * np.exp(
        -((time - current_peak_time) ** 2) / (2 * standard_deviation**2)
    )


def is_in_source_region(position: np.ndarray) -> np.ndarray:
    """True where position (x, y, z) in m is on the J_x nodes of the line current, the nodes nearest to (line_y, line_z)."""
    x, y, z = position
    cell_size = domain.cell_size
    line_node_y = np.round(line_y / cell_size) * cell_size
    line_node_z = np.round(line_z / cell_size) * cell_size
    on_line_tolerance = cell_size / 4  # nodes are on the line or at least half a cell away

    return (
        (x >= line_start_x)
        & (x < line_end_x)
        & (np.abs(y - line_node_y) < on_line_tolerance)
        & (np.abs(z - line_node_z) < on_line_tolerance)
    )


def source_current(position: np.ndarray, time: float) -> np.ndarray:
    """J (A/m^2) at position (x, y, z) and time: the line current along x, used where is_in_source_region is true."""
    current_density = np.zeros((3, *position.shape[1:]))
    current_density[0] = line_current(time) / domain.cell_size**2
    return current_density


def check_inputs() -> None:
    """Raise if the domain lengths, pml_alpha_max or the time step are not valid."""
    preprocess.check_domain_lengths(
        (domain.domain_x_length, domain.domain_y_length, domain.domain_z_length),
        domain.cell_size,
    )
    preprocess.check_pml_alpha_max(pml_alpha_max)
    preprocess.check_time_step(
        time_step,
        domain.cell_size,
        relative_permittivity,
        vacuum_permeability,
        vacuum_permittivity,
    )


if __name__ == "__main__":
    fdtd.reset_gpu()
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    os.makedirs("results", exist_ok=True)
    # no plots here (the cluster has no graphics): postprocess.py plots the data

    check_inputs()

    grid = domain.grid
    ground_conductivity = create_ground_conductivity(
        grid,
        ground_layer_count,
        left_conductivity,
        right_conductivity,
        gradient_first_node,
        gradient_end_node,
        gradient_factor,
    )
    conductivity = create_full_grid_conductivity(
        ground_conductivity, air_conductivity, grid
    )

    boundary_condition_data_per_face = {}  # no PMC, only PML

    initial_condition = None  # E = H = 0 at t = 0, hardcoded in src
    simulation = solver.create_simulation(
        vacuum_permeability=vacuum_permeability,
        vacuum_permittivity=vacuum_permittivity,
        conductivity=conductivity,
        relative_permittivity=relative_permittivity,
        #
        grid=grid,
        time_step=time_step,
        boundary_condition_data_per_face=boundary_condition_data_per_face,
        threads_per_block=threads_per_block,
        pml_alpha_max=pml_alpha_max,
        pml_grading_order=pml_grading_order,
        pml_alpha_grading_order=pml_alpha_grading_order,
        pml_kappa_max=pml_kappa_max,
        pml_sigma_max_factor=pml_sigma_max_factor,
        #
        source_current=source_current,
        is_in_source_region=is_in_source_region,
        coordinate_origin_node=(*grid.domain_start[:2], ground_layer_count),
        add_sources_hook=None,
        initial_condition=initial_condition,
    )

    for first_step_idx in range(0, step_count, steps_between_output_saves):
        E, B = solver.advance_n_timestep(
            simulation=simulation, n=steps_between_output_saves
        )

        last_step_idx = first_step_idx + steps_between_output_saves
        np.save(f"results/E_{last_step_idx:06d}.npy", E)
        np.save(f"results/B_{last_step_idx:06d}.npy", B)
        print(f"step {last_step_idx}/{step_count}", flush=True)

    solver.delete_simulation(simulation)

    fdtd.reset_gpu()

    print("Done!")
