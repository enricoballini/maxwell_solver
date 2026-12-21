# ruff: noqa: I001
import os
from pdb import set_trace as st

import domain  # puts the folder of src and utils on the path
import h5py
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
pml_alpha_max = 1e-8
pml_grading_order = 3
pml_alpha_grading_order = 1
pml_kappa_max = 1
pml_sigma_max_factor = 0.8

# line current along x: first and last node along x, y, z
current_indices = [
    0,
    domain.grid.shape[0] - 2,
    139,
    139,
    26,
    26,
]  # i0, i1, j0, j1, k0, k1

# ground
soil_labels_file = "data/250x280gem.h5"
soil_materials_file = "data/cond_250x280_materials.txt"
air_conductivity = 0.0  # S/m

# output
steps_between_output_saves = 10_000  # steps


def create_ground_conductivity(
    soil_labels_file: str, soil_materials_file: str, cell_size: float
) -> np.ndarray:
    """Conductivity (S/m) of the ground nodes: (nodes along x, along y, ground layers)."""
    with h5py.File(soil_labels_file) as soil_file:
        assert (soil_file.attrs["dx_dy_dz"] == cell_size).all()
        soil_labels = soil_file["data"][:]
    # columns of the gprMax materials file: #material: eps_r sigma mu_r sigma_m ID
    conductivity_by_label = np.loadtxt(soil_materials_file, usecols=2, comments=None)
    return conductivity_by_label[soil_labels]


def create_full_grid_conductivity(
    ground_conductivity: np.ndarray, air_conductivity: float, grid: Grid
) -> np.ndarray:
    """Conductivity (S/m) of the x, y and z edges on the whole grid.

    Shape (3, *grid.shape). Air above the ground; the x and y edges on the surface plane
    lie between the top layer and the air and get their mean. The ground covers the whole
    grid along x and y, boundary layers included.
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


def source_current(position: np.ndarray, time: float) -> np.ndarray:
    """J (A/m^2) at position (x, y, z) and time: the line current along x on the nodes current_indices."""
    x, y, z = position
    cell_size = domain.cell_size
    first_i, last_i, line_j, _, line_k, _ = current_indices

    is_on_line = (
        (x > first_i * cell_size)
        & (x < (last_i + 1) * cell_size)
        & (np.abs(y - line_j * cell_size) < cell_size / 2)
        & (np.abs(z - line_k * cell_size) < cell_size / 2)
    )
    current_density = np.zeros((3, *position.shape[1:]))
    current_density[0] = line_current(time) / cell_size**2 * is_on_line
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
    # no plots here (the cluster has no graphics): postprocess.py turns the data into ParaView files

    check_inputs()

    grid = domain.grid
    ground_conductivity = create_ground_conductivity(
        soil_labels_file, soil_materials_file, domain.cell_size
    )
    conductivity = create_full_grid_conductivity(
        ground_conductivity, air_conductivity, grid
    )

    boundary_condition_data_per_face = {}  # no PMC, only PML

    simulation = solver.create_simulation(
        vacuum_permeability=vacuum_permeability,
        vacuum_permittivity=vacuum_permittivity,
        conductivity=conductivity,
        relative_permittivity=relative_permittivity,
        #
        grid=grid,
        time_step=time_step,
        boundary_condition_data_per_face=boundary_condition_data_per_face,
        pml_alpha_max=pml_alpha_max,
        pml_grading_order=pml_grading_order,
        pml_alpha_grading_order=pml_alpha_grading_order,
        pml_kappa_max=pml_kappa_max,
        pml_sigma_max_factor=pml_sigma_max_factor,
        #
        source_current=source_current,
        source_box_indices=current_indices,
        add_sources_hook=None,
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
