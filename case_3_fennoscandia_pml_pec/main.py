# ruff: noqa: I001
import json
import os

import domain  # puts the folder of src and utils on the path
import numpy as np
from scipy.spatial import cKDTree
from src import fdtd, solver
from utils import preprocess
from utils.grid import Grid

from pdb import set_trace as st

# problem setup and data: ---------------------------------------------------

speed_of_light = 299792458  # m/s
vacuum_permeability = 4 * np.pi * 1e-7  # H/m
vacuum_permittivity = 1 / speed_of_light**2 / vacuum_permeability  # F/m
relative_permittivity = (1, 1, 1)

# time
time_step = 0.99 * domain.cell_size / (np.sqrt(3) * speed_of_light)  # s
step_count = 300_000
time_final = time_step * step_count

print(f"\ntime_final = {time_final}")

# PML
pml_alpha_max = 1e-8
pml_grading_order = 3
pml_alpha_grading_order = 1
pml_kappa_max = 1
pml_sigma_max_factor = 0.8

# coordinates (m) of the sources: x, y from the low faces of the domain, z from the ground surface
# line current along x
line_start_x = -100_000  # m, the low face of the grid
line_end_x = 2_390_000  # m, the high face of the grid
line_y = 1_290_000  # m
line_z = 100_000  # m above the ground

# ground
conductivity_file = "data/conduct.json"
air_conductivity = 0.0  # S/m
earth_radius = 6_371_008.8  # m
projection_center_latitude = 63.83  # degrees, Umeå
projection_center_longitude = 20.26  # degrees, Umeå
projection_scale_factor = 1  # length factor at the center

# GPU
threads_per_block = 1024  # GPU threads per block, speed only

# output
steps_between_output_saves = 10_000  # steps


def nearest_data_point_indices(
    data_points: np.ndarray, cell_size: float, node_shape: tuple[int, int]
) -> np.ndarray:
    """Copied from J. Vaverka's script, k-d tree instead of its loop:
    /home/space2/Vaverka/Heritage/Complet_notes_and_codes/codes/gprMax/Conductivity/conductivity_10km_Final.m
    """
    grid_nodes = cell_size * np.moveaxis(np.indices(node_shape), 0, -1)
    return cKDTree(data_points).query(grid_nodes)[1]


def create_ground_conductivity(
    conductivity_file: str,
    grid: Grid,
    projection_center_latitude: float,
    projection_center_longitude: float,
    projection_scale_factor: float,
    earth_radius: float,
) -> np.ndarray:
    """Conductivity (S/m) of the ground in the physical domain.

    Shape (nodes along x, nodes along y, layers), the bottom layer first.
    """
    # Electrical conductivity models, provided by LTU - Luleå University of Technology - SE, https://creativecommons.org/licenses/by-nc/4.0/.
    # Accessed on 30-11-2026 through the EPOS ICS-C portal (https://www.ics-c.epos-eu.org/), search "Electrical conductivity models".
    # The origin of x and y of the raw data (south-west corner of the model) lies at latitude 50 deg, longitude 0 deg.
    with open(conductivity_file) as file:
        ground_model = json.load(file)["Model"]

    data_point_positions = preprocess.stereographic_projection(
        np.array(ground_model["Latitude"]),
        np.array(ground_model["Longitude"]),
        projection_center_latitude,
        projection_center_longitude,
        projection_scale_factor,
        earth_radius,
    )  # m, the projection center is at (0, 0)
    domain_center = grid.cell_size * np.array(grid.domain_shape[:2]) / 2  # m
    nearest_data_point = nearest_data_point_indices(
        data_point_positions + domain_center, grid.cell_size, grid.domain_shape[:2]
    )

    # conductance (S) of the six 10 km layers, bottom to top
    layer_conductance = np.array(
        [ground_model[f"Crust{top:02d}_{top + 10}km"] for top in range(50, -1, -10)]
    )
    # water and sediments lie within the top 10 km
    layer_conductance[-1] += np.add(ground_model["Water"], ground_model["Sediments"])
    assert grid.cell_size == 10e3  # one cell per layer
    return np.moveaxis(layer_conductance[:, nearest_data_point] / grid.cell_size, 0, -1)


def create_full_grid_conductivity(
    ground_conductivity: np.ndarray, air_conductivity: float, grid: Grid
) -> np.ndarray:
    """Conductivity (S/m) of the x, y and z edges on the whole grid.

    Shape (3, *grid.shape). Air above the ground; the x and y edges on the surface plane
    lie between the top layer and the air and get their mean. The boundary layers repeat
    the values on the boundary of the physical domain, orthogonal to the boundary.
    """
    ground_layer_count = ground_conductivity.shape[2]
    air_layer_count = grid.domain_shape[2] - ground_layer_count

    # physical domain: the air on top of the ground, the same for the x, y and z edges
    air_layers = np.full((*grid.domain_shape[:2], air_layer_count), air_conductivity)
    domain_layers = np.concatenate([ground_conductivity, air_layers], axis=2)
    domain_conductivity = np.stack([domain_layers] * 3)
    x_edges, y_edges = domain_conductivity[:2]
    surface_conductivity = (ground_conductivity[:, :, -1] + air_conductivity) / 2
    x_edges[:, :, ground_layer_count] = surface_conductivity
    y_edges[:, :, ground_layer_count] = surface_conductivity

    # boundary layers on all six faces of the physical domain, the first axis is not padded
    padding = [(0, 0)] + [grid.layer_counts[axis] for axis in "xyz"]
    return np.pad(domain_conductivity, padding, mode="edge")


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

    check_inputs()

    grid = domain.grid

    ground_conductivity = create_ground_conductivity(
        conductivity_file,
        grid,
        projection_center_latitude,
        projection_center_longitude,
        projection_scale_factor,
        earth_radius,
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
        coordinate_origin_node=(*grid.domain_start[:2], grid.domain_start[2] + ground_conductivity.shape[2]),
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
