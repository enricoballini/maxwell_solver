"""Synthetic magnetometers: reference run.

A current sheet above the ground gives the data at the stations.
reconstruction/main_reconstruction.py then simulates the ground alone.
"""

import json
import os
from pdb import set_trace as st

import domain_reference
import numpy as np
from scipy.interpolate import BSpline
from src import fdtd, solver
from utils import preprocess
from utils.grid import Grid

# problem setup and data: ---------------------------------------------------
speed_of_light = 299792458  # m/s
vacuum_permeability = 4 * np.pi * 1e-7  # H/m
vacuum_permittivity = 1 / speed_of_light**2 / vacuum_permeability  # F/m
relative_permittivity = (1, 1, 1)

time_step = 0.99 * domain_reference.cell_size / (np.sqrt(3) * speed_of_light)  # s
step_count = 150_000

# boundary conditions: PML on every face of the reference run
pml_alpha_max = 1e-8
pml_grading_order = 3
pml_alpha_grading_order = 1
pml_kappa_max = 1
pml_sigma_max_factor = 0.8

# reference current: a sheet at the height z0
current_sheet_z = 100_000  # m above the ground, z0
spline_count_x = 3  # cubic B-splines, zero on the outer faces of the grid
spline_count_y = 3
reference_current = (
    500e3  # A, B on the ground of the order of the IMAGE perturbation of case_22
)

# stations: random cells of the ground, the magnetometer at the centre of the cell
station_count = 50  # n_stations
station_seed = 0

# measurement times: equally spaced, the last one at the end of the time window
measurement_count = 100  # n_times
measurement_interval = step_count // measurement_count  # steps
measurement_steps = measurement_interval * np.arange(1, measurement_count + 1)
measurement_times = measurement_steps * time_step  # s
duration = step_count * time_step  # s
shape_count = spline_count_x * spline_count_y

# output
steps_between_output_saves = measurement_interval

# ground
ground_layer_count = (
    6  # 10 km layers of the ground model, 60 km in total. Then, the pml is applied
)
conductivity_file = "data/conduct.json"
air_conductivity = 0.0  # S/m
earth_radius = 6_371_008.8  # m
projection_center_latitude = 63.83  # degrees, Umeå
projection_center_longitude = 20.26  # degrees, Umeå
projection_scale_factor = 1  # length factor at the center

ground_surface_z_index = (
    domain_reference.reference_grid.domain_start[2] + ground_layer_count
)  # k_g
# coordinates of the sources: x, y from the low faces of the domain, z from the ground surface
coordinate_origin_node = (
    *domain_reference.reference_grid.domain_start[:2],
    ground_surface_z_index,
)

# GPU
threads_per_block = 1024  # GPU threads per block, speed only


def create_ground_conductivity(
    conductivity_file: str,
    grid: Grid,
    projection_center_latitude: float,
    projection_center_longitude: float,
    projection_scale_factor: float,
    earth_radius: float,
) -> np.ndarray:
    """Return the conductivity (S/m) of the ground in the physical domain.

    Shape (grid.domain_shape[0], grid.domain_shape[1], ground layer
    count). The value at index (i, j, l) is the conductivity of the
    10 km layer l below the grid node (i, j). Layer l = 0 is the deepest
    layer (50-60 km), the last layer is the top one (0-10 km).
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
    nearest_data_point = preprocess.nearest_data_point_indices(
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
    ground_conductivity: np.ndarray,
    air_conductivity: float,
    grid: Grid,
) -> np.ndarray:
    """Return the conductivity (S/m) of the x, y and z edges on the grid.

    Shape (3, *grid.shape). The x and y edges on the surface plane get
    the mean of the top layer and the air. The boundary layers repeat
    the values on the boundary of the physical domain, orthogonal to the
    boundary.
    """
    ground_layer_count = ground_conductivity.shape[2]

    air_layer_count = grid.domain_shape[2] - ground_layer_count
    air_layers = np.full((*grid.domain_shape[:2], air_layer_count), air_conductivity)

    domain_layers = np.concatenate([ground_conductivity, air_layers], axis=2)
    domain_conductivity = np.stack([domain_layers] * 3)
    x_edges, y_edges = domain_conductivity[:2]
    surface_conductivity = (ground_conductivity[:, :, -1] + air_conductivity) / 2
    x_edges[:, :, ground_layer_count] = surface_conductivity
    y_edges[:, :, ground_layer_count] = surface_conductivity
    padding = [(0, 0)] + [grid.layer_counts[axis] for axis in "xyz"]
    return np.pad(domain_conductivity, padding, mode="edge")


def cubic_b_spline(
    spline_index: int,
    spline_count: int,
    length: float,
    positions: np.ndarray,
) -> np.ndarray:
    """Return the values at positions of one cubic B-spline.

    The spline is number spline_index (from 0) of spline_count on
    [0, length], zero outside its support. The knots are uniform; every
    spline, and its two derivatives, vanishes at 0 and length.
    """
    knot_spacing = length / (spline_count + 3)
    knots = knot_spacing * np.arange(spline_index, spline_index + 5)
    return np.nan_to_num(BSpline.basis_element(knots, extrapolate=False)(positions))


def create_shape_currents(
    spline_count_x: int,
    spline_count_y: int,
    grid: Grid,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the current densities r_a of the shapes on the sheet.

    The shape a = i * spline_count_y + j has the stream function
    psi_a = B_i(x) B_j(y), with B_i the i-th spline along x and B_j the
    j-th along y. Its current density is r_a = curl(psi_a e_z) /
    cell_size, in A/m^2 per A of stream function amplitude. psi_a is
    taken at the centres of the z faces, so the discrete divergence of
    r_a is zero.

    The result is r_a on the Ex edges and r_a on the Ey edges, two
    arrays of shape (shape count, nodes along x, nodes along y).
    """
    splines_x, splines_y = (
        np.array(
            [
                cubic_b_spline(
                    spline_index,
                    spline_count,
                    grid.cell_size * (node_count - 1),
                    grid.cell_size * (np.arange(node_count + 1) - 0.5),
                )
                for spline_index in range(spline_count)
            ]
        )
        for spline_count, node_count in zip(
            (spline_count_x, spline_count_y), grid.shape[:2]
        )
    )
    stream_functions = np.einsum("ik,jl->ijkl", splines_x, splines_y).reshape(
        spline_count_x * spline_count_y, grid.shape[0] + 1, grid.shape[1] + 1
    )
    # index (k, l) of stream_functions is the point (k - 1/2, l - 1/2)
    current_x = np.diff(stream_functions[:, 1:, :], axis=2) / grid.cell_size**2
    current_y = -np.diff(stream_functions[:, :, 1:], axis=1) / grid.cell_size**2
    return current_x, current_y


def create_polynomial_pulse(
    times: float | np.ndarray,
    duration: float,
) -> float | np.ndarray:
    """Return the pulse 16 s^2 (1 - s)^2 with s = times / duration.

    It rises from 0 to 1 at the middle of the duration and returns to 0
    at its end.
    """
    scaled_times = times / duration
    return 16 * scaled_times**2 * (1 - scaled_times) ** 2


# source current
shape_currents = create_shape_currents(
    spline_count_x, spline_count_y, domain_reference.reference_grid
)


def compute_reference_amplitudes(time: float) -> np.ndarray:
    """Return one stream function amplitude (A) per shape at time (s)."""
    return (
        reference_current
        * create_polynomial_pulse(time, duration)
        * np.ones(shape_count)
    )


def source_current(position: np.ndarray, time: float) -> np.ndarray:
    """Return the current density J (A/m^2) of the sheet at time (s).

    position has shape (3, ...), the coordinates (x, y, z) in m. The
    result has shape (3, ...), its z component is zero. Used where
    is_in_source_region is true.
    """
    x, y, z = position
    cell_size = domain_reference.cell_size
    cell_i, cell_j = (
        np.floor(axis / cell_size).astype(int) + origin_index
        for axis, origin_index in zip((x, y), coordinate_origin_node)
    )

    amplitudes = compute_reference_amplitudes(time)
    current_density = np.zeros((3, *position.shape[1:]))
    for component, shape_current in enumerate(shape_currents):
        sheet_current = np.tensordot(amplitudes, shape_current, 1)
        current_density[component] = sheet_current[cell_i, cell_j]
    return current_density


def is_in_source_region(position: np.ndarray) -> np.ndarray:
    """True where position (x, y, z) in m is on the plane of J_x, J_y nodes nearest to z = current_sheet_z.
    This function is separate from source_current for computational efficiency: the solver does not evaluate the current where it is zero.
    """
    z = position[2]
    cell_size = domain_reference.cell_size
    sheet_plane_z = np.round(current_sheet_z / cell_size) * cell_size
    on_plane_tolerance = (
        cell_size / 4
    )  # nodes are on the plane or at least half a cell away
    return np.abs(z - sheet_plane_z) < on_plane_tolerance


def choose_station_nodes(
    station_count: int,
    station_seed: int,
    grid: Grid,
) -> np.ndarray:
    """Return the grid indices (i, j) of the station cells.

    station_count different cells of the physical domain are drawn with
    the seed station_seed, so the choice is reproducible. The result has
    shape (station_count, 2).
    """
    cell_numbers = np.random.default_rng(station_seed).choice(
        grid.domain_shape[0] * grid.domain_shape[1], station_count, replace=False
    )
    return np.column_stack(
        np.unravel_index(cell_numbers, grid.domain_shape[:2])
    ) + np.array(grid.domain_start[:2])


def check_inputs() -> None:
    """Raise if the domain lengths, pml_alpha_max or the time step are not valid."""
    preprocess.check_domain_lengths(
        (
            domain_reference.domain_x_length,
            domain_reference.domain_y_length,
            domain_reference.domain_z_length,
        ),
        domain_reference.cell_size,
    )
    preprocess.check_pml_alpha_max(pml_alpha_max)
    preprocess.check_time_step(
        time_step,
        domain_reference.cell_size,
        relative_permittivity,
        vacuum_permeability,
        vacuum_permittivity,
    )


if __name__ == "__main__":
    fdtd.reset_gpu()
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    os.makedirs("../results/reference", exist_ok=True)

    check_inputs()
    print(
        f"\n\nWARNING: the simulated time, {duration:.2f} s, is very small compared to a real storm, "
        "which lasts hours\n\n",
        flush=True,
    )

    grid = domain_reference.reference_grid
    ground_conductivity = create_ground_conductivity(
        conductivity_file,
        grid,
        projection_center_latitude,
        projection_center_longitude,
        projection_scale_factor,
        earth_radius,
    )
    assert ground_conductivity.shape[2] == ground_layer_count
    conductivity = create_full_grid_conductivity(
        ground_conductivity, air_conductivity, grid
    )

    boundary_condition_data_per_face = {}  # no PMC, only PML

    initial_condition = None  # E = H = 0 at t = 0, hardcoded in src

    print("reference run: sheet current, ground below", flush=True)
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
        coordinate_origin_node=coordinate_origin_node,
        add_sources_hook=None,
        initial_condition=initial_condition,
    )

    for first_step_idx in range(0, step_count, steps_between_output_saves):
        E, B = solver.advance_n_timestep(
            simulation=simulation, n=steps_between_output_saves
        )

        last_step_idx = first_step_idx + steps_between_output_saves
        np.save(f"../results/reference/E_{last_step_idx:06d}.npy", E)
        np.save(f"../results/reference/B_{last_step_idx:06d}.npy", B)
        print(f"step {last_step_idx}/{step_count}", flush=True)

    solver.delete_simulation(simulation)

    fdtd.reset_gpu()

    print("Done!")
