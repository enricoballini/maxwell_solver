# ruff: noqa: I001
import json
import os
from collections.abc import Callable
from pdb import set_trace as st

import domain  # puts the folder of src and utils on the path
import numpy as np
from scipy.interpolate import BSpline
from scipy.spatial import cKDTree
from src import fdtd, solver
from utils import preprocess, results
from utils.grid import Grid

# problem setup and data: ---------------------------------------------------
# The reference current and the reconstruction are described in README.md.

speed_of_light = 299792458  # m/s
vacuum_permeability = 4 * np.pi * 1e-7  # H/m
vacuum_permittivity = 1 / speed_of_light**2 / vacuum_permeability  # F/m
relative_permittivity = (1, 1, 1)

# time
time_step = 0.99 * domain.cell_size / (np.sqrt(3) * speed_of_light)  # s
step_count = 150_000  # half of the time window of case_3

# PML
pml_alpha_max = 1e-8
pml_grading_order = 3
pml_alpha_grading_order = 1
pml_kappa_max = 1
pml_sigma_max_factor = 0.8

# current sheet, the same height and the same splines for reference and reconstruction
sheet_height = 100_000  # m above the ground, z0
spline_count_x = 3  # cubic B-splines, zero on the outer faces of the grid
spline_count_y = 3
reference_current = 100e3  # A, stream function amplitude of every reference spline

# stations: random cells on the ground, B_x, B_y, B_z on three faces of each cell
station_count = 3  # n_stations
station_seed = 0

# measurement times: equally spaced, the last one at the end of the time window
measurement_count = 10  # n_times
measurement_interval = step_count // measurement_count  # steps
measurement_steps = measurement_interval * np.arange(1, measurement_count + 1)
measurement_times = measurement_steps * time_step  # s
duration = step_count * time_step  # s
shape_count = spline_count_x * spline_count_y

# GPU
threads_per_block = 1024  # GPU threads per block, speed only

# output
steps_between_output_saves = measurement_interval

# ground
ground_layer_count = 6  # 10 km layers of the ground model
conductivity_file = "data/conduct.json"
air_conductivity = 0.0  # S/m
earth_radius = 6_371_008.8  # m
projection_center_latitude = 63.83  # degrees, Umeå
projection_center_longitude = 20.26  # degrees, Umeå
projection_scale_factor = 1  # length factor at the center

surface_index = domain.grid.domain_start[2] + ground_layer_count
sheet_node = surface_index + round(sheet_height / domain.cell_size)
# coordinates of the sources: x, y from the low faces of the domain, z from the ground surface
coordinate_origin_node = (*domain.grid.domain_start[:2], surface_index)


def nearest_data_point_indices(
    data_points: np.ndarray,
    cell_size: float,
    node_shape: tuple[int, int],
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
    ground_conductivity: np.ndarray,
    air_conductivity: float,
    grid: Grid,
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


def cubic_b_spline(
    spline_index: int,
    spline_count: int,
    length: float,
    positions: np.ndarray,
) -> np.ndarray:
    """B-spline number spline_index (from 0) of spline_count on [0, length].

    Uniform knots; every spline, and its two derivatives, vanishes at 0 and length.
    """
    knot_spacing = length / (spline_count + 3)
    knots = knot_spacing * np.arange(spline_index, spline_index + 5)
    return np.nan_to_num(BSpline.basis_element(knots, extrapolate=False)(positions))


def create_shape_currents(
    spline_count_x: int,
    spline_count_y: int,
    grid: Grid,
) -> tuple[np.ndarray, np.ndarray]:
    """Current densities r_a of the shapes on the Ex and Ey edges of the sheet.

    r_a = curl(psi_a e_z) / cell_size with psi_a = B_i(x) B_j(y) and a = i
    spline_count_y + j, per unit stream function amplitude (A/m^2 per A). psi_a is taken
    at the centres of the z faces, so the discrete divergence of r_a is zero.
    Returns two arrays of shape (shape count, nodes along x, nodes along y).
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
    """16 s^2 (1 - s)^2 with s = times / duration: grows from 0 to 1 at the middle of
    the duration and decreases back to 0 at its end.
    """
    scaled_times = times / duration
    return 16 * scaled_times**2 * (1 - scaled_times) ** 2


def create_hats(
    time: float,
    center_times: np.ndarray,
    half_width: float,
) -> np.ndarray:
    """Hat functions at time, shape (len(center_times),).

    Each one is 1 at its center time and 0 farther than half_width from it.
    """
    return np.maximum(0, 1 - np.abs(time - center_times) / half_width)


# source current
def make_source_current(
    shape_currents: tuple[np.ndarray, np.ndarray],
    compute_amplitudes: Callable[[float], np.ndarray],
) -> Callable[[np.ndarray, float], np.ndarray]:
    """source_current(position, time) of the sheet with the stream function amplitudes (A) compute_amplitudes(time), one per shape."""

    def source_current(position: np.ndarray, time: float) -> np.ndarray:
        """J (A/m^2) at position (x, y, z) and time: sum_a amplitudes[a] r_a, used where is_in_source_region is true.

        shape_currents = (r_a on the Ex edges, r_a on the Ey edges), constant over each cell.
        """
        x, y, z = position
        cell_size = domain.cell_size
        cell_i, cell_j = (
            np.floor(axis / cell_size).astype(int) + origin_index
            for axis, origin_index in zip((x, y), coordinate_origin_node)
        )

        amplitudes = compute_amplitudes(time)
        current_density = np.zeros((3, *position.shape[1:]))
        for component, shape_current in enumerate(shape_currents):
            sheet_current = np.tensordot(amplitudes, shape_current, 1)
            current_density[component] = sheet_current[cell_i, cell_j]
        return current_density

    return source_current


def is_in_source_region(position: np.ndarray) -> np.ndarray:
    """True where position (x, y, z) in m is on the plane of J_x, J_y nodes nearest to z = sheet_height."""
    z = position[2]
    cell_size = domain.cell_size
    sheet_plane_z = np.round(sheet_height / cell_size) * cell_size
    on_plane_tolerance = cell_size / 4  # nodes are on the plane or at least half a cell away
    return np.abs(z - sheet_plane_z) < on_plane_tolerance


def compute_reference_amplitudes(time: float) -> np.ndarray:
    return reference_current * create_polynomial_pulse(time, duration) * np.ones(shape_count)


def compute_hats(time: float) -> np.ndarray:
    return create_hats(time, measurement_times, measurement_interval * time_step)


def choose_station_nodes(
    station_count: int,
    station_seed: int,
    grid: Grid,
) -> np.ndarray:
    """Grid indices (i, j) of station_count different random cells of the physical
    domain, shape (station_count, 2).
    """
    cell_numbers = np.random.default_rng(station_seed).choice(
        grid.domain_shape[0] * grid.domain_shape[1], station_count, replace=False
    )
    return np.column_stack(
        np.unravel_index(cell_numbers, grid.domain_shape[:2])
    ) + np.array(grid.domain_start[:2])


def sample_stations(
    magnetic_fields: np.ndarray,
    station_nodes: np.ndarray,
    surface_index: int,
) -> np.ndarray:
    """R_u: B_x, B_y, B_z (T) on the three faces of every station cell on the ground.

    magnetic_fields: (times, 3, *grid_shape). B_z is on the ground, B_x and B_y are half
    a cell above it. Returns shape (times, stations, 3).
    """
    station_i, station_j = station_nodes.T
    return np.swapaxes(
        magnetic_fields[:, :, station_i, station_j, surface_index], 1, 2
    ).astype(float)


def assemble_green_matrix(green_station_values: np.ndarray) -> np.ndarray:
    """G from the station values of the Green's functions of the first measurement time.

    green_station_values: (shapes, times, stations, 3). The Green's function of a later
    time is the same one shifted, so the block (row time i, column time j) of G holds the
    values at the time i - j, and is zero for i < j. Rows: (time, station, component);
    columns: (time, shape).
    """
    shape_count, time_count = green_station_values.shape[:2]
    responses = green_station_values.reshape(shape_count, time_count, -1)
    data_count_per_time = responses.shape[2]
    green_matrix = np.zeros(
        (time_count * data_count_per_time, time_count * shape_count)
    )
    for row_time in range(time_count):
        for column_time in range(row_time + 1):
            green_matrix[
                row_time * data_count_per_time : (row_time + 1) * data_count_per_time,
                column_time * shape_count : (column_time + 1) * shape_count,
            ] = responses[:, row_time - column_time].T
    return green_matrix


def invert_measurements(
    station_nodes: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solves G f_mu = data with the saved fields of the reference and of the Green's functions.

    Returns the data (T) (times, stations, 3), G and the amplitudes f_mu (A) (times, shapes).
    """
    data = sample_stations(
        results.load_field_series("results/reference", "B"), station_nodes, surface_index
    )
    green_station_values = [
        sample_stations(
            results.load_field_series(f"results/green_{shape_index:02d}", "B"),
            station_nodes,
            surface_index,
        )
        for shape_index in range(shape_count)
    ]
    green_matrix = assemble_green_matrix(np.array(green_station_values))
    amplitudes = np.linalg.solve(green_matrix, data.ravel()).reshape(
        measurement_count, shape_count
    )
    return data, green_matrix, amplitudes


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
    assert ground_conductivity.shape[2] == ground_layer_count
    conductivity = create_full_grid_conductivity(ground_conductivity, air_conductivity, grid)

    shape_currents = create_shape_currents(spline_count_x, spline_count_y, grid)
    station_nodes = choose_station_nodes(station_count, station_seed, grid)
    assert shape_count == 3 * station_count  # G is square

    boundary_condition_data_per_face = {}  # no PMC, only PML

    # reference: the solution to recover and the measurements
    # green_NN: the Green's functions, one run per shape, source r_a times the first hat
    # check: one run with the whole reconstructed current, without shifting
    green_names = [f"green_{shape_index:02d}" for shape_index in range(shape_count)]
    for run_name in ["reference", *green_names, "check"]:
        os.makedirs(f"results/{run_name}", exist_ok=True)
        print(run_name, flush=True)

        if run_name == "reference":
            compute_amplitudes = compute_reference_amplitudes
        elif run_name in green_names:
            shape_amplitudes = np.eye(shape_count)[green_names.index(run_name)]

            def compute_amplitudes(time: float) -> np.ndarray:
                return compute_hats(time)[0] * shape_amplitudes

        else:
            _, _, reconstructed_amplitudes = invert_measurements(station_nodes)

            def compute_amplitudes(time: float) -> np.ndarray:
                return compute_hats(time) @ reconstructed_amplitudes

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
            source_current=make_source_current(shape_currents, compute_amplitudes),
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
            np.save(f"results/{run_name}/E_{last_step_idx:06d}.npy", E)
            np.save(f"results/{run_name}/B_{last_step_idx:06d}.npy", B)
            print(f"step {last_step_idx}/{step_count}", flush=True)

        solver.delete_simulation(simulation)

    fdtd.reset_gpu()

    print("Done!")
