# ruff: noqa: I001
import json
import os
import warnings
from datetime import datetime, timedelta
from pdb import set_trace as st

import domain  # puts the folder of src and utils on the path
import numpy as np
from plot_IMAGE_magnetometer_data import (
    read_magnetic_field,
    read_station_codes,
    read_station_coordinates,
)
from preprocess import data_date, perturbation_file, storm_start_time
from src import fdtd, solver
from utils import interpolation, preprocess
from utils.grid import Grid

# problem setup and data: ---------------------------------------------------
# Theory: notes-umea/03_physics.tex, "B data", "Implemented approach: synthetic data before t0".
# The ground alone: the magnetic field of the IMAGE magnetometers is the boundary condition on its
# top face (PMC face with data), PML on the other five faces.

speed_of_light = 299792458  # m/s
vacuum_permeability = 4 * np.pi * 1e-7  # H/m
vacuum_permittivity = 1 / speed_of_light**2 / vacuum_permeability  # F/m
relative_permittivity = (1, 1, 1)

time_step = 0.99 * domain.cell_size / (np.sqrt(3) * speed_of_light)  # s

# boundary conditions: the top face z = 0 carries the data
pml_alpha_max = 1e-8
pml_grading_order = 3
pml_alpha_grading_order = 1
pml_kappa_max = 1
pml_sigma_max_factor = 0.8

# GPU
threads_per_block = 1024  # GPU threads per block, speed only

# magnetometer data (IMAGE network, 10 s samples) without the baseline, written by
# preprocess.py (date and storm_start_time are set there), and the simulated time window,
# centred on storm_start_time
window_duration = 20  # s, T - t_0
downsample_interval = 10  # s, the sampling interval of the data: every sample is kept
data_header_line_count = 2
tesla_per_nanotesla = 1e-9
# IMAGE: X north, Y east, Z down; grid: x east, y north, z up
grid_component_columns = (1, 0, 2)
grid_component_signs = (1, 1, -1)
space_interpolation_method = "shepard"  # in space: "shepard", "rbf" or "linear"
space_interpolation_parameters = {
    "shepard": {"exponent": 4, "nu_grad": 0.1},  # p, nu_grad (gradient correction)
    "rbf": {"length_scale": 300e3},  # m, L of the Gaussian exp(-(r / L)^2)
    "linear": {},
}

# time axis: t = 0 at t_0, the start of the window; the simulation starts at t_-; the data
# are linear in time between the samples
t_minus = -0.5  # s, t_- of the notes: B = 0 until here, then linear ramp to t_0
data_time_count = round(window_duration / downsample_interval) + 1
data_step_times = downsample_interval * np.arange(data_time_count)  # s, from t_0 = 0
T = data_step_times[-1]  # s, T of the notes: the last data time
ramp_step_count = round(-t_minus / time_step)  # from t_- to t_0

# output: from t_0 to T, step indices counted from t_0
output_interval = 1  # s
steps_between_output_saves = round(output_interval / time_step)
step_count = round(window_duration / output_interval) * steps_between_output_saves

# ground
conductivity_file = "data/conduct.json"
air_conductivity = 0.0  # S/m
earth_radius = 6_371_008.8  # m
projection_center_latitude = 63.83  # degrees, Umeå
projection_center_longitude = 20.26  # degrees, Umeå
projection_scale_factor = 1  # length factor at the center

ground_layer_count = 6  # 10 km layers of the ground model
ground_surface_z_index = domain.ground_grid.domain_start[2] + ground_layer_count  # k_g


def create_ground_conductivity(
    conductivity_file: str,
    grid: Grid,
    projection_center_latitude: float,
    projection_center_longitude: float,
    projection_scale_factor: float,
    earth_radius: float,
) -> np.ndarray:
    """Conductivity (S/m) of the ground in the physical domain, as in case_20.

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
    ground_conductivity: np.ndarray, air_conductivity: float, grid: Grid
) -> np.ndarray:
    """Conductivity (S/m) of the x, y and z edges on the whole grid, as in case_20.

    Shape (3, *grid.shape). The x and y edges on the surface plane get the mean of the top
    layer and the air. The boundary layers repeat the values on the boundary of the physical
    domain, orthogonal to the boundary.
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


def downsample_in_time(
    sample_times: np.ndarray, values: np.ndarray, interval: float, duration: float
) -> tuple[np.ndarray, np.ndarray]:
    """Block means: at the times 0, interval, 2 interval, ... duration the mean of the samples
    within interval / 2 of that time (missing values ignored), shape (new times, ...).

    sample_times (s) is the time of every entry of values along the first axis.
    """
    new_times = interval * np.arange(round(duration / interval) + 1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)  # all samples missing
        new_values = np.array(
            [
                np.nanmean(
                    values[np.abs(sample_times - new_time) < interval / 2], axis=0
                )
                for new_time in new_times
            ]
        )
    return new_times, new_values


def read_downsampled_image_data(
    text_file: str,
    window_start: datetime,
    window_duration: float,
    downsample_interval: float,
    header_line_count: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Times (s after window_start) and magnetic field (nT, IMAGE components X, Y, Z) of the
    window, downsampled in time. The field has shape (times, stations, 3).
    """
    times, field = read_magnetic_field(text_file, header_line_count)
    seconds = np.array(
        [(timestamp - window_start).total_seconds() for timestamp in times]
    )
    return downsample_in_time(seconds, field, downsample_interval, window_duration)


def convert_to_grid_components(
    image_field: np.ndarray,
    component_columns: tuple[int, ...],
    component_signs: tuple[int, ...],
    tesla_per_nanotesla: float,
) -> np.ndarray:
    """IMAGE X (north), Y (east), Z (down) in nT as B_x, B_y, B_z in T; last axis the components."""
    return (
        tesla_per_nanotesla
        * np.array(component_signs)
        * image_field[..., list(component_columns)]
    )


def project_stations(
    latitudes: np.ndarray,
    longitudes: np.ndarray,
    projection_center_latitude: float,
    projection_center_longitude: float,
    projection_scale_factor: float,
    earth_radius: float,
    grid: Grid,
) -> np.ndarray:
    """Station positions (m) from the grid node (0, 0), shape (stations, 2).

    The projection center is at the middle of the physical domain.
    """
    return (
        preprocess.stereographic_projection(
            latitudes,
            longitudes,
            projection_center_latitude,
            projection_center_longitude,
            projection_scale_factor,
            earth_radius,
        )
        + grid.cell_size * np.array(grid.domain_shape[:2]) / 2
        + grid.cell_size * np.array(grid.domain_start[:2])
    )


def choose_stations(
    station_positions: np.ndarray, magnetic_field: np.ndarray, grid: Grid
) -> np.ndarray:
    """Mask of the stations inside the physical domain with no missing value in magnetic_field
    (times, stations, 3)."""
    first_position = grid.cell_size * np.array(grid.domain_start[:2])
    last_position = first_position + grid.cell_size * (
        np.array(grid.domain_shape[:2]) - 1
    )
    inside = np.all(
        (station_positions >= first_position) & (station_positions <= last_position),
        axis=1,
    )
    return inside & np.isfinite(magnetic_field).all(axis=(0, 2))


def read_station_data() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Magnetometer data of the window, downsampled in time, on the stations inside the domain with data.

    Returns the codes of these stations, their positions (m) from the grid node (0, 0), shape (stations, 2),
    and their B (T) at data_step_times, shape (times, stations, 3).
    """
    storm_start = datetime.strptime(
        f"{data_date} {storm_start_time}", "%Y%m%d %H:%M:%S"
    )
    window_start = storm_start - timedelta(seconds=window_duration / 2)  # t_0
    text_file = perturbation_file
    text2_file = f"data/IMAGE_{data_date}_text2.txt"
    _, image_field = read_downsampled_image_data(
        text_file,
        window_start,
        window_duration,
        downsample_interval,
        data_header_line_count,
    )
    station_codes = np.array(read_station_codes(text_file))
    station_coordinates = read_station_coordinates(text2_file)
    station_positions = project_stations(
        station_coordinates[:, 0],
        station_coordinates[:, 1],
        projection_center_latitude,
        projection_center_longitude,
        projection_scale_factor,
        earth_radius,
        domain.ground_grid,
    )
    used = choose_stations(station_positions, image_field, domain.ground_grid)
    print(
        f"{used.sum()} of {len(used)} stations inside the domain with data: "
        f"{', '.join(station_codes[used])}"
    )
    station_field = convert_to_grid_components(
        image_field[:, used],
        grid_component_columns,
        grid_component_signs,
        tesla_per_nanotesla,
    )
    return station_codes[used], station_positions[used], station_field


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

    grid = domain.ground_grid
    ground_conductivity = create_ground_conductivity(
        conductivity_file,
        grid,
        projection_center_latitude,
        projection_center_longitude,
        projection_scale_factor,
        earth_radius,
    )
    assert ground_conductivity.shape[2] == ground_layer_count
    assert ground_surface_z_index == grid.shape[2] - 2  # the wall of the top face
    conductivity = create_full_grid_conductivity(
        ground_conductivity, air_conductivity, grid
    )

    # boundary data on the plane of the top face at every data time
    _, station_positions, station_field = read_station_data()
    boundary_fields = interpolation.create_boundary_fields(
        station_field,
        station_positions,
        grid.shape[:2],
        grid.cell_size,
        space_interpolation_method,
        space_interpolation_parameters[space_interpolation_method],
        vacuum_permeability,
    )
    boundary_condition_data_per_face = {
        "z_high": interpolation.make_boundary_data(
            data_step_times, boundary_fields, t_minus, time_step
        )
    }
    print(
        f"{ramp_step_count + step_count} steps of {time_step:.2e} s from t_- = {t_minus} s "
        f"to T = {T:.0f} s, output every {steps_between_output_saves} steps from t_0 = 0",
        flush=True,
    )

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
        source_current=None,  # the boundary data drive the fields
        add_sources_hook=None,
        initial_condition=initial_condition,
    )

    # from t_- to t_0: the ramp of the boundary data, no output
    print(f"ramp from t_- = {t_minus} s to t_0 = 0", flush=True)
    solver.advance_n_timestep(simulation=simulation, n=ramp_step_count)

    # from t_0 to T: output every output_interval
    for first_step_idx in range(0, step_count, steps_between_output_saves):
        E, B = solver.advance_n_timestep(
            simulation=simulation, n=steps_between_output_saves
        )

        last_step_idx = first_step_idx + steps_between_output_saves
        np.save(f"results/E_{last_step_idx:06d}.npy", E)
        np.save(f"results/B_{last_step_idx:06d}.npy", B)
        print(
            f"step {last_step_idx}/{step_count} ({last_step_idx / step_count:.0%})",
            flush=True,
        )

    solver.delete_simulation(simulation)

    fdtd.reset_gpu()

    print("Done!")
