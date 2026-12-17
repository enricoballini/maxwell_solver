import functools
import json
import math
import os
import sys
import time
import warnings
from datetime import datetime

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import fdtd, time_stepping
from utils import grid, interpolation, preprocess

from plot_IMAGE_magnetometer_data import (
    read_magnetic_field,
    read_station_codes,
    read_station_coordinates,
)

# problem setup and data: ---------------------------------------------------
# Theory: notes-umea/03_physics.tex, "B data", "Implemented approach: synthetic data before t0".
# The ground alone: the magnetic field of the IMAGE magnetometers is the boundary condition on its
# top face (PMC face with data), PML on the other five faces.

speed_of_light = 299792458  # m/s
vacuum_permeability = 4 * math.pi * 1e-7  # H/m
vacuum_permittivity = 1 / speed_of_light**2 / vacuum_permeability  # F/m
relative_permittivity = 1

# grid: the whole Fennoscandia of case_1 and case_3
cell_size = 10_000  # m
domain_x_length = 2_300_000  # m, between the boundary layers
domain_y_length = 2_600_000  # m
domain_z_length = 70_000  # m, the six ground layers and the surface plane
time_step = 0.99 * cell_size / (math.sqrt(3) * speed_of_light)  # s

# boundary conditions: the top face z = 0 carries the data
pml_size = 10  # node layers outside the domain on every PML face, along its normal
alpha_max = 1e-8
pml_grading_order = 3
pml_alpha_grading_order = 1
pml_kappa_max = 1
pml_sigma_max_factor = 0.8
ground_grid = grid.Grid(
    cell_size,
    domain_shape=tuple(
        round(length / cell_size)
        for length in (domain_x_length, domain_y_length, domain_z_length)
    ),
    face_types={
        "x_low": "pml",
        "x_high": "pml",
        "y_low": "pml",
        "y_high": "pml",
        "z_low": "pml",
        "z_high": "pmc",
    },
    pml_layer_count=pml_size,
)

# magnetometer data (IMAGE network, 10 s samples) and the simulated time window
data_date = "20240510"  # YYYYMMDD, UT
window_start_time = "22:30:00"  # UT, t_0
window_duration = 600  # s, T - t_0
ramp_duration = 3600  # s, t_0 - t_-, rounded to a whole number of downsample intervals
downsample_interval = 60  # s
data_header_line_count = 2
tesla_per_nanotesla = 1e-9
# IMAGE: X north, Y east, Z down; grid: x east, y north, z up
grid_component_columns = (1, 0, 2)
grid_component_signs = (1, 1, -1)
interpolation_exponent = 4  # p
gradient_correction_factor = 1  # nu
progress_interval = 1_000_000  # steps between two progress lines

# ground
conductivity_file = "data/conduct.json"
air_conductivity = 0.0  # S/m
earth_radius = 6_371_008.8  # m
projection_center_latitude = 63.83  # degrees, Umeå
projection_center_longitude = 20.26  # degrees, Umeå
projection_scale_factor = 1  # length factor at the center


def create_ground_conductivity(
    conductivity_file,
    grid,
    projection_center_latitude,
    projection_center_longitude,
    projection_scale_factor,
    earth_radius,
):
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


def create_conductivity(ground_conductivity, air_conductivity, grid):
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


def downsample_in_time(sample_times, values, interval, duration):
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
    text_file,
    window_start,
    window_duration,
    downsample_interval,
    header_line_count,
):
    """Times (s after window_start) and magnetic field (nT, IMAGE components X, Y, Z) of the
    window, downsampled in time. The field has shape (times, stations, 3).
    """
    times, field = read_magnetic_field(text_file, header_line_count)
    seconds = np.array(
        [(timestamp - window_start).total_seconds() for timestamp in times]
    )
    return downsample_in_time(seconds, field, downsample_interval, window_duration)


def convert_to_grid_components(
    image_field, component_columns, component_signs, tesla_per_nanotesla
):
    """IMAGE X (north), Y (east), Z (down) in nT as B_x, B_y, B_z in T; last axis the components."""
    return (
        tesla_per_nanotesla
        * np.array(component_signs)
        * image_field[..., list(component_columns)]
    )


def project_stations(
    latitudes,
    longitudes,
    projection_center_latitude,
    projection_center_longitude,
    projection_scale_factor,
    earth_radius,
    grid,
):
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


def choose_stations(station_positions, magnetic_field, grid):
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


def simulate(
    run_simulation,
    step_count,
    sample_interval,
    progress_interval,
    vacuum_permeability,
    store_sample,
):
    """One simulation with the hooks that sample E and B every sample_interval steps and print
    the progress every progress_interval steps; store_sample(sample_number, E, B)."""
    keep_previous_magnetic_field_hook, after_magnetic_update_hook = (
        time_stepping.make_sampling_hooks(
            sample_interval, vacuum_permeability, store_sample
        )
    )
    report_progress_hook = time_stepping.make_progress_and_snapshot_hook(
        step_count, progress_interval, progress_interval, time_stepping.do_nothing_hook
    )

    def before_magnetic_update_hook(simulation, step):
        keep_previous_magnetic_field_hook(simulation, step)
        report_progress_hook(simulation, step)

    run_simulation(
        before_magnetic_update_hook=before_magnetic_update_hook,
        after_magnetic_update_hook=after_magnetic_update_hook,
        add_sources_hook=time_stepping.do_nothing_hook,
    )


if __name__ == "__main__":
    fdtd.reset_gpu()
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    os.makedirs("results", exist_ok=True)
    tic = time.time()

    # 1. magnetometer data of the window, downsampled in time, on the stations inside the domain
    window_start = datetime.strptime(
        f"{data_date} {window_start_time}", "%Y%m%d %H:%M:%S"
    )
    text_file = f"data/IMAGE_{data_date}_text.txt"
    text2_file = f"data/IMAGE_{data_date}_text2.txt"
    data_times, image_field = read_downsampled_image_data(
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
        ground_grid,
    )
    used = choose_stations(station_positions, image_field, ground_grid)
    print(
        f"{used.sum()} of {len(used)} stations inside the domain with data: "
        f"{', '.join(station_codes[used])}"
    )
    station_field = convert_to_grid_components(
        image_field[:, used],
        grid_component_columns,
        grid_component_signs,
        tesla_per_nanotesla,
    )  # T, shape (times, stations, 3)
    station_positions = station_positions[used]

    # 2. boundary data on the plane of the top face at every data time
    boundary_fields = interpolation.create_boundary_fields(
        station_field,
        station_positions,
        ground_grid.shape[:2],
        cell_size,
        interpolation_exponent,
        gradient_correction_factor,
        vacuum_permeability,
    )

    # 3. time axis: t = 0 at t_-, t_0 after ramp_steps; data and samples on multiples of sample_interval
    sample_interval = round(downsample_interval / time_step)  # steps
    ramp_steps = sample_interval * round(ramp_duration / (sample_interval * time_step))
    window_steps = sample_interval * (len(data_times) - 1)
    step_count = ramp_steps + window_steps
    data_step_times = (
        ramp_steps + sample_interval * np.arange(len(data_times))
    ) * time_step
    print(
        f"{step_count} steps of {time_step:.2e} s: ramp {ramp_steps * time_step:.0f} s, "
        f"window {window_steps * time_step:.0f} s, one sample every {sample_interval} steps",
        flush=True,
    )

    ground_conductivity = create_ground_conductivity(
        conductivity_file,
        ground_grid,
        projection_center_latitude,
        projection_center_longitude,
        projection_scale_factor,
        earth_radius,
    )
    ground_surface_z_index = (
        ground_grid.domain_start[2] + ground_conductivity.shape[2]
    )  # k_g
    assert (
        ground_surface_z_index == ground_grid.shape[2] - 2
    )  # the wall of the top face
    run_simulation = functools.partial(
        time_stepping.run_simulation,
        cell_size=cell_size,
        time_step=time_step,
        vacuum_permeability=vacuum_permeability,
        vacuum_permittivity=vacuum_permittivity,
        step_count=step_count,
        grid_shape=ground_grid.shape,
        domain_lengths=(domain_x_length, domain_y_length, domain_z_length),
        pml_layer_count=pml_size,
        alpha_max=alpha_max,
        first_ex_edge_with_pml_memory=0,
        pml_grading_order=pml_grading_order,
        pml_alpha_grading_order=pml_alpha_grading_order,
        pml_kappa_max=pml_kappa_max,
        pml_sigma_max_factor=pml_sigma_max_factor,
        conductivity=create_conductivity(
            ground_conductivity, air_conductivity, ground_grid
        ),
        relative_permittivity=(relative_permittivity,) * 3,
        face_types=ground_grid.face_types,
        face_data={
            "z_high": interpolation.make_boundary_data(
                data_step_times, boundary_fields, 0.0, time_step
            )
        },
    )

    # 4. simulation, B at the stations and E on the surface plane at every sample
    simulated_station_field = []
    surface_electric_field = []

    def store_sample(sample_number, electric_field, magnetic_field):
        simulated_station_field.append(
            interpolation.sample_stations(
                magnetic_field, station_positions, ground_surface_z_index, cell_size
            )
        )
        surface_electric_field.append(electric_field[:2, :, :, ground_surface_z_index])

    simulate(
        run_simulation,
        step_count,
        sample_interval,
        progress_interval,
        vacuum_permeability,
        store_sample,
    )
    np.savez(
        "results/stations.npz",
        station_codes=station_codes[used],
        station_coordinates=station_coordinates[used],
        station_positions=station_positions,
        window_start=str(window_start),
        data_times=data_step_times,
        data_field=station_field,
        sample_times=sample_interval
        * time_step
        * np.arange(1, len(simulated_station_field) + 1),
        simulated_field=np.array(simulated_station_field),
        ramp_start_time=0.0,
        surface_electric_field=np.array(surface_electric_field),
    )
    fdtd.reset_gpu()

    print(f"Elapsed time is {time.time() - tic:.0f} seconds.")
    print("Done!")
