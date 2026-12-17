# ruff: noqa: I001
import functools
import json
import math
import os
import time

import domain_reference  # puts the folder of src and utils on the path
import numpy as np
from scipy.interpolate import BSpline
from src import fdtd, time_stepping
from utils import preprocess

# problem setup and data: ---------------------------------------------------
# The method of case_22 with synthetic magnetometers. This file sets up the problem and runs the reference: a
# current sheet above the ground gives the data at the stations. main_reconstruction.py then simulates the ground
# alone, with the data on its top face, and compares it with this run. Reference current, stations and
# measurement times are those of case_20.

speed_of_light = 299792458  # m/s
vacuum_permeability = 4 * math.pi * 1e-7  # H/m
vacuum_permittivity = 1 / speed_of_light**2 / vacuum_permeability  # F/m
relative_permittivity = 1

time_step = 0.99 * domain_reference.cell_size / (math.sqrt(3) * speed_of_light)  # s
step_count = 150_000  # half of the time window of case_3

# boundary conditions: PML on every face of the reference run
alpha_max = 1e-8
pml_grading_order = 3
pml_alpha_grading_order = 1
pml_kappa_max = 1
pml_sigma_max_factor = 0.8

# reference current: a sheet at the height z0
sheet_height = 100_000  # m above the ground, z0
spline_count_x = 3  # cubic B-splines, zero on the outer faces of the grid
spline_count_y = 3
reference_current = 100e3  # A, stream function amplitude of every reference spline

# stations: random cells of the ground, the magnetometer at the centre of the cell
station_count = 5  # n_stations
station_seed = 0

# measurement times: equally spaced, the last one at the end of the time window
measurement_count = 10  # n_times
measurement_interval = step_count // measurement_count  # steps
progress_interval = 5000  # steps between two progress lines
measurement_steps = measurement_interval * np.arange(1, measurement_count + 1)
measurement_times = measurement_steps * time_step  # s
duration = step_count * time_step  # s
shape_count = spline_count_x * spline_count_y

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


def cubic_b_spline(spline_index, spline_count, length, positions):
    """B-spline number spline_index (from 0) of spline_count on [0, length].

    Uniform knots; every spline, and its two derivatives, vanishes at 0 and length.
    """
    knot_spacing = length / (spline_count + 3)
    knots = knot_spacing * np.arange(spline_index, spline_index + 5)
    return np.nan_to_num(BSpline.basis_element(knots, extrapolate=False)(positions))


def create_shape_currents(spline_count_x, spline_count_y, grid):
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


def create_polynomial_pulse(times, duration):
    """16 s^2 (1 - s)^2 with s = times / duration: grows from 0 to 1 at the middle of
    the duration and decreases back to 0 at its end.
    """
    scaled_times = times / duration
    return 16 * scaled_times**2 * (1 - scaled_times) ** 2


def make_sheet_current_hook(shape_currents, amplitude_series, current_sheet_z_index):
    """add_sources_hook: J^{n+1/2} = sum_a amplitude_series[n, a] r_a on the plane
    k = current_sheet_z_index; shape_currents = (r_a on the Ex edges, r_a on the Ey edges).
    """

    def add_sources_hook(simulation, step):
        for axis, shape_current in zip("xy", shape_currents):
            fdtd.add_current_density(
                simulation,
                axis,
                (0, 0, current_sheet_z_index),
                np.tensordot(amplitude_series[step], shape_current, 1)[:, :, None],
            )

    return add_sources_hook


def simulate(
    run_simulation,
    add_sources_hook,
    step_count,
    progress_interval,
    storing_interval,
    vacuum_permeability,
):
    """One simulation, printing the progress every progress_interval steps. Returns E
    and B stored every storing_interval steps, both of shape (times, 3, *grid_shape).
    """
    electric_fields, magnetic_fields = [], []

    def store_sample(sample_number, electric_field, magnetic_field):
        electric_fields.append(electric_field)
        magnetic_fields.append(magnetic_field)

    keep_previous_magnetic_field_hook, after_magnetic_update_hook = (
        time_stepping.make_sampling_hooks(
            storing_interval, vacuum_permeability, store_sample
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
        add_sources_hook=add_sources_hook,
    )
    return np.array(electric_fields), np.array(magnetic_fields)


def choose_station_nodes(station_count, station_seed, grid):
    """Grid indices (i, j) of station_count different random cells of the physical
    domain, shape (station_count, 2).
    """
    cell_numbers = np.random.default_rng(station_seed).choice(
        grid.domain_shape[0] * grid.domain_shape[1], station_count, replace=False
    )
    return np.column_stack(
        np.unravel_index(cell_numbers, grid.domain_shape[:2])
    ) + np.array(grid.domain_start[:2])


run_simulation = functools.partial(
    time_stepping.run_simulation,
    cell_size=domain_reference.cell_size,
    time_step=time_step,
    vacuum_permeability=vacuum_permeability,
    vacuum_permittivity=vacuum_permittivity,
    step_count=step_count,
    pml_layer_count=domain_reference.pml_size,
    alpha_max=alpha_max,
    first_ex_edge_with_pml_memory=0,
    pml_grading_order=pml_grading_order,
    pml_alpha_grading_order=pml_alpha_grading_order,
    pml_kappa_max=pml_kappa_max,
    pml_sigma_max_factor=pml_sigma_max_factor,
    relative_permittivity=(relative_permittivity,) * 3,
)


if __name__ == "__main__":
    fdtd.reset_gpu()
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    os.makedirs("results", exist_ok=True)
    tic = time.time()

    preprocess.check_domain_lengths(
        (
            domain_reference.domain_x_length,
            domain_reference.domain_y_length,
            domain_reference.domain_z_length,
        ),
        domain_reference.cell_size,
    )
    preprocess.check_alpha_max(alpha_max)
    preprocess.check_time_step(
        time_step,
        domain_reference.cell_size,
        (relative_permittivity,) * 3,
        vacuum_permeability,
        vacuum_permittivity,
    )

    ground_conductivity = create_ground_conductivity(
        conductivity_file,
        domain_reference.reference_grid,
        projection_center_latitude,
        projection_center_longitude,
        projection_scale_factor,
        earth_radius,
    )
    ground_surface_z_index = (
        domain_reference.reference_grid.domain_start[2] + ground_conductivity.shape[2]
    )  # k_g
    current_sheet_z_index = ground_surface_z_index + round(
        sheet_height / domain_reference.cell_size
    )
    shape_currents = create_shape_currents(
        spline_count_x, spline_count_y, domain_reference.reference_grid
    )
    source_times = (np.arange(step_count) + 0.5) * time_step  # s, t_{n+1/2}

    print("reference run: sheet current, ground below", flush=True)

    reference_electric_fields, reference_magnetic_fields = simulate(
        run_simulation=functools.partial(
            run_simulation,
            grid_shape=domain_reference.reference_grid.shape,
            conductivity=create_conductivity(
                ground_conductivity, air_conductivity, domain_reference.reference_grid
            ),
            face_types=domain_reference.reference_grid.face_types,
            face_data={},
        ),
        add_sources_hook=make_sheet_current_hook(
            shape_currents,
            reference_current
            * create_polynomial_pulse(source_times, duration)[:, None]
            * np.ones(shape_count),
            current_sheet_z_index,
        ),
        step_count=step_count,
        progress_interval=progress_interval,
        storing_interval=measurement_interval,
        vacuum_permeability=vacuum_permeability,
    )
    np.save("results/E_reference.npy", reference_electric_fields)
    np.save("results/B_reference.npy", reference_magnetic_fields)

    fdtd.reset_gpu()

    print(f"Elapsed time is {time.time() - tic:.0f} seconds.")
    print("Done!")
