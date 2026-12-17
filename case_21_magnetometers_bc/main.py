import functools
import json
import math
import os
import sys
import time

import numpy as np
from scipy.interpolate import BSpline
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import fdtd, time_stepping
from utils import interpolation, preprocess

# problem setup and data: ---------------------------------------------------
# Theory: notes-umea/03_physics.tex, "B data", "Implemented approach: synthetic data before t0". README.md.
# The method of case_22 with synthetic magnetometers: a reference run with a current sheet gives the data at
# the stations; the ground alone, with the data on its top face (PMC) and PML on the other five faces,
# reconstructs the fields. Reference current, stations and measurement times are those of case_20.

speed_of_light = 299792458  # m/s
vacuum_permeability = 4 * math.pi * 1e-7  # H/m
vacuum_permittivity = 1 / speed_of_light**2 / vacuum_permeability  # F/m
relative_permittivity = 1

# grid: window of the ground model and of the domain, centred on the projection center
cell_size = 10_000  # m
domain_x_length = 600_000  # m, between the boundary layers
domain_y_length = 600_000  # m
domain_z_length = 300_000  # m, reference run: the ground and the air above it
ground_domain_z_length = (
    70_000  # m, reconstruction: the six ground layers and the surface plane
)
time_step = 0.99 * cell_size / (math.sqrt(3) * speed_of_light)  # s
step_count = 150_000  # half of the time window of case_3

# boundary conditions: PML on every face of the reference run; the reconstruction has the data
# on its top face z = 0
reference_face_types = {face: "pml" for face in fdtd.face_names}
ground_face_types = {
    "x_low": "pml",
    "x_high": "pml",
    "y_low": "pml",
    "y_high": "pml",
    "z_low": "pml",
    "z_high": "pmc",
}
pml_size = 10  # cells on every PML face
alpha_max = 1e-8
pml_grading_order = 3
pml_alpha_grading_order = 1
pml_kappa_max = 1
pml_sigma_max_factor = 0.8
domain_shape = tuple(
    round(length / cell_size)
    for length in (domain_x_length, domain_y_length, domain_z_length)
)  # reference run
reference_layer_counts = preprocess.count_boundary_layers(
    reference_face_types, pml_size
)
grid_shape = preprocess.compute_grid_shape(domain_shape, reference_face_types, pml_size)
ground_domain_shape = (
    *domain_shape[:2],
    round(ground_domain_z_length / cell_size),
)
ground_layer_counts = preprocess.count_boundary_layers(ground_face_types, pml_size)
ground_grid_shape = preprocess.compute_grid_shape(
    ground_domain_shape, ground_face_types, pml_size
)

# reference current: a sheet at the height z0
sheet_height = 100_000  # m above the ground, z0
spline_count_x = 3  # cubic B-splines, zero on the outer faces of the grid
spline_count_y = 3
reference_current = 100e3  # A, stream function amplitude of every reference spline

# stations: random cells of the ground, the magnetometer at the centre of the cell
station_count = 5  # n_stations
station_seed = 0
interpolation_exponent = 4  # p
gradient_correction_factor = 1  # nu
ramp_start_time = (
    0.0  # s, quiet start: B = 0 until here, linear ramp to the first measurement
)

# measurement times: equally spaced, the last one at the end of the time window
measurement_count = 10  # n_times
measurement_interval = step_count // measurement_count  # steps
progress_interval = 5000  # steps between two progress lines

# ground
conductivity_file = "data/conduct.json"
air_conductivity = 0.0  # S/m
earth_radius = 6_371_008.8  # m
projection_center_latitude = 63.83  # degrees, Umeå
projection_center_longitude = 20.26  # degrees, Umeå
projection_scale_factor = 1  # length factor at the center


def nearest_data_point_indices(data_points, cell_size, node_shape):
    """Copied from J. Vaverka's script, k-d tree instead of its loop:
    /home/space2/Vaverka/Heritage/Complet_notes_and_codes/codes/gprMax/Conductivity/conductivity_10km_Final.m
    """
    grid_nodes = cell_size * np.moveaxis(np.indices(node_shape), 0, -1)
    return cKDTree(data_points).query(grid_nodes)[1]


def create_ground_conductivity(
    conductivity_file,
    domain_shape,
    cell_size,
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
    domain_center = cell_size * np.array(domain_shape[:2]) / 2  # m
    nearest_data_point = nearest_data_point_indices(
        data_point_positions + domain_center, cell_size, domain_shape[:2]
    )

    # conductance (S) of the six 10 km layers, bottom to top
    layer_conductance = np.array(
        [ground_model[f"Crust{top:02d}_{top + 10}km"] for top in range(50, -1, -10)]
    )
    # water and sediments lie within the top 10 km
    layer_conductance[-1] += np.add(ground_model["Water"], ground_model["Sediments"])
    assert cell_size == 10e3  # one cell per layer
    return np.moveaxis(layer_conductance[:, nearest_data_point] / cell_size, 0, -1)


def create_conductivity(
    ground_conductivity, domain_shape, air_conductivity, layer_counts
):
    """Conductivity (S/m) of the x, y and z edges on the whole grid, as in case_20.

    Shape (3, nodes along x, nodes along y, nodes along z). The x and y edges on the surface
    plane get the mean of the top layer and the air. The boundary layers repeat the values on
    the boundary of the physical domain, orthogonal to the boundary.
    """
    ground_layer_count = ground_conductivity.shape[2]
    air_layer_count = domain_shape[2] - ground_layer_count
    air_layers = np.full((*domain_shape[:2], air_layer_count), air_conductivity)
    domain_layers = np.concatenate([ground_conductivity, air_layers], axis=2)
    domain_conductivity = np.stack([domain_layers] * 3)
    x_edges, y_edges = domain_conductivity[:2]
    surface_conductivity = (ground_conductivity[:, :, -1] + air_conductivity) / 2
    x_edges[:, :, ground_layer_count] = surface_conductivity
    y_edges[:, :, ground_layer_count] = surface_conductivity
    padding = [(0, 0)] + [layer_counts[axis] for axis in "xyz"]
    return np.pad(domain_conductivity, padding, mode="edge")


def cubic_b_spline(spline_index, spline_count, length, positions):
    """B-spline number spline_index (from 0) of spline_count on [0, length].

    Uniform knots; every spline, and its two derivatives, vanishes at 0 and length.
    """
    knot_spacing = length / (spline_count + 3)
    knots = knot_spacing * np.arange(spline_index, spline_index + 5)
    return np.nan_to_num(BSpline.basis_element(knots, extrapolate=False)(positions))


def create_shape_currents(spline_count_x, spline_count_y, grid_shape, cell_size):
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
                    cell_size * (node_count - 1),
                    cell_size * (np.arange(node_count + 1) - 0.5),
                )
                for spline_index in range(spline_count)
            ]
        )
        for spline_count, node_count in zip(
            (spline_count_x, spline_count_y), grid_shape[:2]
        )
    )
    stream_functions = np.einsum("ik,jl->ijkl", splines_x, splines_y).reshape(
        spline_count_x * spline_count_y, grid_shape[0] + 1, grid_shape[1] + 1
    )
    # index (k, l) of stream_functions is the point (k - 1/2, l - 1/2)
    current_x = np.diff(stream_functions[:, 1:, :], axis=2) / cell_size**2
    current_y = -np.diff(stream_functions[:, :, 1:], axis=1) / cell_size**2
    return current_x, current_y


def create_polynomial_pulse(times, duration):
    """16 s^2 (1 - s)^2 with s = times / duration: grows from 0 to 1 at the middle of
    the duration and decreases back to 0 at its end.
    """
    scaled_times = times / duration
    return 16 * scaled_times**2 * (1 - scaled_times) ** 2


def make_sheet_current_hook(shape_currents, amplitude_series, sheet_node):
    """Hook add_sources: J^{n+1/2} = sum_a amplitude_series[n, a] r_a on the plane
    k = sheet_node; shape_currents = (r_a on the Ex edges, r_a on the Ey edges).
    """

    def add_sources(simulation, step):
        for axis, shape_current in zip("xy", shape_currents):
            fdtd.add_current_density(
                simulation,
                axis,
                (0, 0, sheet_node),
                np.tensordot(amplitude_series[step], shape_current, 1)[:, :, None],
            )

    return add_sources


def simulate(
    run_simulation,
    add_sources,
    step_count,
    progress_interval,
    measurement_interval,
    vacuum_permeability,
):
    """One simulation, printing the progress every progress_interval steps. Returns E
    and B at the measurement times, both of shape (times, 3, *grid_shape).
    """
    electric_fields, magnetic_fields = [], []

    def store_sample(sample_number, electric_field, magnetic_field):
        electric_fields.append(electric_field)
        magnetic_fields.append(magnetic_field)

    keep_previous_magnetic_field, after_magnetic_update = (
        time_stepping.make_sampling_hooks(
            measurement_interval, vacuum_permeability, store_sample
        )
    )
    report_progress = time_stepping.make_progress_and_snapshot_hook(
        step_count, progress_interval, progress_interval, time_stepping.do_nothing
    )

    def before_magnetic_update(simulation, step):
        keep_previous_magnetic_field(simulation, step)
        report_progress(simulation, step)

    run_simulation(
        before_magnetic_update=before_magnetic_update,
        after_magnetic_update=after_magnetic_update,
        add_sources=add_sources,
    )
    return np.array(electric_fields), np.array(magnetic_fields)


def choose_station_nodes(station_count, station_seed, domain_shape, pml_size):
    """Grid indices (i, j) of station_count different random cells of the physical
    domain, shape (station_count, 2).
    """
    cell_numbers = np.random.default_rng(station_seed).choice(
        domain_shape[0] * domain_shape[1], station_count, replace=False
    )
    return np.column_stack(np.unravel_index(cell_numbers, domain_shape[:2])) + pml_size


def relative_difference(values, reference_values):
    return np.linalg.norm(values - reference_values) / np.linalg.norm(reference_values)


def norms_per_time(values):
    """Euclidean norm of each entry along the first axis."""
    return np.linalg.norm(values.reshape(len(values), -1), axis=1)


def ground_values(fields, surface_index, field_name, pml_size, domain_shape):
    """The components of fields (times, 3, *grid_shape) that lie in the ground, z <= 0, inside
    the physical domain: shape (times, values).

    E_x, E_y are on the nodes, up to the surface plane k_g; E_z up to k_g - 1/2, index k_g - 1.
    B_x, B_y are half a cell above the nodes, up to index k_g - 1 (z = -5 km); B_z up to k_g.
    """
    last_tangential, last_normal = {
        "E": (surface_index, surface_index - 1),
        "B": (surface_index - 1, surface_index),
    }[field_name]
    x_nodes = slice(pml_size, pml_size + domain_shape[0])
    y_nodes = slice(pml_size, pml_size + domain_shape[1])
    tangential = fields[:, :2, x_nodes, y_nodes, pml_size : last_tangential + 1]
    normal = fields[:, 2, x_nodes, y_nodes, pml_size : last_normal + 1]
    return np.concatenate(
        [tangential.reshape(len(fields), -1), normal.reshape(len(fields), -1)], axis=1
    )


if __name__ == "__main__":
    fdtd.reset_gpu()
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    os.makedirs("results", exist_ok=True)
    tic = time.time()

    ground_conductivity = create_ground_conductivity(
        conductivity_file,
        domain_shape,
        cell_size,
        projection_center_latitude,
        projection_center_longitude,
        projection_scale_factor,
        earth_radius,
    )
    surface_index = reference_layer_counts["z"][0] + ground_conductivity.shape[2]  # k_g
    assert surface_index == ground_grid_shape[2] - 2  # the wall of the top face
    sheet_node = surface_index + round(sheet_height / cell_size)
    shape_currents = create_shape_currents(
        spline_count_x, spline_count_y, grid_shape, cell_size
    )
    shape_count = spline_count_x * spline_count_y
    station_nodes = choose_station_nodes(
        station_count, station_seed, domain_shape, pml_size
    )
    station_positions = cell_size * (station_nodes + 0.5)  # m from the node (0, 0)
    run_simulation = functools.partial(
        time_stepping.run_simulation,
        cell_size=cell_size,
        time_step=time_step,
        vacuum_permeability=vacuum_permeability,
        vacuum_permittivity=vacuum_permittivity,
        step_count=step_count,
        pml_layer_count=pml_size,
        alpha_max=alpha_max,
        first_ex_edge_with_pml_memory=0,
        pml_grading_order=pml_grading_order,
        pml_alpha_grading_order=pml_alpha_grading_order,
        pml_kappa_max=pml_kappa_max,
        pml_sigma_max_factor=pml_sigma_max_factor,
        relative_permittivity=(relative_permittivity,) * 3,
    )
    simulate_with_sources = functools.partial(
        simulate,
        step_count=step_count,
        progress_interval=progress_interval,
        measurement_interval=measurement_interval,
        vacuum_permeability=vacuum_permeability,
    )

    source_times = (np.arange(step_count) + 0.5) * time_step  # s, t_{n+1/2}
    measurement_steps = measurement_interval * np.arange(1, measurement_count + 1)
    measurement_times = measurement_steps * time_step  # s
    duration = step_count * time_step  # s

    # 1. reference solution, as in case_20: the sheet current, the ground and the air above it
    print("\n1/2 reference run: sheet current, ground below", flush=True)
    reference_electric_fields, reference_magnetic_fields = simulate_with_sources(
        functools.partial(
            run_simulation,
            grid_shape=grid_shape,
            domain_lengths=(domain_x_length, domain_y_length, domain_z_length),
            conductivity=create_conductivity(
                ground_conductivity,
                domain_shape,
                air_conductivity,
                reference_layer_counts,
            ),
            face_types=reference_face_types,
            face_data={},
        ),
        make_sheet_current_hook(
            shape_currents,
            reference_current
            * create_polynomial_pulse(source_times, duration)[:, None]
            * np.ones(shape_count),
            sheet_node,
        ),
    )
    np.savez(
        "results/reference.npz",
        E=reference_electric_fields,
        B=reference_magnetic_fields,
    )
    print(f"reference run done, {time.time() - tic:.0f} s", flush=True)

    # 2. synthetic magnetometers: B of the reference at the stations at the measurement times,
    # and the boundary data on the plane of the top face, from t = 0 (B = 0) to the data
    data = np.array(
        [
            interpolation.sample_stations(
                magnetic_field, station_positions, surface_index, cell_size
            )
            for magnetic_field in reference_magnetic_fields
        ]
    ).astype(float)  # T, shape (times, stations, 3)
    boundary_fields = interpolation.create_boundary_fields(
        data,
        station_positions,
        ground_grid_shape[:2],
        cell_size,
        interpolation_exponent,
        gradient_correction_factor,
        vacuum_permeability,
    )

    # 3. the ground alone with the data on its top face, no ionospheric current
    print("\n2/2 boundary condition run: B_x, B_y from the stations", flush=True)
    reconstructed_electric_fields, reconstructed_magnetic_fields = (
        simulate_with_sources(
            functools.partial(
                run_simulation,
                grid_shape=ground_grid_shape,
                domain_lengths=(
                    domain_x_length,
                    domain_y_length,
                    ground_domain_z_length,
                ),
                conductivity=create_conductivity(
                    ground_conductivity,
                    ground_domain_shape,
                    air_conductivity,
                    ground_layer_counts,
                ),
                face_types=ground_face_types,
                face_data={
                    "z_high": interpolation.make_boundary_data(
                        measurement_times, boundary_fields, ramp_start_time, time_step
                    )
                },
            ),
            time_stepping.do_nothing,
        )
    )
    np.savez(
        "results/reconstructed.npz",
        E=reconstructed_electric_fields,
        B=reconstructed_magnetic_fields,
    )
    reconstructed_data = np.array(
        [
            interpolation.sample_stations(
                magnetic_field, station_positions, surface_index, cell_size
            )
            for magnetic_field in reconstructed_magnetic_fields
        ]
    ).astype(float)
    np.savez(
        "results/stations.npz",
        station_nodes=station_nodes,
        station_positions=station_positions,
        measurement_steps=measurement_steps,
        data_times=measurement_times,
        data_field=data,
        sample_times=measurement_times,
        simulated_field=reconstructed_data,
        ramp_start_time=ramp_start_time,
        reference_amplitudes=reference_current
        * create_polynomial_pulse(measurement_times, duration)[:, None]
        * np.ones(shape_count),
    )
    print(f"boundary condition run done, {time.time() - tic:.0f} s", flush=True)

    print(f"\nstation cells (i, j): {station_nodes.tolist()}")
    print(
        "reconstruction against the data at the stations, B_z: "
        f"{relative_difference(reconstructed_data[:, :, 2], data[:, :, 2]):.1e}"
    )
    print(
        "\ndifference reconstruction - reference in the ground (z <= 0), divided by the largest "
        "reference norm\n  time (s)        E        B"
    )
    differences = []
    for field_name, reconstructed_fields, reference_fields in [
        ("E", reconstructed_electric_fields, reference_electric_fields),
        ("B", reconstructed_magnetic_fields, reference_magnetic_fields),
    ]:
        reconstructed_values, reference_values = (
            ground_values(fields, surface_index, field_name, pml_size, domain_shape)
            for fields in (reconstructed_fields, reference_fields)
        )
        differences.append(
            norms_per_time(reconstructed_values - reference_values)
            / norms_per_time(reference_values).max()
        )
    for measurement_time, *time_differences in zip(measurement_times, *differences):
        print(
            f"{measurement_time:10.3f}  "
            + " ".join(f"{difference:8.1e}" for difference in time_differences)
        )

    fdtd.reset_gpu()

    print(f"Elapsed time is {time.time() - tic:.0f} seconds.")
    print("Done!")
