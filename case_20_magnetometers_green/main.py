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
from src import fdtd, time_stepping  # noqa: E402
from utils import preprocess  # noqa: E402

# problem setup and data: ---------------------------------------------------
# The reference current and the reconstruction are described in README.md.

speed_of_light = 299792458  # m/s
vacuum_permeability = 4 * math.pi * 1e-7  # H/m
vacuum_permittivity = 1 / speed_of_light**2 / vacuum_permeability  # F/m
relative_permittivity = 1

# grid: window of the ground model and of the domain, centred on the projection center
cell_size = 10_000  # m
domain_x_length = 600_000  # m, between the PML layers
domain_y_length = 600_000  # m
domain_z_length = 300_000  # m
time_step = 0.99 * cell_size / (math.sqrt(3) * speed_of_light)  # s
step_count = 150_000  # half of the time window of case_3

# PML
pml_size = 10  # cells on every side
alpha_max = 1e-8
pml_grading_order = 3
pml_alpha_grading_order = 1
pml_kappa_max = 1
pml_sigma_max_factor = 0.8
domain_shape = tuple(
    round(length / cell_size)
    for length in (domain_x_length, domain_y_length, domain_z_length)
)
grid_shape = tuple(cell_count + 2 * pml_size for cell_count in domain_shape)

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


def create_conductivity(ground_conductivity, domain_shape, air_conductivity, pml_size):
    """Conductivity (S/m) of the x, y and z edges on the whole grid.

    Shape (3, nodes along x, nodes along y, nodes along z). Air above the ground; the x
    and y edges on the surface plane lie between the top layer and the air and get their
    mean. The PML repeats the values on the boundary of the physical domain, orthogonal
    to the boundary.
    """
    ground_layer_count = ground_conductivity.shape[2]
    air_layer_count = domain_shape[2] - ground_layer_count

    # physical domain: the air on top of the ground, the same for the x, y and z edges
    air_layers = np.full((*domain_shape[:2], air_layer_count), air_conductivity)
    domain_layers = np.concatenate([ground_conductivity, air_layers], axis=2)
    domain_conductivity = np.stack([domain_layers] * 3)
    x_edges, y_edges = domain_conductivity[:2]
    surface_conductivity = (ground_conductivity[:, :, -1] + air_conductivity) / 2
    x_edges[:, :, ground_layer_count] = surface_conductivity
    y_edges[:, :, ground_layer_count] = surface_conductivity

    # PML on all six faces of the physical domain, the first axis is not padded
    padding = [(0, 0)] + [(pml_size, pml_size)] * 3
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


def create_hats(times, center_times, half_width):
    """Hat functions in time, shape (len(times), len(center_times)).

    Each one is 1 at its center time and 0 farther than half_width from it.
    """
    distances = np.abs(times[:, None] - center_times[None, :])
    return np.maximum(0, 1 - distances / half_width)


def make_sheet_current_hook(shape_currents, amplitude_series, sheet_node):
    """add_sources_hook: J^{n+1/2} = sum_a amplitude_series[n, a] r_a on the plane
    k = sheet_node; shape_currents = (r_a on the Ex edges, r_a on the Ey edges).
    """

    def add_sources_hook(simulation, step):
        for axis, shape_current in zip("xy", shape_currents):
            fdtd.add_current_density(
                simulation,
                axis,
                (0, 0, sheet_node),
                np.tensordot(amplitude_series[step], shape_current, 1)[:, :, None],
            )

    return add_sources_hook


def simulate(
    run_simulation,
    shape_currents,
    amplitude_series,
    sheet_node,
    measurement_interval,
    vacuum_permeability,
):
    """One simulation with the sheet current of amplitude_series (step, shape).

    Returns E and B at the measurement times, both of shape (times, 3, *grid_shape).
    """
    electric_fields, magnetic_fields = [], []

    def store_sample(sample_number, electric_field, magnetic_field):
        electric_fields.append(electric_field)
        magnetic_fields.append(magnetic_field)

    before_magnetic_update_hook, after_magnetic_update_hook = (
        time_stepping.make_sampling_hooks(
            measurement_interval, vacuum_permeability, store_sample
        )
    )
    run_simulation(
        before_magnetic_update_hook=before_magnetic_update_hook,
        after_magnetic_update_hook=after_magnetic_update_hook,
        add_sources_hook=make_sheet_current_hook(
            shape_currents, amplitude_series, sheet_node
        ),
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


def sample_stations(magnetic_fields, station_nodes, surface_index):
    """R_u: B_x, B_y, B_z (T) on the three faces of every station cell on the ground.

    magnetic_fields: (times, 3, *grid_shape). B_z is on the ground, B_x and B_y are half
    a cell above it. Returns shape (times, stations, 3).
    """
    station_i, station_j = station_nodes.T
    return np.swapaxes(
        magnetic_fields[:, :, station_i, station_j, surface_index], 1, 2
    ).astype(float)


def assemble_green_matrix(green_station_values):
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


def superpose_green_fields(green_fields, amplitudes):
    """sum_a sum_{j <= i} amplitudes[j, a] w_a(time i - j) at every measurement time i.

    green_fields: iterable over the shapes a of arrays (times, 3, *grid_shape);
    amplitudes: (times, shapes).
    """
    superposition = 0
    for shape_index, fields in enumerate(green_fields):
        shifted_sum = np.zeros_like(fields)
        for time_index in range(len(fields)):
            for source_time_index in range(time_index + 1):
                shifted_sum[time_index] += (
                    amplitudes[source_time_index, shape_index]
                    * fields[time_index - source_time_index]
                )
        superposition = superposition + shifted_sum
    return superposition


def relative_difference(values, reference_values):
    return np.linalg.norm(values - reference_values) / np.linalg.norm(reference_values)


def norms_per_time(values):
    """Euclidean norm of each entry along the first axis."""
    return np.linalg.norm(values.reshape(len(values), -1), axis=1)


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
    surface_index = pml_size + ground_conductivity.shape[2]
    sheet_node = surface_index + round(sheet_height / cell_size)
    shape_currents = create_shape_currents(
        spline_count_x, spline_count_y, grid_shape, cell_size
    )
    shape_count = spline_count_x * spline_count_y
    station_nodes = choose_station_nodes(
        station_count, station_seed, domain_shape, pml_size
    )
    assert shape_count == 3 * station_count  # G is square

    run_simulation = functools.partial(
        time_stepping.run_simulation,
        cell_size=cell_size,
        time_step=time_step,
        vacuum_permeability=vacuum_permeability,
        vacuum_permittivity=vacuum_permittivity,
        step_count=step_count,
        grid_shape=grid_shape,
        domain_lengths=(domain_x_length, domain_y_length, domain_z_length),
        pml_layer_count=pml_size,
        alpha_max=alpha_max,
        first_ex_edge_with_pml_memory=0,
        pml_grading_order=pml_grading_order,
        pml_alpha_grading_order=pml_alpha_grading_order,
        pml_kappa_max=pml_kappa_max,
        pml_sigma_max_factor=pml_sigma_max_factor,
        conductivity=create_conductivity(
            ground_conductivity, domain_shape, air_conductivity, pml_size
        ),
        relative_permittivity=(relative_permittivity,) * 3,
        face_types={face: "pml" for face in fdtd.face_names},
        face_data={},
    )
    simulate_sheet_current = functools.partial(
        simulate,
        run_simulation,
        shape_currents,
        sheet_node=sheet_node,
        measurement_interval=measurement_interval,
        vacuum_permeability=vacuum_permeability,
    )

    source_times = (np.arange(step_count) + 0.5) * time_step  # s, t_{n+1/2}
    measurement_steps = measurement_interval * np.arange(1, measurement_count + 1)
    measurement_times = measurement_steps * time_step  # s
    hats = create_hats(
        source_times, measurement_times, measurement_interval * time_step
    )

    # 1. reference solution and measurements
    duration = step_count * time_step  # s
    reference_electric_fields, reference_magnetic_fields = simulate_sheet_current(
        reference_current
        * create_polynomial_pulse(source_times, duration)[:, None]
        * np.ones(shape_count)
    )
    np.savez(
        "results/reference.npz",
        E=reference_electric_fields,
        B=reference_magnetic_fields,
    )
    data = sample_stations(reference_magnetic_fields, station_nodes, surface_index)
    print(f"reference run done, {time.time() - tic:.0f} s", flush=True)

    # 2. Green's functions: one run per shape, source r_a times the first hat
    green_station_values = []
    for shape_index in range(shape_count):
        amplitude_series = np.zeros((step_count, shape_count))
        amplitude_series[:, shape_index] = hats[:, 0]
        electric_fields, magnetic_fields = simulate_sheet_current(amplitude_series)
        np.savez(
            f"results/green_{shape_index:02d}.npz",
            E=electric_fields,
            B=magnetic_fields,
        )
        green_station_values.append(
            sample_stations(magnetic_fields, station_nodes, surface_index)
        )
        print(
            f"Green's function {shape_index + 1}/{shape_count} done, "
            f"{time.time() - tic:.0f} s",
            flush=True,
        )

    # 3. G f_mu = data
    green_matrix = assemble_green_matrix(np.array(green_station_values))
    amplitudes = np.linalg.solve(green_matrix, data.ravel()).reshape(
        measurement_count, shape_count
    )

    # 4. solution: superposition of the shifted Green's functions
    reconstructed_fields = {
        field_name: superpose_green_fields(
            (
                np.load(f"results/green_{shape_index:02d}.npz")[field_name]
                for shape_index in range(shape_count)
            ),
            amplitudes,
        )
        for field_name in ("E", "B")
    }
    np.savez("results/reconstructed.npz", **reconstructed_fields)

    # 5. check: one run with the whole reconstructed current, without shifting
    direct_electric_fields, direct_magnetic_fields = simulate_sheet_current(
        hats @ amplitudes
    )
    print(f"check run done, {time.time() - tic:.0f} s", flush=True)

    reference_amplitudes = (
        reference_current
        * create_polynomial_pulse(measurement_times, duration)[:, None]
        * np.ones(shape_count)
    )
    np.savez(
        "results/inversion.npz",
        station_nodes=station_nodes,
        measurement_steps=measurement_steps,
        data=data,
        green_matrix=green_matrix,
        amplitudes=amplitudes,
        reference_amplitudes=reference_amplitudes,
    )

    physical_domain = (...,) + tuple(
        slice(pml_size, pml_size + cell_count) for cell_count in domain_shape
    )
    print(f"\nstation cells (i, j): {station_nodes.tolist()}")
    print(
        f"G: {green_matrix.shape}, condition number {np.linalg.cond(green_matrix):.2e}"
    )
    print(
        "G f_mu against the data:                      "
        f"{relative_difference(green_matrix @ amplitudes.ravel(), data.ravel()):.1e}"
    )
    print(
        "check run against the data at the stations:   "
        f"{relative_difference(sample_stations(direct_magnetic_fields, station_nodes, surface_index), data):.1e}"
    )
    for field_name, direct_fields in [
        ("E", direct_electric_fields),
        ("B", direct_magnetic_fields),
    ]:
        print(
            f"superposition against the check run, {field_name}:       "
            f"{relative_difference(reconstructed_fields[field_name], direct_fields):.1e}"
        )
    print(
        "\ndifference reconstruction - reference, divided by the largest reference norm\n"
        "  time (s)   current        E        B   (E, B: physical domain)"
    )
    currents, reference_currents = (
        np.array(
            [
                np.tensordot(shape_amplitudes, shape_current, 1)
                for shape_current in shape_currents
            ]
        )
        for shape_amplitudes in (amplitudes, reference_amplitudes)
    )
    differences = [
        norms_per_time(np.swapaxes(currents - reference_currents, 0, 1))
        / norms_per_time(np.swapaxes(reference_currents, 0, 1)).max()
    ]
    for field_name, reference_fields in [
        ("E", reference_electric_fields),
        ("B", reference_magnetic_fields),
    ]:
        differences.append(
            norms_per_time(
                (reconstructed_fields[field_name] - reference_fields)[physical_domain]
            )
            / norms_per_time(reference_fields[physical_domain]).max()
        )
    for measurement_time, *time_differences in zip(measurement_times, *differences):
        print(
            f"{measurement_time:10.3f}  "
            + " ".join(f"{difference:8.1e}" for difference in time_differences)
        )

    fdtd.reset_gpu()

    print(f"Elapsed time is {time.time() - tic:.0f} seconds.")
    print("Done!")
