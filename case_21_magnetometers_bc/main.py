import functools
import json
import math
import os
import sys
import time

import numpy as np
from scipy.interpolate import BSpline, CubicSpline
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import fdtd, time_stepping
from utils import preprocess

# problem setup and data: ---------------------------------------------------
# Theory: notes-umea/03_physics.tex, "Second approach: direct data reconstruction". README.md.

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
step_count = 150_000  # as case_20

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

# reference current: a vortex sheet at the height z0, zero outside the physical domain
sheet_height = 100_000  # m above the ground, z0
spline_count = 3  # cubic B-splines along x and along y
reference_current = 100e3  # A, stream function at the centre at the peak of the pulse

# magnetometers: random cells on the ground, B_x, B_y, B_z on three faces of each cell
station_count = 36
station_seed = 0
data_interval = 1000  # steps between two data times: 151 data times in the run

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


def create_conductivity(ground_conductivity, domain_shape, air_conductivity, pml_size):
    """Conductivity (S/m) of the x, y and z edges on the whole grid, as in case_20.

    Shape (3, nodes along x, nodes along y, nodes along z). The x and y edges on the
    surface plane get the mean of the top layer and the air. The PML repeats the values on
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
    padding = [(0, 0)] + [(pml_size, pml_size)] * 3
    return np.pad(domain_conductivity, padding, mode="edge")


def sum_of_cubic_b_splines(spline_count, length, positions):
    """S(x) = sum of the spline_count cubic B-splines on uniform knots on [0, length].

    S, and its two derivatives, vanish at 0 and at length and outside [0, length].
    """
    knot_spacing = length / (spline_count + 3)
    return sum(
        np.nan_to_num(
            BSpline.basis_element(
                knot_spacing * np.arange(spline_index, spline_index + 5),
                extrapolate=False,
            )(positions)
        )
        for spline_index in range(spline_count)
    )


def create_sheet_current(spline_count, domain_lengths, grid_shape, pml_size, cell_size):
    """Current density (A/m^2 per A of stream function) on the Ex and Ey edges of the sheet.

    psi = S(x) S(y) on the physical domain (x, y from its south-west corner), taken at the
    centres of the z faces; J = curl(psi e_z) / cell_size, so its discrete divergence is zero.
    Returns (J on the Ex edges, J on the Ey edges), each of shape (nodes along x, along y).
    """
    shape_x, shape_y = (
        sum_of_cubic_b_splines(
            spline_count,
            length,
            cell_size * (np.arange(node_count + 1) - 0.5 - pml_size),
        )
        for length, node_count in zip(domain_lengths, grid_shape[:2])
    )
    stream_function = np.outer(shape_x, shape_y)
    # index (k, l) of stream_function is the point (k - 1/2, l - 1/2)
    current_x = np.diff(stream_function[1:, :], axis=1) / cell_size**2
    current_y = -np.diff(stream_function[:, 1:], axis=0) / cell_size**2
    return current_x, current_y


def create_polynomial_pulse(times, duration):
    """16 s^2 (1 - s)^2 with s = times / duration: from 0 to 1 at the middle and back to 0."""
    scaled_times = times / duration
    return 16 * scaled_times**2 * (1 - scaled_times) ** 2


def make_sheet_current_hook(sheet_current, current_series, sheet_node):
    """Hook add_sources: J^{n+1/2} = current_series[n] * sheet_current on the plane sheet_node."""

    def add_sources(simulation, step):
        for axis, current in zip("xy", sheet_current):
            fdtd.add_current_density(
                simulation,
                axis,
                (0, 0, sheet_node),
                (current_series[step] * current)[:, :, None],
            )

    return add_sources


def make_surface_sampling_hook(data_interval, surface_index, store_sample):
    """Hook after_magnetic_update: at n = 0, data_interval, 2 data_interval, ... calls
    store_sample(E_x^n, E_y^n, H_z^{n+1/2} on the surface plane, H_x^{n+1/2}, H_y^{n+1/2} on
    the plane above it). Each array has shape (nodes along x, nodes along y).
    """

    def sample(simulation, step):
        if step % data_interval == 0:
            store_sample(
                *(
                    fdtd.read_field(simulation, name)[:, :, surface_index]
                    for name in ("Ex", "Ey", "Hz", "Hx", "Hy")
                )
            )

    return sample


def make_tangential_field_hook(tangential_field_at, surface_index, cell_size):
    """Hook add_sources: the boundary condition B_x = Bbar_x, B_y = Bbar_y on the plane
    k_g + 1/2 (array index surface_index of Hx, Hy).

    tangential_field_at(step) gives (Hbar_x, Hbar_y) at t_{n+1/2}, each of shape (nodes
    along x, along y). The update of E_x, E_y on k_g has used the simulated H_x, H_y of that
    plane; the current J_x = (Hbar_y - H_y) / cell_size, J_y = -(Hbar_x - H_x) / cell_size
    on the surface edges replaces them with the data, since add_current_density subtracts
    J times the same coefficient as the curl of H. Nothing else in the ground uses the plane.
    """

    def add_sources(simulation, step):
        data_x, data_y = tangential_field_at(step)
        simulated_x, simulated_y = (
            fdtd.read_field(simulation, name)[:, :, surface_index]
            for name in ("Hx", "Hy")
        )
        for axis, current in [
            ("x", (data_y - simulated_y) / cell_size),
            ("y", -(data_x - simulated_x) / cell_size),
        ]:
            fdtd.add_current_density(
                simulation, axis, (0, 0, surface_index), current[:, :, None]
            )

    return add_sources


def simulate(run_simulation, add_sources, data_interval, surface_index):
    """One simulation; returns the surface samples as a dict of arrays (times, nx, ny)."""
    samples = []
    run_simulation(
        before_magnetic_update=time_stepping.do_nothing,
        after_magnetic_update=make_surface_sampling_hook(
            data_interval, surface_index, lambda *planes: samples.append(planes)
        ),
        add_sources=add_sources,
    )
    return dict(zip(("Ex", "Ey", "Hz", "Hx", "Hy"), np.array(samples).swapaxes(0, 1)))


def choose_station_nodes(station_count, station_seed, domain_shape, pml_size):
    """Grid indices (i, j) of station_count different random cells of the physical domain."""
    cell_numbers = np.random.default_rng(station_seed).choice(
        domain_shape[0] * domain_shape[1], station_count, replace=False
    )
    return np.column_stack(np.unravel_index(cell_numbers, domain_shape[:2])) + pml_size


def face_positions(component, node_indices_x, node_indices_y, cell_size):
    """Positions (m) of the B faces of the plane, as (..., 2): B_x at (i, j + 1/2),
    B_y at (i + 1/2, j), B_z at (i + 1/2, j + 1/2)."""
    offset_x, offset_y = {"x": (0, 0.5), "y": (0.5, 0), "z": (0.5, 0.5)}[component]
    return cell_size * np.stack(
        [node_indices_x + offset_x, node_indices_y + offset_y], axis=-1
    )


def thin_plate_spline_weights(station_positions, target_positions):
    """Weights w_s(x) of the thin-plate spline: f(targets) = weights @ f(stations).

    f(x) = sum_s a_s phi(|x - x_s|) + b_0 + b_1 x + b_2 y, phi(r) = r^2 ln r, with
    f(x_s) = f_s and sum_s a_s (1, x_s, y_s) = 0 (notes, "From the stations to S_g").
    Positions as (count, 2), in any unit.
    """

    def phi(first_positions, second_positions):
        distances = np.linalg.norm(
            first_positions[:, None, :] - second_positions[None, :, :], axis=-1
        )
        return np.where(
            distances > 0, distances**2 * np.log(np.maximum(distances, 1e-300)), 0
        )

    def affine_basis(positions):
        return np.column_stack([np.ones(len(positions)), positions])

    station_count = len(station_positions)
    system = np.zeros((station_count + 3, station_count + 3))
    system[:station_count, :station_count] = phi(station_positions, station_positions)
    system[:station_count, station_count:] = affine_basis(station_positions)
    system[station_count:, :station_count] = affine_basis(station_positions).T
    coefficients_per_value = np.linalg.solve(
        system, np.vstack([np.eye(station_count), np.zeros((3, station_count))])
    )  # (a, b) for the values f_s = delta_{s s'}, column s'
    target_matrix = np.hstack(
        [phi(target_positions, station_positions), affine_basis(target_positions)]
    )
    return target_matrix @ coefficients_per_value


def solver_plane_mask(component, grid_shape):
    """1 on the faces of the plane whose H the solver updates, 0 on the outer rows where
    it stays 0 (normal H on the outer faces and faces outside the grid)."""
    node_count_x, node_count_y = grid_shape[:2]
    i, j = np.indices((node_count_x, node_count_y))
    if component == "x":
        return (i > 0) & (i < node_count_x - 1) & (j < node_count_y - 1)
    return (j > 0) & (j < node_count_y - 1) & (i < node_count_x - 1)


def relative_difference_per_time(values, reference_values):
    """|values - reference| at each time, divided by the largest |reference| over time.

    values: tuple of arrays (times, ...), the components of one vector field."""
    difference = np.sqrt(
        sum(np.sum((v - r) ** 2, axis=(1, 2)) for v, r in zip(values, reference_values))
    )
    reference_norm = np.sqrt(sum(np.sum(r**2, axis=(1, 2)) for r in reference_values))
    return difference / reference_norm.max()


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
    surface_index = pml_size + ground_conductivity.shape[2]  # k_g
    sheet_node = surface_index + round(sheet_height / cell_size)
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
    )
    duration = step_count * time_step  # s
    half_step_times = (np.arange(step_count) + 0.5) * time_step  # s, t_{n+1/2}
    data_steps = np.arange(0, step_count + 1, data_interval)
    data_times = (data_steps + 0.5) * time_step  # s, the time level of H in the samples

    # 1. reference: sheet current in the ionosphere, air and ground
    reference = simulate(
        run_simulation,
        make_sheet_current_hook(
            create_sheet_current(
                spline_count,
                (domain_x_length, domain_y_length),
                grid_shape,
                pml_size,
                cell_size,
            ),
            reference_current * create_polynomial_pulse(half_step_times, duration),
            sheet_node,
        ),
        data_interval,
        surface_index,
    )
    np.savez("results/reference.npz", **reference)
    print(f"reference run done, {time.time() - tic:.0f} s", flush=True)

    # 2. magnetometer data: B_x, B_y on the plane k_g + 1/2, B_z on k_g, at the station faces
    station_i, station_j = choose_station_nodes(
        station_count, station_seed, domain_shape, pml_size
    ).T
    station_data = {
        name: vacuum_permeability * reference[name][:, station_i, station_j]
        for name in ("Hx", "Hy", "Hz")
    }  # T, shape (data times, stations)

    # 3. boundary data on the plane: thin-plate spline in space, cubic spline in time
    plane_i, plane_j = np.indices(grid_shape[:2])
    station_spline_in_time = {
        name: CubicSpline(data_times, station_data[name], axis=0)(half_step_times)
        for name in ("Hx", "Hy")
    }  # T at t_{n+1/2}, shape (steps, stations)
    plane_weights = {
        name: (
            solver_plane_mask(component, grid_shape).reshape(-1, 1)
            * thin_plate_spline_weights(
                face_positions(component, station_i, station_j, cell_size) / 1e3,
                face_positions(component, plane_i, plane_j, cell_size).reshape(-1, 2)
                / 1e3,
            )
        )
        for name, component in (("Hx", "x"), ("Hy", "y"))
    }  # shape (faces of the plane, stations)

    def station_tangential_field_at(step):
        return tuple(
            (plane_weights[name] @ station_spline_in_time[name][step]).reshape(
                grid_shape[:2]
            )
            / vacuum_permeability
            for name in ("Hx", "Hy")
        )

    exact_spline_in_time = {
        name: CubicSpline(data_times, reference[name], axis=0) for name in ("Hx", "Hy")
    }

    def exact_tangential_field_at(step):
        return tuple(
            exact_spline_in_time[name](half_step_times[step]) for name in ("Hx", "Hy")
        )

    # 4. ground with the boundary condition, no ionospheric current: exact data, station data
    runs = {}
    for run_name, tangential_field_at in [
        ("exact", exact_tangential_field_at),
        ("stations", station_tangential_field_at),
    ]:
        runs[run_name] = simulate(
            run_simulation,
            make_tangential_field_hook(tangential_field_at, surface_index, cell_size),
            data_interval,
            surface_index,
        )
        np.savez(f"results/{run_name}.npz", **runs[run_name])
        print(f"{run_name} data run done, {time.time() - tic:.0f} s", flush=True)

    np.savez(
        "results/station_data.npz",
        station_i=station_i,
        station_j=station_j,
        data_steps=data_steps,
        surface_index=surface_index,
        **station_data,
    )

    # 5. differences on the surface of the physical domain
    physical = (
        slice(None),
        slice(pml_size, pml_size + domain_shape[0]),
        slice(pml_size, pml_size + domain_shape[1]),
    )
    print(
        "\ndifferences from the reference on the surface (physical domain), divided by "
        "the largest reference norm;\nB_z at stations: simulated against measured, "
        "divided by the largest measured norm"
    )
    for run_name, run in runs.items():
        errors = {
            "E_x, E_y": relative_difference_per_time(
                (run["Ex"][physical], run["Ey"][physical]),
                (reference["Ex"][physical], reference["Ey"][physical]),
            ),
            "B_z": relative_difference_per_time(
                (run["Hz"][physical],), (reference["Hz"][physical],)
            ),
            "B_z at stations": relative_difference_per_time(
                (run["Hz"][:, station_i, station_j][:, :, None],),
                (reference["Hz"][:, station_i, station_j][:, :, None],),
            ),
        }
        print(f"\n{run_name} data\n  time (s) " + "".join(f"{n:>17}" for n in errors))
        for index in range(0, len(data_steps), 15):
            print(
                f"{data_steps[index] * time_step:10.3f}"
                + "".join(f"{e[index]:17.1e}" for e in errors.values())
            )
        print("  largest " + "".join(f"{e.max():17.1e}" for e in errors.values()))

    fdtd.reset_gpu()
    print(f"\nElapsed time is {time.time() - tic:.0f} seconds.")
    print("Done!")
