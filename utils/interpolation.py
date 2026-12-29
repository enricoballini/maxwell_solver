"""Interpolation of the magnetometer data on a plane and in time.

Notes: 03_physics.tex, "B data", "From the stations to S_g" and "From the times t_l to [t_0, T]".
Space, one scalar at a time, the methods of space_interpolation_methods: "shepard" (Araujo2025,
Sec. 4.2: Shepard weights with a gradient correction), "rbf" (Gaussian radial basis functions) and
"linear" (on the triangles of the stations). Time: piecewise linear on the data times, and a linear ramp from zero before the
first data time. The functions at the end bring the data to the top face of a simulation (the H_x,
H_y planes) and read a simulated B at the stations.
"""

import numpy as np
from scipy.interpolate import LinearNDInterpolator, RBFInterpolator
from scipy.ndimage import map_coordinates
from scipy.spatial import Delaunay


def compute_shepard_weights(target_positions, station_positions, exponent):
    """w_s(x) / sum_r w_r(x) with w_s(x) = 1 / |x - x_s|^exponent, shape (targets, stations).

    A target on a station gets the weight 1 on that station and 0 on the others.
    Positions as (count, 2), in any unit.
    """
    distances = np.linalg.norm(
        target_positions[:, None, :] - station_positions[None, :, :], axis=-1
    )
    on_station = distances == 0
    inverse_powers = 1 / np.where(on_station, 1, distances) ** exponent
    target_on_a_station = on_station.any(axis=1)
    inverse_powers[target_on_a_station] = on_station[target_on_a_station]
    return inverse_powers / inverse_powers.sum(axis=1, keepdims=True)


def estimate_gradients(station_positions, station_values, exponent):
    """(D_x,s, D_y,s) at every station s, shape (stations, 2): the estimate of the gradient

    D_q,s = sum_r w_s(x_r) (F_r - F_s) (q_r - q_s) / |x_r - x_s|^2 / sum_r w_s(x_r),

    with the sums over the other stations r and w_s(x_r) = 1 / |x_r - x_s|^exponent
    (Araujo2025, eq. (8)). station_values: F_s, shape (stations,).
    """
    offsets = station_positions[None, :, :] - station_positions[:, None, :]  # x_r - x_s
    other_stations = ~np.eye(len(station_positions), dtype=bool)
    squared_distances = np.where(other_stations, (offsets**2).sum(axis=-1), 1)
    weights = np.where(other_stations, squared_distances ** (-exponent / 2), 0)
    value_differences = station_values[None, :] - station_values[:, None]  # F_r - F_s
    slopes = value_differences[..., None] * offsets / squared_distances[..., None]
    return (weights[..., None] * slopes).sum(axis=1) / weights.sum(axis=1)[:, None]


def compute_correction_length(station_values, gradients, nu_grad):
    """nu~ = nu_grad (max F - min F) / max_s |D_s| (Araujo2025, eq. (9)).

    0 when all the values are equal (no correction is needed).
    """
    largest_gradient = np.linalg.norm(gradients, axis=1).max()
    if largest_gradient == 0:
        return 0.0
    return (
        nu_grad
        * (station_values.max() - station_values.min())
        / largest_gradient
    )


def interpolate_in_space_shepard(
    target_positions,
    station_positions,
    station_values,
    exponent,
    nu_grad,
):
    """F(x) = sum_s w_s(x) (F_s + DF_s(x)) / sum_s w_s(x) at the targets, F(x_s) = F_s, with

    DF_s(x) = D_s . (x - x_s) nu~ / (nu~ + |x - x_s|).

    The sign of the correction is that of a Taylor expansion, F_s + D_s . (x - x_s); eq. (10)
    of Araujo2025 prints (x_s - x). The data of each time are interpolated alone, one scalar at
    a time. target_positions (targets, 2), station_positions (stations, 2) in the same unit;
    station_values (times, stations). Returns shape (times, targets).
    """
    weights = compute_shepard_weights(target_positions, station_positions, exponent)
    offsets = target_positions[:, None, :] - station_positions[None, :, :]  # x - x_s
    distances = np.linalg.norm(offsets, axis=-1)
    interpolated = np.empty((len(station_values), len(target_positions)))
    for time_index, values in enumerate(station_values):
        gradients = estimate_gradients(station_positions, values, exponent)
        correction_length = compute_correction_length(
            values, gradients, nu_grad
        )
        reach = np.divide(
            correction_length,
            correction_length + distances,
            out=np.zeros_like(distances),
            where=correction_length + distances > 0,
        )
        corrections = np.einsum("tsq,sq->ts", offsets, gradients) * reach
        interpolated[time_index] = (weights * (values + corrections)).sum(axis=1)
    return interpolated


def interpolate_in_space_rbf(
    target_positions,
    station_positions,
    station_values,
    length_scale,
):
    """F(x) = sum_s c_s exp(-(|x - x_s| / L)^2) + c_0, with F(x_s) = F_s and sum_s c_s = 0.

    Radial basis functions with a Gaussian kernel, L = length_scale in the unit of the positions.
    The constant c_0 is added by scipy's RBFInterpolator: far from all the stations F tends to it.
    Arrays as in interpolate_in_space_shepard.
    """
    interpolator = RBFInterpolator(
        station_positions,
        station_values.T,
        kernel="gaussian",
        epsilon=1 / length_scale,
    )
    return interpolator(target_positions).T


def interpolate_in_space_linear(
    target_positions,
    station_positions,
    station_values,
):
    """F linear on every triangle of the Delaunay triangulation of the stations, F(x_s) = F_s.

    Outside the convex hull of the stations, where scipy's LinearNDInterpolator gives no value,
    F takes its value at the closest point of the hull. Arrays as in interpolate_in_space_shepard.
    """
    triangulation = Delaunay(station_positions)
    interpolator = LinearNDInterpolator(triangulation, station_values.T)
    interpolated = interpolator(target_positions).T  # (times, targets), NaN outside the hull
    outside = np.isnan(interpolated).any(axis=0)

    edges = triangulation.convex_hull  # station indices of the ends, (edges, 2)
    starts = station_positions[edges[:, 0]]
    directions = station_positions[edges[:, 1]] - starts
    offsets = target_positions[outside, None, :] - starts  # (outside, edges, 2)
    # closest point of every edge: start + fraction * direction
    fractions = np.clip(
        (offsets * directions).sum(axis=-1) / (directions**2).sum(axis=-1), 0, 1
    )
    distances = np.linalg.norm(offsets - fractions[..., None] * directions, axis=-1)
    closest_edges = distances.argmin(axis=1)
    fraction = fractions[np.arange(len(closest_edges)), closest_edges]
    first, last = edges[closest_edges].T
    interpolated[:, outside] = (1 - fraction) * station_values[
        :, first
    ] + fraction * station_values[:, last]
    return interpolated


space_interpolation_methods = {
    "shepard": interpolate_in_space_shepard,
    "rbf": interpolate_in_space_rbf,
    "linear": interpolate_in_space_linear,
}


def interpolate_in_time(data_times, data_fields, time, t_minus):
    """The data at one time: piecewise linear between the data times, zero before the ramp.

    data_times: ascending, data_times[0] = t_0, data_times[-1] = T; data_fields: one array per
    data time, shape (times, ...). On [t_0, T] the field is linear between the two neighbouring
    data times. On [t_minus, t_0] it grows linearly from 0 to its value at t_0; before
    t_minus it is 0; after T it keeps the value at T.
    """
    if time <= t_minus:
        return np.zeros_like(data_fields[0])
    if time < data_times[0]:
        return ((time - t_minus) / (data_times[0] - t_minus)) * data_fields[0]
    if time >= data_times[-1]:
        return data_fields[-1]
    next_index = np.searchsorted(data_times, time, side="right")
    previous_time, next_time = data_times[next_index - 1], data_times[next_index]
    next_weight = (time - previous_time) / (next_time - previous_time)
    return (1 - next_weight) * data_fields[next_index - 1] + next_weight * data_fields[
        next_index
    ]


def compute_plane_positions(component, node_shape, cell_size):
    """Positions (m, from the node (0, 0)) of the H_x or H_y values on a plane of nodes, shape
    (nodes along x * nodes along y, 2): H_x at (i, j + 1/2), H_y at (i + 1/2, j)."""
    offsets = {"x": (0, 0.5), "y": (0.5, 0)}[component]
    node_i, node_j = np.indices(node_shape)
    return cell_size * np.stack(
        [node_i + offsets[0], node_j + offsets[1]], axis=-1
    ).reshape(-1, 2)


def create_boundary_fields(
    station_field,
    station_positions,
    node_shape,
    cell_size,
    method,
    method_parameters,
    vacuum_permeability,
):
    """H_x and H_y (A/m) on the plane of the top face at every data time, interpolated in space
    from the stations, shape (times, 2, nodes along x, nodes along y).

    station_field: B (T) at the stations, shape (times, stations, 3); positions in m.
    method: a key of space_interpolation_methods; method_parameters: the other arguments of
    its function, lengths in m.
    """
    interpolate = space_interpolation_methods[method]
    boundary_fields = np.empty((len(station_field), 2, *node_shape))
    for component_index, component in enumerate("xy"):
        boundary_fields[:, component_index] = interpolate(
            compute_plane_positions(component, node_shape, cell_size),
            station_positions,
            station_field[:, :, component_index],
            **method_parameters,
        ).reshape(-1, *node_shape)
    return boundary_fields / vacuum_permeability


def make_boundary_data(data_times, boundary_fields, t_minus, time_step):
    """boundary_condition_data_per_face function of the top face: H_x, H_y (A/m) and None for H_z, at
    t_{n+1/2} = t_minus + (n + 1/2) time_step, from the data at data_times (s) and the ramp
    from t_minus (s). The simulation starts at t_minus: step n is at t_minus + n time_step."""

    def boundary_data(step):
        field = interpolate_in_time(
            data_times, boundary_fields, t_minus + (step + 0.5) * time_step, t_minus
        )
        return field[0], field[1], None

    return boundary_data


def sample_stations(
    magnetic_field, station_positions, ground_surface_z_index, cell_size
):
    """B_x, B_y, B_z (T) of a simulated magnetic field (3, nodes) at the stations, shape
    (stations, 3): bilinear interpolation on the plane of each component. B_x, B_y are half a
    cell above the surface plane ground_surface_z_index, B_z on it."""
    station_i, station_j = station_positions.T / cell_size
    plane_offsets = {0: (0, 0.5), 1: (0.5, 0), 2: (0.5, 0.5)}
    return np.stack(
        [
            map_coordinates(
                magnetic_field[component, :, :, ground_surface_z_index],
                [station_i - offset_i, station_j - offset_j],
                order=1,
                mode="nearest",
            )
            for component, (offset_i, offset_j) in plane_offsets.items()
        ],
        axis=1,
    )
