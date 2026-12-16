"""Interpolation of the magnetometer data on a plane and in time.

Notes: 03_physics.tex, "B data", "From the stations to S_g" and "From the times t_l to [t_0, T]".
Space: the interpolation of Araujo2025, Sec. 4.2 (Shepard weights with a gradient correction), one
scalar at a time. Time: piecewise linear on the data times, and a linear ramp from zero before the
first data time.
"""

import numpy as np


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


def compute_correction_length(station_values, gradients, correction_factor):
    """nu~ = nu (max F - min F) / max_s |D_s| (Araujo2025, eq. (9)), nu = correction_factor.

    0 when all the values are equal (no correction is needed).
    """
    largest_gradient = np.linalg.norm(gradients, axis=1).max()
    if largest_gradient == 0:
        return 0.0
    return (
        correction_factor
        * (station_values.max() - station_values.min())
        / largest_gradient
    )


def interpolate_in_space(
    target_positions,
    station_positions,
    station_values,
    exponent,
    correction_factor,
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
            values, gradients, correction_factor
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


def interpolate_in_time(data_times, data_fields, time, ramp_start_time):
    """The data at one time: piecewise linear between the data times, zero before the ramp.

    data_times: ascending, data_times[0] = t_0, data_times[-1] = T; data_fields: one array per
    data time, shape (times, ...). On [t_0, T] the field is linear between the two neighbouring
    data times. On [ramp_start_time, t_0] it grows linearly from 0 to its value at t_0; before
    ramp_start_time it is 0; after T it keeps the value at T.
    """
    if time <= ramp_start_time:
        return np.zeros_like(data_fields[0])
    if time < data_times[0]:
        return (
            (time - ramp_start_time) / (data_times[0] - ramp_start_time)
        ) * data_fields[0]
    if time >= data_times[-1]:
        return data_fields[-1]
    next_index = np.searchsorted(data_times, time, side="right")
    previous_time, next_time = data_times[next_index - 1], data_times[next_index]
    next_weight = (time - previous_time) / (next_time - previous_time)
    return (1 - next_weight) * data_fields[next_index - 1] + next_weight * data_fields[
        next_index
    ]
