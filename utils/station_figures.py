"""Figures of the three components of B at the magnetometer stations: data and simulation, and
their difference."""

import matplotlib.pyplot as plt
import numpy as np

component_labels = ("B_x", "B_y", "B_z")  # east, north, up
data_color = "black"
magnetic_field_color = "tab:blue"  # B is blue in every figure
panel_width = 4.5  # inches
panel_height = 1.5  # inches


def compute_window_rms(values, times, window_start):
    """Root mean square of values (samples, ...) over the samples at times >= window_start."""
    return np.sqrt(np.mean(values[times >= window_start] ** 2, axis=0))


def plot_stations(
    times, data, simulated, station_codes, plot_difference, window_start, time_label
):
    """One row per station and one column per component: the data and the simulation, or their
    difference, in nT against times (data, simulated: samples, stations, 3). window_start marks
    t_0 and starts the rms of the difference; time_label is the label of the time axis."""
    station_count = len(station_codes)
    figure, axes = plt.subplots(
        station_count,
        len(component_labels),
        figsize=(len(component_labels) * panel_width, station_count * panel_height),
        sharex=True,
        squeeze=False,
        layout="constrained",
    )
    difference_rms = compute_window_rms(simulated - data, times, window_start)
    for station_index, code in enumerate(station_codes):
        for component_index, label in enumerate(component_labels):
            axis = axes[station_index, component_index]
            if plot_difference:
                axis.axhline(0, color="gray", linewidth=0.5)
                axis.plot(
                    times,
                    (simulated - data)[:, station_index, component_index],
                    color=magnetic_field_color,
                    linewidth=0.8,
                    marker=".",
                )
                title = (
                    rf"{code}: ${label}$ simulation $-$ data (nT), rms "
                    rf"${difference_rms[station_index, component_index]:.3g}$"
                )
            else:
                axis.plot(
                    times,
                    data[:, station_index, component_index],
                    color=data_color,
                    linestyle="--",
                    linewidth=0.8,
                    label="data",
                )
                axis.plot(
                    times,
                    simulated[:, station_index, component_index],
                    color=magnetic_field_color,
                    linewidth=0.8,
                    marker=".",
                    label="simulation",
                )
                title = rf"{code}: ${label}$ (nT)"
            axis.axvline(window_start, color="gray", linewidth=0.5)
            axis.set_title(title)
            axis.grid(alpha=0.3)
            axis.tick_params(labelbottom=True)
    for axis in axes[-1]:
        axis.set_xlabel(time_label)
    if not plot_difference:
        axes[0, 0].legend()
    return figure
