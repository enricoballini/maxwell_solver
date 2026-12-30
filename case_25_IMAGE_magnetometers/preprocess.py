"""Removes the baseline from the IMAGE data of one day: perturbation = total - baseline,
the baseline being the mean of each station over the quiet interval of the day. Plots the three of them.
Theory:
https://space.fmi.fi/image/www/index.php?page=il_index
https://space.fmi.fi/MIRACLE/iono_2D.php
"""

import os
import shutil
import warnings
from datetime import datetime
from pdb import set_trace as st

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from plot_IMAGE_magnetometer_data import (
    missing_value,
    read_magnetic_field,
    read_station_codes,
    read_station_coordinates,
)

data_date = "20240510"  # YYYYMMDD, UT
quiet_interval_duration = 3  # hours
header_line_count = 2
north_component = 0  # IMAGE: X north, Y east, Z down
storm_start_time = (
    "17:00:00"  # UT, set by the user; the storm is shaded until the end of the data
)

raw_data_file = f"data/IMAGE_{data_date}_text.txt"
coordinates_file = f"data/IMAGE_{data_date}_text2.txt"  # same stations, same order
perturbation_file = f"results/IMAGE_{data_date}_perturbation.txt"  # read by main.py
figure_file = f"results/figures/IMAGE_{data_date}_baseline_and_perturbation.pdf"

component_labels = ("X (north)", "Y (east)", "Z (down)")
total_field_color = "black"
baseline_color = "tab:red"
perturbation_color = "tab:blue"
storm_color = "tab:orange"
panel_width = 5.0  # inches
panel_height = 2.8  # inches
vertical_margin = 0.05  # of the range, above and below


def select_interval(hours: np.ndarray, start_hour: int) -> np.ndarray:
    """Mask of the samples of the quiet_interval_duration hours from start_hour (UT)."""
    return (hours >= start_hour) & (hours < start_hour + quiet_interval_duration)


def compute_average_ranges(hours: np.ndarray, total_field: np.ndarray) -> np.ndarray:
    """r_a (nT) for a = 0, 1, ... : the range (max - min) of the north component in the interval
    starting at a UT, averaged over the stations with data.

    hours: UT hour of every sample; total_field: (times, stations, components) in nT.
    """
    average_ranges = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)  # all samples missing
        for start_hour in range(24 - quiet_interval_duration + 1):
            north = total_field[select_interval(hours, start_hour), :, north_component]
            station_ranges = np.nanmax(north, axis=0) - np.nanmin(north, axis=0)
            average_ranges.append(np.nanmean(station_ranges))
    return np.array(average_ranges)


def remove_baseline(
    hours: np.ndarray, total_field: np.ndarray
) -> tuple[np.ndarray, np.ndarray, int, np.ndarray]:
    """The perturbation (times, stations, components) and the baseline (stations, components) in nT,
    the first hour of the quiet interval and the average ranges of all the intervals.

    The baseline is the mean over the quiet interval, the one with the smallest average range.
    A station with no data in that interval gets no perturbation (all NaN).
    """
    average_ranges = compute_average_ranges(hours, total_field)
    quiet_start_hour = int(np.nanargmin(average_ranges))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)  # all samples missing
        baseline = np.nanmean(
            total_field[select_interval(hours, quiet_start_hour)], axis=0
        )
    return total_field - baseline, baseline, quiet_start_hour, average_ranges


def write_magnetic_field(
    output_file: str,
    header_lines: list[str],
    times: list[datetime],
    magnetic_field: np.ndarray,
) -> None:
    """Writes the data in the IMAGE "text" format, so read_magnetic_field reads it back."""
    time_columns = np.array(
        [(t.year, t.month, t.day, t.hour, t.minute, t.second) for t in times]
    )
    values = magnetic_field.reshape(len(times), -1)
    table = np.hstack([time_columns, np.where(np.isnan(values), missing_value, values)])
    with open(output_file, "w") as file:
        file.writelines(header_lines)
        np.savetxt(
            file, table, fmt=["%04d"] + ["%02d"] * 5 + ["%9.1f"] * values.shape[1]
        )


def compute_vertical_limits(perturbation: np.ndarray) -> np.ndarray:
    """Lowest and highest value (nT) of the vertical axis of every component, shape (2, components):
    the range over all the times and stations plus a margin, so all the stations share it.
    """
    lowest = np.nanmin(perturbation, axis=(0, 1))
    highest = np.nanmax(perturbation, axis=(0, 1))
    margin = vertical_margin * (highest - lowest)
    return np.array([lowest - margin, highest + margin])


def plot_station(
    times: list[datetime],
    total_field: np.ndarray,
    baseline: np.ndarray,
    perturbation: np.ndarray,
    station_name: str,
    storm_start: datetime,
    vertical_limits: np.ndarray,
) -> plt.Figure:
    """One station, one column per component: total field and baseline above, perturbation below.
    The storm, from storm_start to the last time, is shaded.

    total_field, perturbation: (times, components); baseline: (components,), all in nT.
    vertical_limits: (2, components), of the perturbation; those of the total field are shifted by
    the baseline, so both have the same scale.
    """
    figure, axes = plt.subplots(
        2,
        len(component_labels),
        figsize=(len(component_labels) * panel_width, 2 * panel_height),
        sharex=True,
        layout="constrained",
    )
    for component, label in enumerate(component_labels):
        total_axis, perturbation_axis = axes[:, component]
        total_axis.plot(
            times,
            total_field[:, component],
            color=total_field_color,
            linewidth=0.6,
            label="total",
        )
        total_axis.axhline(
            baseline[component], color=baseline_color, linewidth=1, label="baseline"
        )
        total_axis.set_title(f"{station_name}, {label}: total field and baseline (nT)")
        total_axis.ticklabel_format(axis="y", useOffset=False)
        if np.isfinite(baseline[component]):
            total_axis.set_ylim(baseline[component] + vertical_limits[:, component])

        perturbation_axis.axhline(0, color="gray", linewidth=0.5)
        perturbation_axis.plot(
            times, perturbation[:, component], color=perturbation_color, linewidth=0.6
        )
        perturbation_axis.set_title(f"{station_name}, {label}: perturbation (nT)")
        perturbation_axis.set_ylim(vertical_limits[:, component])
        perturbation_axis.set_xlabel("UT")

        for axis in (total_axis, perturbation_axis):
            axis.axvspan(
                storm_start,
                times[-1],
                color=storm_color,
                alpha=0.2,
                linewidth=0,
                label="storm",
            )
            axis.set_xlim(times[0], times[-1])
            axis.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
            axis.tick_params(labelbottom=True)
            axis.grid(alpha=0.3)
    axes[0, 0].legend()
    return figure


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    os.makedirs("results/figures", exist_ok=True)

    with open(raw_data_file) as file:
        header_lines = [file.readline() for _ in range(header_line_count)]
    times, total_field = read_magnetic_field(raw_data_file, header_line_count)
    hours = np.array([time.hour for time in times])

    perturbation, baseline, quiet_start_hour, average_ranges = remove_baseline(
        hours, total_field
    )
    print(
        f"quiet interval {quiet_start_hour:02d}-"
        f"{quiet_start_hour + quiet_interval_duration:02d} UT, average range "
        f"{average_ranges[quiet_start_hour]:.0f} nT (largest "
        f"{np.nanmax(average_ranges):.0f} nT)"
    )
    write_magnetic_field(perturbation_file, header_lines, times, perturbation)
    print(f"written {perturbation_file}")

    use_latex = shutil.which("latex") is not None
    plt.rcParams.update({"text.usetex": use_latex, "font.family": "serif"})
    storm_start = datetime.strptime(
        f"{data_date} {storm_start_time}", "%Y%m%d %H:%M:%S"
    )
    station_codes = read_station_codes(raw_data_file)
    latitudes = read_station_coordinates(coordinates_file)[:, 0]
    vertical_limits = compute_vertical_limits(perturbation)
    with PdfPages(figure_file) as pdf:  # one page per station, from north to south
        for station in np.argsort(-latitudes):
            figure = plot_station(
                times,
                total_field[:, station],
                baseline[station],
                perturbation[:, station],
                rf"{station_codes[station]} (${latitudes[station]:.1f}^\circ$ N)",
                storm_start,
                vertical_limits,
            )
            pdf.savefig(figure)
            plt.close(figure)
    print(f"written {figure_file}")
