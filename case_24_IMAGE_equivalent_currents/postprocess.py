"""Figures of the equivalent currents of main.py, for each of the two baselines:

equivalent_currents.pdf      maps against time and latitude, then profiles against latitude
integrated_currents.pdf      total eastward and westward current against time
quiet_window_difference.pdf  what changes from one baseline to the other

There is no 1D reference for the currents of 10 May 2024, and the figures say so. FMI's online currents
(./download_FMI_currents.sh) are shown for comparison only: they are 2D equivalent currents of all IMAGE
stations, of which FMI gives the eastward part at 22.06 degrees east, at 1 min.
"""

import json
import os
from datetime import datetime, timedelta
from pdb import set_trace as st

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import secs_1d
from figure_style import (
    add_sources_footer,
    comparison_color,
    fmi_tool_url,
    grid_color,
    paper_url,
    reference_color,
    set_title_with_warning,
    tex,
    this_code_color,
    use_latex_if_installed,
)
from image_data import case_folder, component_names, data_date, read_data
from main import pole_spacing
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap
from preprocess_baselines import (
    chain_station_codes,
    quiet_interval_duration,
    read_fmi_indicators,
    station_set_names,
)

figure_folder = "results/figures"
# blue westward, red eastward, grey zero, as the colors of FMI's plots
current_colormap = LinearSegmentedColormap.from_list(
    "west_east", ["#0e3d7e", "#257de0", "#efefef", "#ec4647", "#8a1c1d"]
)
color_limit_percentile = 99.5  # of |current|, larger values get the end colors
# UT, the times of the profiles; case_25 simulates 17:00
profile_times = ["02:00", "14:00", "17:00", "18:00", "21:00", "22:30"]
zoom_end_hour = 16  # UT, end of the second panel of the integrated currents, before the storm
amperes_per_kilometre = 1e3  # A/km in 1 A/m

missing_reference_warning = "1D REFERENCE MISSING for 10 May 2024"
why_1d_method = (
    "FMI's 2D results cannot be reconstructed exactly (SVD cutoff, stations, grid missing): "
    "the 1D method is used"
)
this_code_name = "This code: 1D SECS"
comparison_name = "Comparison only, not a reference: FMI online tool (2D)"
current_sources = [
    (
        "1D reference: MISSING, the form of FMI's 1D online tool answers 404 not found",
        "https://space.fmi.fi/MIRACLE/iono.html",
    ),
    (
        "Missing to reconstruct the 2D currents: SVD cutoff, stations, online grid. Manual",
        "https://space.fmi.fi/MIRACLE/ECLATandMIRACLE/Manual.pdf",
    ),
    (
        "Comparison only: FMI online currents (2D, all IMAGE stations, at 22.06 deg E)",
        fmi_tool_url,
    ),
    (
        "This code: 1D SECS of Vanhamäki, Amm and Viljanen (2003), 12-station chain",
        paper_url,
    ),
]


def read_fmi_currents(currents_file: str, quiet_start_hour: int) -> dict:
    """File of FMI's 1D tool: times, latitudes (degrees) and the eastward current (A/m), shape
    (latitudes, times), of the day."""
    end_hour = quiet_start_hour + quiet_interval_duration
    with open(currents_file) as file:
        header = [line for line in file if line.startswith("%")]
    baseline_line = next(line for line in header if "Baseline period" in line)
    assert f"{quiet_start_hour:02d}:00:00 - " in baseline_line, baseline_line
    assert f"{end_hour:02d}:00:00" in baseline_line, baseline_line

    table = np.loadtxt(currents_file, delimiter=",", comments="%")
    latitudes = table[0, 6:]  # first line: six zeros, then the latitudes
    times = [datetime(*row) for row in table[1:, :6].astype(int)]
    of_the_day = [time.strftime("%Y%m%d") == data_date for time in times]
    return {
        "times": [time for time, keep in zip(times, of_the_day) if keep],
        "latitudes": latitudes,
        "current": table[1:, 6:][of_the_day].T / amperes_per_kilometre,
    }


def baseline_label(name: str, quiet_start_hour: int) -> str:
    end_hour = quiet_start_hour + quiet_interval_duration
    chosen_with = {
        "all_stations": "all stations, as case_25",
        "chain_stations": "the 12 chain stations",
    }
    return tex(
        f"10 May 2024, baseline: mean over {quiet_start_hour:02d}-{end_hour:02d} UT "
        f"(quiet interval chosen with {chosen_with[name]})"
    )


def format_time_axis(axis: plt.Axes) -> None:
    axis.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    axis.tick_params(labelbottom=True)


def plot_current_maps(
    fmi: dict,
    times: list,
    latitudes: np.ndarray,
    current: np.ndarray,
    color_limit: float,
    quiet_start_hour: int,
    station_latitudes: np.ndarray,
    title: str,
) -> plt.Figure:
    """This code above, FMI for comparison below: current (A/km) against UT and latitude, with the
    same colors and axes. The quiet interval lies between the two black lines."""
    figure, axes = plt.subplots(
        2, 1, figsize=(11, 7.5), sharex=True, sharey=True, layout="constrained"
    )
    panels = [
        (this_code_name, times, latitudes, current),
        (comparison_name, fmi["times"], fmi["latitudes"], fmi["current"]),
    ]
    quiet_start = times[0] + timedelta(hours=quiet_start_hour)
    quiet_end = quiet_start + timedelta(hours=quiet_interval_duration)
    for axis, (name, panel_times, panel_latitudes, panel_current) in zip(axes, panels):
        image = axis.pcolormesh(
            panel_times,
            panel_latitudes,
            amperes_per_kilometre * panel_current,
            cmap=current_colormap,
            vmin=-color_limit,
            vmax=color_limit,
            shading="nearest",
            rasterized=True,
        )
        for time in (quiet_start, quiet_end):
            axis.axvline(time, color="black", linewidth=1)
        axis.set_title(tex(name), loc="left", fontsize=13)
        axis.set_ylabel("latitude (degrees)")
        format_time_axis(axis)
        station_axis = axis.secondary_yaxis("right")
        station_axis.set_yticks(station_latitudes, chain_station_codes, fontsize=6)
    axes[0].set_ylim(latitudes[0], fmi["latitudes"][-1])
    axes[-1].set_xlabel("UT")
    figure.colorbar(
        image, ax=axes, extend="both", label="eastward equivalent current (A/km)"
    )
    set_title_with_warning(figure, missing_reference_warning, f"{why_1d_method}\n{title}")
    add_sources_footer(figure, current_sources)
    return figure


def plot_current_profiles(
    fmi: dict,
    times: list,
    latitudes: np.ndarray,
    current: np.ndarray,
    station_latitudes: np.ndarray,
    title: str,
) -> plt.Figure:
    """This code, and FMI for comparison: current (A/km) against latitude at the profile_times."""
    figure, axes = plt.subplots(
        3, 2, figsize=(11, 8), sharex=True, layout="constrained"
    )
    for axis, clock in zip(axes.flat, profile_times):
        time = datetime.strptime(f"{data_date} {clock}", "%Y%m%d %H:%M")
        for station_latitude in station_latitudes:
            axis.axvline(station_latitude, color=grid_color, linewidth=0.8)
        axis.axhline(0, color="gray", linewidth=0.6)
        axis.plot(
            fmi["latitudes"],
            amperes_per_kilometre * fmi["current"][:, fmi["times"].index(time)],
            color=comparison_color,
            linewidth=2.5,
            label=comparison_name,
        )
        axis.plot(
            latitudes,
            amperes_per_kilometre * current[:, times.index(time)],
            color=this_code_color,
            linewidth=1.5,
            label=this_code_name,
        )
        simulated = ", the time case_25 simulates" if clock == "17:00" else ""
        axis.set_title(tex(f"{clock} UT{simulated}"))
    for axis in axes[-1]:
        axis.set_xlabel("latitude (degrees); thin lines: chain stations")
    for axis in axes[:, 0]:
        axis.set_ylabel("eastward current (A/km)")
    axes[0, 0].legend(loc="lower left")
    set_title_with_warning(figure, missing_reference_warning, f"{why_1d_method}\n{title}")
    add_sources_footer(figure, current_sources)
    return figure


def plot_integrated_currents(
    fmi: dict,
    times: list,
    latitudes: np.ndarray,
    current: np.ndarray,
    title: str,
) -> plt.Figure:
    """Total eastward (positive) and westward (negative) current (kA), of this code and of FMI for
    comparison, over the latitudes that both have; whole day, and the hours before zoom_end_hour."""
    common = latitudes >= fmi["latitudes"][0]
    fmi_current = np.array(
        [
            np.interp(latitudes[common], fmi["latitudes"], profile)
            for profile in fmi["current"].T
        ]
    ).T
    latitude_width = secs_1d.ionosphere_radius * np.radians(pole_spacing)  # m

    figure, axes = plt.subplots(2, 1, figsize=(11, 7), layout="constrained")
    curves = [
        (comparison_name, fmi["times"], fmi_current, comparison_color, 1.8),
        (this_code_name, times, current[common], this_code_color, 0.8),
    ]
    zoom_end = times[0] + timedelta(hours=zoom_end_hour)
    largest_before_zoom_end = 0
    for name, curve_times, curve_current, color, line_width in curves:
        eastward = np.sum(np.maximum(curve_current, 0), axis=0) * latitude_width / 1e3
        westward = np.sum(np.minimum(curve_current, 0), axis=0) * latitude_width / 1e3
        for axis in axes:
            axis.plot(
                curve_times, eastward, color=color, linewidth=line_width, label=name
            )
            axis.plot(curve_times, westward, color=color, linewidth=line_width)
        before = np.array([time < zoom_end for time in curve_times])
        largest_before_zoom_end = max(
            largest_before_zoom_end,
            np.abs(np.concatenate([eastward[before], westward[before]])).max(),
        )

    for axis in axes:
        axis.axhline(0, color="gray", linewidth=0.6)
        axis.grid(color=grid_color, linewidth=0.6)
        axis.set_ylabel("eastward (+), westward (-) (kA)")
        axis.set_xlabel("UT")
        format_time_axis(axis)
    axes[0].set_xlim(times[0], times[-1])
    axes[0].set_title(
        tex(
            f"current integrated from {latitudes[common][0]:.1f} to "
            f"{latitudes[-1]:.1f} degrees"
        )
    )
    axes[0].legend(loc="lower left")
    axes[1].set_xlim(times[0], zoom_end)
    axes[1].set_ylim(-1.1 * largest_before_zoom_end, 1.1 * largest_before_zoom_end)
    axes[1].set_title(f"the same, before {zoom_end_hour:02d} UT")
    set_title_with_warning(figure, missing_reference_warning, f"{why_1d_method}\n{title}")
    add_sources_footer(figure, current_sources)
    return figure


def plot_window_difference(
    fmi_currents: dict,
    latitudes: np.ndarray,
    currents: dict,
    quiet_start_hours: dict,
    station_latitudes: np.ndarray,
) -> plt.Figure:
    """Baseline of chain_stations - baseline of all_stations: of X, Y, Z at the stations, and the
    difference of the equivalent currents that it causes. All are constant in time."""
    difference = np.load("results/baseline_chain_stations.npy") - np.load(
        "results/baseline_all_stations.npy"
    )
    fmi_baseline_x = {}
    for name in station_set_names:
        fmi = read_fmi_indicators(f"data/FMI_indicators_{data_date}_{name}.il")
        fmi_baseline_x[name] = np.array(
            [fmi["baseline_x"][fmi["stations"].index(c)] for c in chain_station_codes]
        )
    fmi_difference_x = (
        fmi_baseline_x["chain_stations"] - fmi_baseline_x["all_stations"]
    )

    figure, axes = plt.subplots(
        2, 2, figsize=(11, 7), sharex=True, layout="constrained"
    )
    for component, component_name in enumerate(component_names):
        axis = axes.flat[component]
        if component_name == "X":
            axis.plot(
                station_latitudes,
                fmi_difference_x,
                "o",
                markersize=10,
                color=reference_color,
                label="Reference: FMI online baselines",
            )
        axis.plot(
            station_latitudes,
            difference[:, component],
            "o-",
            markersize=4,
            color=this_code_color,
            label="This code",
        )
        note = " (reference: FMI)" if component_name == "X" else " (reference missing)"
        axis.set_title(f"baseline of {component_name} at the stations{note}")
        axis.set_ylabel("difference (nT)")
    axes[0, 0].legend()
    limit = 1.1 * max(np.abs(difference).max(), np.abs(fmi_difference_x).max())
    for axis in axes.flat[:3]:  # the three baseline panels with the same scale
        axis.set_ylim(-limit, limit)

    current_axis = axes[1, 1]
    # constant in time, so any time gives it
    fmi_difference = (
        fmi_currents["chain_stations"]["current"][:, 0]
        - fmi_currents["all_stations"]["current"][:, 0]
    )
    current_axis.plot(
        fmi_currents["all_stations"]["latitudes"],
        amperes_per_kilometre * fmi_difference,
        color=comparison_color,
        linewidth=2.5,
        label=comparison_name,
    )
    current_axis.plot(
        latitudes,
        amperes_per_kilometre
        * (currents["chain_stations"][:, 0] - currents["all_stations"][:, 0]),
        color=this_code_color,
        linewidth=1.5,
        label=this_code_name,
    )
    current_axis.set_title("equivalent current (1D reference missing)")
    current_axis.set_ylabel("difference (A/km, eastward)")
    current_axis.legend()

    for axis in axes.flat:
        axis.axhline(0, color="gray", linewidth=0.6)
        axis.grid(axis="y", color=grid_color, linewidth=0.6)
    for axis in axes[-1]:
        axis.set_xlabel("latitude (degrees)")
    hours = {name: quiet_start_hours[name] for name in station_set_names}
    set_title_with_warning(
        figure,
        "1D REFERENCE MISSING for the equivalent current",
        f"{why_1d_method}\n"
        f"quiet interval from {hours['chain_stations']:02d} UT "
        f"minus quiet interval from {hours['all_stations']:02d} UT",
    )
    add_sources_footer(
        figure,
        [
            (
                "Reference: FMI online baselines (electrojet indicator tool, X only)",
                "https://space.fmi.fi/image/www/il_index_panel.php",
            ),
            *current_sources,
        ],
    )
    return figure


if __name__ == "__main__":
    os.chdir(case_folder)
    os.makedirs(figure_folder, exist_ok=True)

    times, station_codes, all_latitudes, _ = read_data()
    station_latitudes = all_latitudes[
        [station_codes.index(code) for code in chain_station_codes]
    ]
    latitudes = np.load("results/current_latitudes.npy")
    with open("results/quiet_start_hours.json") as file:
        quiet_start_hours = json.load(file)
    currents = {}
    fmi_currents = {}
    for name in station_set_names:
        currents[name] = np.load(f"results/current_{name}.npy")
        start_hour = quiet_start_hours[name]
        end_hour = start_hour + quiet_interval_duration
        fmi_currents[name] = read_fmi_currents(
            f"data/FMI_currents_{data_date}_quiet_{start_hour:02d}_{end_hour:02d}.csv",
            start_hour,
        )

    # one color scale for all the maps
    all_values = np.concatenate(
        [np.abs(current).ravel() for current in currents.values()]
        + [np.abs(fmi["current"]).ravel() for fmi in fmi_currents.values()]
    )
    color_limit = amperes_per_kilometre * np.percentile(
        all_values, color_limit_percentile
    )

    use_latex_if_installed()
    currents_file = f"{figure_folder}/equivalent_currents_{data_date}.pdf"
    integrated_file = f"{figure_folder}/integrated_currents_{data_date}.pdf"
    with PdfPages(currents_file) as currents_pdf:
        with PdfPages(integrated_file) as integrated_pdf:
            for name in station_set_names:
                title = baseline_label(name, quiet_start_hours[name])
                pages = [
                    (
                        currents_pdf,
                        plot_current_maps(
                            fmi_currents[name],
                            times,
                            latitudes,
                            currents[name],
                            color_limit,
                            quiet_start_hours[name],
                            station_latitudes,
                            title,
                        ),
                    ),
                    (
                        currents_pdf,
                        plot_current_profiles(
                            fmi_currents[name],
                            times,
                            latitudes,
                            currents[name],
                            station_latitudes,
                            title,
                        ),
                    ),
                    (
                        integrated_pdf,
                        plot_integrated_currents(
                            fmi_currents[name],
                            times,
                            latitudes,
                            currents[name],
                            title,
                        ),
                    ),
                ]
                for pdf, figure in pages:
                    pdf.savefig(figure, dpi=200)
                    plt.close(figure)
    print(f"written {currents_file}")
    print(f"written {integrated_file}")

    difference_file = f"{figure_folder}/quiet_window_difference_{data_date}.pdf"
    figure = plot_window_difference(
        fmi_currents,
        latitudes,
        currents,
        quiet_start_hours,
        station_latitudes,
    )
    figure.savefig(difference_file)
    plt.close(figure)
    print(f"written {difference_file}")
