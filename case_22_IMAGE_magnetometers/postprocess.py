import os

import main
import matplotlib.pyplot as plt
import numpy as np
from utils import interpolation

# Plots of the three components of B at the stations: the data (with the ramp before t_0) and the
# simulation, and their difference. Reads results/stations.npz of main.py.

component_labels = ("B_x", "B_y", "B_z")  # east, north, up
nanotesla = 1 / main.tesla_per_nanotesla
seconds_per_minute = 60
data_color = "black"
magnetic_field_color = "tab:blue"  # B is blue in every figure
panel_width = 4.5  # inches
panel_height = 1.5  # inches


def compute_data_at_samples(results):
    """The data B (nT) at the sample times: piecewise linear in time and the ramp before t_0, as
    the boundary data of the simulation, shape (samples, stations, 3)."""
    return nanotesla * np.array(
        [
            interpolation.interpolate_in_time(
                results["data_times"],
                results["data_field"],
                sample_time,
                float(results["ramp_start_time"]),
            )
            for sample_time in results["sample_times"]
        ]
    )


def compute_window_rms(values, minutes_after_t0):
    """Root mean square of values (samples, ...) over the samples from t_0 on."""
    return np.sqrt(np.mean(values[minutes_after_t0 >= 0] ** 2, axis=0))


def plot_stations(minutes_after_t0, data, simulated, station_codes, plot_difference):
    """One row per station and one column per component: the data and the simulation, or their
    difference, in nT against the time after t_0 in minutes."""
    station_count = len(station_codes)
    figure, axes = plt.subplots(
        station_count,
        len(component_labels),
        figsize=(len(component_labels) * panel_width, station_count * panel_height),
        sharex=True,
        squeeze=False,
        layout="constrained",
    )
    difference_rms = compute_window_rms(simulated - data, minutes_after_t0)
    for station_index, code in enumerate(station_codes):
        for component_index, label in enumerate(component_labels):
            axis = axes[station_index, component_index]
            if plot_difference:
                axis.axhline(0, color="gray", linewidth=0.5)
                axis.plot(
                    minutes_after_t0,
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
                    minutes_after_t0,
                    data[:, station_index, component_index],
                    color=data_color,
                    linestyle="--",
                    linewidth=0.8,
                    label="data",
                )
                axis.plot(
                    minutes_after_t0,
                    simulated[:, station_index, component_index],
                    color=magnetic_field_color,
                    linewidth=0.8,
                    marker=".",
                    label="simulation",
                )
                title = rf"{code}: ${label}$ (nT)"
            axis.axvline(0, color="gray", linewidth=0.5)
            axis.set_title(title)
            axis.grid(alpha=0.3)
            axis.tick_params(labelbottom=True)
    for axis in axes[-1]:
        axis.set_xlabel(r"$t - t_0$ (min)")
    if not plot_difference:
        axes[0, 0].legend()
    return figure


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    os.makedirs("results/figures", exist_ok=True)
    plt.rcParams.update({"text.usetex": True, "font.family": "serif"})

    results = np.load("results/stations.npz")
    station_codes = results["station_codes"]
    data = compute_data_at_samples(results)
    simulated = nanotesla * results["simulated_field"]
    minutes_after_t0 = (
        results["sample_times"] - results["data_times"][0]
    ) / seconds_per_minute

    window_rms = {
        name: compute_window_rms(values, minutes_after_t0)
        for name, values in (("data", data), ("error", simulated - data))
    }
    print(
        "rms over the window, nT: station, then B_x, B_y, B_z of the data and of the error"
    )
    for station_index, code in enumerate(station_codes):
        print(
            f"{code:>4}  "
            + " ".join(f"{value:9.1f}" for value in window_rms["data"][station_index])
            + "   "
            + " ".join(f"{value:9.1f}" for value in window_rms["error"][station_index])
        )

    for file_name, plot_difference in (
        ("stations_magnetic_field.pdf", False),
        ("stations_magnetic_field_error.pdf", True),
    ):
        plot_stations(
            minutes_after_t0, data, simulated, station_codes, plot_difference
        ).savefig(os.path.join("results/figures", file_name))
