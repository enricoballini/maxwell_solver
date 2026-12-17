import os

import main
import matplotlib.pyplot as plt
import numpy as np
from utils import interpolation, station_figures

# Plots of the three components of B at the stations: the data (with the ramp before t_0) and the
# simulation, and their difference. Reads results/stations.npz of main.py.

nanotesla = 1 / main.tesla_per_nanotesla
seconds_per_minute = 60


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
        name: station_figures.compute_window_rms(values, minutes_after_t0, 0)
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
        station_figures.plot_stations(
            minutes_after_t0,
            data,
            simulated,
            station_codes,
            plot_difference,
            0,
            r"$t - t_0$ (min)",
        ).savefig(os.path.join("results/figures", file_name))
