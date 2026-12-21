import os
from pdb import set_trace as st

import domain
import main
import matplotlib.pyplot as plt
import numpy as np
from utils import interpolation, station_figures

# Plots of the three components of B at the stations: the data (with the ramp before t_0) and the
# simulation, and their difference. Reads the B_<step>.npy files of main.py in results/.

nanotesla = 1 / main.tesla_per_nanotesla
seconds_per_minute = 60


def compute_data_at_samples(
    station_field: np.ndarray, sample_times: np.ndarray
) -> np.ndarray:
    """The data B (nT) at the sample times: piecewise linear in time and the ramp before t_0, as
    the boundary data of the simulation, shape (samples, stations, 3)."""
    return nanotesla * np.array(
        [
            interpolation.interpolate_in_time(
                main.data_step_times, station_field, sample_time, main.t_minus
            )
            for sample_time in sample_times
        ]
    )


def sample_simulated_field(
    station_positions: np.ndarray, sample_steps: np.ndarray
) -> np.ndarray:
    """The simulated B (nT) at the stations at the saved steps, shape (samples, stations, 3)."""
    return nanotesla * np.array(
        [
            interpolation.sample_stations(
                np.load(f"results/B_{step:06d}.npy"),
                station_positions,
                main.ground_surface_z_index,
                domain.cell_size,
            )
            for step in sample_steps
        ]
    )


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    os.makedirs("results/figures", exist_ok=True)
    plt.rcParams.update({"text.usetex": True, "font.family": "serif"})

    station_codes, station_positions, station_field = main.read_station_data()
    sample_steps = np.arange(
        main.steps_between_output_saves,
        main.step_count + 1,
        main.steps_between_output_saves,
    )
    sample_times = main.t_minus + sample_steps * main.time_step
    data = compute_data_at_samples(station_field, sample_times)
    simulated = sample_simulated_field(station_positions, sample_steps)
    minutes_after_t0 = (sample_times - main.data_step_times[0]) / seconds_per_minute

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
