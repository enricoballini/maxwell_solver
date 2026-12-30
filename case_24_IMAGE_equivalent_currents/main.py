"""Test 2: 1D equivalent currents over the magnetometer chain, from the data with each of the two
baselines of preprocess_baselines.py.

Method: 1D SECS of Vanhamäki, Amm and Viljanen (2003), with the parameters of its Sec. 4.1.
"""

import json
import os
from pdb import set_trace as st

import numpy as np
import secs_1d
from image_data import case_folder, read_data
from preprocess_baselines import (
    chain_station_codes,
    select_interval,
    station_set_names,
)

pole_spacing = 0.35  # degrees of latitude (40 km), between the elementary systems
pole_margin = 5.0  # degrees, the elementary systems reach this far beyond the chain
singular_value_cutoff = 0.015  # epsilon of the truncated SVD, Sec. 3.2
legendre_term_count = 500  # "several hundred" terms of the series, Sec. 3.1
# degrees, where the currents are given: the range of the 1D SECS curves of Fig. 3
current_latitude_range = (57.26, 79.56)
tesla_per_nanotesla = 1e-9


def create_pole_latitudes(station_latitudes: np.ndarray) -> np.ndarray:
    """Latitudes (degrees) of the elementary systems, pole_margin beyond the stations."""
    return np.arange(
        station_latitudes.min() - pole_margin,
        station_latitudes.max() + pole_margin,
        pole_spacing,
    )


def create_current_latitudes(pole_latitudes: np.ndarray) -> np.ndarray:
    """Latitudes (degrees) of the currents: half way between the elementary systems, where their
    current has no jump, inside current_latitude_range."""
    midpoints = (pole_latitudes[:-1] + pole_latitudes[1:]) / 2
    southernmost, northernmost = current_latitude_range
    return midpoints[(midpoints >= southernmost) & (midpoints <= northernmost)]


def compute_equivalent_currents(
    station_latitudes: np.ndarray, north_field: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Eastward equivalent sheet current density from the north field (T) of the stations.

    north_field: (stations,) or (stations, times). Returns the latitudes (degrees), the current
    (A/m) there and the north field (T) of the currents at the stations.
    """
    pole_latitudes = create_pole_latitudes(station_latitudes)
    latitudes = create_current_latitudes(pole_latitudes)

    field_matrix, _ = secs_1d.compute_ground_field_matrices(
        station_latitudes, pole_latitudes, legendre_term_count
    )
    # eqs. (8), (9): singular values below singular_value_cutoff times the largest are dropped
    amplitudes = np.linalg.pinv(field_matrix, rcond=singular_value_cutoff) @ north_field
    current = secs_1d.compute_current_matrix(latitudes, pole_latitudes) @ amplitudes
    return latitudes, current, field_matrix @ amplitudes


if __name__ == "__main__":
    os.chdir(case_folder)

    times, station_codes, all_latitudes, _ = read_data()
    station_latitudes = all_latitudes[
        [station_codes.index(code) for code in chain_station_codes]
    ]
    hours = np.array([time.hour for time in times])
    with open("results/quiet_start_hours.json") as file:
        quiet_start_hours = json.load(file)

    currents = {}
    for name in station_set_names:
        perturbation = np.load(f"results/perturbation_{name}.npy")  # nT
        north_field = tesla_per_nanotesla * perturbation[:, :, 0].T  # (stations, times)
        latitudes, currents[name], fitted_field = compute_equivalent_currents(
            station_latitudes, north_field
        )
        np.save(f"results/current_{name}.npy", currents[name])  # (latitudes, times)

        start_hour = quiet_start_hours[name]
        quiet = select_interval(hours, start_hour)
        misfit = (fitted_field - north_field) / tesla_per_nanotesla
        print(
            f"{name}: quiet interval from {start_hour:02d} UT\n"
            f"  currents (A/km): largest {1e3 * np.abs(currents[name]).max():.0f}, "
            f"rms in the quiet interval {1e3 * np.sqrt(np.mean(currents[name][:, quiet] ** 2)):.0f}\n"
            f"  X of the currents - data (nT): rms {np.sqrt(np.mean(misfit**2)):.1f}, "
            f"largest {np.abs(misfit).max():.0f}"
        )
    np.save("results/current_latitudes.npy", latitudes)

    # the method is linear and the baselines are constant, so this is the same at every time
    difference = currents["chain_stations"] - currents["all_stations"]
    assert np.abs(difference - difference[:, :1]).max() < 1e-9
    largest = np.argmax(np.abs(difference[:, 0]))
    print(
        "\nchain_stations - all_stations, the same at all times (A/km): "
        f"largest {1e3 * difference[largest, 0]:.0f} at {latitudes[largest]:.1f} degrees, "
        f"rms {1e3 * np.sqrt(np.mean(difference[:, 0] ** 2)):.0f}"
    )
