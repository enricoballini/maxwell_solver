import os
import sys
from datetime import datetime
from pdb import set_trace as st

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np

date = "20240510"  # YYYYMMDD, UT, overridden by the first command line argument

case_folder = os.path.dirname(os.path.abspath(__file__))
component_names = ("X", "Y", "Z")  # north, east, down
time_column_count = 6  # year, month, day, hour, minute, second
missing_value = 99999.9  # nT
magnetic_field_color = "tab:blue"
panel_width = 5.0  # inches
panel_height = 1.5  # inches


def read_station_codes(text_file: str) -> list[str]:
    """Three-letter station codes from the first line of the "text" format file.

    That line is "YYYY MM DD HH MM SS  NRD X  NRD Y  NRD Z  NAL X ...": after the
    six time words, each station takes six words (code and component, three times),
    so every sixth word is the next station code.
    """
    with open(text_file) as file:
        header_words = file.readline().split()
    return header_words[time_column_count::6]


def read_station_coordinates(text2_file: str) -> np.ndarray:
    """Latitudes and longitudes in degrees, one row per station."""
    with open(text2_file) as file:
        header_values = file.readline().split()[time_column_count:]
    return np.array(header_values, dtype=float).reshape(-1, 3)[:, :2]


def read_magnetic_field(
    text_file: str, header_line_count: int
) -> tuple[list[datetime], np.ndarray]:
    """Times and magnetic field in nT, shape (times, stations, components)."""
    table = np.loadtxt(text_file, skiprows=header_line_count)
    times = [datetime(*row) for row in table[:, :time_column_count].astype(int)]
    magnetic_field = table[:, time_column_count:]
    magnetic_field[np.isclose(magnetic_field, missing_value)] = np.nan
    return times, magnetic_field.reshape(len(times), -1, len(component_names))


def plot_stations(
    times: list[datetime],
    magnetic_field: np.ndarray,
    station_codes: list[str],
    station_coordinates: np.ndarray,
) -> plt.Figure:
    """One row per station, one column per component, daily median removed."""
    variation = magnetic_field - np.nanmedian(magnetic_field, axis=0)
    station_count = len(station_codes)
    figure, axes = plt.subplots(
        station_count,
        len(component_names),
        figsize=(len(component_names) * panel_width, station_count * panel_height),
        sharex=True,
        squeeze=False,
        layout="constrained",
    )
    for station_index, code in enumerate(station_codes):
        latitude, longitude = station_coordinates[station_index]
        for component_index, component_name in enumerate(component_names):
            axis = axes[station_index, component_index]
            axis.plot(
                times,
                variation[:, station_index, component_index],
                color=magnetic_field_color,
                linewidth=0.6,
            )
            axis.set_title(
                rf"{code} (${latitude:.2f}^\circ$, ${longitude:.2f}^\circ$): "
                rf"$\Delta B_{component_name.lower()}$ (nT)"
            )
            axis.grid(alpha=0.3)
            axis.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
            axis.tick_params(labelbottom=True)
    for axis in axes[-1]:
        axis.set_xlabel("UT")
    return figure


if __name__ == "__main__":
    if len(sys.argv) > 1:
        date = sys.argv[1]
    text_file = os.path.join(case_folder, "data", f"IMAGE_{date}_text.txt")
    text2_file = os.path.join(case_folder, "data", f"IMAGE_{date}_text2.txt")
    figure_folder = os.path.join(case_folder, "results", "figures")

    plt.rcParams.update({"text.usetex": True, "font.family": "serif"})
    times, magnetic_field = read_magnetic_field(text_file, header_line_count=2)
    figure = plot_stations(
        times,
        magnetic_field,
        read_station_codes(text_file),
        read_station_coordinates(text2_file),
    )
    os.makedirs(figure_folder, exist_ok=True)
    figure.savefig(os.path.join(figure_folder, f"IMAGE_{date}_magnetic_field.pdf"))
