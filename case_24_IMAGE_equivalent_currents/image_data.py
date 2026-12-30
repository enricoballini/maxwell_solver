"""The IMAGE magnetometer data of data/ (./download_IMAGE_magnetometer_data.sh) and its readers.

The readers are a copy of those of case_25 (plot_IMAGE_magnetometer_data.py): the cases do not
depend on each other.
"""

import os
from datetime import datetime
from pdb import set_trace as st

import numpy as np

data_date = "20240510"  # YYYYMMDD, UT

case_folder = os.path.dirname(os.path.abspath(__file__))
data_file = os.path.join(case_folder, "data", f"IMAGE_{data_date}_text.txt")
# same stations as data_file, in the same order
coordinates_file = os.path.join(case_folder, "data", f"IMAGE_{data_date}_coordinates.txt")
header_line_count = 2  # of data_file
time_column_count = 6  # year, month, day, hour, minute, second
missing_value = 99999.9  # nT
component_names = ["X", "Y", "Z"]  # north, east, down


def read_station_codes(text_file: str) -> list[str]:
    """Three-letter station codes from the first line of the "text" format file.

    That line is "YYYY MM DD HH MM SS  NRD X  NRD Y  NRD Z  NAL X ...": after the
    six time words, each station takes six words (code and component, three times),
    so every sixth word is the next station code.
    """
    with open(text_file) as file:
        header_words = file.readline().split()
    return header_words[time_column_count::6]


def read_station_coordinates(text_file: str) -> np.ndarray:
    """Latitudes and longitudes in degrees, one row per station, from the first line of the
    "text2" format file."""
    with open(text_file) as file:
        header_values = file.readline().split()[time_column_count:]
    return np.array(header_values, dtype=float).reshape(-1, 3)[:, :2]


def read_magnetic_field(text_file: str) -> tuple[list[datetime], np.ndarray]:
    """Times and magnetic field in nT, shape (times, stations, components)."""
    table = np.loadtxt(text_file, skiprows=header_line_count)
    times = [datetime(*row) for row in table[:, :time_column_count].astype(int)]
    magnetic_field = table[:, time_column_count:]
    magnetic_field[np.isclose(magnetic_field, missing_value)] = np.nan
    return times, magnetic_field.reshape(len(times), -1, len(component_names))


def read_data() -> tuple[list[datetime], list[str], np.ndarray, np.ndarray]:
    """Times, station codes, station latitudes (degrees) and the total magnetic field (nT),
    shape (times, stations, 3)."""
    times, total_field = read_magnetic_field(data_file)
    station_codes = read_station_codes(data_file)
    latitudes = read_station_coordinates(coordinates_file)[:, 0]
    return times, station_codes, latitudes, total_field
