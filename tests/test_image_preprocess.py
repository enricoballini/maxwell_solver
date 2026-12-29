"""Preprocessing of case 22 on a made-up day: the quiet interval is found, the baseline of every
station is removed, and the written file reads back."""

import os
import sys
import tempfile
from datetime import datetime, timedelta

import numpy as np

case_folder = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "case_22_IMAGE_magnetometers",
)
sys.path.insert(0, case_folder)
import preprocess
from plot_IMAGE_magnetometer_data import read_magnetic_field

sample_interval = 600  # s
times = [
    datetime(2024, 5, 10) + timedelta(seconds=sample_interval * sample)
    for sample in range(24 * 3600 // sample_interval)
]
hours = np.array([time.hour for time in times])

# two stations with their own baseline, a perturbation everywhere except 05-08 UT
baseline = np.array([[10000.0, 2000.0, 50000.0], [15000.0, -1000.0, 48000.0]])
quiet = (hours >= 5) & (hours < 8)
perturbation = 100 * (-1.0) ** np.arange(len(times))
perturbation[quiet] = 0
total_field = baseline + perturbation[:, None, None]
total_field[0, 1, :] = np.nan  # one missing sample

result, computed_baseline, quiet_start_hour, average_ranges = preprocess.remove_baseline(
    hours, total_field
)
np.testing.assert_allclose(computed_baseline, baseline)
assert quiet_start_hour == 5, quiet_start_hour
assert average_ranges[5] == 0
np.testing.assert_allclose(result[:, 0], np.repeat(perturbation[:, None], 3, axis=1))
np.testing.assert_allclose(result[1:, 1], np.repeat(perturbation[1:, None], 3, axis=1))
assert np.isnan(result[0, 1]).all()

with tempfile.TemporaryDirectory() as folder:
    output_file = os.path.join(folder, "perturbation.txt")
    preprocess.write_magnetic_field(output_file, ["header\n", "---\n"], times, result)
    read_times, read_field = read_magnetic_field(output_file, header_line_count=2)
assert read_times == times
np.testing.assert_allclose(read_field, result, atol=0.05)

print("passed")
