"""Test 1, the quiet interval: the data of the magnetometer chain with two baselines, each compared
with the baseline that FMI computes online (./download_FMI_baselines.sh).

Both follow the rule of case_25 and differ in the stations that choose the quiet interval:
all_stations    all the stations of the data file, as case_25 does
chain_stations  only the stations of the magnetometer chain

The rule (quiet_interval_duration, select_interval, compute_average_ranges, remove_baseline) is a
copy of the one in case_25 (preprocess.py): the cases do not depend on each other. A change there
must be copied here, or this case keeps checking the old rule.
"""

import json
import os
import warnings
from datetime import datetime
from pdb import set_trace as st

import numpy as np
from image_data import case_folder, component_names, data_date, read_data

# north-south chain of Vanhamäki et al. (2003), Fig. 2
chain_station_codes = "NAL LYR HOR BJN SOR MAS MUO PEL OUJ HAN NUR TAR".split()
station_set_names = ["all_stations", "chain_stations"]

quiet_interval_duration = 3  # hours
north_component = 0  # IMAGE: X north, Y east, Z down
storm_start_time = "17:00:00"  # UT, the time that case_25 simulates

# unit of the baseline values in FMI's file; the file does not state it, found by comparison
fmi_baseline_unit = 0.1  # nT
agreement_tolerance = 0.1  # nT, FMI's values are rounded to 0.1 nT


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


def read_fmi_indicators(indicator_file: str) -> dict:
    """Data file of the FMI electrojet indicator tool: stations used, baseline period, X baseline
    (nT) of every station, and the IL and IU indices (nT) of every sample."""
    header = {
        "stations are used": [],
        "Station baseline values": [],
        "Baseline period": [],
    }
    table = []
    current_entry = None
    with open(indicator_file) as file:
        for line in file:
            if not line.startswith("%"):
                if line.strip():
                    table.append([float(word) for word in line.split()])
                continue
            titles = [title for title in header if title in line]
            if titles:
                current_entry = titles[0]
            elif "Station contributions" in line or "File created" in line:
                current_entry = None
            elif current_entry:
                header[current_entry] += line[1:].split()

    table = np.array(table)
    baseline_values = np.array(header["Station baseline values"], dtype=float)
    return {
        "stations": header["stations are used"],
        "baseline_period": " ".join(header["Baseline period"]),
        "baseline_x": fmi_baseline_unit * baseline_values,
        "il": table[:, 6],  # columns: 6 of the time, then IL, IU, IE, ...
        "iu": table[:, 7],
    }


def compare_with_fmi(
    fmi: dict, quiet_start_hour: int, baseline_x: np.ndarray, total_x: np.ndarray
) -> None:
    """Prints how the baseline period, the X baselines and the IL and IU indices computed here differ
    from FMI's. baseline_x: (stations,), total_x: (times, stations), both of the stations of fmi.
    """
    perturbation_x = total_x - baseline_x
    il = np.nanmin(perturbation_x, axis=1)
    iu = np.nanmax(perturbation_x, axis=1)
    largest_differences = {
        "X baseline": np.max(np.abs(baseline_x - fmi["baseline_x"])),
        "IL index": np.max(np.abs(il - fmi["il"])),
        "IU index": np.max(np.abs(iu - fmi["iu"])),
    }
    print(
        f"  quiet interval: {quiet_start_hour:02d}-"
        f"{quiet_start_hour + quiet_interval_duration:02d} UT here, "
        f"FMI: {fmi['baseline_period']}"
    )
    for name, difference in largest_differences.items():
        verdict = "agree" if difference <= agreement_tolerance else "DIFFER"
        print(f"  {name}: largest difference from FMI {difference:.3f} nT, {verdict}")


def print_chain_table(
    latitudes: np.ndarray,
    chain_total_field: np.ndarray,
    hours: np.ndarray,
    baselines: dict,
    quiet_start_hours: dict,
) -> None:
    """Per chain station: the difference of the two baselines and the range of X in both quiet
    intervals."""
    difference = baselines["chain_stations"] - baselines["all_stations"]
    ranges = {}
    for name in station_set_names:
        quiet = select_interval(hours, quiet_start_hours[name])
        ranges[name] = np.ptp(chain_total_field[quiet, :, 0], axis=0)

    print("\nchain_stations baseline - all_stations baseline, and range of X (nT)")
    hour_labels = [f"{quiet_start_hours[name]:02d} UT" for name in station_set_names]
    print(
        f"station  latitude      dX      dY      dZ   range at {hour_labels[0]}"
        f"   range at {hour_labels[1]}"
    )
    for station, code in enumerate(chain_station_codes):
        print(
            f"{code:7s}  {latitudes[station]:8.2f}"
            + "".join(f"{value:8.1f}" for value in difference[station])
            + "".join(f"{ranges[name][station]:16.0f}" for name in station_set_names)
        )


def print_effect_on_case_25(
    times: list, total_field: np.ndarray, quiet_start_hours: dict
) -> None:
    """All stations at the time that case_25 simulates: the size of its data, and of the change of
    them when the other quiet interval is used (medians of the absolute values over the stations).
    """
    hours = np.array([time.hour for time in times])
    storm_start = f"{data_date} {storm_start_time}"
    time_index = times.index(datetime.strptime(storm_start, "%Y%m%d %H:%M:%S"))
    baselines = {
        name: np.nanmean(
            total_field[select_interval(hours, quiet_start_hours[name])], axis=0
        )
        for name in station_set_names
    }
    perturbation = total_field[time_index] - baselines["all_stations"]
    change = baselines["chain_stations"] - baselines["all_stations"]

    print(f"\nat {storm_start_time} UT, median over the stations (nT)")
    for label, values in (("data of case_25", perturbation), ("change", change)):
        medians = np.nanmedian(np.abs(values), axis=0)
        print(
            f"  {label:16s}"
            + "".join(
                f"  {name} {median:4.0f}"
                for name, median in zip(component_names, medians)
            )
        )


if __name__ == "__main__":
    os.chdir(case_folder)
    os.makedirs("results", exist_ok=True)

    times, station_codes, latitudes, total_field = read_data()
    hours = np.array([time.hour for time in times])
    chain_columns = [station_codes.index(code) for code in chain_station_codes]
    chain_total_field = total_field[:, chain_columns]
    assert np.isfinite(chain_total_field).all(), "a chain station misses samples"

    station_sets = {
        "all_stations": station_codes,
        "chain_stations": chain_station_codes,
    }
    quiet_start_hours = {}
    chain_baselines = {}
    for name in station_set_names:
        codes = station_sets[name]
        set_total_field = total_field[:, [station_codes.index(code) for code in codes]]
        _, baseline, quiet_start_hour, _ = remove_baseline(
            hours, set_total_field
        )
        print(f"{name}: {len(codes)} stations")
        fmi = read_fmi_indicators(f"data/FMI_indicators_{data_date}_{name}.il")
        assert fmi["stations"] == codes, "FMI used other stations"
        compare_with_fmi(
            fmi, quiet_start_hour, baseline[:, 0], set_total_field[:, :, 0]
        )

        quiet_start_hours[name] = quiet_start_hour
        chain_baselines[name] = baseline[[codes.index(c) for c in chain_station_codes]]
        np.save(f"results/baseline_{name}.npy", chain_baselines[name])
        np.save(
            f"results/perturbation_{name}.npy",
            chain_total_field - chain_baselines[name],
        )  # nT, shape (times, chain stations, 3)

    with open("results/quiet_start_hours.json", "w") as file:
        json.dump(quiet_start_hours, file)

    print_chain_table(
        latitudes[chain_columns],
        chain_total_field,
        hours,
        chain_baselines,
        quiet_start_hours,
    )
    print_effect_on_case_25(times, total_field, quiet_start_hours)
