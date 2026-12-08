import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm

import main

plt.rcParams.update({"text.usetex": True, "font.family": "serif", "font.size": 8})

volts_per_kilometer_per_volt_per_meter = 1e3
nanotesla_per_tesla = 1e9
color_bin_count = 10

os.chdir(os.path.dirname(os.path.abspath(__file__)))
os.makedirs("results/figures", exist_ok=True)
reference, exact, stations = (
    np.load(f"results/{name}.npz") for name in ("reference", "exact", "stations")
)
station_data = np.load("results/station_data.npz")
data_times = station_data["data_steps"] * main.time_step
physical = (
    slice(main.pml_size, main.pml_size + main.domain_shape[0]),
    slice(main.pml_size, main.pml_size + main.domain_shape[1]),
)
cell_km = main.cell_size / 1e3


def horizontal_electric_field(run, time_index):
    """|(E_x, E_y)| (V/km) at the centres of the surface cells of the physical domain."""
    electric_x = run["Ex"][time_index]
    electric_y = run["Ey"][time_index]
    cell_x = (electric_x[:-1, :-1] + electric_x[:-1, 1:]) / 2  # (i + 1/2, j + 1/2)
    cell_y = (electric_y[:-1, :-1] + electric_y[1:, :-1]) / 2
    return (
        volts_per_kilometer_per_volt_per_meter
        * np.hypot(cell_x, cell_y)[physical[0], physical[1]]
    )


def vertical_magnetic_field(run, time_index):
    """B_z (nT) at the centres of the surface cells of the physical domain."""
    return (
        nanotesla_per_tesla
        * main.vacuum_permeability
        * run["Hz"][time_index][physical[0], physical[1]]
    )


def show_map(axes, values, value_range, title, colorbar_label):
    edges = np.linspace(*value_range, color_bin_count + 1)
    extent_km = (0, main.domain_x_length / 1e3, 0, main.domain_y_length / 1e3)
    image = axes.imshow(
        values.T,
        origin="lower",
        extent=extent_km,
        cmap="viridis",
        norm=BoundaryNorm(edges, 256),
    )
    axes.plot(
        (station_data["station_i"] - main.pml_size + 0.5) * cell_km,
        (station_data["station_j"] - main.pml_size + 0.5) * cell_km,
        "w.",
        markersize=3,
    )
    axes.set_title(title)
    axes.set_xlabel(r"$x$ (km)")
    axes.set_ylabel(r"$y$ (km)")
    plt.colorbar(image, ax=axes, label=colorbar_label, ticks=edges[::2])


# surface maps at the peak of the pulse
peak_index = len(data_times) // 2
figure, axes_grid = plt.subplots(2, 3, figsize=(10, 6.4))
for axes_row, field, unit, symbol in [
    (axes_grid[0], horizontal_electric_field, "V/km", r"|(E_x, E_y)|"),
    (axes_grid[1], vertical_magnetic_field, "nT", r"B_z"),
]:
    reference_values = field(reference, peak_index)
    station_values = field(stations, peak_index)
    shared_range = (
        min(reference_values.min(), station_values.min()),
        max(reference_values.max(), station_values.max()),
    )
    difference = station_values - reference_values
    show_map(
        axes_row[0], reference_values, shared_range, "reference", f"${symbol}$ ({unit})"
    )
    show_map(
        axes_row[1],
        station_values,
        shared_range,
        "station data",
        f"${symbol}$ ({unit})",
    )
    show_map(
        axes_row[2],
        difference,
        (difference.min(), difference.max()),
        "station data $-$ reference",
        f"difference ({unit})",
    )
figure.suptitle(f"Surface, $t = {data_times[peak_index]:.2f}$ s")
figure.tight_layout()
figure.savefig("results/figures/surface_maps.pdf")

# differences over time
figure, axes = plt.subplots(figsize=(4.5, 3))
for run, line_style, run_label in [
    (exact, "--", "exact data"),
    (stations, "-", "station data"),
]:
    for name, components, color, symbol in [
        ("E", ("Ex", "Ey"), "tab:orange", r"$E_x, E_y$"),
        ("B", ("Hz",), "tab:blue", r"$B_z$"),
    ]:
        errors = main.relative_difference_per_time(
            tuple(run[c][:, physical[0], physical[1]] for c in components),
            tuple(reference[c][:, physical[0], physical[1]] for c in components),
        )
        axes.semilogy(
            data_times[1:],
            errors[1:],
            line_style,
            color=color,
            label=f"{symbol}, {run_label}",
        )
axes.set_xlabel(r"$t$ (s)")
axes.set_ylabel("difference from the reference")
axes.legend()
figure.tight_layout()
figure.savefig("results/figures/differences_in_time.pdf")
print("figures in results/figures/")
