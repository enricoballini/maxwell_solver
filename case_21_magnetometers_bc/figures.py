# ruff: noqa: I001
import os
import sys
from pdb import set_trace as st

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm


case_folder = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(case_folder, "reference"))
sys.path.insert(0, os.path.join(case_folder, "reconstruction"))
import compare  # noqa: E402
import domain_reconstruction  # noqa: E402
import domain_reference  # noqa: E402
import main_reference  # noqa: E402
from utils import results, station_figures  # noqa: E402

plt.rcParams.update({"text.usetex": True, "font.family": "serif", "font.size": 8})

volts_per_kilometer_per_volt_per_meter = 1e3
nanotesla_per_tesla = 1e9
color_bin_count = 10

os.chdir(os.path.dirname(os.path.abspath(__file__)))
os.makedirs("results/figures", exist_ok=True)
reference = {
    name: results.load_field_series("results/reference", name)
    for name in "EB"
}
reconstructed = {name: results.load_field_series("results/reconstruction", name) for name in "EB"}
stations = np.load("results/stations.npz")
measurement_times = stations["data_times"]
ground_surface_z_index = (
    domain_reference.reference_grid.domain_start[2]
    + main_reference.create_ground_conductivity(
        os.path.join("reference", main_reference.conductivity_file),
        domain_reference.reference_grid,
        main_reference.projection_center_latitude,
        main_reference.projection_center_longitude,
        main_reference.projection_scale_factor,
        main_reference.earth_radius,
    ).shape[2]
)
physical = domain_reference.reference_grid.domain_nodes[:2]
domain_start = np.array(domain_reference.reference_grid.domain_start[:2])
station_km = (
    stations["station_positions"] - domain_reference.cell_size * domain_start
) / 1e3  # from the first node of the physical domain
cell_km = domain_reference.cell_size / 1e3


def horizontal_electric_field(run, time_index):
    """|(E_x, E_y)| (V/km) at the centres of the surface cells of the physical domain."""
    electric_x, electric_y = run["E"][time_index, :2, :, :, ground_surface_z_index]
    cell_x = (electric_x[:-1, :-1] + electric_x[:-1, 1:]) / 2  # (i + 1/2, j + 1/2)
    cell_y = (electric_y[:-1, :-1] + electric_y[1:, :-1]) / 2
    return volts_per_kilometer_per_volt_per_meter * np.hypot(cell_x, cell_y)[physical]


def vertical_magnetic_field(run, time_index):
    """B_z (nT) at the centres of the surface cells of the physical domain."""
    return (
        nanotesla_per_tesla
        * run["B"][time_index, 2, :, :, ground_surface_z_index][physical]
    )


def show_map(axes, values, value_range, title, colorbar_label):
    edges = np.linspace(*value_range, color_bin_count + 1)
    extent_km = (
        0,
        domain_reference.domain_x_length / 1e3,
        0,
        domain_reference.domain_y_length / 1e3,
    )
    image = axes.imshow(
        values.T,
        origin="lower",
        extent=extent_km,
        cmap="viridis",
        norm=BoundaryNorm(edges, 256),
    )
    axes.plot(
        station_km[:, 0],
        station_km[:, 1],
        "w.",
        markersize=6,
    )
    axes.set_title(title)
    axes.set_xlabel(r"$x$ (km)")
    axes.set_ylabel(r"$y$ (km)")
    plt.colorbar(image, ax=axes, label=colorbar_label, ticks=edges[::2])


# surface maps at the peak of the pulse, t = T/2
peak_index = main_reference.measurement_count // 2 - 1
figure, axes_grid = plt.subplots(2, 3, figsize=(10, 6.4))
for axes_row, field, unit, symbol in [
    (axes_grid[0], horizontal_electric_field, "V/km", r"|(E_x, E_y)|"),
    (axes_grid[1], vertical_magnetic_field, "nT", r"B_z"),
]:
    reference_values = field(reference, peak_index)
    reconstructed_values = field(reconstructed, peak_index)
    shared_range = (
        min(reference_values.min(), reconstructed_values.min()),
        max(reference_values.max(), reconstructed_values.max()),
    )
    difference = reconstructed_values - reference_values
    show_map(
        axes_row[0], reference_values, shared_range, "reference", f"${symbol}$ ({unit})"
    )
    show_map(
        axes_row[1],
        reconstructed_values,
        shared_range,
        "reconstructed",
        f"${symbol}$ ({unit})",
    )
    show_map(
        axes_row[2],
        difference,
        (difference.min(), difference.max()),
        "reconstructed $-$ reference",
        f"difference ({unit})",
    )
figure.suptitle(f"Surface, $t = {measurement_times[peak_index]:.2f}$ s")
figure.tight_layout()
figure.savefig("results/figures/surface_maps.pdf")

# differences over time in the ground, divided by the largest reference norm
figure, axes = plt.subplots(figsize=(4.5, 3))
for name, color in [("E", "tab:orange"), ("B", "tab:blue")]:
    reconstructed_values, reference_values = (
        compare.ground_values(
            fields[name],
            ground_surface_z_index,
            name,
            domain_reconstruction.ground_grid,
        )
        for fields in (reconstructed, reference)
    )
    axes.semilogy(
        measurement_times,
        compare.norms_per_time(reconstructed_values - reference_values)
        / compare.norms_per_time(reference_values).max(),
        color=color,
        label=f"${name}$, ground",
    )
axes.set_xlabel(r"$t$ (s)")
axes.set_ylabel("difference from the reference")
axes.legend()
figure.tight_layout()
figure.savefig("results/figures/differences_in_time.pdf")

# B at the stations: the data and the reconstruction, and their difference
station_codes = [
    f"cell ({station_i}, {station_j})"
    for station_i, station_j in stations["station_nodes"] - domain_start
]
for file_name, plot_difference in [
    ("stations_magnetic_field.pdf", False),
    ("stations_magnetic_field_error.pdf", True),
]:
    station_figures.plot_stations(
        measurement_times,
        nanotesla_per_tesla * stations["data_field"],
        nanotesla_per_tesla * stations["simulated_field"],
        station_codes,
        plot_difference,
        measurement_times[0],
        r"$t$ (s)",
    ).savefig(f"results/figures/{file_name}")
print("figures in results/figures/")
