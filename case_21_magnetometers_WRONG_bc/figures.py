# ruff: noqa: I001
import os
import sys
from pdb import set_trace as st

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm
from matplotlib.figure import SubFigure


case_folder = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(case_folder, "reference"))
sys.path.insert(0, os.path.join(case_folder, "reconstruction"))
import compare  # noqa: E402
import domain_reconstruction  # noqa: E402
import domain_reference  # noqa: E402
import main_reference  # noqa: E402
from utils import results  # noqa: E402

plt.rcParams.update(
    {
        "text.usetex": True,
        "text.latex.preamble": r"\usepackage{amsmath,mathtools}",
        "font.family": "serif",
        "font.size": 8,
    }
)

volts_per_kilometer_per_volt_per_meter = 1e3
nanotesla_per_tesla = 1e9
color_bin_count = 10

os.chdir(os.path.dirname(os.path.abspath(__file__)))
os.makedirs("results/figures", exist_ok=True)
reference = {
    name: results.load_field_series("results/reference", name) for name in "EB"
}
reconstructed = {
    name: results.load_field_series("results/reconstruction", name) for name in "EB"
}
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


yee_offsets = {  # position of each component in its cell, in cells along x, y, z
    "E": ((0.5, 0, 0), (0, 0.5, 0), (0, 0, 0.5)),
    "B": ((0, 0.5, 0.5), (0.5, 0, 0.5), (0.5, 0.5, 0)),
}
unit_factors = {"E": volts_per_kilometer_per_volt_per_meter, "B": nanotesla_per_tesla}
units = {"E": "V/km", "B": "nT"}


def component_nearest_to_surface(
    run: dict[str, np.ndarray],
    name: str,
    component_index: int,
    time_index: int,
) -> np.ndarray:
    """Component of E (V/km) or B (nT) on its nodes of the physical domain in the ground
    nearest to the surface: z = 0 for the components on the planes of the nodes, z = -cell/2
    for the components half a cell above the nodes (index k_g - 1, at k_g - 1/2)."""
    z_offset = yee_offsets[name][component_index][2]
    z_index = ground_surface_z_index - 1 if z_offset else ground_surface_z_index
    return (
        unit_factors[name]
        * run[name][time_index, component_index, :, :, z_index][physical]
    )


def norm_at_top_cell_centres(
    run: dict[str, np.ndarray],
    name: str,
    time_index: int,
) -> np.ndarray:
    """|E| (V/km) or |B| (nT) at the centres (i + 1/2, j + 1/2, k_g - 1/2) of the top ground
    cells of the physical domain: each component is averaged over its nodes of that cell
    around the centre (along every axis where it lies on the node planes)."""
    square_sum = 0
    for component_index, offsets in enumerate(yee_offsets[name]):
        values = run[name][
            time_index,
            component_index,
            :,
            :,
            ground_surface_z_index - 1 : ground_surface_z_index + 1,
        ]
        for axis, offset in enumerate(offsets):
            lower, upper = ([slice(None)] * 3 for _ in range(2))
            lower[axis], upper[axis] = slice(None, -1), slice(1, None)
            if offset == 0:
                values = (values[tuple(lower)] + values[tuple(upper)]) / 2
            elif axis == 2:
                values = values[tuple(lower)]  # index k_g - 1, at k_g - 1/2
        square_sum = square_sum + values[:, :, 0][physical] ** 2
    return unit_factors[name] * np.sqrt(square_sum)


def show_map(
    axes: plt.Axes,
    values: np.ndarray,
    x_offset: float,
    y_offset: float,
    value_range: tuple[float, float],
    colorbar_label: str,
) -> None:
    """Values on the nodes (i + x_offset, j + y_offset) of the physical domain, in cells."""
    edges = np.linspace(*value_range, color_bin_count + 1)
    x_count, y_count = values.shape
    extent_km = (
        cell_km * (x_offset - 0.5),
        cell_km * (x_count - 0.5 + x_offset),
        cell_km * (y_offset - 0.5),
        cell_km * (y_count - 0.5 + y_offset),
    )
    image = axes.imshow(
        values.T,
        origin="lower",
        extent=extent_km,
        cmap="viridis",
        norm=BoundaryNorm(edges, 256),
    )
    axes.plot(station_km[:, 0], station_km[:, 1], "w.", markersize=4)
    plt.colorbar(image, ax=axes, label=colorbar_label, ticks=edges[::2])


# E and B in the top ground layer at the peak of the pulse, t = T/2
peak_index = main_reference.measurement_count // 2 - 1
rows = [
    (name, component_index, symbol)
    for name in "EB"
    for component_index, symbol in enumerate(
        [f"{name}_x", f"{name}_y", f"{name}_z", rf"|\mathbf {name}|"]
    )
]
figure, axes_grid = plt.subplots(
    len(rows),
    3,
    figsize=(9, 2.3 * len(rows)),
    sharex=True,
    sharey=True,
    layout="constrained",
)
for axes_row, (name, component_index, symbol) in zip(axes_grid, rows):
    if component_index < 3:
        x_offset, y_offset, z_offset = yee_offsets[name][component_index]
        reference_values, reconstructed_values = (
            component_nearest_to_surface(run, name, component_index, peak_index)
            for run in (reference, reconstructed)
        )
    else:
        x_offset, y_offset, z_offset = 0.5, 0.5, 0.5
        reference_values, reconstructed_values = (
            norm_at_top_cell_centres(run, name, peak_index)
            for run in (reference, reconstructed)
        )
    plane = rf"z = {-cell_km * z_offset:g}\ \mathrm{{km}}" if z_offset else "z = 0"
    shared_range = (
        min(reference_values.min(), reconstructed_values.min()),
        max(reference_values.max(), reconstructed_values.max()),
    )
    difference = reconstructed_values - reference_values
    unit = units[name]
    show_map(
        axes_row[0],
        reference_values,
        x_offset,
        y_offset,
        shared_range,
        rf"${symbol}$ ({unit})",
    )
    show_map(
        axes_row[1],
        reconstructed_values,
        x_offset,
        y_offset,
        shared_range,
        rf"${symbol}$ ({unit})",
    )
    show_map(
        axes_row[2],
        difference,
        x_offset,
        y_offset,
        (difference.min(), difference.max()),
        rf"${symbol}^{{\mathrm{{rec}}}} - {symbol}^{{\mathrm{{ref}}}}$ ({unit})",
    )
    axes_row[0].set_ylabel(rf"${symbol}$ at ${plane}$" + "\n" + r"$y$ (km)")
for axes, column_title in zip(
    axes_grid[0], ["reference", "reconstruction", r"reconstruction $-$ reference"]
):
    axes.set_title(column_title)
for axes in axes_grid[-1]:
    axes.set_xlabel(r"$x$ (km)")
figure.suptitle(
    rf"Top ground layer at $t = {measurement_times[peak_index]:.2f}$ s; "
    r"$|\mathbf E|$, $|\mathbf B|$ at the cell centres; white dots: stations"
)
figure.savefig("results/figures/surface_maps.pdf")

# relative differences reconstruction - reference in the ground at the measurement times
figure, axes = plt.subplots(figsize=(5.5, 4.2), layout="constrained")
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
        marker=".",
        markersize=3,
        label=rf"$e_{{\mathbf {name}}}(t_m)$",
    )
axes.set_xlim(0, measurement_times[-1])
axes.set_xlabel(rf"$t_m = m\,T/{main_reference.measurement_count}$ (s)")
axes.set_ylabel(r"$e_{\mathbf F}(t_m)$")
axes.grid(alpha=0.3)
axes.legend()
axes.set_title(
    r"$e_{\mathbf F}(t_m) \coloneqq "
    r"\dfrac{\|\mathbf F^{\mathrm{rec}}(t_m) - \mathbf F^{\mathrm{ref}}(t_m)\|}"
    r"{\max_{m'}\|\mathbf F^{\mathrm{ref}}(t_{m'})\|}, \qquad "
    r"\|\mathbf F\|^2 \coloneqq \sum_{c \in \{x, y, z\}} \ "
    r"\sum_{\text{nodes of } F_c \text{ in } \overline{\Omega}_g} F_c^2$"
    "\n"
    r"ref: reference run; rec: reconstruction; "
    r"$\overline{\Omega}_g$: physical domain with $z \le 0$"
)
figure.savefig("results/figures/differences_in_time.pdf")

# B at the stations: data (the reference run) and reconstruction, and their difference
station_count = len(station_km)
half_cell_km = cell_km / 2  # B_x, B_y of the Yee grid lie half a cell above the surface
component_headers = (
    rf"$B_x$ (nT) at $z = {half_cell_km:g}$ km, from the boundary data",
    rf"$B_y$ (nT) at $z = {half_cell_km:g}$ km, from the boundary data",
    r"$B_z$ (nT) at $z = 0$, computed",
)


def create_station_figure(title: str) -> tuple[plt.Figure, SubFigure, np.ndarray]:
    """Map of the numbered stations on top, below one row per station and one column per
    component of B, against t."""
    figure = plt.figure(figsize=(10, 2.6 + 1.25 * station_count), layout="constrained")
    map_figure, series_figure = figure.subfigures(
        2, 1, height_ratios=(2.6, 1.25 * station_count)
    )
    map_axes = map_figure.subplots()
    map_axes.plot(
        station_km[:, 0],
        station_km[:, 1],
        "k.",
        markersize=5,
        label="stations on the surface $z = 0$",
    )
    for station_number, (station_x, station_y) in enumerate(station_km, start=1):
        map_axes.annotate(
            f"{station_number}",
            (station_x, station_y),
            xytext=(3, 3),
            textcoords="offset points",
        )
    map_axes.set_xlim(0, domain_reference.domain_x_length / 1e3)
    map_axes.set_ylim(0, domain_reference.domain_y_length / 1e3)
    map_axes.set_aspect("equal")
    map_axes.set_xlabel(r"$x$ (km)")
    map_axes.set_ylabel(r"$y$ (km)")
    axes_grid = series_figure.subplots(station_count, 3, sharex=True)
    for axes, header in zip(axes_grid[0], component_headers):
        axes.set_title(header)
    for station_number, axes_row in enumerate(axes_grid, start=1):
        axes_row[0].set_ylabel(f"station {station_number}")
    for axes in axes_grid.flat:
        axes.set_xlim(0, measurement_times[-1])
        axes.grid(alpha=0.3)
    for axes in axes_grid[-1]:
        axes.set_xlabel(r"$t$ (s)")
    map_figure.suptitle(title)
    return figure, map_figure, axes_grid


data_field = nanotesla_per_tesla * stations["data_field"]  # (times, stations, 3)
reconstructed_field = nanotesla_per_tesla * stations["simulated_field"]

figure, map_figure, axes_grid = create_station_figure(
    r"$\mathbf B$ at the stations: data (reference run) and reconstruction"
)
for station_index, axes_row in enumerate(axes_grid):
    for component_index, axes in enumerate(axes_row):
        axes.plot(
            measurement_times,
            reconstructed_field[:, station_index, component_index],
            color="tab:blue",
            linewidth=1,
            label="reconstruction",
        )
        axes.plot(
            measurement_times,
            data_field[:, station_index, component_index],
            "k.",
            markersize=2.5,
            label=r"data $\overline{\mathbf B}(t_m)$",
        )
map_figure.axes[0].legend(
    handles=map_figure.axes[0].get_lines() + axes_grid[0, 0].get_lines(),
    loc="center left",
    bbox_to_anchor=(1.1, 0.5),
)
figure.savefig("results/figures/stations_magnetic_field.pdf")

figure, map_figure, axes_grid = create_station_figure(
    r"$\mathbf B$ at the stations: reconstruction $-$ data"
)
for station_index, axes_row in enumerate(axes_grid):
    for component_index, axes in enumerate(axes_row):
        axes.axhline(0, color="gray", linewidth=0.5)
        axes.plot(
            measurement_times,
            (reconstructed_field - data_field)[:, station_index, component_index],
            color="tab:blue",
            linewidth=1,
        )
figure.savefig("results/figures/stations_magnetic_field_error.pdf")
print("figures in results/figures/")
