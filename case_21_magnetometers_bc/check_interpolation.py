# ruff: noqa: I001
"""Graphical check of the interpolation of B on the ground, without the reconstruction run.

The steps are those of reconstruction/main_reconstruction.py: B of the reference is sampled at the
stations, then interpolated from the stations to the ground with every method of utils/interpolation.py
(Shepard, RBF, linear), with the parameters of space_interpolation_parameters in main_reconstruction.py.
The reference B and the interpolated ones are compared at the same points of the grid, at one
measurement time: page 1 of the figure shows the fields, page 2 the differences. It needs
results/reference/.
"""

import os
import shutil
import sys
from pdb import set_trace as st

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import BoundaryNorm

case_folder = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(case_folder, "reconstruction"))
import domain_reconstruction  # noqa: E402
import main_reconstruction  # noqa: E402
from utils import interpolation, results  # noqa: E402

measurement_number = 50  # m of t_m = m T / measurement_count, the time plotted; 50 is the peak, T/2
figure_file = "results/figures/interpolation_on_ground.pdf"

component_names = ("B_x", "B_y", "B_z")
component_offsets = ((0, 0.5), (0.5, 0), (0.5, 0.5))  # position in the cell, in cells along x, y
nanotesla_per_tesla = 1e9
meters_per_kilometer = 1e3
color_bin_count = 10


def show_map(
    axes: plt.Axes,
    values: np.ndarray,
    offsets: tuple[float, float],
    value_range: tuple[float, float],
    colorbar_label: str,
    color_map: str = "viridis",
) -> tuple[BoundaryNorm, str]:
    """Values on the nodes (i, j) + offsets of the physical domain, in cells. Returns the color
    scale and map, so other artists can share them."""
    cell_km = domain_reconstruction.cell_size / meters_per_kilometer
    norm = BoundaryNorm(np.linspace(*value_range, color_bin_count + 1), 256)
    x_count, y_count = values.shape
    x_offset, y_offset = offsets
    image = axes.imshow(
        values.T,
        origin="lower",
        extent=(
            cell_km * (x_offset - 0.5),
            cell_km * (x_count - 0.5 + x_offset),
            cell_km * (y_offset - 0.5),
            cell_km * (y_count - 0.5 + y_offset),
        ),
        cmap=color_map,
        norm=norm,
    )
    axes.figure.colorbar(image, ax=axes, label=colorbar_label, ticks=norm.boundaries[::2])
    return norm, color_map


if __name__ == "__main__":
    os.chdir(case_folder)
    os.makedirs("results/figures", exist_ok=True)

    grid = domain_reconstruction.ground_grid
    cell_size = domain_reconstruction.cell_size
    ground_surface_z_index = (
        grid.domain_start[2]
        + main_reconstruction.create_ground_conductivity(
            os.path.join("reconstruction", main_reconstruction.conductivity_file),
            grid,
            main_reconstruction.projection_center_latitude,
            main_reconstruction.projection_center_longitude,
            main_reconstruction.projection_scale_factor,
            main_reconstruction.earth_radius,
        ).shape[2]
    )  # k_g
    station_positions = cell_size * (
        main_reconstruction.choose_station_nodes(
            main_reconstruction.station_count, main_reconstruction.station_seed, grid
        )
        + 0.5
    )  # m from the node (0, 0)

    reference_field = results.load_field_series("results/reference", "B")[
        measurement_number - 1
    ]  # T, (3, *grid.shape)
    data = interpolation.sample_stations(
        reference_field, station_positions, ground_surface_z_index, cell_size
    ).astype(float)[None]  # T, shape (1 time, stations, 3)

    # B_x, B_y: the boundary data of the reconstruction. B_z: the same interpolation, for
    # comparison only, the reconstruction does not use it
    cell_centres = cell_size * (
        np.stack(np.indices(grid.shape[:2]), axis=-1).reshape(-1, 2) + 0.5
    )
    interpolated_fields = {}  # T, (3, nodes along x, nodes along y) per method
    for method, parameters in main_reconstruction.space_interpolation_parameters.items():
        field = np.empty((3, *grid.shape[:2]))
        field[:2] = (
            main_reconstruction.vacuum_permeability
            * interpolation.create_boundary_fields(
                data,
                station_positions,
                grid.shape[:2],
                cell_size,
                method,
                parameters,
                main_reconstruction.vacuum_permeability,
            )[0]
        )
        field[2] = interpolation.space_interpolation_methods[method](
            cell_centres, station_positions, data[:, :, 2], **parameters
        ).reshape(grid.shape[:2])
        interpolated_fields[method] = field

    plt.rcParams.update(
        {
            "text.usetex": shutil.which("latex") is not None,
            "font.family": "serif",
            "font.size": 8,
        }
    )
    physical = grid.domain_nodes[:2]
    station_km = (
        station_positions - cell_size * np.array(grid.domain_start[:2])
    ) / meters_per_kilometer  # from the first node of the physical domain
    method_titles = {"shepard": "Shepard", "rbf": "Gaussian RBF", "linear": "linear"}
    methods = list(interpolated_fields)
    time_label = rf"$t = {main_reconstruction.measurement_times[measurement_number - 1]:.2f}$ s"

    def create_page(column_count: int, title: str):
        figure, axes_grid = plt.subplots(
            3, column_count, figsize=(3 * column_count, 7.2), sharex=True, sharey=True,
            layout="constrained",
        )  # fmt: skip
        figure.suptitle(title)
        for name, axes_row in zip(component_names, axes_grid):
            axes_row[0].set_ylabel(rf"${name}$" + "\n" + r"$y$ (km)")
        for axes in axes_grid[-1]:
            axes.set_xlabel(r"$x$ (km)")
        return figure, axes_grid

    field_figure, field_axes = create_page(
        1 + len(methods),
        rf"B on the ground at {time_label}; dots: stations, with the sampled value as color "
        "($B_z$ is not a boundary datum)",
    )
    difference_figure, difference_axes = create_page(
        len(methods),
        rf"interpolated $-$ reference at {time_label}; "
        r"error: $\|$difference$\|_2$ / $\|$reference$\|_2$ on the physical domain",
    )
    print(f"relative error (2-norm, physical domain) at t_{measurement_number}:")
    errors = {method: [] for method in methods}
    for component, name in enumerate(component_names):
        reference_values = nanotesla_per_tesla * (
            reference_field[component, :, :, ground_surface_z_index][physical]
        )
        values_per_method = [
            nanotesla_per_tesla * interpolated_fields[method][component][physical]
            for method in methods
        ]
        sampled_values = nanotesla_per_tesla * data[0, :, component]
        all_values = [reference_values, *values_per_method]
        shared_range = (
            min(values.min() for values in all_values),
            max(values.max() for values in all_values),
        )  # the same colors for the reference and every method
        for axes, values in zip(field_axes[component], all_values):
            norm, color_map = show_map(
                axes, values, component_offsets[component], shared_range, rf"${name}$ (nT)"
            )
            axes.scatter(
                *station_km.T, c=sampled_values, norm=norm, cmap=color_map, s=18,
                edgecolors="white", linewidths=0.6,
            )  # fmt: skip
        largest_difference = max(
            np.abs(values - reference_values).max() for values in values_per_method
        )  # the same colors for every method
        for axes, method, values in zip(
            difference_axes[component], methods, values_per_method
        ):
            difference = values - reference_values
            error = np.linalg.norm(difference) / np.linalg.norm(reference_values)
            errors[method].append(error)
            show_map(
                axes,
                difference,
                component_offsets[component],
                (-largest_difference, largest_difference),
                rf"${name}$ difference (nT)",
                "RdBu_r",
            )
            axes.plot(*station_km.T, "k.", markersize=4)
            error_label = f"error {100 * error:.0f}" + (r"\%" if plt.rcParams["text.usetex"] else "%")
            axes.set_title(
                error_label if component else f"{method_titles[method]}\n{error_label}"
            )
    for axes, title in zip(
        field_axes[0], ["reference", *(method_titles[method] for method in methods)]
    ):
        axes.set_title(title)

    for method, method_errors in errors.items():
        print(
            f"  {method:8s}"
            + "".join(f"  {name} {100 * error:3.0f}%" for name, error in zip(component_names, method_errors))
        )
    with PdfPages(figure_file) as pdf:
        pdf.savefig(field_figure)
        pdf.savefig(difference_figure)
    print(f"written {figure_file}")
