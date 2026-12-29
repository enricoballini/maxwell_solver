import os
from pdb import set_trace as st

import domain
import main
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import BoundaryNorm
from utils import interpolation, station_figures

# Plots of the three components of B at the stations: the data (with the ramp before t_0) and the
# simulation, and their difference. Then maps of B on the ground at every saved time, as in
# case_21_magnetometers_bc/check_interpolation.py. Reads the B_<step>.npy files of main.py in results/.

nanotesla = 1 / main.tesla_per_nanotesla
meters_per_kilometer = 1e3

component_names = ("B_x", "B_y", "B_z")
component_offsets = ((0, 0.5), (0.5, 0), (0.5, 0.5))  # position in the cell, in cells along x, y
color_bin_count = 10
map_figure_file = "results/figures/magnetic_field_on_ground.pdf"


def compute_data_at_samples(
    data_times: np.ndarray, station_field: np.ndarray, sample_times: np.ndarray
) -> np.ndarray:
    """The data B (nT) at the sample times: piecewise linear in time and the ramp before t_0, as
    the boundary data of the simulation, shape (samples, stations, 3)."""
    return nanotesla * np.array(
        [
            interpolation.interpolate_in_time(
                data_times, station_field, sample_time, main.t_minus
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


def interpolate_data_on_ground(
    station_data: np.ndarray, station_positions: np.ndarray
) -> np.ndarray:
    """B (T) on the whole plane of the ground from the values at the stations at one time, shape
    (stations, 3), interpolated in space as in main.py, shape (3, nodes along x, nodes along y).

    B_x, B_y: the boundary data of the simulation. B_z: the same interpolation, for comparison
    only, the simulation does not use it.
    """
    node_shape = domain.ground_grid.shape[:2]
    parameters = main.space_interpolation_parameters[main.space_interpolation_method]
    field = np.empty((3, *node_shape))
    field[:2] = (
        main.vacuum_permeability
        * interpolation.create_boundary_fields(
            station_data[None],
            station_positions,
            node_shape,
            domain.cell_size,
            main.space_interpolation_method,
            parameters,
            main.vacuum_permeability,
        )[0]
    )
    cell_centres = domain.cell_size * (
        np.stack(np.indices(node_shape), axis=-1).reshape(-1, 2) + 0.5
    )
    field[2] = interpolation.space_interpolation_methods[
        main.space_interpolation_method
    ](
        cell_centres, station_positions, station_data[None, :, 2], **parameters
    ).reshape(node_shape)
    return field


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
    cell_km = domain.cell_size / meters_per_kilometer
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
    axes.figure.colorbar(
        image, ax=axes, label=colorbar_label, ticks=norm.boundaries[::2], format="%.4g"
    )
    return norm, color_map


def plot_ground_maps(
    time: float,
    simulated_field: np.ndarray,
    station_data: np.ndarray,
    station_positions: np.ndarray,
) -> tuple[plt.Figure, plt.Figure]:
    """Maps of B on the ground at one time: a figure with the data and the simulation, the dots
    being the stations with the measured value as color, and one with simulation - data.

    simulated_field: B (T), (3, *grid.shape); station_data: B (T), (stations, 3).
    """
    grid = domain.ground_grid
    physical = grid.domain_nodes[:2]
    station_km = (
        station_positions - domain.cell_size * np.array(grid.domain_start[:2])
    ) / meters_per_kilometer  # from the first node of the physical domain
    data_field = interpolate_data_on_ground(station_data, station_positions)
    time_label = rf"$t = {time:.0f}$ s"

    field_figure, field_axes = plt.subplots(
        3, 2, figsize=(6.5, 7.2), sharex=True, sharey=True, layout="constrained"
    )
    field_figure.suptitle(
        rf"B on the ground at {time_label}; dots: stations, measured value"
        "\n"
        r"($B_z$ is not a boundary datum)"
    )
    difference_figure, difference_axes = plt.subplots(
        3, 1, figsize=(4, 7.2), sharex=True, sharey=True, layout="constrained"
    )
    percent = r"\%" if plt.rcParams["text.usetex"] else "%"
    difference_figure.suptitle(
        rf"simulation $-$ data at {time_label}"
        "\n"
        r"error: $\|$difference$\|_2$ / $\|$data$\|_2$"
    )
    for component, name in enumerate(component_names):
        data_values = nanotesla * data_field[component][physical]
        simulated_values = nanotesla * (
            simulated_field[component, :, :, main.ground_surface_z_index][physical]
        )
        shared_range = (
            min(data_values.min(), simulated_values.min()),
            max(data_values.max(), simulated_values.max()),
        )  # the same colors for the data and the simulation
        for axes, values in zip(field_axes[component], (data_values, simulated_values)):
            norm, color_map = show_map(
                axes, values, component_offsets[component], shared_range, rf"${name}$ (nT)"
            )
            axes.scatter(
                *station_km.T, c=nanotesla * station_data[:, component], norm=norm,
                cmap=color_map, s=18, edgecolors="white", linewidths=0.6,
            )  # fmt: skip

        difference = simulated_values - data_values
        largest_difference = np.abs(difference).max()
        error = np.linalg.norm(difference) / np.linalg.norm(data_values)
        axes = difference_axes[component]
        show_map(
            axes,
            difference,
            component_offsets[component],
            (-largest_difference, largest_difference),
            rf"${name}$ difference (nT)",
            "RdBu_r",
        )
        axes.plot(*station_km.T, "k.", markersize=4)
        axes.set_title(f"error {100 * error:.0f}{percent}")

        field_axes[component, 0].set_ylabel(rf"${name}$" + "\n" + r"$y$ (km)")
        difference_axes[component].set_ylabel(rf"${name}$" + "\n" + r"$y$ (km)")
    for axes, title in zip(field_axes[0], ("data", "simulation")):
        axes.set_title(title)
    for axes in (*field_axes[-1], difference_axes[-1]):
        axes.set_xlabel(r"$x$ (km)")
    return field_figure, difference_figure


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    os.makedirs("results/figures", exist_ok=True)
    plt.rcParams.update({"text.usetex": True, "font.family": "serif"})

    station_codes, station_positions, data_times, station_field = main.read_station_data()
    sample_steps = np.arange(
        main.steps_between_output_saves,
        main.step_count + 1,
        main.steps_between_output_saves,
    )
    sample_times = sample_steps * main.time_step  # s, from t_0 = 0
    data = compute_data_at_samples(data_times, station_field, sample_times)
    simulated = sample_simulated_field(station_positions, sample_steps)

    window_rms = {
        name: station_figures.compute_window_rms(values, sample_times, 0)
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
            sample_times,
            data,
            simulated,
            station_codes,
            plot_difference,
            0,
            r"$t - t_0$ (s)",
        ).savefig(os.path.join("results/figures", file_name))

    plt.close("all")
    with PdfPages(map_figure_file) as pdf, plt.rc_context({"font.size": 8}):
        for step, time in zip(sample_steps, sample_times):
            station_data = interpolation.interpolate_in_time(
                data_times, station_field, time, main.t_minus
            )
            for figure in plot_ground_maps(
                time,
                np.load(f"results/B_{step:06d}.npy"),
                station_data,
                station_positions,
            ):
                pdf.savefig(figure)
                plt.close(figure)
    print(f"written {map_figure_file}")
