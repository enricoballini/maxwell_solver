import json
import os

import domain
import main
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm
from utils import preprocess
from utils.grid import Grid

matplotlib.use("Agg")
plt.rcParams.update({"text.usetex": True, "font.family": "serif", "font.size": 9})


def plot_map(
    node_values: np.ndarray,
    bin_edges: np.ndarray,
    colorbar_ticks: np.ndarray,
    colorbar_label: str,
    file_name: str,
    grid: Grid,
) -> None:
    """Map over the physical domain of a value per ground node; NaN is drawn white."""
    x_nodes = domain.cell_size / 1e3 * np.arange(grid.domain_shape[0])  # km
    y_nodes = domain.cell_size / 1e3 * np.arange(grid.domain_shape[1])  # km
    section_y = domain.cell_size / 1e3 * (grid.domain_shape[1] // 2)  # km
    colormap = plt.get_cmap("viridis", len(bin_edges) - 1)
    figure, axes = plt.subplots(figsize=(3.2, 3.2), layout="constrained")
    image = axes.pcolormesh(
        x_nodes,
        y_nodes,
        node_values.T,
        cmap=colormap,
        norm=BoundaryNorm(bin_edges, colormap.N),
        shading="nearest",
        rasterized=True,
    )
    axes.axhline(section_y, color="black", linestyle="--", linewidth=0.8)
    axes.set_aspect("equal")
    axes.set_xlabel(r"$x$ (km)")
    axes.set_ylabel(r"$y$ (km)")
    colorbar = figure.colorbar(image, ax=axes, ticks=colorbar_ticks)
    colorbar.ax.set_yticklabels(
        [rf"$10^{{{round(np.log10(tick))}}}$" for tick in colorbar_ticks]
    )
    colorbar.set_label(colorbar_label)
    figure.savefig(f"results/figures/{file_name}")


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    os.makedirs("results/figures", exist_ok=True)

    grid = domain.grid
    ground_conductivity = main.create_ground_conductivity(
        main.conductivity_file,
        grid,
        main.projection_center_latitude,
        main.projection_center_longitude,
        main.projection_scale_factor,
        main.earth_radius,
    )  # (x nodes, y nodes, layers), water in the top layer
    conductivity = main.create_full_grid_conductivity(
        ground_conductivity, main.air_conductivity, grid
    )

    # water thickness on the ground nodes, with the same nearest data point as the conductivity
    with open(main.conductivity_file) as file:
        ground_model = json.load(file)["Model"]
    data_point_positions = preprocess.stereographic_projection(
        np.array(ground_model["Latitude"]),
        np.array(ground_model["Longitude"]),
        main.projection_center_latitude,
        main.projection_center_longitude,
        main.projection_scale_factor,
        main.earth_radius,
    )
    domain_center = grid.cell_size * np.array(grid.domain_shape[:2]) / 2  # m
    nearest_data_point = main.nearest_data_point_indices(
        data_point_positions + domain_center, grid.cell_size, grid.domain_shape[:2]
    )
    water_thickness = np.array(ground_model["WaterThickness"])[nearest_data_point]  # m

    conductivity_bin_edges = 10 ** np.arange(-5, 1.5, 0.5)  # S/m
    conductivity_ticks = 10.0 ** np.arange(-5, 2)
    plot_map(
        np.where(water_thickness > 0, water_thickness, np.nan),
        10 ** np.arange(0, 4.5, 0.5),
        10.0 ** np.arange(0, 5),
        r"$h_w$ (m)",
        "ground_water_thickness.pdf",
        grid,
    )
    plot_map(
        ground_conductivity[:, :, -1],
        conductivity_bin_edges,
        conductivity_ticks,
        r"$\sigma$ (S/m)",
        "ground_top_layer.pdf",
        grid,
    )

    # vertical section through the projection center: z edges on the whole grid along x
    ground_layer_count = ground_conductivity.shape[2]
    ground_surface_z_index = grid.domain_start[2] + ground_layer_count  # k_g
    shown_air_layer_count = 4
    section_j = grid.domain_start[1] + grid.domain_shape[1] // 2
    section = conductivity[2, :, section_j, : ground_surface_z_index + shown_air_layer_count]
    cell_size_km = domain.cell_size / 1e3
    x_cell_edges = cell_size_km * (np.arange(grid.shape[0] + 1) - grid.domain_start[0])
    z_cell_edges = cell_size_km * (np.arange(section.shape[1] + 1) - ground_surface_z_index)
    domain_x_end = cell_size_km * (grid.domain_shape[0] - 1)
    domain_z_start = -cell_size_km * ground_layer_count

    colormap = plt.get_cmap("viridis", len(conductivity_bin_edges) - 1)
    figure, axes = plt.subplots(figsize=(6.4, 2.3), layout="constrained")
    image = axes.pcolormesh(
        x_cell_edges,
        z_cell_edges,
        np.where(section > 0, section, np.nan).T,
        cmap=colormap,
        norm=BoundaryNorm(conductivity_bin_edges, colormap.N),
        rasterized=True,
    )
    for x_boundary in (0, domain_x_end):
        axes.axvline(x_boundary, color="white", linestyle="--", linewidth=0.8)
    axes.axhline(domain_z_start, color="white", linestyle="--", linewidth=0.8)
    axes.axhline(0, color="black", linewidth=0.8)
    axes.text(domain_x_end / 2, -110, r"PML", color="white", ha="center", va="center")
    axes.text(domain_x_end / 2, -30, r"$\Omega$", color="white", ha="center", va="center")
    axes.text(domain_x_end / 2, 20, r"air, $\sigma = 0$", ha="center", va="center")
    axes.set_xlabel(r"$x$ (km)")
    axes.set_ylabel(r"$z$ (km)")
    axes.set_yticks([-160, -110, -60, 0, 40])
    colorbar = figure.colorbar(image, ax=axes, ticks=conductivity_ticks)
    colorbar.ax.set_yticklabels(
        [rf"$10^{{{round(np.log10(tick))}}}$" for tick in conductivity_ticks]
    )
    colorbar.set_label(r"$\sigma$ (S/m)")
    figure.savefig("results/figures/ground_section.pdf")
