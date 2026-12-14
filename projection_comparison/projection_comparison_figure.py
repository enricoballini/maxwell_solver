import os
import sys

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from compare_projections import (
    center_latitude,
    center_longitude,
    earth_radius,
    half_height,
    half_width,
    stereographic,
    transverse_mercator,
    tuned_scale,
)
from matplotlib.colors import BoundaryNorm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import preprocess

matplotlib.use("Agg")
plt.rcParams.update({"text.usetex": True, "font.family": "serif", "font.size": 9})


def stereographic_length_factor(x_east, y_north, scale):
    return scale * (1 + (x_east**2 + y_north**2) / (2 * earth_radius * scale) ** 2)


def transverse_mercator_length_factor(x_east, y_north, scale):
    return scale * np.cosh(x_east / (earth_radius * scale))


def sinusoidal_largest_length_error(x_east, y_north):
    latitude = 50 + y_north / 110574
    longitude = 15 + (x_east - 1073e3) / (111320 * np.cos(np.radians(latitude)))
    east_x = 111320 * 180 / (np.pi * earth_radius)
    north_x = -111320 * (longitude - 15) * np.sin(np.radians(latitude)) / earth_radius
    north_y = 110574 * 180 / (np.pi * earth_radius)
    frobenius_squared = east_x**2 + north_x**2 + north_y**2
    determinant = east_x * north_y
    root = np.sqrt(frobenius_squared**2 - 4 * determinant**2)
    largest = np.sqrt((frobenius_squared + root) / 2)
    smallest = np.sqrt((frobenius_squared - root) / 2)
    return np.maximum(largest - 1, 1 - smallest)


x_east, y_north = np.meshgrid(
    np.linspace(-half_width, half_width, 251),
    np.linspace(-half_height, half_height, 281),
)
levels = np.linspace(-1.2, 2.4, 11)
norm = BoundaryNorm(levels, plt.cm.viridis.N)
latitudes = np.radians(np.linspace(40, 85, 451))
longitudes = np.radians(np.linspace(-40, 90, 1301))

figure, axes_by_name = plt.subplot_mosaic(
    [
        ["stereographic 0", "stereographic 1"],
        ["transverse Mercator 0", "transverse Mercator 1"],
        ["colorbar", "colorbar"],
        ["sinusoidal", "sinusoidal"],
        ["sinusoidal colorbar", "sinusoidal colorbar"],
    ],
    height_ratios=[1, 1, 0.07, 1, 0.07],
    figsize=(5.4, 9.0),
    layout="constrained",
)
for row, (name, projection, length_factor) in enumerate(
    (
        ("stereographic", stereographic, stereographic_length_factor),
        ("transverse Mercator", transverse_mercator, transverse_mercator_length_factor),
    )
):
    for column, scale in enumerate((1.0, tuned_scale(projection))):
        axes = axes_by_name[f"{name} {column}"]
        error = 100 * (length_factor(x_east, y_north, scale) - 1)
        filled = axes.contourf(
            x_east / 1e3, y_north / 1e3, error, levels=levels, cmap="viridis", norm=norm
        )
        axes.contour(
            x_east / 1e3,
            y_north / 1e3,
            error,
            levels=[0],
            colors="white",
            linewidths=1.2,
        )
        center_x, center_y = projection(center_latitude, center_longitude, scale)
        for parallel in range(50, 85, 5):
            line_x, line_y = projection(
                np.full_like(longitudes, np.radians(parallel)), longitudes, scale
            )
            axes.plot(
                (line_x - center_x) / 1e3,
                (line_y - center_y) / 1e3,
                color="black",
                linewidth=0.4,
            )
        for meridian in range(-30, 90, 10):
            line_x, line_y = projection(
                latitudes, np.full_like(latitudes, np.radians(meridian)), scale
            )
            axes.plot(
                (line_x - center_x) / 1e3,
                (line_y - center_y) / 1e3,
                color="black",
                linewidth=0.4,
            )
        axes.set_xlim(-half_width / 1e3, half_width / 1e3)
        axes.set_ylim(-half_height / 1e3, half_height / 1e3)
        axes.set_aspect("equal")
        axes.set_title(rf"{name}, $k_0 = {scale:.4f}$")
        axes.set_xlabel(r"$x$ (km)")
        axes.set_ylabel(r"$y$ (km)")
figure.colorbar(
    filled,
    cax=axes_by_name["colorbar"],
    orientation="horizontal",
    label=r"$k - 1$ (\%)",
    ticks=levels,
)

axes = axes_by_name["sinusoidal"]
grid_x, grid_y = np.meshgrid(np.linspace(0, 2500e3, 251), np.linspace(0, 2800e3, 281))
sinusoidal_levels = np.arange(0, 55, 5)
filled = axes.contourf(
    grid_x / 1e3,
    grid_y / 1e3,
    100 * sinusoidal_largest_length_error(grid_x, grid_y),
    levels=sinusoidal_levels,
    cmap="viridis",
    norm=BoundaryNorm(sinusoidal_levels, plt.cm.viridis.N, extend="max"),
    extend="max",
)
for parallel in range(50, 85, 5):
    line_x, line_y = preprocess.sinusoidal_projection(
        np.full_like(longitudes, parallel), np.degrees(longitudes)
    ).T
    axes.plot(line_x / 1e3, line_y / 1e3, color="black", linewidth=0.4)
for meridian in range(-30, 90, 10):
    line_x, line_y = preprocess.sinusoidal_projection(
        np.degrees(latitudes), np.full_like(latitudes, meridian)
    ).T
    axes.plot(line_x / 1e3, line_y / 1e3, color="black", linewidth=0.4)
axes.set_xlim(0, 2500)
axes.set_ylim(0, 2800)
axes.set_aspect("equal")
axes.set_title("sinusoidal, as coded")
axes.set_xlabel(r"$x$ (km)")
axes.set_ylabel(r"$y$ (km)")
figure.colorbar(
    filled,
    cax=axes_by_name["sinusoidal colorbar"],
    orientation="horizontal",
    label=r"largest length change (\%)",
    ticks=sinusoidal_levels,
)
figure.savefig("results/figures/projection_comparison.pdf")
