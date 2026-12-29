import math
import warnings
from datetime import datetime, timedelta

import numpy as np
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import Delaunay, cKDTree


def interpolate_source_current_on_dual_grid(
    points, current_density, cell_size, grid_shape
):
    """J_x at (x_{i+1/2}, y_j, z_k) and cyclically, 0 outside the convex hull of the points.

    points (m, from the grid node (0, 0, 0)): (number of points, 3); current_density (A/m^2):
    (number of points, 3, ...). Returns [J_x, J_y, J_z], each of shape (*grid_shape, ...).
    """
    triangulation = Delaunay(points)
    node_indices = np.moveaxis(np.indices(grid_shape), 0, -1)
    return [
        LinearNDInterpolator(
            triangulation, current_density[:, component], fill_value=0
        )(cell_size * (node_indices + half_cell_along_component))
        for component, half_cell_along_component in enumerate(0.5 * np.eye(3))
    ]


def nearest_data_point_indices(data_points, cell_size, node_shape):
    """Index of the data point nearest to each grid node, shape node_shape.

    data_points: positions (m) of the data points, shape (count, 2), from the node (0, 0).
    node_shape: nodes along x and y. Nodes lie at cell_size times their index.

    Copied from J. Vaverka's script, k-d tree instead of its loop:
    /home/space2/Vaverka/Heritage/Complet_notes_and_codes/codes/gprMax/Conductivity/conductivity_10km_Final.m
    """
    grid_nodes = cell_size * np.moveaxis(np.indices(node_shape), 0, -1)
    return cKDTree(data_points).query(grid_nodes)[1]


def check_domain_lengths(domain_lengths, cell_size):
    """Stops unless every domain length (m) along x, y, z is a whole number of cells."""
    for axis, domain_length in zip("xyz", domain_lengths):
        cell_count = domain_length / cell_size
        if not math.isclose(cell_count, round(cell_count), rel_tol=1e-12):
            raise ValueError(
                f"domain_{axis}_length = {domain_length} m is not a multiple of "
                f"cell_size = {cell_size} m"
            )


def check_pml_alpha_max(pml_alpha_max):
    """Warns if pml_alpha_max lies outside [1e-16, 1e-1]."""
    if not 1e-16 <= pml_alpha_max <= 1e-1:
        warnings.warn(f"pml_alpha_max = {pml_alpha_max} is outside [1e-16, 1e-1]", stacklevel=2)


def check_window_on_data(
    sample_seconds: np.ndarray, window_start: datetime, window_duration: float
) -> None:
    """Raise if the data have no sample at the start or at the end of the time window.

    sample_seconds: time of every data sample, s after window_start.
    """
    for name, seconds in (("start", 0), ("end", window_duration)):
        if np.any(sample_seconds == seconds):
            continue
        window_time = window_start + timedelta(seconds=seconds)
        nearest = window_start + timedelta(
            seconds=float(sample_seconds[np.abs(sample_seconds - seconds).argmin()])
        )
        raise ValueError(
            f"the time window must start and end on a data sample, but its {name}, "
            f"{window_time}, is not one (nearest sample: {nearest}). "
            "Change storm_start_time or window_duration."
        )


def check_time_step(
    time_step,
    cell_size,
    relative_permittivity,
    vacuum_permeability,
    vacuum_permittivity,
):
    """Stops unless time_step (s) is below the CFL limit cell_size sqrt(mu_0 eps_0 eps_min / 3).

    eps_min is the smallest value of relative_permittivity (one number or array per axis);
    mu_0 = vacuum_permeability (H/m), eps_0 = vacuum_permittivity (F/m).
    """
    time_step_limit = cell_size * math.sqrt(
        vacuum_permeability
        * vacuum_permittivity
        * min(np.min(axis_values) for axis_values in relative_permittivity)
        / 3
    )
    if time_step >= time_step_limit:
        raise ValueError(
            f"time_step = {time_step} s is not below the stability limit "
            f"{time_step_limit} s"
        )


def sinusoidal_projection(latitude, longitude):
    """Copied from J. Vaverka's script, in m instead of km:
    /home/space2/Vaverka/Heritage/Complet_notes_and_codes/codes/gprMax/Conductivity/conductivity_10km_Final.m
    """
    x_east = 111320 * (longitude - 15) * np.cos(np.radians(latitude)) + 1073e3
    y_north = 110574 * (latitude - 50)
    return np.column_stack([x_east, y_north])


def stereographic_projection(
    latitude, longitude, center_latitude, center_longitude, scale_factor, earth_radius
):
    """(x_east, y_north) (m) of points on a sphere, the center point at (0, 0).

    Angles in degrees, earth_radius in m. scale_factor is the length factor at the center.
    Returns shape (*np.shape(latitude), 2).
    """
    latitude = np.radians(latitude)
    center_latitude = np.radians(center_latitude)
    longitude_difference = np.radians(longitude - center_longitude)
    length_factor = (
        2
        * scale_factor
        / (
            1
            + np.sin(center_latitude) * np.sin(latitude)
            + np.cos(center_latitude) * np.cos(latitude) * np.cos(longitude_difference)
        )
    )
    return np.stack(
        [
            earth_radius
            * length_factor
            * np.cos(latitude)
            * np.sin(longitude_difference),
            earth_radius
            * length_factor
            * (
                np.cos(center_latitude) * np.sin(latitude)
                - np.sin(center_latitude)
                * np.cos(latitude)
                * np.cos(longitude_difference)
            ),
        ],
        axis=-1,
    )


def transverse_mercator_projection(
    latitude, longitude, center_latitude, center_longitude, scale_factor, earth_radius
):
    """(x_east, y_north) (m) of points on a sphere, the center point at (0, 0).

    Angles in degrees, earth_radius in m. scale_factor is the length factor on the meridian
    center_longitude. Returns shape (*np.shape(latitude), 2).
    """
    latitude = np.radians(latitude)
    longitude_difference = np.radians(longitude - center_longitude)
    return (
        earth_radius
        * scale_factor
        * np.stack(
            [
                np.arctanh(np.cos(latitude) * np.sin(longitude_difference)),
                np.arctan2(np.tan(latitude), np.cos(longitude_difference))
                - np.radians(center_latitude),
            ],
            axis=-1,
        )
    )
