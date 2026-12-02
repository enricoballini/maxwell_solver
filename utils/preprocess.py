import math
import warnings

import numpy as np
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import Delaunay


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


def check_domain_lengths(domain_lengths, cell_size):
    """Stops unless every domain length (m) along x, y, z is a whole number of cells."""
    for axis, domain_length in zip("xyz", domain_lengths):
        cell_count = domain_length / cell_size
        if not math.isclose(cell_count, round(cell_count), rel_tol=1e-12):
            raise ValueError(
                f"domain_{axis}_length = {domain_length} m is not a multiple of "
                f"cell_size = {cell_size} m"
            )


def check_alpha_max(alpha_max):
    """Warns if alpha_max lies outside [1e-16, 1e-1]."""
    if not 1e-16 <= alpha_max <= 1e-1:
        warnings.warn(f"alpha_max = {alpha_max} is outside [1e-16, 1e-1]", stacklevel=2)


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
