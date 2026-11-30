import numpy as np
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import Delaunay


def interpolate_source_current_on_dual_grid(points, current_density, cell_size, grid_shape):
    """J_x at (x_{i+1/2}, y_j, z_k) and cyclically, 0 outside the convex hull of the points.

    points (m, from the grid node (0, 0, 0)): (number of points, 3); current_density (A/m^2):
    (number of points, 3, ...). Returns [J_x, J_y, J_z], each of shape (*grid_shape, ...).
    """
    triangulation = Delaunay(points)
    node_indices = np.moveaxis(np.indices(grid_shape), 0, -1)
    return [
        LinearNDInterpolator(triangulation, current_density[:, component], fill_value=0)(
            cell_size * (node_indices + half_cell_along_component)
        )
        for component, half_cell_along_component in enumerate(0.5 * np.eye(3))
    ]
