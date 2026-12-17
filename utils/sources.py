"""add_sources_hook factories for src.solver.create_simulation."""

import numpy as np
from src import fdtd


def make_box_current_hook(current_axis, box_indices, current_series, cell_size):
    """add_sources_hook: J^{n+1/2} = current_series[n] / cell_size^2 on a box of nodes.

    box_indices = [i0, i1, j0, j1, k0, k1]: first and last node of the box along x, y, z.
    J (A/m^2) points along current_axis; current_series (A): the current through one cell
    face at t_{n+1/2}.
    """
    first_node = box_indices[::2]
    box_shape = np.subtract(box_indices[1::2], first_node) + 1

    def add_sources_hook(gpu_solver_pointer, step):
        fdtd.add_current_density(
            gpu_solver_pointer,
            current_axis,
            first_node,
            np.full(box_shape, current_series[step] / cell_size**2),  # J^{n+1/2}
        )

    return add_sources_hook
