"""add_sources_hook factories for src.time_stepping.run_simulation."""

import numpy as np
from src import fdtd


def do_nothing_hook(simulation, step):
    """add_sources_hook of a run without sources."""


def make_current_source_hook(source_current, grid, time_step):
    """add_sources_hook of a current density given as a function of space and time.

    source_current(x, y, z, time) returns J (A/m^2) as an array (3, *shape of x): its
    components along x, y, z at the points x, y, z (m, from the grid node (0, 0, 0)).
    The hook adds J^{n+1/2} = J(t = (n + 1/2) time_step) on the nodes of each component.
    """
    node_indices = [np.arange(node_count) for node_count in grid.shape]
    half_cell_shifts = 0.5 * np.eye(3)  # J_x lives half a cell from the node along x, ...
    positions_per_component = [
        np.meshgrid(
            *[
                grid.cell_size * (indices + shift)
                for indices, shift in zip(node_indices, component_shifts)
            ],
            indexing="ij",
        )
        for component_shifts in half_cell_shifts
    ]

    def add_sources_hook(simulation, step):
        for component, positions in enumerate(positions_per_component):
            current_density = source_current(*positions, (step + 0.5) * time_step)[
                component
            ]  # J^{n+1/2}
            if current_density.any():
                fdtd.add_current_density(
                    simulation, "xyz"[component], (0, 0, 0), current_density
                )

    return add_sources_hook


def make_box_current_hook(current_axis, box_indices, current_series, cell_size):
    """add_sources_hook: J^{n+1/2} = current_series[n] / cell_size^2 on a box of nodes.

    box_indices = [i0, i1, j0, j1, k0, k1]: first and last node of the box along x, y, z.
    J (A/m^2) points along current_axis; current_series (A): the current through one cell
    face at t_{n+1/2}.
    """
    first_node = box_indices[::2]
    box_shape = np.subtract(box_indices[1::2], first_node) + 1

    def add_sources_hook(simulation, step):
        fdtd.add_current_density(
            simulation,
            current_axis,
            first_node,
            np.full(box_shape, current_series[step] / cell_size**2),  # J^{n+1/2}
        )

    return add_sources_hook
