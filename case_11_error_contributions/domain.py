"""Grid of case 11: the box between the PML layers, for every space refinement."""

import os
import sys
from pdb import set_trace as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.grid import Grid

# grid of refinement 1; refinement m divides cell_size by m and keeps the faces in place
cell_size = 2_000  # m # same cell size in each direction x,y,z

# domain between the PML layers of refinement 1
domain_x_length = 100_000  # m
domain_y_length = 100_000  # m
domain_z_length = 100_000  # m

pml_layer_count = 10  # node layers on every side, at every refinement
pml_width = (pml_layer_count - 1) * cell_size  # m, at refinement 1


def node_index(position: float, space_refinement: int) -> int:
    return round(position * space_refinement / cell_size)


def grid_shape(space_refinement: int) -> tuple[int, int, int]:
    return tuple(
        node_index(domain_length + 2 * pml_width, space_refinement) + 1
        for domain_length in (domain_x_length, domain_y_length, domain_z_length)
    )


def create_grid(space_refinement: int) -> Grid:
    refined_cell_size = cell_size / space_refinement
    return Grid(
        cell_size=refined_cell_size,
        domain_xyz_lengths=tuple(
            (node_count - 2 * pml_layer_count) * refined_cell_size
            for node_count in grid_shape(space_refinement)
        ),
        boundary_condition_x_low="pml",
        boundary_condition_x_high="pml",
        boundary_condition_y_low="pml",
        boundary_condition_y_high="pml",
        boundary_condition_z_low="pml",
        boundary_condition_z_high="pml",
        pml_layer_count=pml_layer_count,
    )
