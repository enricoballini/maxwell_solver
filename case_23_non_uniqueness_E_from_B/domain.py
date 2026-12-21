"""Grid of case 23: the box between the PML layers."""

import os
import sys
from pdb import set_trace as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.grid import Grid

cell_size = 2_000  # m # same cell size in each direction x,y,z

# domain between the PML layers
domain_x_length = 100_000  # m
domain_y_length = 100_000  # m
domain_z_length = 100_000  # m

pml_layer_count = 10  # node layers on every side
pml_width = (pml_layer_count - 1) * cell_size  # m


def node_index(position: float) -> int:
    return round(position / cell_size)


grid_shape = tuple(
    node_index(domain_length + 2 * pml_width) + 1
    for domain_length in (domain_x_length, domain_y_length, domain_z_length)
)

grid = Grid(
    cell_size=cell_size,
    domain_xyz_lengths=tuple(
        (node_count - 2 * pml_layer_count) * cell_size for node_count in grid_shape
    ),
    boundary_condition_x_low="pml",
    boundary_condition_x_high="pml",
    boundary_condition_y_low="pml",
    boundary_condition_y_high="pml",
    boundary_condition_z_low="pml",
    boundary_condition_z_high="pml",
    pml_layer_count=pml_layer_count,
)
