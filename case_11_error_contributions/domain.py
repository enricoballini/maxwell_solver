"""Grid of case 11: the box between the PML layers, for every space refinement."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# grid of refinement 1; refinement m divides cell_size by m and keeps the faces in place
cell_size = 2_000  # m # same cell size in each direction x,y,z

# domain between the PML layers of refinement 1
domain_x_length = 100_000  # m
domain_y_length = 100_000  # m
domain_z_length = 100_000  # m

pml_layer_count = 10  # node layers on every side, at every refinement
pml_width = (pml_layer_count - 1) * cell_size  # m, at refinement 1


def node_index(position, space_refinement):
    return round(position * space_refinement / cell_size)


def grid_shape(space_refinement):
    return tuple(
        node_index(domain_length + 2 * pml_width, space_refinement) + 1
        for domain_length in (domain_x_length, domain_y_length, domain_z_length)
    )
