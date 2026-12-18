"""Grid of case 22: the ground alone, PMC top face with the magnetometer data, PML on the other faces."""

import os
import sys
from pdb import set_trace as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.grid import Grid

# the whole Fennoscandia of case_1 and case_3
cell_size = 10_000  # m
domain_x_length = 2_300_000  # m, between the boundary layers
domain_y_length = 2_600_000  # m
domain_z_length = 70_000  # m, the six ground layers and the surface plane
pml_size = 10  # node layers outside the domain on every PML face, along its normal

ground_grid = Grid(
    cell_size=cell_size,
    domain_xyz_lengths=(domain_x_length, domain_y_length, domain_z_length),
    boundary_condition_x_low="pml",
    boundary_condition_x_high="pml",
    boundary_condition_y_low="pml",
    boundary_condition_y_high="pml",
    boundary_condition_z_low="pml",
    boundary_condition_z_high="pmc",
    pml_layer_count=pml_size,
)
