import sys
import os
from pdb import set_trace as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import grid

cell_size = 0.01
domain_xyz_lengths = (1.0, 1.0, 1.0)

pml_size = 10

grid = grid.Grid(
    cell_size=cell_size,
    domain_xyz_lengths=domain_xyz_lengths,
    boundary_condition_x_low="pml",
    boundary_condition_x_high="pml",
    boundary_condition_y_low="pml",
    boundary_condition_y_high="pml",
    boundary_condition_z_low="pml",
    boundary_condition_z_high="pml",
    pml_layer_count=pml_size,
)
