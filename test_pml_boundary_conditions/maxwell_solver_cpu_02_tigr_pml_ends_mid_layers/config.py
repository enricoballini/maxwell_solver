import math
from pdb import set_trace as st

import numpy as np


def source_edges(nodes_along_x, layer_cells):
    return slice(layer_cells // 2, nodes_along_x - layer_cells // 2 - 1)


speed_of_light = 299792458.0
vacuum_permeability = 4e-7 * np.pi
vacuum_permittivity = 1 / (speed_of_light**2 * vacuum_permeability)
layer_cells = 10  # PML cells next to each face
pml_frequency_shift_maximum = 0.08  # S/m

cell_size = 10e3
time_step = 0.99 * cell_size / (math.sqrt(3) * speed_of_light)
time_steps = 300  # original: 300000
nodes_x, nodes_y, nodes_z = (
    30 + 2 * layer_cells,
    30 + 2 * layer_cells,
    30 + 2 * layer_cells,
)  # original: 230, 260, 30
ground_surface_z_index = 16
line_y_index = nodes_y // 2 - 1
line_z_index = 26
line = np.s_[0, source_edges(nodes_x, layer_cells), line_y_index, line_z_index]

run_fraction = time_steps / 300000
peak_time, pulse_width = 5 * run_fraction, 10 / 4 / 2.355 * run_fraction
line_current = 100e3 * np.exp(  # at t_{n+1/2}
    -(((np.arange(time_steps) + 0.5) * time_step - peak_time) ** 2) / (2 * pulse_width**2)
)

ground_conductivity = 0.01586
conductivity_for_Ex_Ey = np.zeros((nodes_x, nodes_y, nodes_z))
conductivity_for_Ex_Ey[:, :, :ground_surface_z_index] = ground_conductivity
conductivity_for_Ex_Ey[:, :, ground_surface_z_index] = ground_conductivity / 2
conductivity_for_Ez = conductivity_for_Ex_Ey.copy()
conductivity_for_Ez[:, :, ground_surface_z_index] = 0
