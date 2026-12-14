import math
from pdb import set_trace as st

import numpy as np

speed_of_light = 299792458.0
vacuum_permeability = 4e-7 * np.pi
vacuum_permittivity = 1 / (speed_of_light**2 * vacuum_permeability)
pml_number_cells = 10
pml_frequency_shift_maximum = 1e-8  # original: 0.08

cell_size = 10e3
time_step = 0.99 * cell_size / (math.sqrt(3) * speed_of_light)
