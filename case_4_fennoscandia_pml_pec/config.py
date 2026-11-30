import math

speed_of_light = 299792458  # m/s

# grid
cell_size = 10_000  # m
domain_shape = (230, 260, 30)  # cells without the PML
time_step = 0.99 * cell_size / (math.sqrt(3) * speed_of_light)  # s
step_count = 300_000

# PML
pml_size = 10  # cells on every side
alpha_max = 1e-8
grid_shape = tuple(cells + 2 * pml_size for cells in domain_shape)

# line current
current_peak = 100e3  # A
current_peak_time = 5  # s
current_fwhm = 10  # s
current_polarization = 1  # 1: x, 2: y, 3: z
current_indices = [0, grid_shape[0] - 2, 139, 139, 26, 26]  # i0, i1, j0, j1, k0, k1

# ground
conductivity_file = "data/conduct.json"

# solver
center_frequency = 5.5e9  # Hz, stored by the solver but unused
antenna_count = 0

# output
progress_interval = 1000  # steps
snapshot_interval = 10_000  # steps
