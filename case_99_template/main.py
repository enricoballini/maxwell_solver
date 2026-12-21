import os
from pdb import set_trace as st

import domain  # puts the folder of src and utils on the path
import numpy as np
from src import fdtd, solver
from utils import preprocess
from utils.grid import Grid

# physical parameters
speed_of_light = 1.0
vacuum_permeability = 1.0
vacuum_permittivity = 1.0
relative_permittivity = (1, 1, 1)

# time
time_step = 0.99 * domain.cell_size / (np.sqrt(3) * speed_of_light)  # stability limit
time_final = 1.0
step_count = int(time_final / time_step)

# PML
pml_alpha_max = 1e-8
pml_grading_order = 3
pml_alpha_grading_order = 1
pml_kappa_max = 1
pml_sigma_max_factor = 0.8


def create_full_grid_conductivity(grid: Grid) -> np.ndarray:
    """Conductivity (S/m) of the x, y and z edges on the whole grid, shape (3, *grid.shape)."""
    uniform_conductivity = 0.0
    return np.full((3, *grid.shape), uniform_conductivity)


# source current
def source_current(position: np.ndarray, time: float) -> np.ndarray:
    """J (A/m^2) at position (x, y, z) and time: a Gaussian pulse along x through the domain center."""
    current_peak = 1.0
    current_peak_time = 0.5
    x, y, z = position
    cell_size = domain.cell_size
    domain_center = cell_size * (
        np.array(domain.grid.domain_start) + np.array(domain.grid.domain_shape) / 2
    )
    line_y, line_z = domain_center[1], domain_center[2]

    current = current_peak * np.exp(-((time - current_peak_time) ** 2))
    is_on_line = (np.abs(y - line_y) < cell_size / 2) & (
        np.abs(z - line_z) < cell_size / 2
    )
    current_density = np.zeros((3, *position.shape[1:]))
    current_density[0] = current / cell_size**2 * is_on_line
    return current_density


# output
steps_between_output_saves = 2


if __name__ == "__main__":
    fdtd.reset_gpu()

    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    os.makedirs("results", exist_ok=True)

    grid = domain.grid
    conductivity = create_full_grid_conductivity(grid)

    boundary_condition_data_per_face = {}  # no PMC, only PML

    simulation = solver.create_simulation(
        vacuum_permeability=vacuum_permeability,
        vacuum_permittivity=vacuum_permittivity,
        conductivity=conductivity,
        relative_permittivity=relative_permittivity,
        #
        grid=grid,
        time_step=time_step,
        boundary_condition_data_per_face=boundary_condition_data_per_face,
        pml_alpha_max=pml_alpha_max,
        pml_grading_order=pml_grading_order,
        pml_alpha_grading_order=pml_alpha_grading_order,
        pml_kappa_max=pml_kappa_max,
        pml_sigma_max_factor=pml_sigma_max_factor,
        #
        source_current=source_current,
        add_sources_hook=None,
    )

    for first_step_idx in range(0, step_count, steps_between_output_saves):
        E, B = solver.advance_n_timestep(
            simulation=simulation, n=steps_between_output_saves
        )

        last_step_idx = first_step_idx + steps_between_output_saves
        np.save(f"results/E_{last_step_idx:06d}.npy", E)
        np.save(f"results/B_{last_step_idx:06d}.npy", B)
        print(f"step {last_step_idx}/{step_count}", flush=True)

    solver.delete_simulation(simulation)

    fdtd.reset_gpu()

    print("Done!")
