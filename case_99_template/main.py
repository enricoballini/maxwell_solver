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


# coordinates of the sources: from the low corner of the domain
domain_center = domain.cell_size * np.array(domain.grid.domain_shape) / 2  # m


# source current: a Gaussian pulse along x through the domain center
def is_in_source_region(position: np.ndarray) -> np.ndarray:
    """True where position (x, y, z) in m is on the J_x nodes of the line along x through the domain center."""
    _, y, z = position
    cell_size = domain.cell_size
    line_node_y, line_node_z = np.round(domain_center[1:] / cell_size) * cell_size
    on_line_tolerance = cell_size / 4  # nodes are on the line or at least half a cell away
    return (np.abs(y - line_node_y) < on_line_tolerance) & (
        np.abs(z - line_node_z) < on_line_tolerance
    )


def source_current(position: np.ndarray, time: float) -> np.ndarray:
    """J (A/m^2) at position (x, y, z) and time: the Gaussian pulse, used where is_in_source_region is true."""
    current_peak = 1.0
    current_peak_time = 0.5
    current = current_peak * np.exp(-((time - current_peak_time) ** 2))
    current_density = np.zeros((3, *position.shape[1:]))
    current_density[0] = current / domain.cell_size**2
    return current_density


# GPU
threads_per_block = 1024  # GPU threads per block, speed only

# output
steps_between_output_saves = 2


if __name__ == "__main__":
    fdtd.reset_gpu()

    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    os.makedirs("results", exist_ok=True)

    grid = domain.grid
    conductivity = create_full_grid_conductivity(grid)

    boundary_condition_data_per_face = {}  # no PMC, only PML

    initial_condition = None  # E = H = 0 at t = 0, hardcoded in src
    simulation = solver.create_simulation(
        vacuum_permeability=vacuum_permeability,
        vacuum_permittivity=vacuum_permittivity,
        conductivity=conductivity,
        relative_permittivity=relative_permittivity,
        #
        grid=grid,
        time_step=time_step,
        boundary_condition_data_per_face=boundary_condition_data_per_face,
        threads_per_block=threads_per_block,
        pml_alpha_max=pml_alpha_max,
        pml_grading_order=pml_grading_order,
        pml_alpha_grading_order=pml_alpha_grading_order,
        pml_kappa_max=pml_kappa_max,
        pml_sigma_max_factor=pml_sigma_max_factor,
        #
        source_current=source_current,
        is_in_source_region=is_in_source_region,
        coordinate_origin_node=grid.domain_start,
        add_sources_hook=None,
        initial_condition=initial_condition,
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
