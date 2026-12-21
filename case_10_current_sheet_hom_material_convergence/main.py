# ruff: noqa: I001
import os
from collections.abc import Callable
from pdb import set_trace as st

import domain  # puts the folder of src and utils on the path
import numpy as np
from src import fdtd, solver
from utils import preprocess

# problem setup and data: ---------------------------------------------------

speed_of_light = 299_792_458  # m/s
vacuum_permeability = 4e-7 * np.pi  # H/m
vacuum_permittivity = 1 / (vacuum_permeability * speed_of_light**2)  # F/m

# time
run_time = 1e-4  # s
# time steps of refinement 1, the fields are compared after each
time_step_max_for_stability = domain.cell_size / (np.sqrt(3) * speed_of_light)
print(f"\ntime_step_max_for_stability = {time_step_max_for_stability:.6e}")
step_count = int(np.ceil(run_time / (0.99 * time_step_max_for_stability)))
time_step = run_time / step_count  # s

# PML
pml_alpha_max = 1e-8
pml_grading_order = 3
pml_alpha_grading_order = 1
pml_kappa_max = 1
pml_sigma_max_factor = 0.8

# current sheet along x, on all J_x nodes of one z plane, PML included
# coordinates of the sources: from the low corner of the domain, between the PML layers of refinement 1
peak_sheet_current = 1  # A/m, reached at run_time
sheet_z = domain.domain_z_length / 2  # m, on J_x nodes at every refinement

# uniform medium
relative_permittivity = (1, 1, 1)
conductivity = 2e-7  # S/m

# convergence studies: factors dividing cell_size and time_step
# space study: errors against the exact solution
space_study_time_refinement = 16
space_refinements = (1, 2, 4)

# time study: errors against the numerical solution with time_step divided by
# numerical_reference_time_refinement on the same grid, not the exact solution:
# the space error is the same in both and cancels, only the time error remains
time_study_space_refinement = 1
time_refinements = (1, 2, 4)
numerical_reference_time_refinement = 64


# source current
def sheet_current(time: float | np.ndarray) -> float | np.ndarray:
    return peak_sheet_current * (np.maximum(time, 0) / run_time) ** 3  # A/m


def make_source_current(cell_size: float) -> Callable[[np.ndarray, float], np.ndarray]:
    """source_current(position, time) on the grid with this cell size."""

    def source_current(position: np.ndarray, time: float) -> np.ndarray:
        """J (A/m^2) at position (x, y, z) and time: the sheet as its mean over a dual face of height cell_size.

        Used where is_in_source_region is true.
        """
        current_density = np.zeros((3, *position.shape[1:]))
        current_density[0] = sheet_current(time) / cell_size
        return current_density

    return source_current


def make_is_in_source_region(
    cell_size: float,
) -> Callable[[np.ndarray], np.ndarray]:
    """is_in_source_region(position) on the grid with this cell size."""

    def is_in_source_region(position: np.ndarray) -> np.ndarray:
        """True where position (x, y, z) in m is on the plane of J_x nodes nearest to z = sheet_z."""
        z = position[2]
        sheet_plane_z = np.round(sheet_z / cell_size) * cell_size
        on_plane_tolerance = cell_size / 4  # nodes are on the plane or at least half a cell away
        return np.abs(z - sheet_plane_z) < on_plane_tolerance

    return is_in_source_region


# GPU
threads_per_block = 1024  # GPU threads per block, speed only

# output
def results_folder(space_refinement: int, time_refinement: int) -> str:
    """Folder of one simulation; its fields are saved every time_refinement steps, at the same times in all of them."""
    return f"results/space{space_refinement}_time{time_refinement}"


def check_inputs(cell_size: float, simulation_time_step: float) -> None:
    """Raise if the domain lengths, pml_alpha_max or the time step are not valid for this cell size."""
    preprocess.check_domain_lengths(
        (domain.domain_x_length, domain.domain_y_length, domain.domain_z_length),
        cell_size,
    )
    preprocess.check_pml_alpha_max(pml_alpha_max)
    preprocess.check_time_step(
        simulation_time_step,
        cell_size,
        relative_permittivity,
        vacuum_permeability,
        vacuum_permittivity,
    )
    assert (sheet_z / cell_size).is_integer(), "sheet not on J_x nodes"


if __name__ == "__main__":
    fdtd.reset_gpu()

    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    # (space refinement, time refinement) of every simulation: space study, then time study
    refinements = [(refinement, space_study_time_refinement) for refinement in space_refinements]
    refinements += [
        (time_study_space_refinement, refinement)
        for refinement in (numerical_reference_time_refinement, *time_refinements)
    ]

    for space_refinement, time_refinement in refinements:
        grid = domain.create_grid(space_refinement)
        refined_time_step = time_step / time_refinement
        refined_step_count = step_count * time_refinement
        steps_between_output_saves = time_refinement
        output_folder = results_folder(space_refinement, time_refinement)
        os.makedirs(output_folder, exist_ok=True)
        print(
            f"{output_folder}: cell size {grid.cell_size:.3e} m, "
            f"time step {refined_time_step:.3e} s, grid {grid.shape}",
            flush=True,
        )

        check_inputs(grid.cell_size, refined_time_step)

        boundary_condition_data_per_face = {}  # no PMC, only PML

        initial_condition = None  # E = H = 0 at t = 0, hardcoded in src
        simulation = solver.create_simulation(
            vacuum_permeability=vacuum_permeability,
            vacuum_permittivity=vacuum_permittivity,
            conductivity=(conductivity,) * 3,
            relative_permittivity=relative_permittivity,
            #
            grid=grid,
            time_step=refined_time_step,
            boundary_condition_data_per_face=boundary_condition_data_per_face,
            threads_per_block=threads_per_block,
            pml_alpha_max=pml_alpha_max,
            pml_grading_order=pml_grading_order,
            pml_alpha_grading_order=pml_alpha_grading_order,
            pml_kappa_max=pml_kappa_max,
            pml_sigma_max_factor=pml_sigma_max_factor,
            #
            source_current=make_source_current(grid.cell_size),
            is_in_source_region=make_is_in_source_region(grid.cell_size),
            coordinate_origin_node=(domain.node_index(domain.pml_width, space_refinement),) * 3,
            add_sources_hook=None,
            initial_condition=initial_condition,
        )

        for first_step_idx in range(0, refined_step_count, steps_between_output_saves):
            E, B = solver.advance_n_timestep(
                simulation=simulation, n=steps_between_output_saves
            )

            last_step_idx = first_step_idx + steps_between_output_saves
            np.save(f"{output_folder}/E_{last_step_idx:06d}.npy", E)
            np.save(f"{output_folder}/B_{last_step_idx:06d}.npy", B)
            print(f"step {last_step_idx}/{refined_step_count}", flush=True)

        solver.delete_simulation(simulation)

    fdtd.reset_gpu()

    print("Done!")
