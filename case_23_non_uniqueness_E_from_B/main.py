# ruff: noqa: I001
import os
from pdb import set_trace as st

import domain  # puts the folder of src and utils on the path
import numpy as np
from src import fdtd, solver
from utils import preprocess

# problem setup and data: ---------------------------------------------------

speed_of_light = 299_792_458  # m/s
vacuum_permeability = 4e-7 * np.pi  # H/m
vacuum_permittivity = 1 / (vacuum_permeability * speed_of_light**2)  # F/m

run_time = 2e-4  # s
time_step_max_for_stability = domain.cell_size / (np.sqrt(3) * speed_of_light)
step_count = int(np.ceil(run_time / (0.99 * time_step_max_for_stability)))
time_step = run_time / step_count  # s

# PML
pml_alpha_max = 1e-8
pml_grading_order = 3
pml_alpha_grading_order = 1
pml_kappa_max = 1
pml_sigma_max_factor = 0.8

# current sheet along x, on all J_x nodes of one z plane, PML included
# coordinates of the sources: from the low corner of the domain, between the PML layers
peak_sheet_current = 1  # A/m, reached at run_time
sheet_z = 0.3 * domain.domain_z_length  # m, on J_x nodes

# uniform medium; charge relaxation time tau = eps0 / sigma
relative_permittivity = (1, 1, 1)
conductivity = 2e-7  # S/m
relaxation_time = vacuum_permittivity / conductivity  # s

# phi: bump in the middle of the domain, zero on the PML
bump_center = (
    domain.domain_x_length / 2,
    domain.domain_y_length / 2,
    domain.domain_z_length / 2,
)  # m
bump_radius = 30_000  # m
peak_potential_gradient = 1e4  # V/m


# source current
def sheet_current(time: float) -> float:
    return peak_sheet_current * (np.maximum(time, 0) / run_time) ** 3  # A/m


def is_in_sheet_plane(position: np.ndarray) -> np.ndarray:
    """True where position (x, y, z) in m is on the plane of J_x nodes nearest to z = sheet_z."""
    z = position[2]
    cell_size = domain.cell_size
    sheet_plane_z = np.round(sheet_z / cell_size) * cell_size
    on_plane_tolerance = cell_size / 4  # nodes are on the plane or at least half a cell away
    return np.abs(z - sheet_plane_z) < on_plane_tolerance


def is_in_sheet_plane_or_bump(position: np.ndarray) -> np.ndarray:
    """True where position (x, y, z) in m is on the sheet plane or within a cell of the bump, where grad_h phi is not zero."""
    x, y, z = position
    distance = np.sqrt(
        (x - bump_center[0]) ** 2 + (y - bump_center[1]) ** 2 + (z - bump_center[2]) ** 2
    )
    return is_in_sheet_plane(position) | (distance < bump_radius + domain.cell_size)


def source_current_run_1(position: np.ndarray, time: float) -> np.ndarray:
    """J (A/m^2) at position (x, y, z) and time: the sheet as its mean over a dual face of height cell_size."""
    x, y, z = position
    cell_size = domain.cell_size
    current_density = np.zeros((3, *position.shape[1:]))
    current_density[0] = (
        sheet_current(time) / cell_size * (np.abs(z - sheet_z) < cell_size / 2)
    )
    return current_density


def potential(
    x: float | np.ndarray, y: float | np.ndarray, z: float | np.ndarray
) -> np.ndarray:
    """phi (V): a cos^2 bump of radius bump_radius, zero outside it, max |grad phi| = peak_potential_gradient."""
    distance = np.sqrt(
        (x - bump_center[0]) ** 2
        + (y - bump_center[1]) ** 2
        + (z - bump_center[2]) ** 2
    )
    peak_potential = peak_potential_gradient * 2 * bump_radius / np.pi
    return np.where(
        distance < bump_radius,
        peak_potential * np.cos(np.pi * distance / (2 * bump_radius)) ** 2,
        0,
    )


def discrete_gradient_of_potential(position: np.ndarray) -> np.ndarray:
    """grad_h phi (V/m) at position (x, y, z): difference of phi half a cell after and before, along each axis."""
    x, y, z = position
    cell_size = domain.cell_size
    half_cell = cell_size / 2
    return np.array(
        [
            potential(x + half_cell, y, z) - potential(x - half_cell, y, z),
            potential(x, y + half_cell, z) - potential(x, y - half_cell, z),
            potential(x, y, z + half_cell) - potential(x, y, z - half_cell),
        ]
    ) / cell_size


def source_current_run_2(position: np.ndarray, time: float) -> np.ndarray:
    """J (A/m^2) of run 1, plus in the first time step the current that adds grad_h phi to E^1."""
    current_density = source_current_run_1(position, time)
    if time < time_step:
        # the update of E does E -= 2 dt / (2 eps0 + sigma dt) J
        current_density -= (
            discrete_gradient_of_potential(position)
            * (2 * vacuum_permittivity * relative_permittivity[0] + conductivity * time_step)
            / (2 * time_step)
        )
    return current_density


# GPU
threads_per_block = 1024  # GPU threads per block, speed only

# output
steps_between_output_saves = 1


def check_inputs() -> None:
    """Raise if the domain lengths, pml_alpha_max or the time step are not valid."""
    preprocess.check_domain_lengths(
        (domain.domain_x_length, domain.domain_y_length, domain.domain_z_length),
        domain.cell_size,
    )
    preprocess.check_pml_alpha_max(pml_alpha_max)
    preprocess.check_time_step(
        time_step,
        domain.cell_size,
        relative_permittivity,
        vacuum_permeability,
        vacuum_permittivity,
    )
    assert (sheet_z / domain.cell_size).is_integer(), "sheet not on J_x nodes"


if __name__ == "__main__":
    fdtd.reset_gpu()

    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    print(
        f"time step {time_step:.3e} s, relaxation time {relaxation_time:.3e} s "
        f"= {relaxation_time / time_step:.2f} time steps",
        flush=True,
    )
    check_inputs()

    grid = domain.grid

    boundary_condition_data_per_face = {}  # no PMC, only PML

    for run_name, source_current, is_in_source_region in [
        ("run_1", source_current_run_1, is_in_sheet_plane),
        ("run_2", source_current_run_2, is_in_sheet_plane_or_bump),
    ]:
        os.makedirs(f"results/{run_name}", exist_ok=True)
        print(run_name, flush=True)

        initial_condition = None  # E = H = 0 at t = 0, hardcoded in src
        simulation = solver.create_simulation(
            vacuum_permeability=vacuum_permeability,
            vacuum_permittivity=vacuum_permittivity,
            conductivity=(conductivity,) * 3,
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
            coordinate_origin_node=(domain.node_index(domain.pml_width),) * 3,
            add_sources_hook=None,
            initial_condition=initial_condition,
        )

        for first_step_idx in range(0, step_count, steps_between_output_saves):
            E, B = solver.advance_n_timestep(
                simulation=simulation, n=steps_between_output_saves
            )

            last_step_idx = first_step_idx + steps_between_output_saves
            np.save(f"results/{run_name}/E_{last_step_idx:06d}.npy", E)
            np.save(f"results/{run_name}/B_{last_step_idx:06d}.npy", B)
            print(f"step {last_step_idx}/{step_count}", flush=True)

        solver.delete_simulation(simulation)

    fdtd.reset_gpu()

    print("Done!")
