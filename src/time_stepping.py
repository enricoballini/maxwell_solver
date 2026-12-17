"""The leapfrog time loop."""

import time
from collections.abc import Callable
from typing import Any

import numpy as np
from src import fdtd
from utils.grid import Grid

NumberOrArray = float | np.ndarray


def run_simulation(
    vacuum_permeability: float,
    vacuum_permittivity: float,
    conductivity: tuple[NumberOrArray, NumberOrArray, NumberOrArray],
    relative_permittivity: tuple[NumberOrArray, NumberOrArray, NumberOrArray],
    add_sources_hook: Callable[[Any, int], None],
    #
    grid: Grid,
    time_step: float,
    step_count: int,
    boundary_condition_data_per_face: dict[
        str, Callable[[int], tuple[np.ndarray, np.ndarray]]
    ],
    #
    alpha_max: float,
    pml_grading_order: float,
    pml_alpha_grading_order: float,
    pml_kappa_max: float,
    pml_sigma_max_factor: float,
    #
    steps_between_progress_prints: int,
    steps_between_output_saves: int,
    save_output: Callable[[int, np.ndarray, np.ndarray], None],
):
    """Leapfrog over n = 0 ... step_count: step_count + 1 H updates, step_count E updates.

    Output: save_output(n, E, B) every steps_between_output_saves steps (not at n = 0), with E (V/m)
    and B (T) at t_n = n time_step, arrays indexed (component, i, j, k). The progress is
    printed every steps_between_progress_prints steps.

    Sources: add_sources_hook(simulation, n) adds J^{n+1/2} after the E update.

    Grid: utils.grid.Grid, with the cell size, the nodes along each axis and the boundary
    condition of each face, "pml" (adds grid.pml_layer_count node layers) or "pmc" (one layer).

    Boundary condition data: each "pmc" face -> function of the step n returning its tangential H (A/m) at t_{n+1/2}

    Materials: conductivity (S/m) and relative_permittivity, one per axis, each a
    number or an array on the grid.

    PML profile: sigma and kappa grow as depth^pml_grading_order up to
    sigma_max = pml_sigma_max_factor (pml_grading_order + 1) / (eta_0 grid.cell_size) and
    pml_kappa_max; alpha as depth^pml_alpha_grading_order up to alpha_max (S/m).
    """
    pmc_faces = [
        name
        for name in fdtd.face_names
        if grid.boundary_condition_per_face[name] == "pmc"
    ]
    if set(boundary_condition_data_per_face) != set(pmc_faces):
        raise ValueError(
            f"boundary_condition_data_per_face: one function for each PMC face, {pmc_faces}"
        )
    simulation = fdtd.create_simulation()
    fdtd.set_vacuum(simulation, vacuum_permeability, vacuum_permittivity)
    fdtd.set_pml(
        simulation,
        grid.pml_layer_count,
        alpha_max,
        pml_grading_order,
        pml_alpha_grading_order,
        pml_kappa_max,
        pml_sigma_max_factor,
    )
    fdtd.set_boundary_conditions(simulation, grid.boundary_condition_per_face)
    fdtd.set_grid(simulation, grid.cell_size, time_step, grid.shape)
    for axis, axis_conductivity, axis_relative_permittivity in zip(
        "xyz", conductivity, relative_permittivity
    ):
        fdtd.set_conductivity(simulation, axis, axis_conductivity)
        fdtd.set_relative_permittivity(simulation, axis, axis_relative_permittivity)
    fdtd.prepare_time_stepping(simulation)
    tic = time.time()
    for step in range(step_count + 1):
        if step % steps_between_progress_prints == 0:
            print(
                f"step {step}/{step_count}, elapsed {time.time() - tic:.1f} s",
                flush=True,
            )
        is_output_step = step > 0 and step % steps_between_output_saves == 0
        if is_output_step:
            previous_H = read_vector_field(simulation, "H")  # H^{n-1/2}
        fdtd.update_magnetic_field(simulation)
        update_bc_magnetic_field(simulation, boundary_condition_data_per_face, step)
        if is_output_step:
            E = read_vector_field(simulation, "E")
            next_H = read_vector_field(simulation, "H")  # H^{n+1/2}
            B = vacuum_permeability * (previous_H + next_H) / 2
            save_output(step, E, B)
        if step == step_count:
            break
        fdtd.update_electric_field(simulation)
        update_bc_electric_field(simulation)
        add_sources_hook(simulation, step)
    fdtd.delete_simulation(simulation)


def update_bc_magnetic_field(simulation, boundary_condition_data_per_face, step):
    """PML correction of H^{n+1/2}, then the given tangential H on the PMC faces."""
    fdtd.add_pml_correction_to_magnetic_field(simulation)
    for face, data in boundary_condition_data_per_face.items():
        fdtd.set_tangential_magnetic_field(simulation, face, *data(step))


def update_bc_electric_field(simulation):
    """PML correction of E^{n+1}; the PMC faces need nothing here."""
    fdtd.add_pml_correction_to_electric_field(simulation)


def read_vector_field(simulation, field_symbol):
    """E or H, by field_symbol, as an array indexed (component, i, j, k)."""
    return np.array(
        [fdtd.read_field(simulation, field_symbol + axis) for axis in "xyz"]
    )
