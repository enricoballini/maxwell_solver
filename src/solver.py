"""The leapfrog solver: create_simulation, then advance as often as needed."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from src import fdtd
from utils.grid import Grid

NumberOrArray = float | np.ndarray


@dataclass(frozen=True)
class Simulation:
    """What advance needs besides the solver handle: the data of create_simulation."""

    handle: Any
    time_step: float
    vacuum_permeability: float
    boundary_condition_data_per_face: dict[
        str, Callable[[int], tuple[np.ndarray, np.ndarray]]
    ]
    add_sources_hook: Callable[[Any, int], None]


def create_simulation(
    vacuum_permeability: float,
    vacuum_permittivity: float,
    conductivity: tuple[NumberOrArray, NumberOrArray, NumberOrArray],
    relative_permittivity: tuple[NumberOrArray, NumberOrArray, NumberOrArray],
    add_sources_hook: Callable[[Any, int], None],
    #
    grid: Grid,
    time_step: float,
    boundary_condition_data_per_face: dict[
        str, Callable[[int], tuple[np.ndarray, np.ndarray]]
    ],
    #
    alpha_max: float,
    pml_grading_order: float,
    pml_alpha_grading_order: float,
    pml_kappa_max: float,
    pml_sigma_max_factor: float,
) -> Simulation:
    """Simulation at step 0: E^0 = 0, H^{1/2} after the first update of H.

    Leapfrog: step n updates H to H^{n+1/2}, then E to E^{n+1}, then adds the sources J^{n+1/2}.
    advance(simulation, first_step_idx, last_step_idx) does the steps in between and returns the
    fields at last_step_idx; call delete_simulation at the end.

    Sources: add_sources_hook(simulation.handle, n) adds J^{n+1/2} after the E update.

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
    handle = fdtd.create_simulation()
    fdtd.set_vacuum(handle, vacuum_permeability, vacuum_permittivity)
    fdtd.set_pml(
        handle,
        grid.pml_layer_count,
        alpha_max,
        pml_grading_order,
        pml_alpha_grading_order,
        pml_kappa_max,
        pml_sigma_max_factor,
    )
    fdtd.set_boundary_conditions(handle, grid.boundary_condition_per_face)
    fdtd.set_grid(handle, grid.cell_size, time_step, grid.shape)
    for axis, axis_conductivity, axis_relative_permittivity in zip(
        "xyz", conductivity, relative_permittivity
    ):
        fdtd.set_conductivity(handle, axis, axis_conductivity)
        fdtd.set_relative_permittivity(handle, axis, axis_relative_permittivity)
    fdtd.prepare_time_stepping(handle)
    fdtd.update_magnetic_field(handle)  # H^{1/2}
    update_bc_magnetic_field(handle, boundary_condition_data_per_face, 0)
    return Simulation(
        handle=handle,
        time_step=time_step,
        vacuum_permeability=vacuum_permeability,
        boundary_condition_data_per_face=boundary_condition_data_per_face,
        add_sources_hook=add_sources_hook,
    )


def advance(
    simulation: Simulation, first_step_idx: int, last_step_idx: int
) -> tuple[np.ndarray, np.ndarray]:
    """Advances from step first_step_idx to step last_step_idx, the steps already done.

    Returns E (V/m) and B (T) at t_n = n time_step, n = last_step_idx, arrays indexed
    (component, i, j, k), with B = mu_0 (H^{n-1/2} + H^{n+1/2}) / 2.
    """
    handle = simulation.handle
    for step in range(first_step_idx, last_step_idx):
        fdtd.update_electric_field(handle)  # E^{step+1}
        update_bc_electric_field(handle)
        simulation.add_sources_hook(handle, step)  # J^{step+1/2}
        if step == last_step_idx - 1:
            previous_H = read_vector_field(handle, "H")  # H^{last_step_idx-1/2}
        fdtd.update_magnetic_field(handle)  # H^{step+3/2}
        update_bc_magnetic_field(
            handle, simulation.boundary_condition_data_per_face, step + 1
        )
    E = read_vector_field(handle, "E")
    next_H = read_vector_field(handle, "H")  # H^{last_step_idx+1/2}
    B = simulation.vacuum_permeability * (previous_H + next_H) / 2
    return E, B


def delete_simulation(simulation: Simulation):
    fdtd.delete_simulation(simulation.handle)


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
