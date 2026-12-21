"""The leapfrog solver: create_simulation, then advance_n_timestep as often as needed."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from src import fdtd
from utils.grid import Grid

NumberOrArray = float | np.ndarray


@dataclass
class Simulation:
    """The pointer to the solver on the GPU, the data of create_simulation and the step the simulation is at."""

    gpu_solver_pointer: Any
    time_step: float
    vacuum_permeability: float
    boundary_condition_data_per_face: dict[
        str, Callable[[int], tuple[np.ndarray, np.ndarray]]
    ]
    source_current: Callable[[np.ndarray, float], np.ndarray] | None
    source_node_positions: np.ndarray | None
    source_first_node: tuple[int, int, int]
    add_sources_hook: Callable[[Any, int], None] | None
    step_idx: int = (
        0  # the simulation is at t_n, n = step_idx; advance_n_timestep changes it
    )


def create_simulation(
    vacuum_permeability: float,
    vacuum_permittivity: float,
    conductivity: tuple[NumberOrArray, NumberOrArray, NumberOrArray],
    relative_permittivity: tuple[NumberOrArray, NumberOrArray, NumberOrArray],
    #
    grid: Grid,
    time_step: float,
    boundary_condition_data_per_face: dict[
        str, Callable[[int], tuple[np.ndarray, np.ndarray]]
    ],
    #
    pml_alpha_max: float,
    pml_grading_order: float,
    pml_alpha_grading_order: float,
    pml_kappa_max: float,
    pml_sigma_max_factor: float,
    #
    source_current: Callable[[np.ndarray, float], np.ndarray] | None = None,
    source_box_indices: list[int] | None = None,
    add_sources_hook: Callable[[Any, int], None] | None = None,
) -> Simulation:
    """Simulation at step 0: E^0 = 0, H^{1/2} after the first update of H.

    Leapfrog: step n updates H to H^{n+1/2}, then E to E^{n+1}, then adds the sources J^{n+1/2}.
    advance_n_timestep(simulation, n) does the next n steps and returns the fields at the new
    step; call delete_simulation at the end.

    Sources, both optional, added after the E update of each step:
    source_current(position, time) -> J (A/m^2), as one would write it on paper. position
    (m, from the grid node (0, 0, 0)) is an array (3, ...) with x, y, z along its first axis;
    J is an array (3, ...), its components along x, y, z at those points. It is evaluated at
    all the nodes of each component at time (n + 1/2) time_step: J^{n+1/2}.
    source_box_indices = [i0, i1, j0, j1, k0, k1], first and last node along x, y, z: source_current
    is evaluated only at these nodes and is zero elsewhere, much faster for a source on few nodes.
    None: the whole grid.
    add_sources_hook(simulation.gpu_solver_pointer, n) adds J^{n+1/2} by itself, with fdtd.add_current_density;
    see utils/sources.py.

    Grid: utils.grid.Grid, with the cell size, the nodes along each axis and the boundary
    condition of each face, "pml" (adds grid.pml_layer_count node layers) or "pmc" (one layer).

    Boundary condition data: each "pmc" face -> function of the step n returning its tangential H (A/m) at t_{n+1/2}

    Materials: conductivity (S/m) and relative_permittivity, one per axis, each a
    number or an array on the grid.

    PML profile: sigma and kappa grow as depth^pml_grading_order up to
    sigma_max = pml_sigma_max_factor (pml_grading_order + 1) / (eta_0 grid.cell_size) and
    pml_kappa_max; alpha as depth^pml_alpha_grading_order up to pml_alpha_max (S/m).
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
    gpu_solver_pointer = fdtd.create_simulation()
    fdtd.set_vacuum(gpu_solver_pointer, vacuum_permeability, vacuum_permittivity)
    fdtd.set_pml(
        gpu_solver_pointer,
        grid.pml_layer_count,
        pml_alpha_max,
        pml_grading_order,
        pml_alpha_grading_order,
        pml_kappa_max,
        pml_sigma_max_factor,
    )
    fdtd.set_boundary_conditions(gpu_solver_pointer, grid.boundary_condition_per_face)
    fdtd.set_grid(gpu_solver_pointer, grid.cell_size, time_step, grid.shape)
    for axis, axis_conductivity, axis_relative_permittivity in zip(
        "xyz", conductivity, relative_permittivity
    ):
        fdtd.set_conductivity(gpu_solver_pointer, axis, axis_conductivity)
        fdtd.set_relative_permittivity(gpu_solver_pointer, axis, axis_relative_permittivity)
    if source_box_indices is None:
        source_box_indices = [
            index for node_count in grid.shape for index in (0, node_count - 1)
        ]
    fdtd.prepare_time_stepping(gpu_solver_pointer)
    fdtd.update_magnetic_field(gpu_solver_pointer)  # H^{1/2}
    update_bc_magnetic_field(gpu_solver_pointer, boundary_condition_data_per_face, 0)
    return Simulation(
        gpu_solver_pointer=gpu_solver_pointer,
        time_step=time_step,
        vacuum_permeability=vacuum_permeability,
        boundary_condition_data_per_face=boundary_condition_data_per_face,
        source_current=source_current,
        source_node_positions=(
            None
            if source_current is None
            else create_source_node_positions(grid.cell_size, source_box_indices)
        ),
        source_first_node=tuple(source_box_indices[::2]),
        add_sources_hook=add_sources_hook,
    )


def advance_n_timestep(simulation: Simulation, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Advances the simulation by n steps, from step simulation.step_idx.

    Returns E (V/m) and B (T) at t_m = m time_step, m = the new simulation.step_idx, arrays
    indexed (component, i, j, k), with B = mu_0 (H^{m-1/2} + H^{m+1/2}) / 2.
    """
    first_step_idx = simulation.step_idx
    last_step_idx = first_step_idx + n
    gpu_solver_pointer = simulation.gpu_solver_pointer

    for step in range(first_step_idx, last_step_idx):
        fdtd.update_electric_field(gpu_solver_pointer)  # E^{step+1}
        update_bc_electric_field(gpu_solver_pointer)
        if simulation.source_current is not None:
            add_source_current(simulation, step)  # J^{step+1/2}
        if simulation.add_sources_hook is not None:
            simulation.add_sources_hook(gpu_solver_pointer, step)  # J^{step+1/2}
        if step == last_step_idx - 1:
            previous_H = read_vector_field(gpu_solver_pointer, "H")  # H^{last_step_idx-1/2}
        fdtd.update_magnetic_field(gpu_solver_pointer)  # H^{step+3/2}
        update_bc_magnetic_field(
            gpu_solver_pointer, simulation.boundary_condition_data_per_face, step + 1
        )
    simulation.step_idx = last_step_idx
    E = read_vector_field(gpu_solver_pointer, "E")
    next_H = read_vector_field(gpu_solver_pointer, "H")  # H^{last_step_idx+1/2}
    B = simulation.vacuum_permeability * (previous_H + next_H) / 2
    return E, B


def delete_simulation(simulation: Simulation):
    fdtd.delete_simulation(simulation.gpu_solver_pointer)


def create_source_node_positions(cell_size: float, box_indices: list[int]) -> np.ndarray:
    """Positions (m) of the nodes of J_x, J_y, J_z in the box: array (component, axis, i, j, k).

    J_x lives half a cell from the node along x, J_y along y, J_z along z.
    """
    node_indices = [
        np.arange(first_index, last_index + 1)
        for first_index, last_index in zip(box_indices[::2], box_indices[1::2])
    ]
    return np.array(
        [
            np.meshgrid(
                *[
                    cell_size * (indices + shift)
                    for indices, shift in zip(node_indices, component_shifts)
                ],
                indexing="ij",
            )
            for component_shifts in 0.5 * np.eye(3)
        ]
    )


def add_source_current(simulation: Simulation, step: int):
    """Adds J^{n+1/2} = source_current(position, (n + 1/2) time_step), n = step."""
    time = (step + 0.5) * simulation.time_step
    for component, position in enumerate(simulation.source_node_positions):
        current_density = simulation.source_current(position, time)[component]
        if current_density.any():
            fdtd.add_current_density(
                simulation.gpu_solver_pointer,
                "xyz"[component],
                simulation.source_first_node,
                current_density,
            )


def update_bc_magnetic_field(gpu_solver_pointer, boundary_condition_data_per_face, step):
    """PML correction of H^{n+1/2}, then the given tangential H on the PMC faces."""
    fdtd.add_pml_correction_to_magnetic_field(gpu_solver_pointer)
    for face, data in boundary_condition_data_per_face.items():
        fdtd.set_tangential_magnetic_field(gpu_solver_pointer, face, *data(step))


def update_bc_electric_field(gpu_solver_pointer):
    """PML correction of E^{n+1}; the PMC faces need nothing here."""
    fdtd.add_pml_correction_to_electric_field(gpu_solver_pointer)


def read_vector_field(gpu_solver_pointer, field_symbol):
    """E or H, by field_symbol, as an array indexed (component, i, j, k)."""
    return np.array(
        [fdtd.read_field(gpu_solver_pointer, field_symbol + axis) for axis in "xyz"]
    )
