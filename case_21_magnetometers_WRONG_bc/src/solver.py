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
    source_node_is_in_region: np.ndarray | None
    source_first_node: tuple[int, int, int] | None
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
    threads_per_block: int,
    #
    pml_alpha_max: float,
    pml_grading_order: float,
    pml_alpha_grading_order: float,
    pml_kappa_max: float,
    pml_sigma_max_factor: float,
    #
    source_current: Callable[[np.ndarray, float], np.ndarray] | None = None,
    is_in_source_region: Callable[[np.ndarray], np.ndarray] | None = None,
    coordinate_origin_node: tuple[int, int, int] | None = None,
    add_sources_hook: Callable[[Any, int], None] | None = None,
    # E, H and the PML memory start at zero: hardcoded in src/simulation.cuh, allocate_zeros_on_device
    initial_condition: None = None,
) -> Simulation:
    """Simulation at step 0: E^0 = 0, H^{1/2} after the first update of H.

    Leapfrog: step n updates H to H^{n+1/2}, then E to E^{n+1}, then adds the sources J^{n+1/2}.
    advance_n_timestep(simulation, n) does the next n steps and returns the fields at the new
    step; call delete_simulation at the end.

    Sources, source_current, is_in_source_region and coordinate_origin_node given together or not
    at all, added after the E update of each step:
    coordinate_origin_node = (i, j, k): the grid node at the position (0, 0, 0) of the two functions
    below, so that their positions do not depend on the boundary layers or on the cell size.
    source_current(position, time) -> J (A/m^2), as one would write it on paper. position
    (m, from coordinate_origin_node) is an array (3, ...) with x, y, z along its first axis;
    J is an array (3, ...), its components along x, y, z at those points. It is evaluated at
    all the nodes of each component at time (n + 1/2) time_step: J^{n+1/2}.
    is_in_source_region(position) -> array of booleans with the shape of position[0], True where the
    source acts (position as for source_current). J is zero outside the region. The solver finds
    the box around the region once and evaluates source_current only there, much faster for a
    source on few nodes.
    add_sources_hook(simulation.gpu_solver_pointer, n) adds J^{n+1/2} by itself, with fdtd.add_current_density;
    see utils/sources.py.

    threads_per_block: GPU threads per block, a multiple of 32 up to 1024; it changes the speed only.

    Grid: utils.grid.Grid, with the cell size, the nodes along each axis and the boundary
    condition of each face, "pml" (adds grid.pml_layer_count node layers) or "pmc" (one layer).

    Boundary condition data: each "pmc" face -> function of the step n returning (Hx, Hy, Hz) (A/m) at
    t_{n+1/2} on the face, the component normal to the face included

    Materials: conductivity (S/m) and relative_permittivity, one per axis, each a
    number or an array on the grid.

    PML profile: sigma and kappa grow as depth^pml_grading_order up to
    sigma_max = pml_sigma_max_factor (pml_grading_order + 1) / (eta_0 grid.cell_size) and
    pml_kappa_max; alpha as depth^pml_alpha_grading_order up to pml_alpha_max (S/m).

    Initial conditions: E = H = 0 and all the PML memory = 0 at t = 0. This is hardcoded in
    src/simulation.cuh (allocate_zeros_on_device). initial_condition is only a reminder: it must be None.
    """
    if initial_condition is not None:
        raise NotImplementedError(
            "initial_condition: the initial fields are hardcoded to zero in src/simulation.cuh"
        )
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
    fdtd.set_threads_per_block(gpu_solver_pointer, threads_per_block)
    fdtd.set_grid(gpu_solver_pointer, grid.cell_size, time_step, grid.shape)
    for axis, axis_conductivity, axis_relative_permittivity in zip(
        "xyz", conductivity, relative_permittivity
    ):
        fdtd.set_conductivity(gpu_solver_pointer, axis, axis_conductivity)
        fdtd.set_relative_permittivity(
            gpu_solver_pointer, axis, axis_relative_permittivity
        )
    source_arguments_given = [
        argument is not None
        for argument in (source_current, is_in_source_region, coordinate_origin_node)
    ]
    if any(source_arguments_given) and not all(source_arguments_given):
        raise ValueError(
            "source_current, is_in_source_region and coordinate_origin_node are given together or not at all"
        )
    source_node_positions = None
    source_node_is_in_region = None
    source_first_node = None
    if is_in_source_region is not None:
        source_box_indices, source_node_is_in_region = find_source_region_box(
            is_in_source_region, grid, coordinate_origin_node
        )
        source_node_positions = create_source_node_positions(
            grid.cell_size, source_box_indices, coordinate_origin_node
        )
        source_first_node = tuple(source_box_indices[::2])
    fdtd.prepare_time_stepping(gpu_solver_pointer)
    fdtd.update_magnetic_field(gpu_solver_pointer)  # H^{1/2}
    update_bc_magnetic_field(gpu_solver_pointer, boundary_condition_data_per_face, 0)
    return Simulation(
        gpu_solver_pointer=gpu_solver_pointer,
        time_step=time_step,
        vacuum_permeability=vacuum_permeability,
        boundary_condition_data_per_face=boundary_condition_data_per_face,
        source_current=source_current,
        source_node_positions=source_node_positions,
        source_node_is_in_region=source_node_is_in_region,
        source_first_node=source_first_node,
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
            previous_H = read_vector_field(
                gpu_solver_pointer, "H"
            )  # H^{last_step_idx-1/2}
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


def find_source_region_box(
    is_in_source_region: Callable[[np.ndarray], np.ndarray],
    grid: Grid,
    coordinate_origin_node: tuple[int, int, int],
) -> tuple[list[int], np.ndarray]:
    """Box [i0, i1, j0, j1, k0, k1] around the nodes of J_x, J_y, J_z in the source region.

    Also returns where the region is true in the box: array of booleans (component, i, j, k).
    """
    whole_grid_indices = [
        index for node_count in grid.shape for index in (0, node_count - 1)
    ]
    is_in_region = []
    for component in range(3):
        node_positions = create_component_node_positions(
            grid.cell_size, whole_grid_indices, component, coordinate_origin_node
        )
        component_is_in_region = np.asarray(
            is_in_source_region(node_positions), dtype=bool
        )
        if component_is_in_region.shape != node_positions.shape[1:]:
            raise ValueError(
                f"is_in_source_region returns shape {component_is_in_region.shape}, "
                f"expected {node_positions.shape[1:]}"
            )
        is_in_region.append(component_is_in_region)
    is_in_region = np.array(is_in_region)
    region_nodes = np.nonzero(is_in_region.any(axis=0))
    if region_nodes[0].size == 0:
        raise ValueError("is_in_source_region contains no node of J")
    box_indices = [
        int(index)
        for node_indices in region_nodes
        for index in (node_indices.min(), node_indices.max())
    ]
    box = tuple(
        slice(first_index, last_index + 1)
        for first_index, last_index in zip(box_indices[::2], box_indices[1::2])
    )
    return box_indices, is_in_region[(slice(None), *box)]


def create_component_node_positions(
    cell_size: float,
    box_indices: list[int],
    component: int,
    coordinate_origin_node: tuple[int, int, int],
) -> np.ndarray:
    """Positions (m) from coordinate_origin_node of the nodes of J_x, J_y or J_z (component 0, 1, 2) in the box: array (axis, i, j, k).

    J_x lives half a cell from the node along x, J_y along y, J_z along z.
    """
    node_indices = [
        np.arange(first_index, last_index + 1)
        for first_index, last_index in zip(box_indices[::2], box_indices[1::2])
    ]
    component_shifts = 0.5 * np.eye(3)[component]
    return np.array(
        np.meshgrid(
            *[
                cell_size * (indices + shift - origin_index)
                for indices, shift, origin_index in zip(
                    node_indices, component_shifts, coordinate_origin_node
                )
            ],
            indexing="ij",
        )
    )


def create_source_node_positions(
    cell_size: float,
    box_indices: list[int],
    coordinate_origin_node: tuple[int, int, int],
) -> np.ndarray:
    """Positions (m) from coordinate_origin_node of the nodes of J_x, J_y, J_z in the box: array (component, axis, i, j, k)."""
    return np.array(
        [
            create_component_node_positions(
                cell_size, box_indices, component, coordinate_origin_node
            )
            for component in range(3)
        ]
    )


def add_source_current(simulation: Simulation, step: int):
    """Adds J^{n+1/2} = source_current(position, (n + 1/2) time_step), n = step."""
    time = (step + 0.5) * simulation.time_step
    for component, position in enumerate(simulation.source_node_positions):
        current_density = np.where(
            simulation.source_node_is_in_region[component],
            simulation.source_current(position, time)[component],
            0.0,
        )
        if current_density.any():
            fdtd.add_current_density(
                simulation.gpu_solver_pointer,
                "xyz"[component],
                simulation.source_first_node,
                current_density,
            )


def update_bc_magnetic_field(
    gpu_solver_pointer, boundary_condition_data_per_face, step
):
    """PML correction of H^{n+1/2}, then the given H (all three components) on the PMC faces."""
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
