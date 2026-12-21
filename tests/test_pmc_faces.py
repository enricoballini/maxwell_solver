"""PMC faces with data: a box whose faces are PML or PMC, driven on its PMC faces by the exact H of a
larger all-PML reference run, gives the reference solution inside the box (the PMC data are the
tangential H of the half cell outside the wall, src/simulation.cuh). Rebuild the solver with
src/build_library.sh first."""

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import fdtd, solver
from utils import grid, sources

speed_of_light = 299792458
vacuum_permeability = 4 * math.pi * 1e-7
vacuum_permittivity = 1 / speed_of_light**2 / vacuum_permeability
cell_size = 10e3
time_step = 0.99 * cell_size / (math.sqrt(3) * speed_of_light)
step_count = 100
sample_steps = (30, 60, step_count)
pml_layer_count = 4
box_domain_xyz_lengths = (10 * cell_size, 9 * cell_size, 8 * cell_size)  # m, between the layers of the box
# nodes between the PML of the reference and the outer layer of the box
free_node_count = 4
source_length = 3  # nodes
source_peak_step = 35
source_width = 10  # steps
source_amplitude = 1e5  # A
largest_allowed_error = 1e-6  # relative to the largest field value of the reference

cases = {
    "x_low": ["x_low"],
    "x_high": ["x_high"],
    "y_low": ["y_low"],
    "y_high": ["y_high"],
    "z_low": ["z_low"],
    "z_high": ["z_high"],
    "x_low and y_low": ["x_low", "y_low"],
    "x_high and z_high": ["x_high", "z_high"],
    "all six faces": list(fdtd.face_names),
}


def create_materials(grid_shape):
    """Ground with random variations in the lower half, random permittivity, per axis."""
    random_generator = np.random.default_rng(0)
    ground = np.zeros(grid_shape)
    ground[:, :, : grid_shape[2] // 2] = 0.01
    conductivity = tuple(
        ground * random_generator.uniform(0.5, 1.5, grid_shape) for _ in range(3)
    )
    relative_permittivity = tuple(
        random_generator.uniform(1, 4, grid_shape) for _ in range(3)
    )
    return conductivity, relative_permittivity


def run_box(simulation_grid, boundary_condition_data_per_face, materials, add_sources_hook, keep_fields):
    """The time loop of run_simulation; keep_fields(gpu_solver_pointer, n) sees E^n, H^{n+1/2}."""
    gpu_solver_pointer = fdtd.create_simulation()
    fdtd.set_vacuum(gpu_solver_pointer, vacuum_permeability, vacuum_permittivity)
    fdtd.set_pml(
        gpu_solver_pointer,
        layer_count=simulation_grid.pml_layer_count,
        pml_alpha_max=1e-8,
        grading_order=3,
        alpha_grading_order=1,
        kappa_max=1,
        sigma_max_factor=0.8,
    )
    fdtd.set_boundary_conditions(gpu_solver_pointer, simulation_grid.boundary_condition_per_face)
    fdtd.set_grid(gpu_solver_pointer, cell_size, time_step, simulation_grid.shape)
    for axis, conductivity, relative_permittivity in zip("xyz", *materials):
        fdtd.set_conductivity(gpu_solver_pointer, axis, conductivity)
        fdtd.set_relative_permittivity(gpu_solver_pointer, axis, relative_permittivity)
    fdtd.prepare_time_stepping(gpu_solver_pointer)
    for step in range(step_count + 1):
        fdtd.update_magnetic_field(gpu_solver_pointer)
        solver.update_bc_magnetic_field(gpu_solver_pointer, boundary_condition_data_per_face, step)
        keep_fields(gpu_solver_pointer, step)
        if step == step_count:
            break
        fdtd.update_electric_field(gpu_solver_pointer)
        solver.update_bc_electric_field(gpu_solver_pointer)
        if add_sources_hook is not None:
            add_sources_hook(gpu_solver_pointer, step)
    fdtd.delete_simulation(gpu_solver_pointer)


def create_source_hook(position, current_axis, pulse):
    """add_sources_hook: a current of source_length nodes along current_axis around position."""
    first_node = list(position)
    first_node[current_axis] -= source_length // 2
    shape = [1, 1, 1]
    shape[current_axis] = source_length

    def add_sources_hook(gpu_solver_pointer, step):
        fdtd.add_current_density(
            gpu_solver_pointer,
            "xyz"[current_axis],
            first_node,
            np.full(shape, pulse[step] / cell_size**2),
        )

    return add_sources_hook


def compare_box_with_reference(pmc_faces):
    """Largest difference between the box and the reference inside the box, relative to the
    largest field value of the reference, over the sample steps, E and H."""
    boundary_condition_per_face = {
        face: "pmc" if face in pmc_faces else "pml" for face in fdtd.face_names
    }
    box_grid = grid.Grid(
        cell_size,
        box_domain_xyz_lengths,
        **{f"boundary_condition_{face}": bc for face, bc in boundary_condition_per_face.items()},
        pml_layer_count=pml_layer_count,
    )
    box_shape = box_grid.shape
    # the reference is the box inside a larger all-PML grid, with extra nodes outside the PMC faces
    extra_nodes = pml_layer_count + free_node_count
    extra_low = [extra_nodes if f"{axis}_low" in pmc_faces else 0 for axis in "xyz"]
    extra_high = [extra_nodes if f"{axis}_high" in pmc_faces else 0 for axis in "xyz"]
    reference_shape = tuple(
        count + low + high for count, low, high in zip(box_shape, extra_low, extra_high)
    )
    reference_grid = grid.Grid(
        cell_size,
        tuple((count - 2 * pml_layer_count) * cell_size for count in reference_shape),
        **{f"boundary_condition_{face}": "pml" for face in fdtd.face_names},
        pml_layer_count=pml_layer_count,
    )
    box_in_reference = tuple(
        slice(low, low + count) for low, count in zip(extra_low, box_shape)
    )
    materials = create_materials(reference_shape)

    # the source lies in the free nodes beyond the first PMC face, at the middle of the other axes
    first_face = pmc_faces[0]
    face_axis = "xyz".index(first_face[0])
    source_position = [count // 2 + 1 for count in reference_shape]
    if first_face.endswith("low"):
        source_position[face_axis] = extra_low[face_axis] - free_node_count // 2
    else:
        source_position[face_axis] = (
            extra_low[face_axis] + box_shape[face_axis] + free_node_count // 2
        )
    current_axis = 0 if face_axis != 0 else 1
    pulse = source_amplitude * np.exp(
        -(((np.arange(step_count) + 0.5 - source_peak_step) / source_width) ** 2)
    )

    magnetic_history = []  # H^{n+1/2} of every step of the reference
    reference_samples = {}

    def keep_reference(gpu_solver_pointer, step):
        magnetic_field = solver.read_vector_field(gpu_solver_pointer, "H")
        magnetic_history.append(magnetic_field)
        if step in sample_steps:
            reference_samples[step] = (
                solver.read_vector_field(gpu_solver_pointer, "E")[
                    (slice(None), *box_in_reference)
                ],
                magnetic_field[(slice(None), *box_in_reference)],
            )

    run_box(
        reference_grid,
        {},
        materials,
        create_source_hook(source_position, current_axis, pulse),
        keep_reference,
    )

    def create_face_data(face):
        axis = "xyz".index(face[0])
        first_axis, second_axis = [other for other in range(3) if other != axis]
        slab_in_box = 0 if face.endswith("low") else box_shape[axis] - 2
        index = list(box_in_reference)
        index[axis] = slab_in_box + extra_low[axis]

        def data(step):
            magnetic_field = magnetic_history[step]
            return (
                magnetic_field[first_axis][tuple(index)],
                magnetic_field[second_axis][tuple(index)],
            )

        return data

    box_samples = {}

    def keep_box(gpu_solver_pointer, step):
        if step in sample_steps:
            box_samples[step] = (
                solver.read_vector_field(gpu_solver_pointer, "E"),
                solver.read_vector_field(gpu_solver_pointer, "H"),
            )

    run_box(
        box_grid,
        {face: create_face_data(face) for face in pmc_faces},
        tuple(
            tuple(array[box_in_reference] for array in axis_materials)
            for axis_materials in materials
        ),
        None,
        keep_box,
    )

    # from wall to wall (nodes 1 ... N - 2) on the PMC axes, the whole grid on the PML axes
    compared = []
    for axis, node_count in zip("xyz", box_shape):
        first = 1 if f"{axis}_low" in pmc_faces else 0
        last = node_count - 1 if f"{axis}_high" in pmc_faces else node_count
        compared.append(slice(first, last))
    largest_error = 0.0
    for step in sample_steps:
        for reference_field, box_field in zip(
            reference_samples[step], box_samples[step]
        ):
            difference = np.abs(
                reference_field[(slice(None), *compared)]
                - box_field[(slice(None), *compared)]
            ).max()
            largest_error = max(
                largest_error, difference / np.abs(reference_field).max()
            )
    return largest_error


if __name__ == "__main__":
    for case_name, case_faces in cases.items():
        error = compare_box_with_reference(case_faces)
        print(
            f"PMC on {case_name:<18} {error:.1e}  "
            f"{'OK' if error < largest_allowed_error else 'FAILED'}"
        )
