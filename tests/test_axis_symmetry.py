"""x, y, z are equivalent: in a uniform cube with PML on every face, the same line current along
x, y or z, across the whole domain, gives the same fields up to a permutation of the axes.
Rebuild the solver with src/build_library.sh first."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import time_stepping  # noqa: E402
from utils import grid, sources  # noqa: E402

cell_size = 1.0
time_step = 0.99 * cell_size / np.sqrt(3)  # speed of light 1
step_count = 200
cube_grid = grid.Grid(
    cell_size=cell_size,
    domain_xyz_lengths=(16 * cell_size,) * 3,
    boundary_condition_x_low="pml",
    boundary_condition_x_high="pml",
    boundary_condition_y_low="pml",
    boundary_condition_y_high="pml",
    boundary_condition_z_low="pml",
    boundary_condition_z_high="pml",
    pml_layer_count=8,
)


def run_line_current(current_axis):
    """E and B at the last step, for a line current along current_axis through the cube center."""
    center_node = cube_grid.shape[0] // 2
    box_indices = [center_node] * 6
    box_indices[2 * current_axis] = 0
    box_indices[2 * current_axis + 1] = cube_grid.shape[0] - 2
    current_times = (np.arange(step_count) + 0.5) * time_step
    saved_fields = []
    time_stepping.run_simulation(
        vacuum_permeability=1.0,
        vacuum_permittivity=1.0,
        conductivity=(0.0,) * 3,
        relative_permittivity=(1.0,) * 3,
        add_sources_hook=sources.make_box_current_hook(
            current_axis="xyz"[current_axis],
            box_indices=box_indices,
            current_series=np.exp(-(((current_times - 20) / 6) ** 2)),
            cell_size=cell_size,
        ),
        grid=cube_grid,
        time_step=time_step,
        step_count=step_count,
        boundary_condition_data_per_face={},
        alpha_max=1e-8,
        pml_grading_order=3,
        pml_alpha_grading_order=1,
        pml_kappa_max=1,
        pml_sigma_max_factor=0.8,
        steps_between_progress_prints=step_count,
        steps_between_output_saves=20,
        save_output=lambda time_step_idx, E, B: saved_fields.append((E, B)),
    )
    return np.array(saved_fields)  # (output step, E or B, component, i, j, k)


def rotate_to_x(fields, current_axis):
    """Cyclic permutation of the axes that brings current_axis to x."""
    axis_order = [(axis + current_axis) % 3 for axis in range(3)]
    return fields[:, :, axis_order].transpose(0, 1, 2, *(3 + axis for axis in axis_order))


if __name__ == "__main__":
    fields_x = run_line_current(0)
    for current_axis in (1, 2):
        fields = rotate_to_x(run_line_current(current_axis), current_axis)
        difference = np.abs(fields - fields_x).max() / np.abs(fields_x).max()
        print(f"current along {'xyz'[current_axis]} against x: {difference:.1e}")
        assert difference < 1e-5, "the axes are not equivalent"
