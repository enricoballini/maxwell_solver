import functools
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import fdtd, time_stepping  # noqa: E402
from utils import snapshots  # noqa: E402

# problem setup and data: ---------------------------------------------------

speed_of_light = 299792458  # m/s
vacuum_permeability = 4 * math.pi * 1e-7  # H/m
vacuum_permittivity = 1 / speed_of_light**2 / vacuum_permeability  # F/m
relative_permittivity = 1

# grid
cell_size = 10_000  # m
domain_x_length = 2_300_000  # m, between the PML layers
domain_y_length = 2_600_000  # m
domain_z_length = 300_000  # m
time_step = 0.99 * cell_size / (math.sqrt(3) * speed_of_light)  # s
step_count = 300_000

# PML
pml_size = 10  # cells on every side
alpha_max = 0.08
pml_grading_order = 3
pml_alpha_grading_order = 1
pml_kappa_max = 1
pml_sigma_max_factor = 0.8
grid_shape = tuple(
    round(length / cell_size) + 2 * pml_size
    for length in (domain_x_length, domain_y_length, domain_z_length)
)

# line current
current_peak = 100e3  # A
current_peak_time = 5  # s
current_fwhm = 10  # s
current_axis = "x"
current_indices = [1, 249, 139, 139, 26, 26]  # i0, i1, j0, j1, k0, k1

# ground: the layers k < ground_layer_count, the surface plane is k = ground_layer_count
# x nodes before gradient_first_node: left_conductivity; from gradient_end_node on:
# right_conductivity; in between left_conductivity divided by gradient_factor per node
ground_layer_count = 16
left_conductivity = 0.01586  # S/m
right_conductivity = 0.001  # S/m
gradient_first_node = 108
gradient_end_node = 135
gradient_factor = 1.1
air_conductivity = 0.0  # S/m

# output
progress_interval = 1000  # steps
snapshot_interval = 1000  # steps


def create_ground_conductivity(
    grid_shape,
    ground_layer_count,
    left_conductivity,
    right_conductivity,
    gradient_first_node,
    gradient_end_node,
    gradient_factor,
):
    """Conductivity (S/m) of the ground layers.

    Shape (nodes along x, nodes along y, layers).
    """
    ground_conductivity = np.zeros((*grid_shape[:2], ground_layer_count))
    ground_conductivity[:gradient_first_node] = left_conductivity
    ground_conductivity[gradient_end_node:] = right_conductivity
    factor = gradient_factor
    for node in range(gradient_first_node, gradient_end_node):
        ground_conductivity[node] = left_conductivity / factor
        factor = factor * gradient_factor
    return ground_conductivity


def create_conductivity(ground_conductivity, grid_shape, air_conductivity):
    """Conductivity (S/m) of the x, y and z edges on the whole grid.

    Shape (3, nodes along x, nodes along y, nodes along z). Air above the ground; the x
    and y edges on the surface plane lie between the top layer and the air and get their
    mean. The ground covers the whole grid along x and y, PML included.
    """
    ground_layer_count = ground_conductivity.shape[2]
    air_layer_count = grid_shape[2] - ground_layer_count

    air_layers = np.full((*grid_shape[:2], air_layer_count), air_conductivity)
    grid_layers = np.concatenate([ground_conductivity, air_layers], axis=2)
    conductivity = np.stack([grid_layers] * 3)
    x_edges, y_edges = conductivity[:2]
    surface_conductivity = (ground_conductivity[:, :, -1] + air_conductivity) / 2
    x_edges[:, :, ground_layer_count] = surface_conductivity
    y_edges[:, :, ground_layer_count] = surface_conductivity
    return conductivity


def create_source(step_count, time_step, current_peak, current_peak_time, current_fwhm):
    """Gaussian line current (A) at t_{n+1/2}, n = 0 ... step_count - 1."""
    fwhm_per_standard_deviation = 2.355  # of a Gaussian: 2 sqrt(2 ln 2)
    standard_deviation = current_fwhm / 4 / fwhm_per_standard_deviation  # s
    current_times = np.arange(step_count) * time_step + time_step / 2  # s
    return current_peak * np.exp(
        -((current_times - current_peak_time) ** 2) / (2 * standard_deviation**2)
    )


if __name__ == "__main__":
    fdtd.reset_gpu()
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    os.makedirs("results", exist_ok=True)
    # no plots here (the cluster has no graphics): postprocess.py plots the data

    source_current = create_source(
        step_count, time_step, current_peak, current_peak_time, current_fwhm
    )
    np.savez("results/source.npz", dt=time_step, g=source_current)
    ground_conductivity = create_ground_conductivity(
        grid_shape,
        ground_layer_count,
        left_conductivity,
        right_conductivity,
        gradient_first_node,
        gradient_end_node,
        gradient_factor,
    )
    conductivity = create_conductivity(
        ground_conductivity, grid_shape, air_conductivity
    )

    tic = time.time()
    time_stepping.run_simulation(
        cell_size=cell_size,
        time_step=time_step,
        vacuum_permeability=vacuum_permeability,
        vacuum_permittivity=vacuum_permittivity,
        step_count=step_count,
        grid_shape=grid_shape,
        domain_lengths=(domain_x_length, domain_y_length, domain_z_length),
        pml_layer_count=pml_size,
        alpha_max=alpha_max,
        first_ex_edge_with_pml_memory=1,
        pml_grading_order=pml_grading_order,
        pml_alpha_grading_order=pml_alpha_grading_order,
        pml_kappa_max=pml_kappa_max,
        pml_sigma_max_factor=pml_sigma_max_factor,
        conductivity=conductivity,
        relative_permittivity=(relative_permittivity,) * 3,
        face_types={face: "pml" for face in fdtd.face_names},
        face_data={},
        before_magnetic_update_hook=time_stepping.make_progress_and_snapshot_hook(
            step_count=step_count,
            progress_interval=progress_interval,
            snapshot_interval=snapshot_interval,
            save_snapshot=functools.partial(
                snapshots.save_surface_fields,
                output_folder="results",
                surface_index=ground_layer_count,
            ),
        ),
        after_magnetic_update_hook=time_stepping.do_nothing_hook,
        add_sources_hook=time_stepping.make_box_current_hook(
            current_axis=current_axis,
            box_indices=current_indices,
            current_series=source_current,
            cell_size=cell_size,
        ),
    )
    print("Elapsed time is %f seconds." % (time.time() - tic))

    fdtd.reset_gpu()

    print("Done!")
