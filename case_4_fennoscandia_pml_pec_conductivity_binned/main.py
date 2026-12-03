import math
import os
import sys
import time

import h5py
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import fdtd, time_stepping  # noqa: E402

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
alpha_max = 1e-8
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
current_indices = [0, grid_shape[0] - 2, 139, 139, 26, 26]  # i0, i1, j0, j1, k0, k1

# ground
soil_labels_file = "data/250x280gem.h5"
soil_materials_file = "data/cond_250x280_materials.txt"

# output
progress_interval = 1000  # steps
snapshot_interval = 10_000  # steps


def create_ground_conductivity():
    """Conductivity (S/m) of the ground nodes: (nodes along x, along y, ground layers)."""
    with h5py.File(soil_labels_file) as soil_file:
        assert (soil_file.attrs["dx_dy_dz"] == cell_size).all()
        soil_labels = soil_file["data"][:]
    # columns of the gprMax materials file: #material: eps_r sigma mu_r sigma_m ID
    conductivity_by_label = np.loadtxt(soil_materials_file, usecols=2, comments=None)
    return conductivity_by_label[soil_labels]


def create_conductivity(ground_conductivity):
    """sigma_horizontal (x and y edges), sigma_vertical (z edges) in S/m on the whole grid.

    Zero above the ground; the horizontal edges on the surface plane get half of the top layer.
    """
    ground_layer_count = ground_conductivity.shape[2]
    sigma_vertical = np.zeros(grid_shape)
    sigma_vertical[:, :, :ground_layer_count] = ground_conductivity
    sigma_horizontal = sigma_vertical.copy()
    sigma_horizontal[:, :, ground_layer_count] = ground_conductivity[:, :, -1] / 2
    return sigma_horizontal, sigma_vertical


def create_source():
    """Line current (A) at t_{n+1/2}, n = 0 ... step_count - 1."""
    return current_peak * np.exp(
        -((np.arange(step_count) * time_step + time_step / 2 - current_peak_time) ** 2)
        / (2 * (current_fwhm / 4 / 2.355) ** 2)
    )


def save_fields(simulation, iteration):
    np.savez(
        f"results/fields_{iteration:06d}.npz",
        step=iteration,
        **{
            name: fdtd.read_field(simulation, name)
            for name in ["Ex", "Ey", "Ez", "Hx", "Hy", "Hz"]
        },
    )


if __name__ == "__main__":
    fdtd.reset_gpu()
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    os.makedirs("results", exist_ok=True)
    # no plots here (the cluster has no graphics): postprocess.py turns the data into ParaView files

    source_current = create_source()
    np.savez("results/source.npz", dt=time_step, g=source_current)
    sigma_horizontal, sigma_vertical = create_conductivity(create_ground_conductivity())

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
        first_ex_edge_with_pml_memory=0,
        pml_grading_order=pml_grading_order,
        pml_alpha_grading_order=pml_alpha_grading_order,
        pml_kappa_max=pml_kappa_max,
        pml_sigma_max_factor=pml_sigma_max_factor,
        conductivity=(sigma_horizontal, sigma_horizontal, sigma_vertical),
        relative_permittivity=(relative_permittivity,) * 3,
        before_magnetic_update=time_stepping.make_progress_and_snapshot_hook(
            step_count=step_count,
            progress_interval=progress_interval,
            snapshot_interval=snapshot_interval,
            save_snapshot=save_fields,
        ),
        after_magnetic_update=time_stepping.do_nothing,
        add_sources=time_stepping.make_box_current_hook(
            current_axis=current_axis,
            box_indices=current_indices,
            current_series=source_current,
            cell_size=cell_size,
        ),
    )
    print("Elapsed time is %f seconds." % (time.time() - tic))

    fdtd.reset_gpu()

    print("Done!")
