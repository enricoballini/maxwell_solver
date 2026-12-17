# ruff: noqa: I001
import functools
import math
import os
import time

import domain  # puts the folder of src and utils on the path
import h5py
import numpy as np
from src import fdtd, time_stepping
from utils import preprocess, snapshots

# problem setup and data: ---------------------------------------------------

speed_of_light = 299792458  # m/s
vacuum_permeability = 4 * math.pi * 1e-7  # H/m
vacuum_permittivity = 1 / speed_of_light**2 / vacuum_permeability  # F/m
relative_permittivity = 1

# time
time_step = 0.99 * domain.cell_size / (math.sqrt(3) * speed_of_light)  # s
step_count = 300_000

# PML
alpha_max = 1e-8
pml_grading_order = 3
pml_alpha_grading_order = 1
pml_kappa_max = 1
pml_sigma_max_factor = 0.8

# line current
current_peak = 100e3  # A
current_peak_time = 5  # s
current_fwhm = 10  # s
current_axis = "x"
current_indices = [
    0,
    domain.grid.shape[0] - 2,
    139,
    139,
    26,
    26,
]  # i0, i1, j0, j1, k0, k1

# ground
soil_labels_file = "data/250x280gem.h5"
soil_materials_file = "data/cond_250x280_materials.txt"
air_conductivity = 0.0  # S/m

# output
progress_interval = 1000  # steps
snapshot_interval = 10_000  # steps


def create_ground_conductivity(soil_labels_file, soil_materials_file, cell_size):
    """Conductivity (S/m) of the ground nodes: (nodes along x, along y, ground layers)."""
    with h5py.File(soil_labels_file) as soil_file:
        assert (soil_file.attrs["dx_dy_dz"] == cell_size).all()
        soil_labels = soil_file["data"][:]
    # columns of the gprMax materials file: #material: eps_r sigma mu_r sigma_m ID
    conductivity_by_label = np.loadtxt(soil_materials_file, usecols=2, comments=None)
    return conductivity_by_label[soil_labels]


def create_conductivity(ground_conductivity, air_conductivity, grid):
    """Conductivity (S/m) of the x, y and z edges on the whole grid.

    Shape (3, *grid.shape). Air above the ground; the x and y edges on the surface plane
    lie between the top layer and the air and get their mean. The ground covers the whole
    grid along x and y, boundary layers included.
    """
    ground_layer_count = ground_conductivity.shape[2]
    air_layer_count = grid.shape[2] - ground_layer_count

    air_layers = np.full((*grid.shape[:2], air_layer_count), air_conductivity)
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
    # no plots here (the cluster has no graphics): postprocess.py turns the data into ParaView files

    preprocess.check_domain_lengths(
        (domain.domain_x_length, domain.domain_y_length, domain.domain_z_length),
        domain.cell_size,
    )
    preprocess.check_alpha_max(alpha_max)
    preprocess.check_time_step(
        time_step,
        domain.cell_size,
        (relative_permittivity,) * 3,
        vacuum_permeability,
        vacuum_permittivity,
    )

    source_current = create_source(
        step_count, time_step, current_peak, current_peak_time, current_fwhm
    )
    np.savez("results/source.npz", dt=time_step, g=source_current)
    ground_conductivity = create_ground_conductivity(
        soil_labels_file, soil_materials_file, domain.cell_size
    )
    conductivity = create_conductivity(
        ground_conductivity, air_conductivity, domain.grid
    )

    tic = time.time()
    time_stepping.run_simulation(
        cell_size=domain.cell_size,
        time_step=time_step,
        vacuum_permeability=vacuum_permeability,
        vacuum_permittivity=vacuum_permittivity,
        step_count=step_count,
        grid_shape=domain.grid.shape,
        pml_layer_count=domain.pml_size,
        alpha_max=alpha_max,
        first_ex_edge_with_pml_memory=0,
        pml_grading_order=pml_grading_order,
        pml_alpha_grading_order=pml_alpha_grading_order,
        pml_kappa_max=pml_kappa_max,
        pml_sigma_max_factor=pml_sigma_max_factor,
        conductivity=conductivity,
        relative_permittivity=(relative_permittivity,) * 3,
        face_types=domain.grid.face_types,
        face_data={},
        before_magnetic_update_hook=time_stepping.make_progress_and_snapshot_hook(
            step_count=step_count,
            progress_interval=progress_interval,
            snapshot_interval=snapshot_interval,
            save_snapshot=functools.partial(
                snapshots.save_fields, output_folder="results"
            ),
        ),
        after_magnetic_update_hook=time_stepping.do_nothing_hook,
        add_sources_hook=time_stepping.make_box_current_hook(
            current_axis=current_axis,
            box_indices=current_indices,
            current_series=source_current,
            cell_size=domain.cell_size,
        ),
    )
    print("Elapsed time is %f seconds." % (time.time() - tic))

    fdtd.reset_gpu()

    print("Done!")
