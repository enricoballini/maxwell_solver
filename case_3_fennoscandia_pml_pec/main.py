import functools
import json
import math
import os
import sys
import time

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import fdtd, time_stepping  # noqa: E402
from utils import preprocess, snapshots  # noqa: E402

from pdb import set_trace as st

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
domain_shape = tuple(
    round(length / cell_size)
    for length in (domain_x_length, domain_y_length, domain_z_length)
)
grid_shape = tuple(cell_count + 2 * pml_size for cell_count in domain_shape)

# line current
current_peak = 100e3  # A
current_peak_time = 5  # s
current_fwhm = 10  # s
current_axis = "x"
current_indices = [0, grid_shape[0] - 2, 139, 139, 26, 26]  # i0, i1, j0, j1, k0, k1

# ground
conductivity_file = "data/conduct.json"
air_conductivity = 0.0  # S/m
earth_radius = 6_371_008.8  # m
projection_center_latitude = 63.83  # degrees, Umeå
projection_center_longitude = 20.26  # degrees, Umeå
projection_scale_factor = 1  # length factor at the center

# output
progress_interval = 1000  # steps
snapshot_interval = 10_000  # steps


def nearest_data_point_indices(data_points, cell_size, node_shape):
    """Copied from J. Vaverka's script, k-d tree instead of its loop:
    /home/space2/Vaverka/Heritage/Complet_notes_and_codes/codes/gprMax/Conductivity/conductivity_10km_Final.m
    """
    grid_nodes = cell_size * np.moveaxis(np.indices(node_shape), 0, -1)
    return cKDTree(data_points).query(grid_nodes)[1]


def create_ground_conductivity(
    conductivity_file,
    domain_shape,
    cell_size,
    projection_center_latitude,
    projection_center_longitude,
    projection_scale_factor,
    earth_radius,
):
    """Conductivity (S/m) of the ground in the physical domain.

    Shape (nodes along x, nodes along y, layers), the bottom layer first.
    """
    # Electrical conductivity models, provided by LTU - Luleå University of Technology - SE, https://creativecommons.org/licenses/by-nc/4.0/.
    # Accessed on 30-11-2026 through the EPOS ICS-C portal (https://www.ics-c.epos-eu.org/), search "Electrical conductivity models".
    # The origin of x and y of the raw data (south-west corner of the model) lies at latitude 50 deg, longitude 0 deg.
    with open(conductivity_file) as file:
        ground_model = json.load(file)["Model"]

    data_point_positions = preprocess.stereographic_projection(
        np.array(ground_model["Latitude"]),
        np.array(ground_model["Longitude"]),
        projection_center_latitude,
        projection_center_longitude,
        projection_scale_factor,
        earth_radius,
    )  # m, the projection center is at (0, 0)
    domain_center = cell_size * np.array(domain_shape[:2]) / 2  # m
    nearest_data_point = nearest_data_point_indices(
        data_point_positions + domain_center, cell_size, domain_shape[:2]
    )

    # conductance (S) of the six 10 km layers, bottom to top
    layer_conductance = np.array(
        [ground_model[f"Crust{top:02d}_{top + 10}km"] for top in range(50, -1, -10)]
    )
    # water and sediments lie within the top 10 km
    layer_conductance[-1] += np.add(ground_model["Water"], ground_model["Sediments"])
    assert cell_size == 10e3  # one cell per layer
    return np.moveaxis(layer_conductance[:, nearest_data_point] / cell_size, 0, -1)


def create_conductivity(ground_conductivity, domain_shape, air_conductivity, pml_size):
    """Conductivity (S/m) of the x, y and z edges on the whole grid.

    Shape (3, nodes along x, nodes along y, nodes along z). Air above the ground; the x
    and y edges on the surface plane lie between the top layer and the air and get their
    mean. The PML repeats the values on the boundary of the physical domain, orthogonal
    to the boundary.
    """
    ground_layer_count = ground_conductivity.shape[2]
    air_layer_count = domain_shape[2] - ground_layer_count

    # physical domain: the air on top of the ground, the same for the x, y and z edges
    air_layers = np.full((*domain_shape[:2], air_layer_count), air_conductivity)
    domain_layers = np.concatenate([ground_conductivity, air_layers], axis=2)
    domain_conductivity = np.stack([domain_layers] * 3)
    x_edges, y_edges = domain_conductivity[:2]
    surface_conductivity = (ground_conductivity[:, :, -1] + air_conductivity) / 2
    x_edges[:, :, ground_layer_count] = surface_conductivity
    y_edges[:, :, ground_layer_count] = surface_conductivity

    # PML on all six faces of the physical domain, the first axis is not padded
    padding = [(0, 0)] + [(pml_size, pml_size)] * 3
    return np.pad(domain_conductivity, padding, mode="edge")


def create_source(step_count, time_step, current_peak, current_peak_time, current_fwhm):
    """Gaussian line current (A) at t_{n+1/2}, n = 0 ... step_count - 1."""
    fwhm_per_standard_deviation = 2.355  # of a Gaussian: 2 sqrt(2 ln 2)
    standard_deviation = current_fwhm / 4 / fwhm_per_standard_deviation  # s
    current_times = (np.arange(step_count) + 0.5) * time_step  # s
    return current_peak * np.exp(
        -((current_times - current_peak_time) ** 2) / (2 * standard_deviation**2)
    )


if __name__ == "__main__":
    fdtd.reset_gpu()
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    os.makedirs("results", exist_ok=True)

    source_current = create_source(
        step_count, time_step, current_peak, current_peak_time, current_fwhm
    )
    np.savez("results/source.npz", dt=time_step, g=source_current)
    ground_conductivity = create_ground_conductivity(
        conductivity_file,
        domain_shape,
        cell_size,
        projection_center_latitude,
        projection_center_longitude,
        projection_scale_factor,
        earth_radius,
    )
    conductivity = create_conductivity(
        ground_conductivity, domain_shape, air_conductivity, pml_size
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
        first_ex_edge_with_pml_memory=0,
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
                snapshots.save_fields, output_folder="results"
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
