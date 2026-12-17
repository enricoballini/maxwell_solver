# ruff: noqa: I001
import json
import os
import time

import domain  # puts the folder of src and utils on the path
import numpy as np
from scipy.spatial import cKDTree
from src import fdtd, solver
from utils import preprocess, sources

from pdb import set_trace as st

# problem setup and data: ---------------------------------------------------

speed_of_light = 299792458  # m/s
vacuum_permeability = 4 * np.pi * 1e-7  # H/m
vacuum_permittivity = 1 / speed_of_light**2 / vacuum_permeability  # F/m
relative_permittivity = 1

# time
time_step = 0.99 * domain.cell_size / (np.sqrt(3) * speed_of_light)  # s
step_count = 300_000

# PML
alpha_max = 1e-8
pml_grading_order = 3
pml_alpha_grading_order = 1
pml_kappa_max = 1
pml_sigma_max_factor = 0.8

# line current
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
conductivity_file = "data/conduct.json"
air_conductivity = 0.0  # S/m
earth_radius = 6_371_008.8  # m
projection_center_latitude = 63.83  # degrees, Umeå
projection_center_longitude = 20.26  # degrees, Umeå
projection_scale_factor = 1  # length factor at the center

# output
steps_between_output_saves = 10_000  # steps


def nearest_data_point_indices(data_points, cell_size, node_shape):
    """Copied from J. Vaverka's script, k-d tree instead of its loop:
    /home/space2/Vaverka/Heritage/Complet_notes_and_codes/codes/gprMax/Conductivity/conductivity_10km_Final.m
    """
    grid_nodes = cell_size * np.moveaxis(np.indices(node_shape), 0, -1)
    return cKDTree(data_points).query(grid_nodes)[1]


def create_ground_conductivity(
    conductivity_file,
    grid,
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
    domain_center = grid.cell_size * np.array(grid.domain_shape[:2]) / 2  # m
    nearest_data_point = nearest_data_point_indices(
        data_point_positions + domain_center, grid.cell_size, grid.domain_shape[:2]
    )

    # conductance (S) of the six 10 km layers, bottom to top
    layer_conductance = np.array(
        [ground_model[f"Crust{top:02d}_{top + 10}km"] for top in range(50, -1, -10)]
    )
    # water and sediments lie within the top 10 km
    layer_conductance[-1] += np.add(ground_model["Water"], ground_model["Sediments"])
    assert grid.cell_size == 10e3  # one cell per layer
    return np.moveaxis(layer_conductance[:, nearest_data_point] / grid.cell_size, 0, -1)


def create_conductivity(ground_conductivity, air_conductivity, grid):
    """Conductivity (S/m) of the x, y and z edges on the whole grid.

    Shape (3, *grid.shape). Air above the ground; the x and y edges on the surface plane
    lie between the top layer and the air and get their mean. The boundary layers repeat
    the values on the boundary of the physical domain, orthogonal to the boundary.
    """
    ground_layer_count = ground_conductivity.shape[2]
    air_layer_count = grid.domain_shape[2] - ground_layer_count

    # physical domain: the air on top of the ground, the same for the x, y and z edges
    air_layers = np.full((*grid.domain_shape[:2], air_layer_count), air_conductivity)
    domain_layers = np.concatenate([ground_conductivity, air_layers], axis=2)
    domain_conductivity = np.stack([domain_layers] * 3)
    x_edges, y_edges = domain_conductivity[:2]
    surface_conductivity = (ground_conductivity[:, :, -1] + air_conductivity) / 2
    x_edges[:, :, ground_layer_count] = surface_conductivity
    y_edges[:, :, ground_layer_count] = surface_conductivity

    # boundary layers on all six faces of the physical domain, the first axis is not padded
    padding = [(0, 0)] + [grid.layer_counts[axis] for axis in "xyz"]
    return np.pad(domain_conductivity, padding, mode="edge")


def create_source(step_count, time_step):
    """Gaussian line current (A) at t_{n+1/2}, n = 0 ... step_count - 1."""
    current_peak = 100e3  # A
    current_peak_time = 5  # s
    current_fwhm = 10  # s
    fwhm_per_standard_deviation = 2.355  # of a Gaussian: 2 sqrt(2 ln 2)
    standard_deviation = current_fwhm / 4 / fwhm_per_standard_deviation  # s
    current_times = (np.arange(step_count) + 0.5) * time_step  # s
    return current_peak * np.exp(
        -((current_times - current_peak_time) ** 2) / (2 * standard_deviation**2)
    )


def save_output(time_step_idx, electric_field, magnetic_field):
    np.savez(
        f"results/fields_{time_step_idx:06d}.npz",
        step=time_step_idx,
        E=electric_field,
        B=magnetic_field,
    )


if __name__ == "__main__":
    fdtd.reset_gpu()
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    os.makedirs("results", exist_ok=True)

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

    source_current = create_source(step_count, time_step)
    np.savez("results/source.npz", dt=time_step, g=source_current)
    ground_conductivity = create_ground_conductivity(
        conductivity_file,
        domain.grid,
        projection_center_latitude,
        projection_center_longitude,
        projection_scale_factor,
        earth_radius,
    )
    conductivity = create_conductivity(
        ground_conductivity, air_conductivity, domain.grid
    )

    tic = time.time()
    simulation = solver.create_simulation(
        vacuum_permeability=vacuum_permeability,
        vacuum_permittivity=vacuum_permittivity,
        conductivity=conductivity,
        relative_permittivity=(relative_permittivity,) * 3,
        grid=domain.grid,
        time_step=time_step,
        boundary_condition_data_per_face={},
        alpha_max=alpha_max,
        pml_grading_order=pml_grading_order,
        pml_alpha_grading_order=pml_alpha_grading_order,
        pml_kappa_max=pml_kappa_max,
        pml_sigma_max_factor=pml_sigma_max_factor,
        #
        source_current=None,
        add_sources_hook=sources.make_box_current_hook(
            current_axis=current_axis,
            box_indices=current_indices,
            current_series=source_current,
            cell_size=domain.cell_size,
        ),
    )
    for first_step_idx in range(0, step_count, steps_between_output_saves):
        last_step_idx = first_step_idx + steps_between_output_saves
        electric_field, magnetic_field = solver.advance_n_timestep(
            simulation=simulation, n=steps_between_output_saves
        )
        save_output(last_step_idx, electric_field, magnetic_field)
        print(f"step {last_step_idx}/{step_count}, elapsed {time.time() - tic:.1f} s", flush=True)
    solver.delete_simulation(simulation)
    print("Elapsed time is %f seconds." % (time.time() - tic))

    fdtd.reset_gpu()

    print("Done!")
