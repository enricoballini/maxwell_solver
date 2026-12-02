import json
import os
import sys
import time

import config
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import fdtd, time_stepping  # noqa: E402


from pdb import set_trace as st


def sinusoidal_projection(latitude, longitude):
    """Copied from J. Vaverka's script, in m instead of km:
    /home/space2/Vaverka/Heritage/Complet_notes_and_codes/codes/gprMax/Conductivity/conductivity_10km_Final.m
    """
    x_east = 111320 * (longitude - 15) * np.cos(np.radians(latitude)) + 1073e3
    y_north = 110574 * (latitude - 50)
    return np.column_stack([x_east, y_north])


def nearest_data_point_indices(data_points, cell_size, grid_shape):
    """Copied from J. Vaverka's script, k-d tree instead of its loop:
    /home/space2/Vaverka/Heritage/Complet_notes_and_codes/codes/gprMax/Conductivity/conductivity_10km_Final.m
    """
    grid_nodes = cell_size * np.moveaxis(np.indices(grid_shape), 0, -1)
    return cKDTree(data_points).query(grid_nodes)[1]


def create_ground_conductivity(cell_size, grid_shape, pml_size):
    """Permittivity and conductivity on the grid including the CPML (Convolutional Perfectly Matched Layer) cells."""
    # Electrical conductivity models, provided by LTU - Luleå University of Technology - SE, https://creativecommons.org/licenses/by-nc/4.0/.
    # Accessed on 30-11-2026 through the EPOS Platform (https://www.epos-eu.org/dataportal)
    with open(config.conductivity_file) as conductivity_file:
        ground_model = json.load(conductivity_file)["Model"]
    nearest_data_point = nearest_data_point_indices(
        sinusoidal_projection(
            np.array(ground_model["Latitude"]), np.array(ground_model["Longitude"])
        ),
        cell_size,
        grid_shape[:2],
    )
    # conductance (S) of the six 10 km layers, bottom to top
    layer_conductance = np.array(
        [ground_model[f"Crust{top:02d}_{top + 10}km"] for top in range(50, -1, -10)]
    )
    # water and sediments lie within the top 10 km
    layer_conductance[-1] += np.add(ground_model["Water"], ground_model["Sediments"])
    assert cell_size == 10e3  # one cell per layer
    ground_conductivity = np.moveaxis(
        layer_conductance[:, nearest_data_point] / cell_size, 0, -1
    )
    # the bottom PML repeats the 50-60 km layer
    ground_conductivity = np.pad(
        ground_conductivity, ((0, 0), (0, 0), (pml_size, 0)), mode="edge"
    )
    ground_layers = ground_conductivity.shape[2]
    sigma_vertical = np.zeros(grid_shape)
    sigma_vertical[:, :, :ground_layers] = ground_conductivity
    sigma_horizontal = sigma_vertical.copy()
    sigma_horizontal[:, :, ground_layers] = ground_conductivity[:, :, -1] / 2
    return np.ones(grid_shape), sigma_horizontal, sigma_vertical, ground_conductivity


def create_source(step_count, time_step, current_peak, current_peak_time, current_fwhm):
    return current_peak * np.exp(
        -(((np.arange(step_count) + 0.5) * time_step - current_peak_time) ** 2)  # at t_{n+1/2}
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

    source_current = create_source(
        config.step_count,
        config.time_step,
        config.current_peak,
        config.current_peak_time,
        config.current_fwhm,
    )
    np.savez("results/source.npz", dt=config.time_step, g=source_current)

    eps_inf, sigma_horizontal, sigma_vertical, ground_conductivity = (
        create_ground_conductivity(config.cell_size, config.grid_shape, config.pml_size)
    )
    np.savez(
        "results/setup.npz",
        delX=config.cell_size,
        delT=config.time_step,
        pml_size=config.pml_size,
        surface_index=ground_conductivity.shape[2],
        current_indices=config.current_indices,
        ground_conductivity=ground_conductivity,
    )

    tic = time.time()
    time_stepping.run_simulation(
        cell_size=config.cell_size,
        time_step=config.time_step,
        vacuum_permeability=config.vacuum_permeability,
        vacuum_permittivity=config.vacuum_permittivity,
        step_count=config.step_count,
        grid_shape=config.grid_shape,
        domain_lengths=(
            config.domain_x_length,
            config.domain_y_length,
            config.domain_z_length,
        ),
        pml_layer_count=config.pml_size,
        alpha_max=config.alpha_max,
        first_ex_edge_with_pml_memory=0,
        pml_grading_order=config.pml_grading_order,
        pml_alpha_grading_order=config.pml_alpha_grading_order,
        pml_kappa_max=config.pml_kappa_max,
        pml_sigma_max_factor=config.pml_sigma_max_factor,
        conductivity=(sigma_horizontal, sigma_horizontal, sigma_vertical),
        relative_permittivity=(eps_inf,) * 3,
        before_magnetic_update=time_stepping.make_progress_and_snapshot_hook(
            step_count=config.step_count,
            progress_interval=config.progress_interval,
            snapshot_interval=config.snapshot_interval,
            save_snapshot=save_fields,
        ),
        after_magnetic_update=time_stepping.do_nothing,
        add_sources=time_stepping.make_box_current_hook(
            current_axis=config.current_axis,
            box_indices=config.current_indices,
            current_series=source_current,
            cell_size=config.cell_size,
        ),
    )

    print("Elapsed time is %f seconds." % (time.time() - tic))

    fdtd.reset_gpu()

    print("Done!")
