import json
import math
import os
import sys
import time

import config
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.simFDTD import simFDTD, reset_gpuDevice  # noqa: E402


from pdb import set_trace as st


def FDTD_solver(P, timeSteps, FullGPU):
    for i in range(0, timeSteps):
        simFDTD("UpdateH_All", P)
        simFDTD("UpdateH_PML", P)
        simFDTD("UpdateE_All", P)
        simFDTD("UpdateE_PML", P)


def FDTD_solverRe(P, timeSteps, FullGPU):
    for i in range(0, timeSteps):
        simFDTD("UpdateH_All", P)
        # UpdateH_PlaneWave(P,TypeInt([i,1]))
        simFDTD("UpdateH_PlaneWave", P, TypeInt([i, 2]))
        # UpdateH_PlaneWave(P,TypeInt([i,3]))

        simFDTD("UpdateH_PML", P)
        simFDTD("UpdateE_All", P)
        # UpdateE_PlaneWave(P,TypeInt([i,1]))
        simFDTD("UpdateE_PlaneWave", P, TypeInt([i, 2]))
        # UpdateE_PlaneWave(P,TypeInt([i,3]))

        simFDTD("UpdateE_PML", P)


def TypeInt(x):
    x = np.int32(x)
    return x


def TypeReal(x):
    x = np.single(x)
    return x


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
        -((np.arange(step_count) * time_step - current_peak_time) ** 2)
        / (2 * (current_fwhm / 4 / 2.355) ** 2)
    )


if __name__ == "__main__":
    reset_gpuDevice()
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

    # FDTD
    P = simFDTD("CreateSimulation")
    simFDTD("SetPML", P, TypeInt([config.pml_size, 0]), TypeReal([config.alpha_max]))
    simFDTD(
        "SetConst",
        P,
        TypeReal([config.center_frequency, config.cell_size, config.time_step]),
        TypeInt([config.step_count, *config.grid_shape, config.antenna_count]),
    )
    simFDTD("SetSource", P, TypeReal(source_current))

    simFDTD(
        "UpdateMaterial", P, TypeInt(1), TypeReal(sigma_horizontal.flatten(order="F"))
    )
    simFDTD(
        "UpdateMaterial", P, TypeInt(2), TypeReal(sigma_horizontal.flatten(order="F"))
    )
    simFDTD(
        "UpdateMaterial", P, TypeInt(3), TypeReal(sigma_vertical.flatten(order="F"))
    )
    simFDTD("UpdateMaterial", P, TypeInt(4), TypeReal(eps_inf.flatten(order="F")))
    simFDTD("UpdateMaterial", P, TypeInt(5), TypeReal(eps_inf.flatten(order="F")))
    simFDTD("UpdateMaterial", P, TypeInt(6), TypeReal(eps_inf.flatten(order="F")))

    simFDTD("ReadySimulation", P)

    simFDTD("UpdateCuda", P)

    simFDTD("ResetFieldAll", P)
    tic = time.time()
    for i in range(0, config.step_count):
        simFDTD("UpdateH_All", P)
        simFDTD("UpdateH_PML", P)
        simFDTD("UpdateE_All", P)
        simFDTD("UpdateE_PML", P)
        simFDTD(
            "AddCurrents",
            P,
            TypeInt([i, config.current_polarization]),
            TypeInt(config.current_indices),
        )

        if np.mod(i, config.progress_interval) == 0:
            print(
                f"step {i}/{config.step_count}, elapsed {time.time() - tic:.1f} s",
                flush=True,
            )
        if np.mod(i, config.snapshot_interval) == 0:
            n_cells = np.uint32(math.prod(config.grid_shape))
            np.savez(
                f"results/fields_{i:06d}.npz",
                step=i,
                **{
                    name: np.reshape(
                        simFDTD("OutputVis", P, n_cells, np.int32(flag)),
                        config.grid_shape,
                        order="F",
                    )
                    for flag, name in enumerate(
                        ["Ex", "Ey", "Ez", "Hx", "Hy", "Hz"], start=1
                    )
                },
            )

    print("Elapsed time is %f seconds." % (time.time() - tic))

    simFDTD("DeleteSimulation", P)

    reset_gpuDevice()

    print("Done!")
