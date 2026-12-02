import math
import os
import sys
import time

import config
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.simFDTD import reset_gpuDevice, simFDTD  # noqa: E402


def TypeInt(x):
    x = np.int32(x)
    return x


def TypeReal(x):
    x = np.single(x)
    return x


def create_simulation(cell_size, time_step, step_count, grid_shape):
    P = simFDTD("CreateSimulation")
    simFDTD(
        "SetPML", P, TypeInt([config.pml_layer_count, 0]), TypeReal([config.alpha_max])
    )
    simFDTD(
        "SetConst",
        P,
        TypeReal([config.center_frequency, cell_size, time_step]),
        TypeInt([step_count, *grid_shape, config.antenna_count]),
    )
    # flags 1-3: conductivity, 4-6: relative permittivity, each for Ex, Ey, Ez
    for flag, value in enumerate(
        [config.conductivity] * 3 + [config.relative_permittivity] * 3, start=1
    ):
        simFDTD(
            "UpdateMaterial",
            P,
            TypeInt(flag),
            TypeReal(np.full(math.prod(grid_shape), value)),
        )
    simFDTD("ReadySimulation", P)
    simFDTD("UpdateCuda", P)
    simFDTD("ResetFieldAll", P)
    return P


def read_vector_field(P, grid_shape, flags):
    return np.array(
        [
            np.reshape(
                simFDTD(
                    "OutputVis", P, np.uint32(math.prod(grid_shape)), np.int32(flag)
                ),
                grid_shape,
                order="F",
            )
            for flag in flags
        ]
    )


def run_simulation(space_refinement, time_refinement, save_full_fields=False):
    cell_size = config.cell_size / space_refinement
    time_step = config.time_step / time_refinement
    step_count = config.step_count * time_refinement
    grid_shape = config.grid_shape(space_refinement)
    assert time_refinement >= space_refinement, "time step above the stability limit"
    assert (config.sheet_z / cell_size).is_integer(), "sheet not on J_x nodes"
    current_positions = [
        config.node_positions(cell_size, [np.arange(n) for n in grid_shape], offset)
        for offset in config.electric_offsets
    ]
    whole_grid = TypeInt([bound for n in grid_shape for bound in (0, n - 1)])
    error_region = np.ix_(range(3), *config.error_nodes(space_refinement))

    P = create_simulation(cell_size, time_step, step_count, grid_shape)
    E_samples, B_samples = [], []
    tic = time.time()
    for step in range(step_count + 1):
        is_sample = step > 0 and step % time_refinement == 0
        if is_sample:
            previous_H = read_vector_field(P, grid_shape, [4, 5, 6])  # H^{n-1/2}
        simFDTD("UpdateH_All", P)
        simFDTD("UpdateH_PML", P)
        if is_sample:
            E = read_vector_field(P, grid_shape, [1, 2, 3])  # E^n
            B = (  # B^n
                config.vacuum_permeability
                * (previous_H + read_vector_field(P, grid_shape, [4, 5, 6]))
                / 2
            )
            E_samples.append(E[error_region][:, 0])
            B_samples.append(B[error_region][:, 0])
            if save_full_fields:
                np.savez(
                    config.fields_file(space_refinement, step // time_refinement),
                    E=E,
                    B=B,
                )
        if step == step_count:
            break
        simFDTD("UpdateE_All", P)
        simFDTD("UpdateE_PML", P)
        for component, positions in enumerate(current_positions):
            current_density = config.source_current(  # J^{n+1/2}
                *positions, (step + 0.5) * time_step, cell_size
            )[component]
            if current_density.any():
                simFDTD(
                    "AddCurrents",
                    P,
                    TypeInt(component + 1),
                    whole_grid,
                    TypeReal(current_density.flatten(order="F")),
                )
    simFDTD("DeleteSimulation", P)

    np.savez(
        config.run_file(space_refinement, time_refinement), E=E_samples, B=B_samples
    )
    print(
        f"cell size {cell_size / 1e3:g} km, time step {time_step * 1e6:.3g} us: "
        f"grid {grid_shape}, {step_count} steps, {time.time() - tic:.1f} s",
        flush=True,
    )


if __name__ == "__main__":
    reset_gpuDevice()
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    os.makedirs("results", exist_ok=True)

    tic = time.time()
    for space_refinement in config.space_refinements:
        run_simulation(
            space_refinement, config.space_study_time_refinement, save_full_fields=True
        )
    for time_refinement in [*config.time_refinements, config.reference_time_refinement]:
        run_simulation(config.time_study_space_refinement, time_refinement)
    print("Elapsed time is %f seconds." % (time.time() - tic))

    reset_gpuDevice()

    print("Done!")
