import os
import sys
import time

import config
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import fdtd  # noqa: E402


def create_simulation(cell_size, time_step, grid_shape):
    simulation = fdtd.create_simulation()
    fdtd.set_pml(
        simulation,
        config.pml_layer_count,
        config.alpha_max,
        first_ex_edge_with_pml_memory=0,
    )
    fdtd.set_grid(simulation, cell_size, time_step, grid_shape)
    for axis in "xyz":
        fdtd.set_conductivity(simulation, axis, config.conductivity)
        fdtd.set_relative_permittivity(simulation, axis, config.relative_permittivity)
    fdtd.prepare_time_stepping(simulation)
    return simulation


def read_vector_field(simulation, field_symbol):
    return np.array(
        [fdtd.read_field(simulation, field_symbol + axis) for axis in "xyz"]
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
    error_region = np.ix_(range(3), *config.error_nodes(space_refinement))

    simulation = create_simulation(cell_size, time_step, grid_shape)
    E_samples, B_samples = [], []
    tic = time.time()
    for step in range(step_count + 1):
        is_sample = step > 0 and step % time_refinement == 0
        if is_sample:
            previous_H = read_vector_field(simulation, "H")  # H^{n-1/2}
        fdtd.update_magnetic_field(simulation)
        fdtd.add_pml_correction_to_magnetic_field(simulation)
        if is_sample:
            E = read_vector_field(simulation, "E")  # E^n
            B = (  # B^n
                config.vacuum_permeability
                * (previous_H + read_vector_field(simulation, "H"))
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
        fdtd.update_electric_field(simulation)
        fdtd.add_pml_correction_to_electric_field(simulation)
        for component, positions in enumerate(current_positions):
            current_density = config.source_current(  # J^{n+1/2}
                *positions, (step + 0.5) * time_step, cell_size
            )[component]
            if current_density.any():
                fdtd.add_current_density(
                    simulation, "xyz"[component], (0, 0, 0), current_density
                )
    fdtd.delete_simulation(simulation)

    np.savez(
        config.run_file(space_refinement, time_refinement), E=E_samples, B=B_samples
    )
    print(
        f"cell size {cell_size / 1e3:g} km, time step {time_step * 1e6:.3g} us: "
        f"grid {grid_shape}, {step_count} steps, {time.time() - tic:.1f} s",
        flush=True,
    )


if __name__ == "__main__":
    fdtd.reset_gpu()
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

    fdtd.reset_gpu()

    print("Done!")
