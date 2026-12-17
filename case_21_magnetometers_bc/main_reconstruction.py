# ruff: noqa: I001
import functools
import os
import time

import domain_reconstruction
import domain_reference
import main_reference
import numpy as np
from src import fdtd, time_stepping
from utils import interpolation, preprocess

# The ground alone with the data of the reference run (main_reference.py) on its top face (PMC), PML on the
# other five faces, no source. compare.py then compares it with the reference.

interpolation_exponent = 4  # p
gradient_correction_factor = 1  # nu
ramp_start_time = (
    0.0  # s, quiet start: B = 0 until here, linear ramp to the first measurement
)
storing_count = 10  # times at which E and B of this run are stored
storing_interval = main_reference.step_count // storing_count  # steps


if __name__ == "__main__":
    fdtd.reset_gpu()
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    os.makedirs("results", exist_ok=True)
    tic = time.time()

    preprocess.check_domain_lengths(
        (
            domain_reconstruction.domain_x_length,
            domain_reconstruction.domain_y_length,
            domain_reconstruction.domain_z_length,
        ),
        domain_reconstruction.cell_size,
    )
    preprocess.check_alpha_max(main_reference.alpha_max)
    preprocess.check_time_step(
        main_reference.time_step,
        domain_reconstruction.cell_size,
        (main_reference.relative_permittivity,) * 3,
        main_reference.vacuum_permeability,
        main_reference.vacuum_permittivity,
    )

    reference_grid = domain_reference.reference_grid
    ground_grid = domain_reconstruction.ground_grid

    ground_conductivity = main_reference.create_ground_conductivity(
        main_reference.conductivity_file,
        reference_grid,
        main_reference.projection_center_latitude,
        main_reference.projection_center_longitude,
        main_reference.projection_scale_factor,
        main_reference.earth_radius,
    )
    ground_surface_z_index = (
        reference_grid.domain_start[2] + ground_conductivity.shape[2]
    )  # k_g
    # the same window and PML as the reference run
    assert ground_grid.cell_size == reference_grid.cell_size
    assert ground_grid.shape[:2] == reference_grid.shape[:2]
    assert ground_grid.pml_layer_count == reference_grid.pml_layer_count
    assert (
        ground_surface_z_index == ground_grid.shape[2] - 2
    )  # the wall of the top face
    station_nodes = main_reference.choose_station_nodes(
        main_reference.station_count,
        main_reference.station_seed,
        reference_grid,
    )
    station_positions = domain_reconstruction.cell_size * (
        station_nodes + 0.5
    )  # m from the node (0, 0)

    # synthetic magnetometers: B of the reference at the stations at the measurement times,
    # and the boundary data on the plane of the top face, from t = 0 (B = 0) to the data
    reference_magnetic_fields = np.load("results/B_reference.npy")
    data = np.array(
        [
            interpolation.sample_stations(
                magnetic_field,
                station_positions,
                ground_surface_z_index,
                domain_reconstruction.cell_size,
            )
            for magnetic_field in reference_magnetic_fields
        ]
    ).astype(float)  # T, shape (times, stations, 3)
    boundary_fields = interpolation.create_boundary_fields(
        data,
        station_positions,
        ground_grid.shape[:2],
        domain_reconstruction.cell_size,
        interpolation_exponent,
        gradient_correction_factor,
        main_reference.vacuum_permeability,
    )

    print("boundary condition run: B_x, B_y from the stations", flush=True)
    reconstructed_electric_fields, reconstructed_magnetic_fields = (
        main_reference.simulate(
            run_simulation=functools.partial(
                main_reference.run_simulation,
                grid_shape=ground_grid.shape,
                conductivity=main_reference.create_conductivity(
                    ground_conductivity,
                    main_reference.air_conductivity,
                    ground_grid,
                ),
                face_types=ground_grid.face_types,
                face_data={
                    "z_high": interpolation.make_boundary_data(
                        main_reference.measurement_times,
                        boundary_fields,
                        ramp_start_time,
                        main_reference.time_step,
                    )
                },
            ),
            add_sources_hook=time_stepping.do_nothing_hook,
            step_count=main_reference.step_count,
            progress_interval=main_reference.progress_interval,
            storing_interval=storing_interval,
            vacuum_permeability=main_reference.vacuum_permeability,
        )
    )
    np.save("results/E_reconstructed.npy", reconstructed_electric_fields)
    np.save("results/B_reconstructed.npy", reconstructed_magnetic_fields)

    fdtd.reset_gpu()

    print(f"Elapsed time is {time.time() - tic:.0f} seconds.")
    print("Done!")
