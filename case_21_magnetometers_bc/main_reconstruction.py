# ruff: noqa: I001
import functools
import os
import time

import main_reference
import numpy as np
from src import fdtd, time_stepping
from utils import grid, interpolation

# The ground alone with the data of the reference run (main_reference.py) on its top face (PMC), PML on the
# other five faces, no source; then the comparison with the reference in the ground.

ground_domain_z_length = 70_000  # m, the six ground layers and the surface plane
interpolation_exponent = 4  # p
gradient_correction_factor = 1  # nu
ramp_start_time = (
    0.0  # s, quiet start: B = 0 until here, linear ramp to the first measurement
)

ground_grid = grid.Grid(
    main_reference.cell_size,
    domain_shape=(
        *main_reference.reference_grid.domain_shape[:2],
        round(ground_domain_z_length / main_reference.cell_size),
    ),
    face_types={
        "x_low": "pml",
        "x_high": "pml",
        "y_low": "pml",
        "y_high": "pml",
        "z_low": "pml",
        "z_high": "pmc",
    },
    pml_layer_count=main_reference.pml_size,
)


def relative_difference(values, reference_values):
    return np.linalg.norm(values - reference_values) / np.linalg.norm(reference_values)


def norms_per_time(values):
    """Euclidean norm of each entry along the first axis."""
    return np.linalg.norm(values.reshape(len(values), -1), axis=1)


def ground_values(fields, surface_index, field_name, grid):
    """The components of fields (times, 3, *grid.shape) that lie in the ground, z <= 0, inside
    the physical domain: shape (times, values).

    E_x, E_y are on the nodes, up to the surface plane k_g; E_z up to k_g - 1/2, index k_g - 1.
    B_x, B_y are half a cell above the nodes, up to index k_g - 1 (z = -5 km); B_z up to k_g.
    """
    last_tangential, last_normal = {
        "E": (surface_index, surface_index - 1),
        "B": (surface_index - 1, surface_index),
    }[field_name]
    x_nodes, y_nodes, _ = grid.domain_nodes
    first_z_node = grid.domain_start[2]
    tangential = fields[:, :2, x_nodes, y_nodes, first_z_node : last_tangential + 1]
    normal = fields[:, 2, x_nodes, y_nodes, first_z_node : last_normal + 1]
    return np.concatenate(
        [tangential.reshape(len(fields), -1), normal.reshape(len(fields), -1)], axis=1
    )


if __name__ == "__main__":
    fdtd.reset_gpu()
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    os.makedirs("results", exist_ok=True)
    tic = time.time()

    ground_conductivity = main_reference.create_ground_conductivity(
        main_reference.conductivity_file,
        main_reference.reference_grid,
        main_reference.projection_center_latitude,
        main_reference.projection_center_longitude,
        main_reference.projection_scale_factor,
        main_reference.earth_radius,
    )
    surface_index = (
        main_reference.reference_grid.domain_start[2] + ground_conductivity.shape[2]
    )  # k_g
    assert surface_index == ground_grid.shape[2] - 2  # the wall of the top face
    station_nodes = main_reference.choose_station_nodes(
        main_reference.station_count,
        main_reference.station_seed,
        main_reference.reference_grid,
    )
    station_positions = main_reference.cell_size * (
        station_nodes + 0.5
    )  # m from the node (0, 0)

    # synthetic magnetometers: B of the reference at the stations at the measurement times,
    # and the boundary data on the plane of the top face, from t = 0 (B = 0) to the data
    reference = np.load("results/reference.npz")
    reference_electric_fields, reference_magnetic_fields = (
        reference["E"],
        reference["B"],
    )
    data = np.array(
        [
            interpolation.sample_stations(
                magnetic_field,
                station_positions,
                surface_index,
                main_reference.cell_size,
            )
            for magnetic_field in reference_magnetic_fields
        ]
    ).astype(float)  # T, shape (times, stations, 3)
    boundary_fields = interpolation.create_boundary_fields(
        data,
        station_positions,
        ground_grid.shape[:2],
        main_reference.cell_size,
        interpolation_exponent,
        gradient_correction_factor,
        main_reference.vacuum_permeability,
    )

    print("boundary condition run: B_x, B_y from the stations", flush=True)
    reconstructed_electric_fields, reconstructed_magnetic_fields = (
        main_reference.simulate_with_sources(
            functools.partial(
                main_reference.run_simulation,
                grid_shape=ground_grid.shape,
                domain_lengths=(
                    main_reference.domain_x_length,
                    main_reference.domain_y_length,
                    ground_domain_z_length,
                ),
                conductivity=main_reference.create_conductivity(
                    ground_conductivity, main_reference.air_conductivity, ground_grid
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
            time_stepping.do_nothing,
        )
    )
    np.savez(
        "results/reconstructed.npz",
        E=reconstructed_electric_fields,
        B=reconstructed_magnetic_fields,
    )
    reconstructed_data = np.array(
        [
            interpolation.sample_stations(
                magnetic_field,
                station_positions,
                surface_index,
                main_reference.cell_size,
            )
            for magnetic_field in reconstructed_magnetic_fields
        ]
    ).astype(float)
    np.savez(
        "results/stations.npz",
        station_nodes=station_nodes,
        station_positions=station_positions,
        measurement_steps=main_reference.measurement_steps,
        data_times=main_reference.measurement_times,
        data_field=data,
        sample_times=main_reference.measurement_times,
        simulated_field=reconstructed_data,
        ramp_start_time=ramp_start_time,
        reference_amplitudes=main_reference.reference_current
        * main_reference.create_polynomial_pulse(
            main_reference.measurement_times, main_reference.duration
        )[:, None]
        * np.ones(main_reference.shape_count),
    )

    print(f"\nstation cells (i, j): {station_nodes.tolist()}")
    print(
        "reconstruction against the data at the stations, B_z: "
        f"{relative_difference(reconstructed_data[:, :, 2], data[:, :, 2]):.1e}"
    )
    print(
        "\ndifference reconstruction - reference in the ground (z <= 0), divided by the largest "
        "reference norm\n  time (s)        E        B"
    )
    differences = []
    for field_name, reconstructed_fields, reference_fields in [
        ("E", reconstructed_electric_fields, reference_electric_fields),
        ("B", reconstructed_magnetic_fields, reference_magnetic_fields),
    ]:
        reconstructed_values, reference_values = (
            ground_values(fields, surface_index, field_name, ground_grid)
            for fields in (reconstructed_fields, reference_fields)
        )
        differences.append(
            norms_per_time(reconstructed_values - reference_values)
            / norms_per_time(reference_values).max()
        )
    for measurement_time, *time_differences in zip(
        main_reference.measurement_times, *differences
    ):
        print(
            f"{measurement_time:10.3f}  "
            + " ".join(f"{difference:8.1e}" for difference in time_differences)
        )

    fdtd.reset_gpu()

    print(f"Elapsed time is {time.time() - tic:.0f} seconds.")
    print("Done!")
