# ruff: noqa: I001
import os

import domain_reconstruction
import domain_reference
import main_reconstruction
import main_reference
import numpy as np
from utils import interpolation

# Compares the reconstruction with the reference: B at the stations (results/stations.npz) and the difference in
# the ground, printed as a table.


def relative_difference(values, reference_values):
    return np.linalg.norm(values - reference_values) / np.linalg.norm(reference_values)


def norms_per_time(values):
    """Euclidean norm of each entry along the first axis."""
    return np.linalg.norm(values.reshape(len(values), -1), axis=1)


def ground_values(fields, ground_surface_z_index, field_name, grid):
    """The components of fields (times, 3, *grid.shape) that lie in the ground, z <= 0, inside
    the physical domain: shape (times, values).

    E_x, E_y are on the nodes, up to the surface plane k_g; E_z up to k_g - 1/2, index k_g - 1.
    B_x, B_y are half a cell above the nodes, up to index k_g - 1 (z = -5 km); B_z up to k_g.
    """
    last_tangential, last_normal = {
        "E": (ground_surface_z_index, ground_surface_z_index - 1),
        "B": (ground_surface_z_index - 1, ground_surface_z_index),
    }[field_name]
    x_nodes, y_nodes, _ = grid.domain_nodes
    first_z_node = grid.domain_start[2]
    tangential = fields[:, :2, x_nodes, y_nodes, first_z_node : last_tangential + 1]
    normal = fields[:, 2, x_nodes, y_nodes, first_z_node : last_normal + 1]
    return np.concatenate(
        [tangential.reshape(len(fields), -1), normal.reshape(len(fields), -1)], axis=1
    )


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    assert main_reconstruction.storing_interval == main_reference.measurement_interval

    reference_grid = domain_reference.reference_grid
    ground_grid = domain_reconstruction.ground_grid
    cell_size = domain_reconstruction.cell_size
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
    station_nodes = main_reference.choose_station_nodes(
        main_reference.station_count, main_reference.station_seed, reference_grid
    )
    station_positions = cell_size * (station_nodes + 0.5)  # m from the node (0, 0)

    reference_fields = {name: np.load(f"results/{name}_reference.npy") for name in "EB"}
    reconstructed_fields = {
        name: np.load(f"results/{name}_reconstructed.npy") for name in "EB"
    }
    data, reconstructed_data = (
        np.array(
            [
                interpolation.sample_stations(
                    magnetic_field, station_positions, ground_surface_z_index, cell_size
                )
                for magnetic_field in fields["B"]
            ]
        ).astype(float)  # T, shape (times, stations, 3)
        for fields in (reference_fields, reconstructed_fields)
    )
    np.savez(
        "results/stations.npz",
        station_nodes=station_nodes,
        station_positions=station_positions,
        measurement_steps=main_reference.measurement_steps,
        data_times=main_reference.measurement_times,
        data_field=data,
        sample_times=main_reference.measurement_times,
        simulated_field=reconstructed_data,
        ramp_start_time=main_reconstruction.ramp_start_time,
        reference_amplitudes=main_reference.reference_current
        * main_reference.create_polynomial_pulse(
            main_reference.measurement_times, main_reference.duration
        )[:, None]
        * np.ones(main_reference.shape_count),
    )

    print(f"station cells (i, j): {station_nodes.tolist()}")
    print(
        "reconstruction against the data at the stations, B_z: "
        f"{relative_difference(reconstructed_data[:, :, 2], data[:, :, 2]):.1e}"
    )
    print(
        "\ndifference reconstruction - reference in the ground (z <= 0), divided by the largest "
        "reference norm\n  time (s)        E        B"
    )
    differences = []
    for name in "EB":
        reconstructed_values, reference_values = (
            ground_values(fields[name], ground_surface_z_index, name, ground_grid)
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
