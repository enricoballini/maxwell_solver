# ruff: noqa: I001
import os
import sys
from pdb import set_trace as st

import numpy as np

case_folder = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(case_folder, "reference"))
sys.path.insert(0, os.path.join(case_folder, "reconstruction"))
import domain_reconstruction  # noqa: E402
import domain_reference  # noqa: E402
import main_reconstruction  # noqa: E402
import main_reference  # noqa: E402
from utils import interpolation, results  # noqa: E402
from utils.grid import Grid  # noqa: E402

# Compares the reconstruction with the reference: B at the stations (results/stations.npz), the difference in
# the ground and div B in the ground, printed as tables. Run it from this folder after reference/ and reconstruction/.


def relative_difference(values: np.ndarray, reference_values: np.ndarray) -> float:
    return np.linalg.norm(values - reference_values) / np.linalg.norm(reference_values)


def norms_per_time(values: np.ndarray) -> np.ndarray:
    """Euclidean norm of each entry along the first axis."""
    return np.linalg.norm(values.reshape(len(values), -1), axis=1)


def ground_values(
    fields: np.ndarray,
    ground_surface_z_index: int,
    field_name: str,
    grid: Grid,
) -> np.ndarray:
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


def divergence_in_ground(
    magnetic_fields: np.ndarray,
    ground_surface_z_index: int,
    grid: Grid,
) -> np.ndarray:
    """Discrete div B times the cell size on the cells of the ground (between the node layers k and
    k + 1, k + 1 <= k_g) inside the physical domain, shape (times, cells along x, y, z).

    The cell between the nodes i, i + 1, j, j + 1, k, k + 1 has B_x[i], B_x[i + 1] on its x faces,
    B_y[j], B_y[j + 1] on its y faces and B_z[k], B_z[k + 1] on its z faces. The Yee update keeps
    div B = 0 up to round-off.
    """
    x_nodes, y_nodes, _ = grid.domain_nodes
    z_nodes = slice(grid.domain_start[2], ground_surface_z_index + 1)
    Bx, By, Bz = (
        magnetic_fields[:, component, x_nodes, y_nodes, z_nodes] for component in range(3)
    )
    return (
        (Bx[:, 1:, :-1, :-1] - Bx[:, :-1, :-1, :-1])
        + (By[:, :-1, 1:, :-1] - By[:, :-1, :-1, :-1])
        + (Bz[:, :-1, :-1, 1:] - Bz[:, :-1, :-1, :-1])
    )


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    assert (
        main_reconstruction.steps_between_output_saves
        == main_reference.measurement_interval
    )

    reference_grid = domain_reference.reference_grid
    ground_grid = domain_reconstruction.ground_grid
    # the two runs have the same window and PML, time step, steps and measurement times
    assert ground_grid.cell_size == reference_grid.cell_size
    assert ground_grid.shape[:2] == reference_grid.shape[:2]
    assert ground_grid.pml_layer_count == reference_grid.pml_layer_count
    assert main_reconstruction.time_step == main_reference.time_step
    assert main_reconstruction.step_count == main_reference.step_count
    assert np.array_equal(
        main_reconstruction.measurement_times, main_reference.measurement_times
    )
    assert np.array_equal(
        main_reconstruction.choose_station_nodes(
            main_reconstruction.station_count,
            main_reconstruction.station_seed,
            ground_grid,
        ),
        main_reference.choose_station_nodes(
            main_reference.station_count, main_reference.station_seed, reference_grid
        ),
    )
    cell_size = domain_reconstruction.cell_size
    ground_conductivity = main_reference.create_ground_conductivity(
        os.path.join("reference", main_reference.conductivity_file),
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

    reference_fields = {
        name: results.load_field_series("results/reference", name) for name in "EB"
    }
    reconstructed_fields = {
        name: results.load_field_series("results/reconstruction", name) for name in "EB"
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
        t_minus=main_reconstruction.t_minus,
        reference_amplitudes=[
            main_reference.compute_reference_amplitudes(time)
            for time in main_reference.measurement_times
        ],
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

    print(
        "\ndiv B in the ground (z <= 0): |div B| cell size / |B|, round-off for the Yee update\n"
        "  time (s)  reference  reconstruction"
    )
    relative_divergences = [
        norms_per_time(divergence_in_ground(fields["B"], ground_surface_z_index, ground_grid))
        / norms_per_time(ground_values(fields["B"], ground_surface_z_index, "B", ground_grid))
        for fields in (reference_fields, reconstructed_fields)
    ]
    for measurement_time, *time_divergences in zip(
        main_reference.measurement_times, *relative_divergences
    ):
        print(
            f"{measurement_time:10.3f}  "
            + " ".join(f"{divergence:9.1e}" for divergence in time_divergences)
        )
