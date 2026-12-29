# ruff: noqa: I001
import glob
import os
import sys
from pdb import set_trace as st

import numpy as np

case_folder = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(case_folder, "reference"))
sys.path.insert(0, os.path.join(case_folder, "reconstruction"))
import main_reconstruction  # noqa: E402
import domain_reference  # noqa: E402 puts the folder of src and utils on the path
import main_reference  # noqa: E402
from utils import interpolation, preprocess, results, vtk_files  # noqa: E402
import compare  # noqa: E402

# Writes the results of main_reference.py and main_reconstruction.py as ParaView files in results/paraview/; paraview_state.py then writes fields.pvsm, which opens them all.
# Time series at the measurement times:
#   reference_E.pvd, reference_B.pvd, reconstructed_E.pvd, reconstructed_B.pvd: arrays E (V/km), B (nT) on the primal and dual nodes;
#   difference_E.pvd, difference_B.pvd: arrays E_difference, B_difference, reconstructed minus reference.
#   reference_current.pvd: surface current density (A/m) on the plane z = z0, array reference_current.
#   reference_boundary.pvd, reconstructed_boundary.pvd: B_x, B_y (nT) on the plane k_g + 1/2 (z = 5 km) at the cell centres: the reference, and the boundary data of the reconstruction
#   (interpolation of the station values at the measurement times), arrays reference_boundary and reconstructed_boundary.
#   reference_div_B.pvd, reconstructed_div_B.pvd: array abs_div_B, |div B| (nT/km) at the centres of the cells of the ground (z <= 0) in the physical domain.
#   difference_div_B.pvd: the same for div of the difference, reconstructed minus reference.
# The reconstruction is the ground alone: its series and the difference series stop at the surface plane k_g (z = 0).
# stations.vtp: a cross at every station. sigma.vti: vector (S/m) on the primal nodes.
# primal_grid.vtp, dual_grid.vtp: grid lines on three planes; physical_domain_box.vtp, pml_outer_box.vtp: the PML (10 cells on every side) is in between.
# projection_center.vtp: vertical line from the ground at the center of the map projection (main_reference.py), the middle of the grid.
# graticule.vtp: parallels and meridians on the ground (z = 0), projected like the ground conductivity and cut at the physical domain; cell arrays degrees and latitude (1 parallel, 0 meridian).
# The array pml is 1 in the PML (on the grids, boxes, E, B, sigma), dual is 1 on the dual grid. Coordinates in km, z = 0 at the ground.

graticule_latitude_step = 2  # degrees between the parallels
graticule_longitude_step = 4  # degrees between the meridians
graticule_sample_step = 0.05  # degrees between the points of a line
station_cross_half_length = 15  # km

volts_per_kilometer_per_volt_per_meter = 1e3
nanotesla_per_tesla = 1e9

os.chdir(os.path.dirname(os.path.abspath(__file__)))
os.makedirs("results/paraview/steps", exist_ok=True)
for old_file in (
    glob.glob("results/paraview/*.vt[ipm]")
    + glob.glob("results/paraview/*.pvd")
    + glob.glob("results/paraview/steps/*.vt[ip]")
):
    os.remove(old_file)

ground_conductivity = main_reference.create_ground_conductivity(
    os.path.join("reference", main_reference.conductivity_file),
    domain_reference.reference_grid,
    main_reference.projection_center_latitude,
    main_reference.projection_center_longitude,
    main_reference.projection_scale_factor,
    main_reference.earth_radius,
)
cell_km = domain_reference.cell_size / 1e3
spacing_km = (cell_km, cell_km, cell_km)
domain_start = domain_reference.reference_grid.domain_start
ground_surface_z_index = domain_start[2] + ground_conductivity.shape[2]
current_sheet_z_index = ground_surface_z_index + round(
    main_reference.current_sheet_z / domain_reference.cell_size
)
domain_shape = domain_reference.reference_grid.domain_shape
extended_shape = domain_reference.reference_grid.shape
in_pml = np.ones(extended_shape)
in_pml[domain_reference.reference_grid.domain_nodes] = 0


def position_km(index_x: float, index_y: float, index_z: float) -> np.ndarray:
    return (
        np.array(
            [
                index_x - domain_start[0],
                index_y - domain_start[1],
                index_z - ground_surface_z_index,
            ]
        )
        * cell_km
    )


def graticule_lines(
    domain_size_km: np.ndarray,
) -> tuple[list[np.ndarray], list[float], list[float]]:
    """Parallels and meridians (km, z = 0 at the ground) inside the physical domain, for the northern and eastern hemispheres.

    The projection is the one of the ground conductivity; the position (0, 0) is the first node of the physical domain.
    Returns the polylines, their degrees and their latitude flag (1 for a parallel, 0 for a meridian).
    """
    sample_longitudes = np.arange(0, 180, graticule_sample_step)
    sample_latitudes = np.arange(0, 90, graticule_sample_step)
    lines = [
        (True, latitude, latitude, sample_longitudes)
        for latitude in range(0, 90, graticule_latitude_step)
    ]
    lines += [
        (False, longitude, sample_latitudes, longitude)
        for longitude in range(0, 180, graticule_longitude_step)
    ]
    polylines, degrees, latitude_flags = [], [], []
    for is_parallel, line_degrees, latitude, longitude in lines:
        projected_km = (
            preprocess.stereographic_projection(
                latitude,
                longitude,
                main_reference.projection_center_latitude,
                main_reference.projection_center_longitude,
                main_reference.projection_scale_factor,
                main_reference.earth_radius,
            )
            / 1e3
        )
        positions = projected_km + domain_size_km / 2
        inside = np.all((positions >= 0) & (positions <= domain_size_km), axis=1)
        run_starts = np.flatnonzero(np.diff(inside.astype(int))) + 1
        for run, run_is_inside in zip(
            np.split(positions, run_starts), np.split(inside, run_starts)
        ):
            if run_is_inside[0] and len(run) > 1:
                polylines.append(np.column_stack([run, np.zeros(len(run))]))
                degrees.append(float(line_degrees))
                latitude_flags.append(float(is_parallel))
    return polylines, degrees, latitude_flags


def grid_planes(is_dual: bool) -> tuple[list[np.ndarray], dict[str, list[float]]]:
    shift = 0.5 if is_dual else 0
    node_count = [n if is_dual else n + 1 for n in extended_shape]
    last_physical_node = [
        start + n - 1 if is_dual else start + n
        for start, n in zip(domain_start, domain_shape)
    ]
    polylines, pml_tags = [], []
    for fixed_axis, plane_node in enumerate(
        [extended_shape[0] // 2, extended_shape[1] // 2, ground_surface_z_index]
    ):
        for line_axis in [axis for axis in range(3) if axis != fixed_axis]:
            other_axis = 3 - fixed_axis - line_axis
            for other_node in range(node_count[other_axis]):
                other_in_pml = (
                    not domain_start[other_axis]
                    <= other_node
                    <= last_physical_node[other_axis]
                )
                for first, last, in_pml in [
                    (0, domain_start[line_axis], True),
                    (
                        domain_start[line_axis],
                        last_physical_node[line_axis],
                        other_in_pml,
                    ),
                    (last_physical_node[line_axis], node_count[line_axis] - 1, True),
                ]:
                    nodes = np.zeros((last - first + 1, 3))
                    nodes[:, fixed_axis] = plane_node
                    nodes[:, other_axis] = other_node
                    nodes[:, line_axis] = np.arange(first, last + 1)
                    polylines.append(position_km(*(nodes + shift).T).T)
                    pml_tags.append(float(in_pml))
    return polylines, {"pml": pml_tags, "dual": [float(is_dual)] * len(pml_tags)}


def write_field_series(
    name: str,
    array_name: str,
    fields: np.ndarray,
    scale: float,
    node_offset: float,
    times: np.ndarray,
) -> None:
    """Time series name.pvd of fields (times, 3, *grid_shape), multiplied by scale, on the nodes shifted by node_offset cells.

    The grid is the first nodes of the extended grid along every axis, as many as fields has.
    """
    grid_shape = fields.shape[2:]
    pml_mask = in_pml[tuple(slice(0, node_count) for node_count in grid_shape)]
    time_steps = []
    for time_index, (time, field) in enumerate(zip(times, fields)):
        file_name = f"steps/{name}_{time_index:02d}.vti"
        vtk_files.write_image_data(
            f"results/paraview/{file_name}",
            grid_shape,
            position_km(node_offset, node_offset, node_offset),
            spacing_km,
            {array_name: np.moveaxis(field, 0, -1) * scale, "pml": pml_mask},
        )
        time_steps.append((time, file_name))
    vtk_files.write_collection(f"results/paraview/{name}.pvd", time_steps)


def write_current_series(
    name: str,
    amplitudes: np.ndarray,
    shape_currents: tuple[np.ndarray, np.ndarray],
    times: np.ndarray,
) -> None:
    """Time series name.pvd of the sheet current sum_a amplitudes[time, a] r_a as a surface current density (A/m) on the primal nodes of the plane z0."""
    time_steps = []
    for time_index, (time, shape_amplitudes) in enumerate(zip(times, amplitudes)):
        current_x, current_y = (
            domain_reference.cell_size
            * np.tensordot(shape_amplitudes, shape_current, 1)
            for shape_current in shape_currents
        )
        # mean of the two edges of the component next to the node
        sheet_current = np.zeros((*extended_shape[:2], 1, 3))
        sheet_current[1:, :, 0, 0] = (current_x[1:, :] + current_x[:-1, :]) / 2
        sheet_current[:, 1:, 0, 1] = (current_y[:, 1:] + current_y[:, :-1]) / 2
        file_name = f"steps/{name}_{time_index:02d}.vti"
        vtk_files.write_image_data(
            f"results/paraview/{file_name}",
            sheet_current.shape[:3],
            position_km(0, 0, current_sheet_z_index),
            spacing_km,
            {name: sheet_current},
        )
        time_steps.append((time, file_name))
    vtk_files.write_collection(f"results/paraview/{name}.pvd", time_steps)


def write_boundary_series(
    name: str,
    tangential_fields: list[tuple[np.ndarray, np.ndarray]],
    times: np.ndarray,
) -> None:
    """Time series name.pvd of B_x, B_y = tangential_fields[time] = (B_x, B_y) (T, faces of the plane k_g + 1/2) in nT at the cell centres of the plane."""
    time_steps = []
    for time_index, (time, (field_x, field_y)) in enumerate(
        zip(times, tangential_fields)
    ):
        boundary = np.zeros((extended_shape[0] - 1, extended_shape[1] - 1, 1, 3))
        boundary[:, :, 0, 0] = (field_x[:-1, :-1] + field_x[1:, :-1]) / 2
        boundary[:, :, 0, 1] = (field_y[:-1, :-1] + field_y[:-1, 1:]) / 2
        file_name = f"steps/{name}_{time_index:02d}.vti"
        vtk_files.write_image_data(
            f"results/paraview/{file_name}",
            boundary.shape[:3],
            position_km(0.5, 0.5, ground_surface_z_index + 0.5),
            spacing_km,
            {name: boundary * nanotesla_per_tesla},
        )
        time_steps.append((time, file_name))
    vtk_files.write_collection(f"results/paraview/{name}.pvd", time_steps)


def write_divergence_series(
    name: str,
    divergence_magnitudes: np.ndarray,
    times: np.ndarray,
) -> None:
    """Time series name.pvd of divergence_magnitudes (times, cells along x, y, z), |div B| (nT/km) at the centres of the cells of the ground in the physical domain."""
    time_steps = []
    for time_index, (time, divergence_magnitude) in enumerate(
        zip(times, divergence_magnitudes)
    ):
        file_name = f"steps/{name}_{time_index:02d}.vti"
        vtk_files.write_image_data(
            f"results/paraview/{file_name}",
            divergence_magnitude.shape,
            position_km(domain_start[0] + 0.5, domain_start[1] + 0.5, domain_start[2] + 0.5),
            spacing_km,
            {"abs_div_B": divergence_magnitude},
        )
        time_steps.append((time, file_name))
    vtk_files.write_collection(f"results/paraview/{name}.pvd", time_steps)


for name, is_dual in [("primal_grid", False), ("dual_grid", True)]:
    polylines, cell_arrays = grid_planes(is_dual)
    vtk_files.write_polylines(
        f"results/paraview/{name}.vtp", polylines, cell_arrays=cell_arrays
    )
physical_box = vtk_files.box_edges(
    position_km(*domain_start),
    position_km(*[start + n for start, n in zip(domain_start, domain_shape)]),
)
vtk_files.write_polylines(
    "results/paraview/physical_domain_box.vtp",
    physical_box,
    cell_arrays={"pml": [0.0] * len(physical_box)},
)
outer_box = vtk_files.box_edges(position_km(0, 0, 0), position_km(*extended_shape))
vtk_files.write_polylines(
    "results/paraview/pml_outer_box.vtp",
    outer_box,
    cell_arrays={"pml": [1.0] * len(outer_box)},
)
projection_center = np.array(
    [
        position_km(
            extended_shape[0] / 2,
            extended_shape[1] / 2,
            ground_surface_z_index + height,
        )
        for height in (0, 20)
    ]
)
vtk_files.write_polylines("results/paraview/projection_center.vtp", [projection_center])
graticule, graticule_degrees, graticule_latitude_flags = graticule_lines(
    cell_km * np.array(domain_shape[:2])
)
vtk_files.write_polylines(
    "results/paraview/graticule.vtp",
    graticule,
    cell_arrays={"degrees": graticule_degrees, "latitude": graticule_latitude_flags},
)

conductivity = main_reference.create_full_grid_conductivity(
    ground_conductivity,
    main_reference.air_conductivity,
    domain_reference.reference_grid,
)
vtk_files.write_image_data(
    "results/paraview/sigma.vti",
    extended_shape,
    position_km(0, 0, 0),
    spacing_km,
    {"sigma": np.moveaxis(conductivity, 0, -1), "pml": in_pml},
)

stations = np.load("results/stations.npz")
times = stations["data_times"]
station_nodes = stations["station_nodes"]
station_crosses = []
for station_i, station_j in station_nodes:
    center = position_km(station_i + 0.5, station_j + 0.5, ground_surface_z_index)
    for direction in np.eye(3)[:2]:
        station_crosses.append(
            np.array(
                [
                    center - station_cross_half_length * direction,
                    center + station_cross_half_length * direction,
                ]
            )
        )
vtk_files.write_polylines("results/paraview/stations.vtp", station_crosses)

shape_currents = main_reference.create_shape_currents(
    main_reference.spline_count_x,
    main_reference.spline_count_y,
    domain_reference.reference_grid,
)
write_current_series(
    "reference_current", stations["reference_amplitudes"], shape_currents, times
)

reference_fields = {
    name: results.load_field_series("results/reference", name)
    for name in "EB"
}
ground_layers = (..., slice(0, ground_surface_z_index + 1))
reconstructed_fields = {
    name: results.load_field_series("results/reconstruction", name)[ground_layers] for name in "EB"
}
reference_boundary = [
    (
        magnetic_field[0, :, :, ground_surface_z_index],
        magnetic_field[1, :, :, ground_surface_z_index],
    )
    for magnetic_field in reference_fields["B"]
]
boundary_fields = (
    main_reference.vacuum_permeability
    * interpolation.create_boundary_fields(
        stations["data_field"],
        stations["station_positions"],
        extended_shape[:2],
        domain_reference.cell_size,
        main_reconstruction.space_interpolation_method,
        main_reconstruction.space_interpolation_parameters[
            main_reconstruction.space_interpolation_method
        ],
        main_reference.vacuum_permeability,
    )
)  # T
reconstructed_boundary = [(field[0], field[1]) for field in boundary_fields]
write_boundary_series("reference_boundary", reference_boundary, times)
write_boundary_series("reconstructed_boundary", reconstructed_boundary, times)

for name, fields in [
    ("reference", reference_fields),
    ("reconstructed", reconstructed_fields),
]:
    print(f"writing {name}", flush=True)
    write_field_series(
        f"{name}_E", "E", fields["E"], volts_per_kilometer_per_volt_per_meter, 0, times
    )
    write_field_series(f"{name}_B", "B", fields["B"], nanotesla_per_tesla, 0.5, times)
print("writing difference", flush=True)
for field, scale, node_offset in [
    ("E", volts_per_kilometer_per_volt_per_meter, 0),
    ("B", nanotesla_per_tesla, 0.5),
]:
    write_field_series(
        f"difference_{field}",
        f"{field}_difference",
        reconstructed_fields[field] - reference_fields[field][ground_layers],
        scale,
        node_offset,
        times,
    )
print("writing div B", flush=True)
for name, fields in [
    ("reference", reference_fields),
    ("reconstructed", reconstructed_fields),
]:
    divergence_times_cell_size = compare.divergence_in_ground(
        fields["B"], ground_surface_z_index, domain_reference.reference_grid
    )  # T
    write_divergence_series(
        f"{name}_div_B",
        np.abs(divergence_times_cell_size) * nanotesla_per_tesla / cell_km,
        times,
    )
difference_divergence_times_cell_size = compare.divergence_in_ground(
    reconstructed_fields["B"] - reference_fields["B"][ground_layers],
    ground_surface_z_index,
    domain_reference.reference_grid,
)  # T
write_divergence_series(
    "difference_div_B",
    np.abs(difference_divergence_times_cell_size) * nanotesla_per_tesla / cell_km,
    times,
)
