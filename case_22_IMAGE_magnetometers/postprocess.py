import glob
import os

import main
import numpy as np
from utils import preprocess, vtk_files  # noqa: E402

# Writes the results of main.py as ParaView files in results/paraview/; paraview_state.py then writes fields.pvsm, which opens them all.
# Time series at the measurement times:
#   reference_E.pvd, reference_B.pvd, reconstructed_E.pvd, reconstructed_B.pvd: arrays E (V/km), B (nT) on the primal and dual nodes;
#   green_NN_E.pvd, green_NN_B.pvd: Green's function of the shape NN for the first measurement time, arrays green_E (V/km per kA), green_B (nT per kA);
#   green_panels.vti: green_B (nT per kA) of the 9 Green's functions at z = 5 km and at the first measurement time (the peak of their hat), side by side like their splines on the map; array panel is 1 inside a panel.
#   green_panels_lines.vtp: edge of the physical domain and stations in every panel.
#   reference_current.pvd, reconstructed_current.pvd: surface current density (A/m) on the plane z = z0, arrays reference_current, reconstructed_current.
# stations.vtp: a cross at every station. sigma.vti: vector (S/m) on the primal nodes.
# primal_grid.vtp, dual_grid.vtp: grid lines on three planes; physical_domain_box.vtp, pml_outer_box.vtp: the PML (10 cells on every side) is in between.
# projection_center.vtp: vertical line from the ground at the center of the map projection (main.py), the middle of the grid.
# graticule.vtp: parallels and meridians on the ground (z = 0), projected like the ground conductivity and cut at the physical domain; cell arrays degrees and latitude (1 parallel, 0 meridian).
# The array pml is 1 in the PML (on the grids, boxes, E, B, sigma), dual is 1 on the dual grid. Coordinates in km, z = 0 at the ground.

graticule_latitude_step = 2  # degrees between the parallels
graticule_longitude_step = 4  # degrees between the meridians
graticule_sample_step = 0.05  # degrees between the points of a line
station_cross_half_length = 15  # km
green_panel_gap = 8  # nodes between two panels of green_panels.vti

volts_per_kilometer_per_volt_per_meter = 1e3
nanotesla_per_tesla = 1e9
amperes_per_kiloampere = 1e3

os.chdir(os.path.dirname(os.path.abspath(__file__)))
os.makedirs("results/paraview/steps", exist_ok=True)
for old_file in glob.glob("results/paraview/*.vt[ipm]") + glob.glob("results/paraview/*.pvd") + glob.glob("results/paraview/steps/*.vt[ip]"):
    os.remove(old_file)

ground_conductivity = main.create_ground_conductivity(
    main.conductivity_file,
    main.domain_shape,
    main.cell_size,
    main.projection_center_latitude,
    main.projection_center_longitude,
    main.projection_scale_factor,
    main.earth_radius,
)
cell_km = main.cell_size / 1e3
spacing_km = (cell_km, cell_km, cell_km)
pml_size = main.pml_size
surface_index = pml_size + ground_conductivity.shape[2]
sheet_node = surface_index + round(main.sheet_height / main.cell_size)
domain_shape = list(main.domain_shape)
extended_shape = list(main.grid_shape)
in_pml = np.ones(extended_shape)
in_pml[tuple(slice(pml_size, pml_size + n) for n in domain_shape)] = 0


def position_km(index_x, index_y, index_z):
    return (
        np.array([index_x - pml_size, index_y - pml_size, index_z - surface_index])
        * cell_km
    )


def graticule_lines(domain_size_km):
    """Parallels and meridians (km, z = 0 at the ground) inside the physical domain, for the northern and eastern hemispheres.

    The projection is the one of the ground conductivity; the position (0, 0) is the first node of the physical domain.
    Returns the polylines, their degrees and their latitude flag (1 for a parallel, 0 for a meridian).
    """
    sample_longitudes = np.arange(0, 180, graticule_sample_step)
    sample_latitudes = np.arange(0, 90, graticule_sample_step)
    lines = [(True, latitude, latitude, sample_longitudes) for latitude in range(0, 90, graticule_latitude_step)]
    lines += [(False, longitude, sample_latitudes, longitude) for longitude in range(0, 180, graticule_longitude_step)]
    polylines, degrees, latitude_flags = [], [], []
    for is_parallel, line_degrees, latitude, longitude in lines:
        projected_km = preprocess.stereographic_projection(
            latitude, longitude, main.projection_center_latitude, main.projection_center_longitude, main.projection_scale_factor, main.earth_radius
        ) / 1e3
        positions = projected_km + domain_size_km / 2
        inside = np.all((positions >= 0) & (positions <= domain_size_km), axis=1)
        run_starts = np.flatnonzero(np.diff(inside.astype(int))) + 1
        for run, run_is_inside in zip(np.split(positions, run_starts), np.split(inside, run_starts)):
            if run_is_inside[0] and len(run) > 1:
                polylines.append(np.column_stack([run, np.zeros(len(run))]))
                degrees.append(float(line_degrees))
                latitude_flags.append(float(is_parallel))
    return polylines, degrees, latitude_flags


def grid_planes(is_dual):
    shift = 0.5 if is_dual else 0
    node_count = [n if is_dual else n + 1 for n in extended_shape]
    last_physical_node = [pml_size + n - 1 if is_dual else pml_size + n for n in domain_shape]
    polylines, pml_tags = [], []
    for fixed_axis, plane_node in enumerate([extended_shape[0] // 2, extended_shape[1] // 2, surface_index]):
        for line_axis in [axis for axis in range(3) if axis != fixed_axis]:
            other_axis = 3 - fixed_axis - line_axis
            for other_node in range(node_count[other_axis]):
                other_in_pml = not pml_size <= other_node <= last_physical_node[other_axis]
                for first, last, in_pml in [
                    (0, pml_size, True),
                    (pml_size, last_physical_node[line_axis], other_in_pml),
                    (last_physical_node[line_axis], node_count[line_axis] - 1, True),
                ]:
                    nodes = np.zeros((last - first + 1, 3))
                    nodes[:, fixed_axis] = plane_node
                    nodes[:, other_axis] = other_node
                    nodes[:, line_axis] = np.arange(first, last + 1)
                    polylines.append(position_km(*(nodes + shift).T).T)
                    pml_tags.append(float(in_pml))
    return polylines, {"pml": pml_tags, "dual": [float(is_dual)] * len(pml_tags)}


def write_field_series(name, array_name, fields, scale, node_offset, times):
    """Time series name.pvd of fields (times, 3, *grid_shape), multiplied by scale, on the nodes shifted by node_offset cells."""
    time_steps = []
    for time_index, (time, field) in enumerate(zip(times, fields)):
        file_name = f"steps/{name}_{time_index:02d}.vti"
        vtk_files.write_image_data(
            f"results/paraview/{file_name}",
            extended_shape,
            position_km(node_offset, node_offset, node_offset),
            spacing_km,
            {array_name: np.moveaxis(field, 0, -1) * scale, "pml": in_pml},
        )
        time_steps.append((time, file_name))
    vtk_files.write_collection(f"results/paraview/{name}.pvd", time_steps)


def write_current_series(name, amplitudes, shape_currents, times):
    """Time series name.pvd of the sheet current sum_a amplitudes[time, a] r_a as a surface current density (A/m) on the primal nodes of the plane z0."""
    time_steps = []
    for time_index, (time, shape_amplitudes) in enumerate(zip(times, amplitudes)):
        current_x, current_y = (main.cell_size * np.tensordot(shape_amplitudes, shape_current, 1) for shape_current in shape_currents)
        # mean of the two edges of the component next to the node
        sheet_current = np.zeros((*extended_shape[:2], 1, 3))
        sheet_current[1:, :, 0, 0] = (current_x[1:, :] + current_x[:-1, :]) / 2
        sheet_current[:, 1:, 0, 1] = (current_y[:, 1:] + current_y[:, :-1]) / 2
        file_name = f"steps/{name}_{time_index:02d}.vti"
        vtk_files.write_image_data(f"results/paraview/{file_name}", sheet_current.shape[:3], position_km(0, 0, sheet_node), spacing_km, {name: sheet_current})
        time_steps.append((time, file_name))
    vtk_files.write_collection(f"results/paraview/{name}.pvd", time_steps)


for name, is_dual in [("primal_grid", False), ("dual_grid", True)]:
    polylines, cell_arrays = grid_planes(is_dual)
    vtk_files.write_polylines(f"results/paraview/{name}.vtp", polylines, cell_arrays=cell_arrays)
physical_box = vtk_files.box_edges(position_km(pml_size, pml_size, pml_size), position_km(*[pml_size + n for n in domain_shape]))
vtk_files.write_polylines("results/paraview/physical_domain_box.vtp", physical_box, cell_arrays={"pml": [0.0] * len(physical_box)})
outer_box = vtk_files.box_edges(position_km(0, 0, 0), position_km(*extended_shape))
vtk_files.write_polylines("results/paraview/pml_outer_box.vtp", outer_box, cell_arrays={"pml": [1.0] * len(outer_box)})
projection_center = np.array([position_km(extended_shape[0] / 2, extended_shape[1] / 2, surface_index + height) for height in (0, 20)])
vtk_files.write_polylines("results/paraview/projection_center.vtp", [projection_center])
graticule, graticule_degrees, graticule_latitude_flags = graticule_lines(cell_km * np.array(main.domain_shape[:2]))
vtk_files.write_polylines("results/paraview/graticule.vtp", graticule, cell_arrays={"degrees": graticule_degrees, "latitude": graticule_latitude_flags})

conductivity = main.create_conductivity(ground_conductivity, main.domain_shape, main.air_conductivity, pml_size)
vtk_files.write_image_data(
    "results/paraview/sigma.vti",
    extended_shape,
    position_km(0, 0, 0),
    spacing_km,
    {"sigma": np.moveaxis(conductivity, 0, -1), "pml": in_pml},
)

inversion = np.load("results/inversion.npz")
times = inversion["measurement_steps"] * main.time_step
station_crosses = []
for station_i, station_j in inversion["station_nodes"]:
    center = position_km(station_i + 0.5, station_j + 0.5, surface_index)
    for direction in np.eye(3)[:2]:
        station_crosses.append(np.array([center - station_cross_half_length * direction, center + station_cross_half_length * direction]))
vtk_files.write_polylines("results/paraview/stations.vtp", station_crosses)

shape_currents = main.create_shape_currents(main.spline_count_x, main.spline_count_y, main.grid_shape, main.cell_size)
write_current_series("reference_current", inversion["reference_amplitudes"], shape_currents, times)
write_current_series("reconstructed_current", inversion["amplitudes"], shape_currents, times)

field_files = [("reference", "reference.npz", "", 1), ("reconstructed", "reconstructed.npz", "", 1)]
field_files += [(f"green_{a:02d}", f"green_{a:02d}.npz", "green_", amperes_per_kiloampere) for a in range(main.spline_count_x * main.spline_count_y)]
for name, file_name, array_prefix, amplitude_scale in field_files:
    print(f"writing {name}", flush=True)
    fields = np.load(f"results/{file_name}")
    write_field_series(f"{name}_E", f"{array_prefix}E", fields["E"], volts_per_kilometer_per_volt_per_meter * amplitude_scale, 0, times)
    write_field_series(f"{name}_B", f"{array_prefix}B", fields["B"], nanotesla_per_tesla * amplitude_scale, 0.5, times)

panel_shape = np.array(extended_shape[:2])
panel_step = panel_shape + green_panel_gap  # nodes from one panel to the next
mosaic_shape = tuple(np.array([main.spline_count_x, main.spline_count_y]) * panel_step - green_panel_gap)
green_mosaic = np.zeros((*mosaic_shape, 1, 3))
inside_panel = np.zeros((*mosaic_shape, 1))
panel_lines = []
plane_height = cell_km / 2  # km, B is on the dual nodes
corners = position_km(pml_size, pml_size, surface_index)[:2], position_km(pml_size + domain_shape[0], pml_size + domain_shape[1], surface_index)[:2]
domain_edge = np.array([[corners[i][0], corners[j][1], plane_height] for i, j in [(0, 0), (1, 0), (1, 1), (0, 1), (0, 0)]])
for shape_index in range(main.spline_count_x * main.spline_count_y):
    panel = np.array(divmod(shape_index, main.spline_count_y))
    first_i, first_j = panel * panel_step
    nodes = (slice(first_i, first_i + panel_shape[0]), slice(first_j, first_j + panel_shape[1]), 0)
    first_time_field = np.load(f"results/green_{shape_index:02d}.npz")["B"][0]
    green_mosaic[nodes] = np.moveaxis(first_time_field[:, :, :, surface_index], 0, -1) * nanotesla_per_tesla * amperes_per_kiloampere
    inside_panel[nodes] = 1
    offset = np.array([*(panel * panel_step * cell_km), 0])
    panel_lines.append(domain_edge + offset)
    panel_lines += [cross + offset + [0, 0, plane_height] for cross in station_crosses]
vtk_files.write_image_data(
    "results/paraview/green_panels.vti",
    green_mosaic.shape[:3],
    position_km(0.5, 0.5, surface_index + 0.5),
    spacing_km,
    {"green_B": green_mosaic, "panel": inside_panel},
)
vtk_files.write_polylines("results/paraview/green_panels_lines.vtp", panel_lines)
