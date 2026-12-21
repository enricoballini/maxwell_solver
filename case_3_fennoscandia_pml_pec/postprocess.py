import glob
import os
from pdb import set_trace as st

import domain
import main
import numpy as np
from utils import preprocess  # noqa: E402

# Writes the snapshots of main.py as ParaView files in results/paraview/; paraview_state.py then writes fields.pvsm, which opens them all.
# E.pvd, B.pvd: vectors on the primal and dual nodes (V/km, nT); line_current.pvd: array current (A); sigma.vti: vector (S/m) on the primal nodes;
# primal_grid.vtp, dual_grid.vtp: grid lines on three planes; physical_domain_box.vtp, pml_outer_box.vtp: the PML (10 cells on every side) is in between.
# projection_center.vtp: vertical line from the ground at the center of the map projection (main.py), the middle of the grid.
# graticule.vtp: parallels and meridians on the ground (z = 0), projected like the ground conductivity and cut at the physical domain; cell arrays degrees and latitude (1 parallel, 0 meridian).
# The array pml is 1 in the PML (on the grids, boxes, E, B, sigma), dual is 1 on the dual grid. E, B, sigma cover the PML too if the simulation saved it. Coordinates in km, z = 0 at the ground.

graticule_latitude_step = 5  # degrees between the parallels
graticule_longitude_step = 10  # degrees between the meridians
graticule_sample_step = 0.05  # degrees between the points of a line

os.chdir(os.path.dirname(os.path.abspath(__file__)))
os.makedirs("results/paraview/steps", exist_ok=True)
for old_file in glob.glob("results/paraview/*.vt[ipm]") + glob.glob("results/paraview/*.pvd") + glob.glob("results/paraview/steps/*.vt[ip]"):
    os.remove(old_file)

ground_conductivity = main.create_ground_conductivity(
    main.conductivity_file,
    domain.grid,
    main.projection_center_latitude,
    main.projection_center_longitude,
    main.projection_scale_factor,
    main.earth_radius,
)
cell_km = domain.cell_size / 1e3
pml_size = domain.pml_size
surface_index = pml_size + ground_conductivity.shape[2]
vector_fields = {
    "E": {"scale": 1e3, "node_offset": 0},
    "B": {"scale": 1e9, "node_offset": 0.5},
}


def position_km(
    index_x: float | np.ndarray,
    index_y: float | np.ndarray,
    index_z: float | np.ndarray,
) -> np.ndarray:
    return (
        np.array([index_x - pml_size, index_y - pml_size, index_z - surface_index])
        * cell_km
    )


def write_image_data(
    path: str,
    shape: tuple[int, ...],
    origin: np.ndarray,
    point_arrays: dict[str, np.ndarray],
) -> None:
    extent = " ".join(f"0 {n - 1}" for n in shape)
    offsets = np.cumsum([0] + [8 + array.size * 4 for array in point_arrays.values()])
    data_arrays = "".join(
        f'<DataArray type="Float32" Name="{name}" NumberOfComponents="{array.shape[-1] if array.ndim == 4 else 1}" format="appended" offset="{offset}"/>'
        for (name, array), offset in zip(point_arrays.items(), offsets)
    )
    first_name, first_array = next(iter(point_arrays.items()), (None, None))
    active = "" if first_name is None else f' {"Vectors" if first_array.ndim == 4 else "Scalars"}="{first_name}"'
    with open(path, "wb") as file:
        file.write(
            '<?xml version="1.0"?>\n'
            '<VTKFile type="ImageData" version="1.0" byte_order="LittleEndian" header_type="UInt64">\n'
            f'<ImageData WholeExtent="{extent}" Origin="{" ".join(map(str, origin))}" Spacing="{cell_km} {cell_km} {cell_km}">\n'
            f'<Piece Extent="{extent}">\n<PointData{active}>{data_arrays}</PointData>\n</Piece>\n</ImageData>\n'
            '<AppendedData encoding="raw">\n_'.encode()
        )
        for array in point_arrays.values():
            file.write(np.uint64(array.size * 4).tobytes())
            file.write((np.moveaxis(array, -1, 0) if array.ndim == 4 else array).astype("<f4").tobytes(order="F"))
        file.write(b"\n</AppendedData>\n</VTKFile>\n")


def write_polylines(
    path: str,
    polylines: list[np.ndarray],
    point_arrays: dict[str, np.ndarray] | None = None,
    cell_arrays: dict[str, list[float]] | None = None,
) -> None:
    point_arrays, cell_arrays = point_arrays or {}, cell_arrays or {}
    points = np.concatenate(polylines)
    ends = np.cumsum([len(polyline) for polyline in polylines])

    def data_arrays(arrays: dict[str, np.ndarray] | dict[str, list[float]]) -> str:
        return "".join(
            f'<DataArray type="Float32" Name="{name}" format="ascii">{" ".join(map(str, array))}</DataArray>'
            for name, array in arrays.items()
        )

    def active_scalars(arrays: dict[str, np.ndarray] | dict[str, list[float]]) -> str:
        return f' Scalars="{next(iter(arrays))}"' if arrays else ""

    with open(path, "w") as file:
        file.write(
            '<?xml version="1.0"?>\n'
            '<VTKFile type="PolyData" version="1.0" byte_order="LittleEndian">\n'
            f'<PolyData>\n<Piece NumberOfPoints="{len(points)}" NumberOfLines="{len(polylines)}">\n'
            f"<PointData{active_scalars(point_arrays)}>{data_arrays(point_arrays)}</PointData>\n"
            f"<CellData{active_scalars(cell_arrays)}>{data_arrays(cell_arrays)}</CellData>\n"
            '<Points><DataArray type="Float32" NumberOfComponents="3" format="ascii">'
            f'{" ".join(map(str, points.ravel()))}</DataArray></Points>\n'
            '<Lines><DataArray type="Int64" Name="connectivity" format="ascii">'
            f'{" ".join(map(str, range(len(points))))}</DataArray>'
            f'<DataArray type="Int64" Name="offsets" format="ascii">{" ".join(map(str, ends))}</DataArray></Lines>\n'
            "</Piece>\n</PolyData>\n</VTKFile>\n"
        )


def box_edges(low_corner: np.ndarray, high_corner: np.ndarray) -> list[np.ndarray]:
    corners = np.array([(x, y, z) for x in (low_corner[0], high_corner[0]) for y in (low_corner[1], high_corner[1]) for z in (low_corner[2], high_corner[2])])
    return [corners[[a, b]] for a in range(8) for b in range(a + 1, 8) if (a ^ b) in (1, 2, 4)]


def graticule_lines(
    domain_size_km: np.ndarray,
) -> tuple[list[np.ndarray], list[float], list[float]]:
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


def grid_planes(is_dual: bool) -> tuple[list[np.ndarray], dict[str, list[float]]]:
    shift = 0.5 if is_dual else 0
    node_count = [n if is_dual else n + 1 for n in extended_shape]
    last_physical_node = [pml_size + n - 1 if is_dual else pml_size + n for n in domain_shape]
    polylines, pml_tags = [], []
    for fixed_axis, plane_node in enumerate([extended_shape[0] // 2, current_node_y, surface_index]):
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


E_file_names = sorted(glob.glob("results/E_*.npy"))
saved_shape = np.load(E_file_names[0]).shape[1:]
saved_with_pml = saved_shape[:2] == domain.grid.shape[:2]
domain_shape = [n - 2 * pml_size for n in saved_shape] if saved_with_pml else list(saved_shape)
extended_shape = [n + 2 * pml_size for n in domain_shape]
first_saved_node = 0 if saved_with_pml else pml_size
saved_nodes = tuple(slice(first_saved_node, first_saved_node + n) for n in saved_shape)
in_pml = np.ones(extended_shape)
in_pml[tuple(slice(pml_size, pml_size + n) for n in domain_shape)] = 0
current_node_y = pml_size + round(main.line_y / domain.cell_size)

for name, is_dual in [("primal_grid", False), ("dual_grid", True)]:
    polylines, cell_arrays = grid_planes(is_dual)
    write_polylines(f"results/paraview/{name}.vtp", polylines, cell_arrays=cell_arrays)
physical_box = box_edges(position_km(pml_size, pml_size, pml_size), position_km(*[pml_size + n for n in domain_shape]))
write_polylines("results/paraview/physical_domain_box.vtp", physical_box, cell_arrays={"pml": [0.0] * len(physical_box)})
outer_box = box_edges(position_km(0, 0, 0), position_km(*extended_shape))
write_polylines("results/paraview/pml_outer_box.vtp", outer_box, cell_arrays={"pml": [1.0] * len(outer_box)})
projection_center = np.array([position_km(extended_shape[0] / 2, extended_shape[1] / 2, surface_index + height) for height in (0, 20)])
write_polylines("results/paraview/projection_center.vtp", [projection_center])
graticule, graticule_degrees, graticule_latitude_flags = graticule_lines(cell_km * np.array(domain.grid.domain_shape[:2]))
write_polylines("results/paraview/graticule.vtp", graticule, cell_arrays={"degrees": graticule_degrees, "latitude": graticule_latitude_flags})

line_nodes_x = np.arange(main.line_start_x, main.line_end_x + domain.cell_size, domain.cell_size)
line_points = np.stack(np.broadcast_arrays(line_nodes_x, main.line_y, main.line_z), axis=-1) / 1e3

conductivity = main.create_full_grid_conductivity(ground_conductivity, main.air_conductivity, domain.grid)
write_image_data(
    "results/paraview/sigma.vti",
    saved_shape,
    position_km(first_saved_node, first_saved_node, first_saved_node),
    {"sigma": np.moveaxis(conductivity, 0, -1)[saved_nodes], "pml": in_pml[saved_nodes]},
)

time_steps = {"E": [], "B": [], "line_current": []}
for n, E_file_name in enumerate(E_file_names):
    step = int(E_file_name.removesuffix(".npy").split("_")[-1])
    t = step * main.time_step
    print(f"snapshot {n + 1}/{len(E_file_names)}: step {step}, t = {t:.3f} s", flush=True)
    for name, field in vector_fields.items():
        values = np.moveaxis(np.load(f"results/{name}_{step:06d}.npy"), 0, -1) * field["scale"]
        node = first_saved_node + field["node_offset"]
        file_name = f"steps/{name}_{step:06d}.vti"
        write_image_data(f"results/paraview/{file_name}", values.shape[:3], position_km(node, node, node), {name: values, "pml": in_pml[saved_nodes]})
        time_steps[name].append((t, file_name))
    file_name = f"steps/line_current_{step:06d}.vtp"
    write_polylines(f"results/paraview/{file_name}", [line_points], point_arrays={"current": np.full(len(line_points), main.line_current((step - 0.5) * main.time_step))})
    time_steps["line_current"].append((t, file_name))

for name, steps in time_steps.items():
    with open(f"results/paraview/{name}.pvd", "w") as collection:
        collection.write(
            '<?xml version="1.0"?>\n<VTKFile type="Collection" version="0.1">\n<Collection>\n'
            + "".join(f'<DataSet timestep="{t}" file="{file_name}"/>\n' for t, file_name in steps)
            + "</Collection>\n</VTKFile>\n"
        )
