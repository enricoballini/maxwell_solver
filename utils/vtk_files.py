import numpy as np


def write_image_data(path, shape, origin, spacing, point_arrays):
    """ImageData file (.vti) of shape nodes with the given point arrays.

    point_arrays: {name: array of shape (*shape) or (*shape, 3)}; the first one is the active array.
    """
    extent = " ".join(f"0 {n - 1}" for n in shape)
    offsets = np.cumsum([0] + [8 + array.size * 4 for array in point_arrays.values()])
    data_arrays = "".join(
        f'<DataArray type="Float32" Name="{name}" NumberOfComponents="{array.shape[-1] if array.ndim == 4 else 1}" format="appended" offset="{offset}"/>'
        for (name, array), offset in zip(point_arrays.items(), offsets)
    )
    first_name, first_array = next(iter(point_arrays.items()))
    active = "Vectors" if first_array.ndim == 4 else "Scalars"
    with open(path, "wb") as file:
        file.write(
            '<?xml version="1.0"?>\n'
            '<VTKFile type="ImageData" version="1.0" byte_order="LittleEndian" header_type="UInt64">\n'
            f'<ImageData WholeExtent="{extent}" Origin="{" ".join(map(str, origin))}" Spacing="{" ".join(map(str, spacing))}">\n'
            f'<Piece Extent="{extent}">\n<PointData {active}="{first_name}">{data_arrays}</PointData>\n</Piece>\n</ImageData>\n'
            '<AppendedData encoding="raw">\n_'.encode()
        )
        for array in point_arrays.values():
            file.write(np.uint64(array.size * 4).tobytes())
            file.write((np.moveaxis(array, -1, 0) if array.ndim == 4 else array).astype("<f4").tobytes(order="F"))
        file.write(b"\n</AppendedData>\n</VTKFile>\n")


def write_polylines(path, polylines, point_arrays=None, cell_arrays=None):
    """PolyData file (.vtp) of polylines (arrays of points); point_arrays and cell_arrays: {name: values}."""
    point_arrays, cell_arrays = point_arrays or {}, cell_arrays or {}
    points = np.concatenate(polylines)
    ends = np.cumsum([len(polyline) for polyline in polylines])

    def data_arrays(arrays):
        return "".join(
            f'<DataArray type="Float32" Name="{name}" format="ascii">{" ".join(map(str, array))}</DataArray>'
            for name, array in arrays.items()
        )

    def active_scalars(arrays):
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


def write_collection(path, time_steps):
    """Time series (.pvd) of the files in time_steps = [(time, file name relative to path), ...]."""
    with open(path, "w") as collection:
        collection.write(
            '<?xml version="1.0"?>\n<VTKFile type="Collection" version="0.1">\n<Collection>\n'
            + "".join(f'<DataSet timestep="{t}" file="{file_name}"/>\n' for t, file_name in time_steps)
            + "</Collection>\n</VTKFile>\n"
        )


def box_edges(low_corner, high_corner):
    """The 12 edges (two points each) of the box between two opposite corners."""
    corners = np.array([(x, y, z) for x in (low_corner[0], high_corner[0]) for y in (low_corner[1], high_corner[1]) for z in (low_corner[2], high_corner[2])])
    return [corners[[a, b]] for a in range(8) for b in range(a + 1, 8) if (a ^ b) in (1, 2, 4)]
