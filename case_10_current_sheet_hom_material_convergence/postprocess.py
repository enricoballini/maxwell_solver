import os
import shutil
from collections.abc import Iterable, Iterator, Sequence
from pdb import set_trace as st

import domain
import main
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import i0e, i1e

matplotlib.use("Agg")
plt.rcParams.update({"text.usetex": True, "font.family": "serif", "font.size": 8})


electric_offsets = 0.5 * np.eye(3)  # E and J components, in cells from the node
magnetic_offsets = 0.5 - electric_offsets
quadrature_points_reference_solution = 32


def reference_solution(
    x: float | np.ndarray,
    y: float | np.ndarray,
    z: float | np.ndarray,
    time: float,
) -> tuple[np.ndarray, np.ndarray]:
    """E (V/m) and B (T) of the sheet in the unbounded medium, eq:sheet-exact of the notes."""
    height = np.broadcast_to(
        z - (domain.pml_width + main.sheet_z), np.broadcast(x, y, z).shape
    )
    permittivity = main.relative_permittivity[0] * main.vacuum_permittivity
    wave_speed = 1 / np.sqrt(main.vacuum_permeability * permittivity)
    damping_rate = main.conductivity / (2 * permittivity)
    arrival_time = np.abs(height) / wave_speed

    # Gauss-Legendre quadrature of the tail over the delays from arrival_time to time
    quadrature_nodes, quadrature_weights = np.polynomial.legendre.leggauss(
        quadrature_points_reference_solution
    )
    since_arrival = np.maximum(time - arrival_time, 0)[..., None]
    delay = arrival_time[..., None] + since_arrival * (quadrature_nodes + 1) / 2
    root = np.sqrt(np.maximum(delay**2 - arrival_time[..., None] ** 2, 0))
    damping = np.exp(
        -damping_rate * (delay - root)
    )  # damping * i0e = e^(-a delay) I_0(a root)
    bessel_1_over_root = np.divide(
        damping * i1e(damping_rate * root),
        root,
        out=np.zeros_like(root),
        where=root > 0,
    )
    weighted_current = (
        main.sheet_current(time - delay) * since_arrival * quadrature_weights / 2
    )

    front = np.exp(-damping_rate * arrival_time) * main.sheet_current(time - arrival_time)
    electric, magnetic = np.zeros((2, 3, *height.shape))
    electric[0] = (
        -main.vacuum_permeability
        * wave_speed
        / 2
        * (
            front
            - damping_rate
            * np.sum(
                (damping * i0e(damping_rate * root) - delay * bessel_1_over_root)
                * weighted_current,
                axis=-1,
            )
        )
    )
    magnetic[1] = (
        -main.vacuum_permeability
        / 2
        * np.sign(height)
        * (
            front
            + damping_rate
            * arrival_time
            * np.sum(bessel_1_over_root * weighted_current, axis=-1)
        )
    )
    return electric, magnetic


def error_nodes(space_refinement: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The domain: one x node in the middle, all y and z nodes."""
    return (
        np.array(
            [
                domain.node_index(
                    domain.pml_width + domain.domain_x_length / 2, space_refinement
                )
            ]
        ),
        np.arange(
            domain.node_index(domain.pml_width, space_refinement),
            domain.node_index(
                domain.pml_width + domain.domain_y_length, space_refinement
            ),
        ),
        np.arange(
            domain.node_index(domain.pml_width, space_refinement),
            domain.node_index(
                domain.pml_width + domain.domain_z_length, space_refinement
            ),
        ),
    )


def node_positions(
    cell_size: float,
    node_indices: Sequence[np.ndarray],
    offset: np.ndarray,
) -> tuple[np.ndarray, ...]:
    return np.meshgrid(
        *[
            cell_size * (indices + shift)
            for indices, shift in zip(node_indices, offset)
        ],
        indexing="ij",
    )


def exact_samples(space_refinement: int) -> Iterator[np.ndarray]:
    refined_cell_size = domain.cell_size / space_refinement
    error_node_indices = error_nodes(space_refinement)
    for sample in range(1, main.step_count + 1):
        yield np.array(
            [
                [
                    reference_solution(
                        *node_positions(refined_cell_size, error_node_indices, offset),
                        sample * main.time_step,
                    )[field][component, 0]
                    for component, offset in enumerate(offsets)
                ]
                for field, offsets in enumerate([electric_offsets, magnetic_offsets])
            ]
        )


def relative_errors(
    samples_in_time: Iterable[np.ndarray],
    references_in_time: Iterable[np.ndarray],
) -> np.ndarray:  # e_E, e_B
    difference_maximum, reference_maximum = np.zeros(2), np.zeros(2)
    for samples, reference in zip(samples_in_time, references_in_time, strict=True):
        difference_maximum = np.maximum(
            difference_maximum,
            np.linalg.norm(samples - reference, axis=1).max(axis=(1, 2)),
        )
        reference_maximum = np.maximum(
            reference_maximum, np.linalg.norm(reference, axis=1).max(axis=(1, 2))
        )
    return difference_maximum / reference_maximum


def load_samples(space_refinement: int, time_refinement: int) -> np.ndarray:
    """E and B on the error nodes at every saved time, shape (sample, E or B, component, y, z)."""
    folder = main.results_folder(space_refinement, time_refinement)
    error_region = np.ix_(range(3), *error_nodes(space_refinement))
    return np.array(
        [
            [
                np.load(f"{folder}/{field}_{sample * time_refinement:06d}.npy", mmap_mode="r")[
                    error_region
                ][:, 0]
                for field in "EB"
            ]
            for sample in range(1, main.step_count + 1)
        ]
    )


def convergence_study() -> None:
    space_refinements = np.array(main.space_refinements)
    time_refinements = np.array(main.time_refinements)
    space_errors = np.array(
        [
            relative_errors(
                load_samples(refinement, main.space_study_time_refinement),
                exact_samples(refinement),
            )
            for refinement in space_refinements
        ]
    ).T
    numerical_reference = load_samples(
        main.time_study_space_refinement, main.numerical_reference_time_refinement
    )
    time_errors = np.array(
        [
            relative_errors(
                load_samples(main.time_study_space_refinement, refinement),
                numerical_reference,
            )
            for refinement in time_refinements
        ]
    ).T
    cell_sizes = domain.cell_size / space_refinements / 1e3  # km
    time_steps = main.time_step / time_refinements * 1e6  # us
    fixed_time_step = main.time_step / main.space_study_time_refinement * 1e6
    fixed_cell_size = domain.cell_size / main.time_study_space_refinement / 1e3

    print("space study, errors against the exact solution:")
    for cell_size, error in zip(cell_sizes, space_errors.T):
        print(
            f"cell size {cell_size:g} km, time step {fixed_time_step:.3g} us:"
            f" E error {error[0]:.2e}, B error {error[1]:.2e}"
        )
    print(
        "time study, errors against the numerical solution with time step / "
        f"{main.numerical_reference_time_refinement}:"
    )
    for time_step, error in zip(time_steps, time_errors.T):
        print(
            f"cell size {fixed_cell_size:g} km, time step {time_step:.3g} us:"
            f" E error {error[0]:.2e}, B error {error[1]:.2e}"
        )
    for name, errors, refinements in (
        ("space", space_errors, space_refinements),
        ("time", time_errors, time_refinements),
    ):
        orders = np.log(errors[:, :-1] / errors[:, 1:]) / np.log(
            refinements[1:] / refinements[:-1]
        )
        print(f"    {name} orders E {orders[0].round(2)}, B {orders[1].round(2)}")

    figure, (space_axes, time_axes) = plt.subplots(
        1, 2, figsize=(3.1, 1.75), sharey=True, layout="constrained"
    )
    for axes, steps, errors, refinements in (
        (space_axes, cell_sizes, space_errors, space_refinements),
        (time_axes, time_steps, time_errors, time_refinements),
    ):
        axes.loglog(steps, errors[0], "o-", markersize=3, color="tab:orange", label=r"$\mathbf{E}$")
        axes.loglog(steps, errors[1], "s-", markersize=3, color="tab:blue", label=r"$\mathbf{B}$")
        axes.loglog(
            steps,
            errors[0, 0] * (refinements[0] / refinements) ** 2,
            "k--",
            label=r"order 2",
        )
        axes.set_xticks(steps)
        axes.set_xticklabels([f"{tick:.3g}" for tick in steps])
        axes.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        axes.grid(True, which="major")
    space_axes.set_xlabel(r"$\Delta$ (km)")
    space_axes.set_title(rf"$\Delta t = {fixed_time_step:.3g}~\mu$s", fontsize=8)
    time_axes.set_xlabel(r"$\Delta t$ ($\mu$s)")
    time_axes.set_title(rf"$\Delta = {fixed_cell_size:g}$ km", fontsize=8)
    space_axes.set_ylabel(r"$e$")
    figure.savefig("results/figures/convergence.pdf")
    legend_figure = plt.figure(figsize=(3.1, 0.25))
    legend_figure.legend(
        *space_axes.get_legend_handles_labels(), loc="center", ncols=3, frameon=False
    )
    legend_figure.savefig("results/figures/convergence_legend.pdf")


# ParaView files (results/paraview/space<m>/) of the space-study run of every refinement m, saved with its full fields:
# E and J (V/km, A/m^2) on the primal nodes, B (nT) on the dual nodes; pml = 1 in the PML.
# Coordinates in km: x, y = 0 on the low faces of the domain, z = 0 on the sheet.


def position_km(
    node_indices: np.ndarray | Sequence[float],
    space_refinement: int,
) -> np.ndarray:
    origin = [domain.pml_width, domain.pml_width, domain.pml_width + main.sheet_z]
    return (np.asarray(node_indices) * domain.cell_size / space_refinement - origin) / 1e3


def pml_nodes(
    shape: tuple[int, ...],
    is_dual: bool,
    space_refinement: int,
) -> np.ndarray:
    in_pml = np.ones(shape)
    in_pml[
        tuple(
            slice(
                domain.pml_layer_count - 1,
                n - domain.pml_layer_count + (0 if is_dual else 1),
            )
            for n in domain.grid_shape(space_refinement)
        )
    ] = 0
    return in_pml


def write_image_data(
    path: str,
    origin: np.ndarray,
    point_arrays: dict[str, np.ndarray],
    space_refinement: int,
) -> None:
    shape = next(iter(point_arrays.values())).shape[:3]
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
            f'<ImageData WholeExtent="{extent}" Origin="{" ".join(map(str, origin))}" Spacing="{" ".join([str(domain.cell_size / space_refinement / 1e3)] * 3)}">\n'
            f'<Piece Extent="{extent}">\n<PointData {active}="{first_name}">{data_arrays}</PointData>\n</Piece>\n</ImageData>\n'
            '<AppendedData encoding="raw">\n_'.encode()
        )
        for array in point_arrays.values():
            file.write(np.uint64(array.size * 4).tobytes())
            file.write(
                (np.moveaxis(array, -1, 0) if array.ndim == 4 else array)
                .astype("<f4")
                .tobytes(order="F")
            )
        file.write(b"\n</AppendedData>\n</VTKFile>\n")


def write_polylines(
    path: str,
    polylines: list[np.ndarray],
    cell_arrays: dict[str, list[float]],
) -> None:
    points = np.concatenate(polylines)
    ends = np.cumsum([len(polyline) for polyline in polylines])
    data_arrays = "".join(
        f'<DataArray type="Float32" Name="{name}" format="ascii">{" ".join(map(str, array))}</DataArray>'
        for name, array in cell_arrays.items()
    )
    with open(path, "w") as file:
        file.write(
            '<?xml version="1.0"?>\n'
            '<VTKFile type="PolyData" version="1.0" byte_order="LittleEndian">\n'
            f'<PolyData>\n<Piece NumberOfPoints="{len(points)}" NumberOfLines="{len(polylines)}">\n'
            f'<CellData Scalars="{next(iter(cell_arrays))}">{data_arrays}</CellData>\n'
            '<Points><DataArray type="Float32" NumberOfComponents="3" format="ascii">'
            f"{' '.join(map(str, points.ravel()))}</DataArray></Points>\n"
            '<Lines><DataArray type="Int64" Name="connectivity" format="ascii">'
            f"{' '.join(map(str, range(len(points))))}</DataArray>"
            f'<DataArray type="Int64" Name="offsets" format="ascii">{" ".join(map(str, ends))}</DataArray></Lines>\n'
            "</Piece>\n</PolyData>\n</VTKFile>\n"
        )


def box_edges(low_corner: np.ndarray, high_corner: np.ndarray) -> list[np.ndarray]:
    corners = np.array(
        [
            (x, y, z)
            for x in (low_corner[0], high_corner[0])
            for y in (low_corner[1], high_corner[1])
            for z in (low_corner[2], high_corner[2])
        ]
    )
    return [
        corners[[a, b]]
        for a in range(8)
        for b in range(a + 1, 8)
        if (a ^ b) in (1, 2, 4)
    ]


def grid_planes(
    is_dual: bool,
    space_refinement: int,
) -> tuple[list[np.ndarray], dict[str, list[float]]]:
    shift = 0.5 if is_dual else 0
    grid_shape = domain.grid_shape(space_refinement)
    node_count = [n - 1 if is_dual else n for n in grid_shape]
    first_physical_node = domain.pml_layer_count - 1
    last_physical_node = [
        n - domain.pml_layer_count - (1 if is_dual else 0) for n in grid_shape
    ]
    plane_nodes = [
        grid_shape[0] // 2,
        grid_shape[1] // 2,
        domain.node_index(domain.pml_width + main.sheet_z, space_refinement),
    ]
    polylines, pml_tags = [], []
    for fixed_axis, plane_node in enumerate(plane_nodes):
        for line_axis in [axis for axis in range(3) if axis != fixed_axis]:
            other_axis = 3 - fixed_axis - line_axis
            for other_node in range(node_count[other_axis]):
                other_in_pml = not (
                    first_physical_node <= other_node <= last_physical_node[other_axis]
                )
                for first, last, in_pml in [
                    (0, first_physical_node, True),
                    (first_physical_node, last_physical_node[line_axis], other_in_pml),
                    (last_physical_node[line_axis], node_count[line_axis] - 1, True),
                ]:
                    nodes = np.zeros((last - first + 1, 3))
                    nodes[:, fixed_axis] = plane_node
                    nodes[:, other_axis] = other_node
                    nodes[:, line_axis] = np.arange(first, last + 1)
                    polylines.append(position_km(nodes + shift, space_refinement))
                    pml_tags.append(float(in_pml))
    return polylines, {"pml": pml_tags, "dual": [float(is_dual)] * len(pml_tags)}


def write_paraview_files(space_refinement: int) -> None:
    folder = f"results/paraview/space{space_refinement}"
    cell_size = domain.cell_size / space_refinement
    grid_shape = domain.grid_shape(space_refinement)
    shutil.rmtree(folder, ignore_errors=True)
    os.makedirs(f"{folder}/steps")

    for name, is_dual in [("primal_grid", False), ("dual_grid", True)]:
        write_polylines(f"{folder}/{name}.vtp", *grid_planes(is_dual, space_refinement))
    for name, low_node, high_node, in_pml in [
        (
            "domain_box",
            [domain.node_index(domain.pml_width, space_refinement)] * 3,
            [
                domain.node_index(domain.pml_width + length, space_refinement)
                for length in (
                    domain.domain_x_length,
                    domain.domain_y_length,
                    domain.domain_z_length,
                )
            ],
            0.0,
        ),
        ("pml_outer_box", [0] * 3, [n - 1 for n in grid_shape], 1.0),
    ]:
        edges = box_edges(
            position_km(low_node, space_refinement),
            position_km(high_node, space_refinement),
        )
        write_polylines(f"{folder}/{name}.vtp", edges, {"pml": [in_pml] * len(edges)})

    primal_shape = (grid_shape[0] - 1, *grid_shape[1:])
    write_image_data(
        f"{folder}/sigma.vti",
        position_km([0, 0, 0], space_refinement),
        {
            "sigma": np.full((*primal_shape, 3), main.conductivity),
            "pml": pml_nodes(primal_shape, False, space_refinement),
        },
        space_refinement,
    )

    current_positions = [
        node_positions(cell_size, [np.arange(n) for n in grid_shape], offset)
        for offset in electric_offsets
    ]
    source_current = main.make_source_current(cell_size)
    fields_folder = main.results_folder(space_refinement, main.space_study_time_refinement)
    time_steps = {"E": [], "B": [], "J": []}
    for sample in range(1, main.step_count + 1):
        t = sample * main.time_step
        print(
            f"space {space_refinement}, snapshot {sample}/{main.step_count}: "
            f"t = {t * 1e3:.3f} ms",
            flush=True,
        )
        step = sample * main.space_study_time_refinement
        E = np.load(f"{fields_folder}/E_{step:06d}.npy")
        B = np.load(f"{fields_folder}/B_{step:06d}.npy")
        current_density = np.array(
            [
                source_current(np.array(positions), t)[component]
                for component, positions in enumerate(current_positions)
            ]
        )
        for name, values, is_dual in [
            ("E", E[:, :-1] * 1e3, False),
            ("B", B[:, :-1, :-1, :-1] * 1e9, True),
            ("J", current_density[:, :-1], False),
        ]:
            file_name = f"steps/{name}_{sample:04d}.vti"
            write_image_data(
                f"{folder}/{file_name}",
                position_km([0.5 if is_dual else 0] * 3, space_refinement),
                {
                    name: np.moveaxis(values, 0, -1),
                    "pml": pml_nodes(values.shape[1:], is_dual, space_refinement),
                },
                space_refinement,
            )
            time_steps[name].append((t, file_name))

    for name, steps in time_steps.items():
        with open(f"{folder}/{name}.pvd", "w") as collection:
            collection.write(
                '<?xml version="1.0"?>\n<VTKFile type="Collection" version="0.1">\n<Collection>\n'
                + "".join(
                    f'<DataSet timestep="{t}" file="{file_name}"/>\n'
                    for t, file_name in steps
                )
                + "</Collection>\n</VTKFile>\n"
            )


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    os.makedirs("results/figures", exist_ok=True)
    convergence_study()
    for space_refinement in main.space_refinements:
        write_paraview_files(space_refinement)
