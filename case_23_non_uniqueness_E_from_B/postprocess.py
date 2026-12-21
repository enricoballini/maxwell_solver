import os
import shutil
from collections.abc import Sequence
from pdb import set_trace as st

import domain
import main
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from src import solver
from utils import vtk_files

matplotlib.use("Agg")
plt.rcParams.update({"text.usetex": True, "font.family": "serif", "font.size": 8})

bin_count = 10

# the fields of every snapshot_interval-th step are written for ParaView
snapshot_interval = 2

# the plane x = main.bump_center[0] of the figures, and the physical domain of the distances
slice_node_x = domain.node_index(domain.pml_width + main.bump_center[0])
physical_region = tuple(
    slice(
        domain.node_index(domain.pml_width),
        domain.node_index(domain.pml_width + domain_length) + 1,
    )
    for domain_length in (
        domain.domain_x_length,
        domain.domain_y_length,
        domain.domain_z_length,
    )
)


def load_field(run_number: int, field_name: str, step: int) -> np.ndarray:
    return np.load(f"results/run_{run_number}/{field_name}_{step:06d}.npy")


def l2_norm(field: np.ndarray) -> float:
    """||field||_{L^2} over the physical domain, (component, i, j, k)."""
    return np.sqrt(domain.cell_size**3) * np.linalg.norm(
        field[(slice(None), *physical_region)]
    )


def compute_distances() -> np.ndarray:
    """||E2 - E1||, ||B2 - B1||, ||E1||, ||B1|| at every step, shape (steps, 4)."""
    distances = []
    for step in range(1, main.step_count + 1):
        first_E, first_B = (load_field(1, name, step) for name in "EB")
        second_E, second_B = (load_field(2, name, step) for name in "EB")
        distances.append(
            [
                l2_norm(second_E - first_E),
                l2_norm(second_B - first_B),
                l2_norm(first_E),
                l2_norm(first_B),
            ]
        )
    return np.array(distances)


def compute_potential_gradient_norm() -> float:
    """||grad_h phi||_{L^2} on the E edges of the physical domain."""
    edge_positions = solver.create_source_node_positions(
        domain.cell_size,
        [index for n in domain.grid_shape for index in (0, n - 1)],
        (domain.node_index(domain.pml_width),) * 3,
    )
    return l2_norm(
        np.array(
            [
                main.discrete_gradient_of_potential(position)[component]
                for component, position in enumerate(edge_positions)
            ]
        )
    )


def print_distances(distances: np.ndarray, potential_gradient_norm: float) -> None:
    decay_per_step = (
        2 * main.vacuum_permittivity * main.relative_permittivity[0]
        - main.conductivity * main.time_step
    ) / (
        2 * main.vacuum_permittivity * main.relative_permittivity[0]
        + main.conductivity * main.time_step
    )
    for sample in (
        1,
        2,
        round(main.relaxation_time / main.time_step) + 1,
        main.step_count,
    ):
        elapsed = (sample - 1) * main.time_step
        print(
            f"t_n - t_1 = {elapsed:.3e} s: ||E2 - E1|| {distances[sample - 1, 0]:.3e}, "
            f"||grad_h phi|| exp(-(t_n - t_1)/tau) "
            f"{potential_gradient_norm * np.exp(-elapsed / main.relaxation_time):.3e}, "
            f"||grad_h phi|| g^(n-1) "
            f"{potential_gradient_norm * decay_per_step ** (sample - 1):.3e}, "
            f"||E1|| {distances[sample - 1, 2]:.3e}, "
            f"||B2 - B1|| / max_t ||B1|| {distances[sample - 1, 1] / distances[:, 3].max():.3e}"
        )


def distance_figure(distances: np.ndarray, potential_gradient_norm: float) -> None:
    times = np.arange(1, main.step_count + 1) * main.time_step
    elapsed = times - main.time_step
    figure, axes = plt.subplots(figsize=(3.1, 2.0), layout="constrained")
    axes.semilogy(
        elapsed * 1e6,
        distances[:, 0],
        "o",
        markersize=2,
        color="tab:orange",
        label=r"$\|\mathbf{E}_2 - \mathbf{E}_1\|$",
    )
    axes.semilogy(
        elapsed * 1e6,
        potential_gradient_norm * np.exp(-elapsed / main.relaxation_time),
        "k--",
        label=r"$\|\nabla_h\phi\|\,e^{-(t - t_1)/\tau}$",
    )
    axes.semilogy(
        elapsed * 1e6,
        distances[:, 2],
        "-",
        color="tab:orange",
        alpha=0.5,
        label=r"$\|\mathbf{E}_1\|$",
    )
    axes.set_xlabel(r"$t - t_1$ ($\mu$s)")
    axes.set_ylabel(r"$L^2$ norm (V\,m$^{1/2}$)")
    axes.legend(frameon=False)
    figure.savefig("results/figures/distance.pdf")


def field_figure() -> None:
    samples = [1, round(main.relaxation_time / main.time_step) + 1, main.step_count]
    panels = [
        (r"$|\mathbf{E}_1|$ (V/m)", 1, "E", 1),
        (r"$|\mathbf{E}_2|$ (V/m)", 2, "E", 1),
        (r"$|\mathbf{B}|$ (nT), both runs", 1, "B", 1e9),
    ]
    y_km, z_km = [
        (np.arange(n) * domain.cell_size - domain.pml_width) / 1e3
        for n in domain.grid_shape[1:]
    ]
    figure, axes_grid = plt.subplots(
        len(samples),
        len(panels),
        figsize=(6.3, 6.0),
        layout="constrained",
        sharex=True,
        sharey=True,
    )
    for row, sample in enumerate(samples):
        for column, (label, run_number, field_name, scale) in enumerate(panels):
            axes = axes_grid[row, column]
            field_slice = load_field(run_number, field_name, sample)[:, slice_node_x]
            magnitude = scale * np.linalg.norm(field_slice, axis=0)
            bin_edges = np.linspace(0, magnitude.max(), bin_count + 1)
            mesh = axes.pcolormesh(
                y_km,
                z_km,
                magnitude.T,
                cmap="viridis",
                shading="nearest",
                rasterized=True,
                norm=matplotlib.colors.BoundaryNorm(bin_edges, 256),
            )
            figure.colorbar(mesh, ax=axes, format="%.2g")
            axes.set_aspect("equal")
            if row == 0:
                axes.set_title(label)
            if column == 0:
                axes.set_ylabel(
                    rf"$t - t_1 = {(sample - 1) * main.time_step * 1e6:.0f}~\mu$s"
                    "\n"
                    r"$z$ (km)"
                )
            if row == len(samples) - 1:
                axes.set_xlabel(r"$y$ (km)")
    figure.savefig("results/figures/fields.pdf")


# ParaView files in results/paraview/, coordinates in km: x, y = 0 on the low faces of the physical domain, z = 0 on the sheet.
# E1.pvd, E2.pvd (V/km) on the primal nodes, B1.pvd, B2.pvd (nT) on the dual nodes, of the run 1 and 2 snapshots; the time is t - t_1 in us.
# primal_grid.vtp, dual_grid.vtp: grid lines on the planes through the middle of the domain and through the sheet;
# domain_box.vtp, pml_outer_box.vtp. The array pml is 1 in the PML.
# K.pvd (A/m): the surface current of the source, along x on the J_x nodes of the plane z = 0 (the sheet), at the time of each snapshot.


def position_km(node_indices: np.ndarray | Sequence[float]) -> np.ndarray:
    origin = [domain.pml_width, domain.pml_width, domain.pml_width + main.sheet_z]
    return (np.asarray(node_indices) * domain.cell_size - origin) / 1e3


def pml_nodes(shape: tuple[int, ...], is_dual: bool) -> np.ndarray:
    in_pml = np.ones(shape)
    in_pml[
        tuple(
            slice(
                domain.pml_layer_count - 1,
                n - domain.pml_layer_count + (0 if is_dual else 1),
            )
            for n in domain.grid_shape
        )
    ] = 0
    return in_pml


def grid_planes(is_dual: bool) -> tuple[list[np.ndarray], dict[str, list[float]]]:
    shift = 0.5 if is_dual else 0
    node_count = [n - 1 if is_dual else n for n in domain.grid_shape]
    first_physical_node = domain.pml_layer_count - 1
    last_physical_node = [
        n - domain.pml_layer_count - (1 if is_dual else 0) for n in domain.grid_shape
    ]
    plane_nodes = [
        domain.grid_shape[0] // 2,
        domain.grid_shape[1] // 2,
        domain.node_index(domain.pml_width + main.sheet_z),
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
                    polylines.append(position_km(nodes + shift))
                    pml_tags.append(float(in_pml))
    return polylines, {"pml": pml_tags, "dual": [float(is_dual)] * len(pml_tags)}


def write_paraview_files() -> None:
    folder = "results/paraview"
    shutil.rmtree(folder, ignore_errors=True)
    os.makedirs(f"{folder}/steps")
    spacing = [domain.cell_size / 1e3] * 3

    for name, is_dual in [("primal_grid", False), ("dual_grid", True)]:
        polylines, cell_arrays = grid_planes(is_dual)
        vtk_files.write_polylines(
            f"{folder}/{name}.vtp", polylines, cell_arrays=cell_arrays
        )
    for name, low_node, high_node, in_pml in [
        (
            "domain_box",
            [domain.node_index(domain.pml_width)] * 3,
            [
                domain.node_index(domain.pml_width + length)
                for length in (
                    domain.domain_x_length,
                    domain.domain_y_length,
                    domain.domain_z_length,
                )
            ],
            0.0,
        ),
        ("pml_outer_box", [0] * 3, [n - 1 for n in domain.grid_shape], 1.0),
    ]:
        edges = vtk_files.box_edges(position_km(low_node), position_km(high_node))
        vtk_files.write_polylines(
            f"{folder}/{name}.vtp", edges, cell_arrays={"pml": [in_pml] * len(edges)}
        )

    time_steps = {"K": [], "E1": [], "B1": [], "E2": [], "B2": []}
    for sample in range(1, main.step_count + 1, snapshot_interval):
        elapsed = (sample - 1) * main.time_step * 1e6
        print(
            f"ParaView snapshot {sample}/{main.step_count}: t - t_1 = {elapsed:.1f} us",
            flush=True,
        )
        sheet_values = np.zeros((domain.grid_shape[0] - 1, domain.grid_shape[1], 1, 3))
        sheet_values[..., 0] = main.sheet_current((sample - 1) * main.time_step)
        file_name = f"steps/K_{sample:04d}.vti"
        vtk_files.write_image_data(
            f"{folder}/{file_name}",
            sheet_values.shape[:3],
            position_km([0.5, 0, domain.node_index(domain.pml_width + main.sheet_z)]),
            spacing,
            {"K": sheet_values},
        )
        time_steps["K"].append((elapsed, file_name))
        for name, values, is_dual in [
            ("E1", load_field(1, "E", sample)[:, :-1] * 1e3, False),
            ("B1", load_field(1, "B", sample)[:, :-1, :-1, :-1] * 1e9, True),
            ("E2", load_field(2, "E", sample)[:, :-1] * 1e3, False),
            ("B2", load_field(2, "B", sample)[:, :-1, :-1, :-1] * 1e9, True),
        ]:
            file_name = f"steps/{name}_{sample:04d}.vti"
            vtk_files.write_image_data(
                f"{folder}/{file_name}",
                values.shape[1:],
                position_km([0.5 if is_dual else 0] * 3),
                spacing,
                {
                    name: np.moveaxis(values, 0, -1),
                    "pml": pml_nodes(values.shape[1:], is_dual),
                },
            )
            time_steps[name].append((elapsed, file_name))
    for name, steps in time_steps.items():
        vtk_files.write_collection(f"{folder}/{name}.pvd", steps)


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    os.makedirs("results/figures", exist_ok=True)
    distances = compute_distances()
    potential_gradient_norm = compute_potential_gradient_norm()
    print_distances(distances, potential_gradient_norm)
    distance_figure(distances, potential_gradient_norm)
    field_figure()
    write_paraview_files()
    print(
        f"max_t ||B2 - B1|| / max_t ||B1|| "
        f"{distances[:, 1].max() / distances[:, 3].max():.3e}"
    )
    print(f"relaxation time / time step {main.relaxation_time / main.time_step:.2f}")
