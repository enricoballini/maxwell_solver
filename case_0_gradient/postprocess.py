import glob
import os
from pdb import set_trace as st

import matplotlib
import matplotlib.pyplot as plt
import domain
import main
import numpy as np
from PIL import Image
from utils import vtk_files

# Plots the data that main.py saves in results/ as PDFs in results/figures/,
# and joins the frames into the animation results/figures/Ex_Ey.gif.
# Also writes the snapshots as ParaView files in results/paraview/ (below); paraview_state.py then writes fields.pvsm, which opens them all.
# Run it where there is matplotlib (e.g. the laptop), after copying results/ from the cluster.

matplotlib.use("Agg")  # only write the PDFs, never open plot windows
os.chdir(os.path.dirname(os.path.abspath(__file__)))
os.makedirs("results/figures", exist_ok=True)

t = (np.arange(main.step_count) + 0.5) * main.time_step
plt.figure()
plt.plot(t, main.line_current(t) / 1e3, linewidth=2)
plt.xlabel("Time (s)")
plt.ylabel("Current (kA)")
plt.title("Decaying Gaussian Source (Peak at t=0)")
plt.grid(True)
plt.savefig("results/figures/source.pdf")
plt.close()

E_file_names = sorted(glob.glob("results/E_*.npy"))


def load_surface_E(E_file_name: str) -> np.ndarray:
    """Ex and Ey (V/m) on the ground surface, shape (2, nodes along x, nodes along y)."""
    return np.load(E_file_name, mmap_mode="r")[:2, :, :, main.ground_layer_count]


km = 1e3  # the solver saves E in V/m; E * km is in V/km
# x, y in km from the corner of the physical domain (array index 10, after the PML); cells are 10 km.
# Ex[i, j] sits at x = (i - 10 + 1/2) * 10 km, y = (j - 10) * 10 km; Ey[i, j] at x = (i - 10) * 10 km,
# y = (j - 10 + 1/2) * 10 km (Yee grid). extent = [left, right, bottom, top] edges of the plotted pixels.
Ex_extent = [0, 2400, -5, 2595]
Ey_extent = [-5, 2395, 0, 2600]
# One color scale for all frames (the largest value over the whole run), so the frames can be compared
Ex_max = max(np.abs(load_surface_E(file_name)[0, 10:250, 10:270]).max() for file_name in E_file_names) * km
Ey_max = max(np.abs(load_surface_E(file_name)[1, 10:250, 10:270]).max() for file_name in E_file_names) * km
frames = []
for n, E_file_name in enumerate(E_file_names):
    Ex, Ey = load_surface_E(E_file_name)
    i = int(E_file_name.removesuffix(".npy").split("_")[-1])
    t = i * main.time_step
    print(f"frame {n + 1}/{len(E_file_names)}: step {i}, t = {t:.3f} s", flush=True)
    plt.figure(figsize=(5, 8), layout="constrained")  # tall enough for two square maps with labels
    plt.subplot(2, 1, 1)
    plt.imshow(np.abs(Ex[10:250, 10:270] * km).T, aspect="auto", vmin=0, vmax=Ex_max, origin="lower", extent=Ex_extent)
    plt.colorbar(label="|Ex| (V/km)")
    plt.xlabel("x (km)")
    plt.ylabel("y (km)")
    plt.gca().set_box_aspect(1)
    plt.title(f"Ex, t = {t:.3f} s")
    plt.subplot(2, 1, 2)
    plt.imshow(Ey[10:250, 10:270].T * km, aspect="auto", vmin=-Ey_max, vmax=Ey_max, origin="lower", extent=Ey_extent)
    plt.colorbar(label="Ey (V/km)")
    plt.xlabel("x (km)")
    plt.ylabel("y (km)")
    plt.gca().set_box_aspect(1)
    plt.title(f"Ey, t = {t:.3f} s")
    plt.savefig(f"results/figures/Ex_Ey_{i:06d}.pdf")
    plt.gcf().canvas.draw()
    rgba = np.asarray(plt.gcf().canvas.buffer_rgba())
    frames.append(Image.fromarray(rgba).convert("RGB").convert("P", palette=Image.Palette.ADAPTIVE))
    plt.close()

# 0.1 s per frame, as the plt.pause(0.1) of GICsimulation.m; loop=0 repeats forever
frames[0].save("results/figures/Ex_Ey.gif", save_all=True, append_images=frames[1:], duration=100, loop=0)


# ParaView files in results/paraview/, coordinates in km, z = 0 on the ground surface (the plane the snapshots are taken on):
# Ex.pvd, Ey.pvd: scalar on the Ex and Ey nodes of the surface plane (V/km); sigma.vti: vector (S/m) of the x, y, z edges on the primal nodes of the ground, PML included, up to the surface plane;
# line_current.pvd: the line current (A) at its height above the ground; primal_grid.vtp, dual_grid.vtp: grid lines on the surface plane;
# domain_box.vtp, pml_outer_box.vtp: the PML (domain.pml_size cells on every side) is in between. The array pml is 1 in the PML, dual is 1 on the dual grid.


def position_km(
    node_x: float | np.ndarray, node_y: float | np.ndarray, node_z: float | np.ndarray
) -> np.ndarray:
    """Positions (km), shape (..., 3), of nodes given by their indices along x, y, z (half-integers on the dual grid)."""
    origin = [domain.pml_size, domain.pml_size, main.ground_layer_count]
    node_indices = np.stack(np.broadcast_arrays(node_x, node_y, node_z), axis=-1)
    return (node_indices - origin) * domain.cell_size / 1e3


def nodes_in_pml(node_count_x: int, node_count_y: int) -> np.ndarray:
    """1 on the nodes of the PML, 0 in the physical domain (the nodes with the domain on both sides)."""
    in_pml = np.ones((node_count_x, node_count_y))
    in_pml[domain.pml_size : node_count_x - domain.pml_size, domain.pml_size : node_count_y - domain.pml_size] = 0
    return in_pml


def create_surface_grid_lines(
    node_counts: tuple[int, int], is_dual: bool
) -> tuple[list[np.ndarray], dict[str, list[float]]]:
    """Lines along x and y through the nodes of the surface plane, cut where the PML starts; returns the polylines and their cell arrays."""
    shift = 0.5 if is_dual else 0
    line_counts = [n - 1 if is_dual else n for n in node_counts]
    polylines, pml_flags = [], []
    for line_axis in (0, 1):
        other_axis = 1 - line_axis
        first_physical, last_physical = domain.pml_size, line_counts[line_axis] - 1 - domain.pml_size
        for other_node in range(line_counts[other_axis]):
            other_in_pml = not domain.pml_size <= other_node <= line_counts[other_axis] - 1 - domain.pml_size
            for first, last, in_pml in [
                (0, first_physical, True),
                (first_physical, last_physical, other_in_pml),
                (last_physical, line_counts[line_axis] - 1, True),
            ]:
                nodes = np.arange(first, last + 1) + shift
                coordinates = [None, None]
                coordinates[line_axis] = nodes
                coordinates[other_axis] = other_node + shift
                polylines.append(position_km(*coordinates, main.ground_layer_count))
                pml_flags.append(float(in_pml))
    return polylines, {"pml": pml_flags, "dual": [float(is_dual)] * len(pml_flags)}


def write_paraview_files() -> None:
    os.makedirs("results/paraview/steps", exist_ok=True)
    for old_file in glob.glob("results/paraview/*.vt[ip]") + glob.glob("results/paraview/*.pvd") + glob.glob("results/paraview/steps/*.vt[ip]"):
        os.remove(old_file)
    cell_km = domain.cell_size / 1e3
    spacing = (cell_km, cell_km, cell_km)
    node_counts = domain.grid.shape[:2]
    in_pml = nodes_in_pml(*node_counts)[:, :, None]
    surface_node = main.ground_layer_count

    for name, is_dual in [("primal_grid", False), ("dual_grid", True)]:
        polylines, cell_arrays = create_surface_grid_lines(node_counts, is_dual)
        vtk_files.write_polylines(f"results/paraview/{name}.vtp", polylines, cell_arrays=cell_arrays)
    for name, low_node, high_node, pml_flag in [
        ("domain_box", [domain.pml_size] * 3, [domain.pml_size + round(length / domain.cell_size) for length in (domain.domain_x_length, domain.domain_y_length, domain.domain_z_length)], 0.0),
        ("pml_outer_box", [0] * 3, [n - 1 for n in domain.grid.shape], 1.0),
    ]:
        edges = vtk_files.box_edges(position_km(*low_node), position_km(*high_node))
        vtk_files.write_polylines(f"results/paraview/{name}.vtp", edges, cell_arrays={"pml": [pml_flag] * len(edges)})

    ground_conductivity = main.create_ground_conductivity(
        domain.grid,
        main.ground_layer_count,
        main.left_conductivity,
        main.right_conductivity,
        main.gradient_first_node,
        main.gradient_end_node,
        main.gradient_factor,
    )
    conductivity = main.create_full_grid_conductivity(
        ground_conductivity, main.air_conductivity, domain.grid
    )
    ground_node_count = main.ground_layer_count + 1  # the layers and the surface plane
    ground_nodes_in_pml = np.maximum(
        in_pml, (np.arange(ground_node_count) < domain.pml_size)[None, None, :]
    )
    vtk_files.write_image_data(
        "results/paraview/sigma.vti",
        (*node_counts, ground_node_count),
        position_km(0, 0, 0),
        spacing,
        {
            "sigma": np.moveaxis(conductivity[:, :, :, :ground_node_count], 0, -1),
            "pml": ground_nodes_in_pml,
        },
    )

    first_current_x, last_current_x, current_y, _, current_z, _ = main.current_indices
    line_nodes = np.arange(first_current_x, last_current_x + 1)
    line_points = position_km(line_nodes, current_y, current_z)

    time_steps = {"Ex": [], "Ey": [], "line_current": []}
    for n, E_file_name in enumerate(E_file_names):
        Ex, Ey = load_surface_E(E_file_name)
        step = int(E_file_name.removesuffix(".npy").split("_")[-1])
        t = step * main.time_step
        print(f"ParaView snapshot {n + 1}/{len(E_file_names)}: step {step}, t = {t:.3f} s", flush=True)
        for name, values, node_offset in [("Ex", Ex, (0.5, 0, 0)), ("Ey", Ey, (0, 0.5, 0))]:
            file_name = f"steps/{name}_{step:06d}.vti"
            vtk_files.write_image_data(
                f"results/paraview/{file_name}",
                (*node_counts, 1),
                position_km(node_offset[0], node_offset[1], surface_node),
                spacing,
                {name: values[:, :, None] * km, "pml": in_pml},
            )
            time_steps[name].append((t, file_name))
        file_name = f"steps/line_current_{step:06d}.vtp"
        vtk_files.write_polylines(f"results/paraview/{file_name}", [line_points], point_arrays={"current": np.full(len(line_points), main.line_current((step - 0.5) * main.time_step))})
        time_steps["line_current"].append((t, file_name))
    for name, steps in time_steps.items():
        vtk_files.write_collection(f"results/paraview/{name}.pvd", steps)


write_paraview_files()
