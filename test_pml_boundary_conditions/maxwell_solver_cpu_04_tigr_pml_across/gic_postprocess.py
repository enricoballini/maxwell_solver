import sys
from pathlib import Path

import matplotlib
import matplotlib.path
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, PathPatch
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from config import ground_surface_z_index, layer_cells, line

matplotlib.use("Agg")
plt.rcParams.update({"text.usetex": True, "font.family": "serif"})
results_folder = Path(__file__).with_name("results")
figures_folder = results_folder / "figures"
figures_folder.mkdir(parents=True, exist_ok=True)
simulation = sys.argv[1]
data = np.load(results_folder / f"{simulation}_E.npz")
time_step = float(data["time_step"])
frame_times = (data["saved_steps"] + 1) * time_step
cell_km = float(data["cell_size"]) / 1e3

plt.figure()
plt.plot((np.arange(len(data["line_current"])) + 0.5) * time_step, data["line_current"] / 1e3, color="black", linewidth=2, label="line current")
plt.xlabel("Time (s)")
plt.ylabel("Current (kA)")
plt.grid(True)
plt.legend()
plt.savefig(figures_folder / f"{simulation}_line_current.pdf")
plt.close()

E_V_per_km = data["E"] * 1e3
Ex_V_per_km, Ey_V_per_km = E_V_per_km[:, 0, :, :, ground_surface_z_index], E_V_per_km[:, 1, :, :, ground_surface_z_index]
nodes_x, nodes_y, nodes_z = E_V_per_km.shape[2:]
half_cell_km = cell_km / 2
Ex_extent = [0, nodes_x * cell_km, -half_cell_km, nodes_y * cell_km - half_cell_km]
Ey_extent = [-half_cell_km, nodes_x * cell_km - half_cell_km, 0, nodes_y * cell_km]
interior = np.s_[:, layer_cells:-layer_cells, layer_cells:-layer_cells]
Ex_ticks, Ey_ticks = np.linspace(0, 4, 11), np.linspace(-0.5, 0.5, 11)
width_km, height_km, pml_km = (nodes_x - 1) * cell_km, (nodes_y - 1) * cell_km, (layer_cells - 1) * cell_km
pml_frame = matplotlib.path.Path(
    [(0, 0), (width_km, 0), (width_km, height_km), (0, height_km), (0, 0),
     (pml_km, pml_km), (pml_km, height_km - pml_km), (width_km - pml_km, height_km - pml_km), (width_km - pml_km, pml_km), (pml_km, pml_km)],
    [matplotlib.path.Path.MOVETO, *[matplotlib.path.Path.LINETO] * 3, matplotlib.path.Path.CLOSEPOLY] * 2,
)


def box_faces(x_range, y_range, z_range):
    corners = np.array(np.meshgrid(x_range, y_range, z_range, indexing="ij")).reshape(3, -1).T
    return [corners[[0, 1, 3, 2]], corners[[4, 5, 7, 6]], corners[[0, 1, 5, 4]], corners[[2, 3, 7, 6]], corners[[0, 2, 6, 4]], corners[[1, 3, 7, 5]]]


depth_km, surface_km = (nodes_z - 1) * cell_km, ground_surface_z_index * cell_km
figure = plt.figure(figsize=(5, 12), layout="constrained")
domain_axes = figure.add_subplot(3, 1, 1, projection="3d")
Ex_axes, Ey_axes = figure.add_subplot(3, 1, 2), figure.add_subplot(3, 1, 3)
domain_axes.add_collection3d(Poly3DCollection(box_faces([0, width_km], [0, height_km], [0, depth_km]), facecolor=(0, 0, 0, 0), edgecolor="black", linewidth=0.8))
domain_axes.add_collection3d(Poly3DCollection(box_faces([pml_km, width_km - pml_km], [pml_km, height_km - pml_km], [pml_km, depth_km - pml_km]), facecolor=(0, 0, 0, 0), edgecolor="gray", linewidth=0.8, linestyle="dashed"))
domain_axes.add_collection3d(Poly3DCollection(box_faces([0, width_km], [0, height_km], [0, surface_km]), facecolor=(0.55, 0.35, 0.15, 0.15), edgecolor="none"))
domain_axes.add_collection3d(Poly3DCollection([[(0, 0, surface_km), (width_km, 0, surface_km), (width_km, height_km, surface_km), (0, height_km, surface_km)]], facecolor=(0.85, 0.1, 0.1, 0.5), edgecolor="red", linewidth=1.5))
domain_axes.plot(np.array(line[1].indices(nodes_x)[:2]) * cell_km, [line[2] * cell_km] * 2, [line[3] * cell_km] * 2, color="black", linewidth=2)
domain_axes.legend(
    handles=[
        Patch(facecolor=(0.85, 0.1, 0.1, 0.5), edgecolor="red", label=rf"plotted plane, $z = {surface_km:g}$ km"),
        Patch(facecolor=(0.55, 0.35, 0.15, 0.3), label="ground"),
        Line2D([], [], color="black", linewidth=2, label="line current"),
        Line2D([], [], color="gray", linestyle="dashed", label="PML inner boundary"),
    ],
    loc="upper left",
    fontsize="small",
)
domain_axes.set_xlim(0, width_km)
domain_axes.set_ylim(0, height_km)
domain_axes.set_zlim(0, depth_km)
domain_axes.set_box_aspect((width_km, height_km, depth_km))
domain_axes.set_xlabel(r"$x$ (km)")
domain_axes.set_ylabel(r"$y$ (km)")
domain_axes.set_zlabel(r"$z$ (km)")
domain_axes.set_title("Position of the plotted plane in the domain")
Ex_image = Ex_axes.imshow(np.abs(Ex_V_per_km[0]).T, origin="lower", extent=Ex_extent, cmap=plt.get_cmap("viridis", 10), vmin=Ex_ticks[0], vmax=Ex_ticks[-1])
Ey_image = Ey_axes.imshow(Ey_V_per_km[0].T, origin="lower", extent=Ey_extent, cmap=plt.get_cmap("viridis", 10), vmin=Ey_ticks[0], vmax=Ey_ticks[-1])
figure.colorbar(Ex_image, ax=Ex_axes, ticks=Ex_ticks, label=r"$|E_x|$ (V/km)")
figure.colorbar(Ey_image, ax=Ey_axes, ticks=Ey_ticks, label=r"$E_y$ (V/km)")
for axes in (Ex_axes, Ey_axes):
    axes.set_xlabel(r"$x$ (km)")
    axes.set_ylabel(r"$y$ (km)")
    for offset, linestyle in ((0, "solid"), (half_cell_km, "dashed")):
        axes.vlines(np.arange(nodes_x) * cell_km + offset, 0, height_km, color="gray", linewidth=0.2, linestyle=linestyle, zorder=0.5)
        axes.hlines(np.arange(nodes_y) * cell_km + offset, 0, width_km, color="gray", linewidth=0.2, linestyle=linestyle, zorder=0.5)
    axes.plot(np.array(line[1].indices(nodes_x)[:2]) * cell_km, [line[2] * cell_km] * 2, color="black", linewidth=2, label="line current")
    axes.add_patch(PathPatch(pml_frame, facecolor=(1, 1, 1, 0.5), edgecolor="black", hatch="//", linewidth=1, label="PML"))
    axes.set_xlim(0, width_km)
    axes.set_ylim(0, height_km)
    axes.legend(loc="upper right")


def draw_frame(frame):
    Ex_image.set_data(np.abs(Ex_V_per_km[frame]).T)
    Ey_image.set_data(Ey_V_per_km[frame].T)
    Ex_axes.set_title(rf"$E_x$ at the ground surface, $t = {frame_times[frame]:.4f}$ s")
    Ey_axes.set_title(rf"$E_y$ at the ground surface, $t = {frame_times[frame]:.4f}$ s")


largest_frame = np.abs(Ex_V_per_km[interior]).max(axis=(1, 2)).argmax()
FuncAnimation(figure, draw_frame, frames=len(Ex_V_per_km)).save(figures_folder / f"{simulation}_Ex_Ey.gif", writer=PillowWriter(fps=10))
draw_frame(largest_frame)
figure.savefig(figures_folder / f"{simulation}_Ex_Ey_largest.pdf")


def slice_quads(normal_axis, normal_index, kept_nodes):
    in_plane_axes = [axis for axis in range(3) if axis != normal_axis]
    node_indices = np.zeros((kept_nodes.sum(), 3), dtype=int)
    node_indices[:, normal_axis] = normal_index
    node_indices[:, in_plane_axes] = np.argwhere(kept_nodes)
    corner_offsets = np.zeros((4, 3))
    corner_offsets[:, in_plane_axes] = [[-1, -1], [1, -1], [1, 1], [-1, 1]]
    return np.clip((node_indices[:, None, :] + corner_offsets / 2) * cell_km, 0, [width_km, height_km, depth_km]), node_indices


middle_x_index = nodes_x // 2
slices = [
    slice_quads(0, middle_x_index, np.ones((nodes_y, nodes_z), dtype=bool)),
    slice_quads(1, line[2], np.ones((nodes_x, nodes_z), dtype=bool)),
    slice_quads(2, ground_surface_z_index, ~((np.arange(nodes_x)[:, None] > middle_x_index) & (np.arange(nodes_y) < line[2]))),
]
slice_nodes = np.concatenate([node_indices for _, node_indices in slices])
slice_node_indices = tuple(slice_nodes.T)
slice_nodes_in_pml = ((slice_nodes < layer_cells - 1) | (slice_nodes > np.array([nodes_x, nodes_y, nodes_z]) - layer_cells)).any(axis=1)
magnitude_V_per_km = np.sqrt(sum((0.5 * (E_V_per_km[:, axis] + np.roll(E_V_per_km[:, axis], 1, axis=axis + 1))) ** 2 for axis in range(3)))
magnitude_colormap = plt.get_cmap("viridis", 10)


def scientific_label(value, _):
    exponent = int(np.floor(np.log10(value)))
    return rf"${value / 10**exponent:.1f}\times10^{{{exponent}}}$"


def save_field_animation(magnitude_norm, colorbar_ticks, colorbar_format, name):
    field_figure = plt.figure(figsize=(7, 6), layout="constrained")
    field_axes = field_figure.add_subplot(projection="3d", computed_zorder=False)
    field_slices = Poly3DCollection(np.concatenate([quads for quads, _ in slices]), linewidth=0.3)
    field_axes.add_collection3d(field_slices)
    field_axes.plot(np.array(line[1].indices(nodes_x)[:2]) * cell_km, [line[2] * cell_km] * 2, [line[3] * cell_km] * 2, color="black", linewidth=2, zorder=3)
    field_figure.colorbar(
        matplotlib.cm.ScalarMappable(magnitude_norm, magnitude_colormap), ax=field_axes, ticks=colorbar_ticks, format=colorbar_format, shrink=0.6, label=r"$|\mathbf{E}|$ (V/km)"
    )
    field_axes.set_xlim(0, width_km)
    field_axes.set_ylim(0, height_km)
    field_axes.set_zlim(0, depth_km)
    field_axes.set_box_aspect((width_km, height_km, depth_km))
    field_axes.set_xlabel(r"$x$ (km)")
    field_axes.set_ylabel(r"$y$ (km)")
    field_axes.set_zlabel(r"$z$ (km)")
    field_axes.view_init(elev=25, azim=-60)
    field_axes.legend(
        handles=[
            Line2D([], [], color="black", linewidth=2, label="line current"),
            Patch(facecolor=0.5 * np.array(magnitude_colormap(0.5)) + 0.5, edgecolor="black", linewidth=0.5, label="PML (colors mixed with white)"),
        ],
        loc="upper left",
    )

    def draw_field_frame(frame):
        slice_colors = magnitude_colormap(magnitude_norm(np.maximum(magnitude_V_per_km[frame][slice_node_indices], magnitude_norm.vmin)))
        slice_colors[slice_nodes_in_pml] = 0.5 * slice_colors[slice_nodes_in_pml] + 0.5
        field_slices.set_facecolor(slice_colors)
        field_slices.set_edgecolor(slice_colors)
        field_axes.set_title(
            rf"$|\mathbf{{E}}|$ on the planes $x = {middle_x_index * cell_km:g}$ km, $y = {line[2] * cell_km:g}$ km, $z = {surface_km:g}$ km (ground surface)"
            "\n"
            rf"$t = {frame_times[frame]:.4f}$ s"
        )

    FuncAnimation(field_figure, draw_field_frame, frames=len(magnitude_V_per_km)).save(figures_folder / f"{simulation}_{name}.gif", writer=PillowWriter(fps=10))
    return field_figure, draw_field_frame


field_figure, draw_field_frame = save_field_animation(matplotlib.colors.LogNorm(1e-3, 1e2), 10.0 ** np.arange(-3, 3), None, "E_3d")
draw_field_frame(largest_frame)
field_figure.savefig(figures_folder / f"{simulation}_E_3d_largest.pdf")
largest_magnitude_on_planes = magnitude_V_per_km[:, *slice_node_indices].max()
save_field_animation(
    matplotlib.colors.LogNorm(largest_magnitude_on_planes / 1e5, largest_magnitude_on_planes),
    largest_magnitude_on_planes * 10.0 ** np.arange(-5, 1),
    matplotlib.ticker.FuncFormatter(scientific_label),
    "E_3d_field_range",
)
