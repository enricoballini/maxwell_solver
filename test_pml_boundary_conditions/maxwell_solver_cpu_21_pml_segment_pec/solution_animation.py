from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import BoundaryNorm

from config import cell_size, pml_frequency_shift_maximum, time_step, vacuum_permeability
from fdtd import E_update_coefficients, cpml_profiles, curl_matrix_parts, curl_with_pml, updated_nodes

matplotlib.use("Agg")
plt.rcParams.update({"text.usetex": True, "font.family": "serif", "font.size": 8})

peak_current = 100e3
time_steps = 60
run_time = time_steps * time_step
layer_cells = 5
nodes = 2 * layer_cells + 17
line_index = layer_cells + 8
interior_cells = nodes - 1 - 2 * layer_cells
segment_tips = line_index + np.array([-1, 1]) * (interior_cells // 4)
space_refinement, time_refinement = 2, 2


def current(time):
    return peak_current * (np.maximum(time, 0) / run_time) ** 3


shape = (space_refinement * (nodes - 1) + 1,) * 3
size, step_size = cell_size / space_refinement, time_step / time_refinement
line = space_refinement * line_index
segment = np.s_[space_refinement * segment_tips[0] : space_refinement * segment_tips[1]]
E, H = np.zeros((3, *shape)), np.zeros((3, *shape))
E_decay, curl_H_coefficient = E_update_coefficients(
    step_size, relative_permittivity=np.ones((3, *shape)), conductivity=np.zeros((3, *shape))
)
updated_H, updated_E = updated_nodes(shape)
curl_E_parts = curl_matrix_parts(shape, size)
curl_H_parts = [part.T for part in curl_E_parts]
H_pml_profiles, E_pml_profiles = cpml_profiles(
    shape, size, step_size, pml_frequency_shift_maximum, number_cells=space_refinement * layer_cells
)
H_pml_memory, E_pml_memory = np.zeros((3, 3, *shape)), np.zeros((3, 3, *shape))
E_frames, B_frames, E_cross_frames, B_cross_frames = [], [], [], []
for step in range(time_refinement * time_steps):
    curl_E = curl_with_pml(curl_E_parts, E, H_pml_profiles, H_pml_memory)
    H[updated_H] -= (step_size / vacuum_permeability * curl_E)[updated_H]
    curl_H = curl_with_pml(curl_H_parts, H, E_pml_profiles, E_pml_memory)
    E[updated_E] = (E_decay * E + curl_H_coefficient * curl_H)[updated_E]
    E[0, segment, line, line] -= curl_H_coefficient[0, segment, line, line] * current((step + 0.5) * step_size) / size**2
    if (step + 1) % time_refinement == 0:
        E_frames.append(E[0, :, :, line].T.copy())
        B_frames.append(vacuum_permeability * H[2, :, :, line].T.copy())
        E_cross_frames.append(E[0, line, :, :].T.copy())
        B_cross_frames.append(vacuum_permeability * H[2, line, :, :].T.copy())

fields = [np.array(frames) for frames in (E_frames, B_frames, E_cross_frames, B_cross_frames)]
extent = np.array([0, nodes - 1, 0, nodes - 1]) * cell_size / 1e3
pml_inner = cell_size * np.array([layer_cells, nodes - 1 - layer_cells]) / 1e3
figure, axes = plt.subplots(2, 2, figsize=(7.0, 6.0), layout="constrained")
images = []
for axis, frames, label, axis_labels in zip(
    axes.ravel(),
    fields,
    (r"$E_x$ (V/m)", r"$B_z$ (T)") * 2,
    ((r"$x$ (km)", r"$y$ (km)"),) * 2 + ((r"$y$ (km)", r"$z$ (km)"),) * 2,
):
    limit = np.abs(frames).max()
    norm = BoundaryNorm(np.linspace(-limit, limit, 11), ncolors=256)
    images.append(axis.imshow(frames[0], origin="lower", extent=extent, cmap="viridis", norm=norm, interpolation="nearest"))
    figure.colorbar(images[-1], ax=axis, label=label, format="%.1e")
    if axis_labels[0] == r"$x$ (km)":
        axis.plot(cell_size * segment_tips / 1e3, [cell_size * line_index / 1e3] * 2, "w-", linewidth=1.2)
    else:
        axis.plot(cell_size * line_index / 1e3, cell_size * line_index / 1e3, "wo", markersize=3)
    axis.add_patch(plt.Rectangle((pml_inner[0],) * 2, *(pml_inner[1] - pml_inner[0],) * 2, fill=False, edgecolor="w", linestyle="--", linewidth=0.8))
    axis.set_xlabel(axis_labels[0])
    axis.set_ylabel(axis_labels[1])
for axis in axes[0]:
    axis.set_title(r"plane $z = z_\ell$")
for axis in axes[1]:
    axis.set_title(r"plane $x = x_\ell$ (segment centre)")
title = figure.suptitle("")


def draw(frame):
    for image, frames in zip(images, fields):
        image.set_data(frames[frame])
    title.set_text(rf"$t = {(frame + 1) * time_step * 1e3:.3f}$ ms")
    return images


figures_folder = Path(__file__).with_name("results") / "figures"
figures_folder.mkdir(parents=True, exist_ok=True)
FuncAnimation(figure, draw, frames=time_steps).save(figures_folder / "solution_E_B.gif", writer=PillowWriter(fps=8), dpi=250)
for fraction in (0.25, 0.5, 1.0):
    draw(int(fraction * time_steps) - 1)
    figure.savefig(figures_folder / f"solution_E_B_step_{int(fraction * time_steps)}.pdf")
