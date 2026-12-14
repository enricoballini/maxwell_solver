import time
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from config import cell_size, speed_of_light, time_step, vacuum_permeability, vacuum_permittivity
from fdtd import (
    E_update_coefficients,
    cpml_profiles,
    curl_matrix_parts,
    curl_with_pml,
    updated_nodes,
)

matplotlib.use("Agg")
plt.rcParams.update({"text.usetex": True, "font.family": "serif", "font.size": 8})

peak_current = 100e3
time_steps = 60
run_time = time_steps * time_step
layer_cells = 5
nodes = 2 * layer_cells + 17
line_index = layer_cells + 8
excluded_distance = 30e3
sample_times = (1 + np.arange(time_steps)) * time_step
space_refinement = 2
time_refinement = 8
frequency_shift_maxima = np.array([1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.08])
mapped_frequency_shift_maxima = [1e-8, 1e-6, 1e-5, 0.08]


def current(time):
    return peak_current * (time / run_time) ** 3


def exact_Ex(distance_from_line, times):
    travel_time = distance_from_line / speed_of_light
    stretch = np.arccosh(np.maximum(times / travel_time, 1))
    crossed = np.sqrt(np.maximum(times**2 - travel_time**2, 0))
    return (
        -3
        * vacuum_permeability
        * peak_current
        / (2 * np.pi * run_time**3)
        * ((times**2 + travel_time**2 / 2) * stretch - 1.5 * times * crossed)
    )


def exact_B_around_line(distance_from_line, times):
    travel_time = distance_from_line / speed_of_light
    stretch = np.arccosh(np.maximum(times / travel_time, 1))
    crossed = np.sqrt(np.maximum(times**2 - travel_time**2, 0))
    return (
        vacuum_permeability
        * peak_current
        / (2 * np.pi * distance_from_line * run_time**3)
        * ((times**2 + 2 * travel_time**2) * crossed - 3 * times * travel_time**2 * stretch)
    )


def sample_mask():
    index = np.arange(space_refinement * (nodes - 1) + 1)
    in_interior = (index >= space_refinement * layer_cells) & (index < space_refinement * (nodes - 1 - layer_cells))
    from_line = cell_size / space_refinement * (index - space_refinement * line_index)
    far_from_line = np.hypot(from_line[:, None], from_line[None, :]) >= excluded_distance
    return (
        in_interior[:, None, None]
        & in_interior[None, :, None]
        & in_interior[None, None, :]
        & far_from_line[None]
    )


def exact_E_and_B():
    size = cell_size / space_refinement
    from_line = size * (np.argwhere(sample_mask())[:, 1:] - space_refinement * line_index)
    zeros = np.zeros(len(from_line))
    By_offsets = from_line + [0, size / 2]
    Bz_offsets = from_line + [size / 2, 0]
    By_distance, Bz_distance = np.hypot(*By_offsets.T), np.hypot(*Bz_offsets.T)
    references = []
    for sample_time in sample_times:
        Ex = exact_Ex(np.hypot(*from_line.T), sample_time)
        By = -exact_B_around_line(By_distance, sample_time) * By_offsets[:, 1] / By_distance
        Bz = exact_B_around_line(Bz_distance, sample_time) * Bz_offsets[:, 0] / Bz_distance
        references.append(np.array([[Ex, zeros, zeros], [zeros, By, Bz]]))
    return np.array(references)


def simulated_E_and_B(frequency_shift_maximum):
    shape = (space_refinement * (nodes - 1) + 1,) * 3
    size, step_size = cell_size / space_refinement, time_step / time_refinement
    line = space_refinement * line_index
    sample_x = space_refinement * (nodes // 2)
    sampled_nodes = sample_mask()
    E, H = np.zeros((3, *shape)), np.zeros((3, *shape))
    E_decay, curl_H_coefficient = E_update_coefficients(
        step_size,
        relative_permittivity=np.ones((3, *shape)),
        conductivity=np.zeros((3, *shape)),
    )
    updated_H, updated_E = updated_nodes(shape)
    curl_E_parts = curl_matrix_parts(shape, size)
    curl_H_parts = [part.T for part in curl_E_parts]
    H_pml_profiles, E_pml_profiles = cpml_profiles(
        shape,
        size,
        step_size,
        frequency_shift_maximum,
        number_cells=space_refinement * layer_cells,
    )
    H_pml_memory, E_pml_memory = np.zeros((3, 3, *shape)), np.zeros((3, 3, *shape))
    samples = []
    for step in range(time_refinement * time_steps + 1):
        curl_E = curl_with_pml(curl_E_parts, E, H_pml_profiles, H_pml_memory)
        H[updated_H] -= (step_size / vacuum_permeability * curl_E)[updated_H]
        if step > 0 and step % time_refinement == 0:
            samples.append(np.array([sampled_E, (previous_B + vacuum_permeability * H[:, sampled_nodes]) / 2]))
        if step == time_refinement * time_steps:
            break
        if (step + 1) % time_refinement == 0:
            previous_B = vacuum_permeability * H[:, sampled_nodes]
        curl_H = curl_with_pml(curl_H_parts, H, E_pml_profiles, E_pml_memory)
        E[updated_E] = (E_decay * E + curl_H_coefficient * curl_H)[updated_E]
        E[0, :-1, line, line] -= (
            curl_H_coefficient[0, :-1, line, line] * current((step + 0.5) * step_size) / size**2
        )
        if (step + 1) % time_refinement == 0:
            sampled_E = E[:, sampled_nodes]
    return np.array(samples), E[0, sample_x]


def relative_errors(samples_in_time, references_in_time):
    difference_maximum, reference_maximum = np.zeros(2), np.zeros(2)
    for samples, reference in zip(samples_in_time, references_in_time, strict=True):
        difference_maximum = np.maximum(difference_maximum, np.linalg.norm(samples - reference, axis=1).max(axis=1))
        reference_maximum = np.maximum(reference_maximum, np.linalg.norm(reference, axis=1).max(axis=1))
    return difference_maximum / reference_maximum


start_time = time.time()
references = exact_E_and_B()
errors, final_Ex = [], {}
for frequency_shift_maximum in frequency_shift_maxima:
    samples, Ex_on_plane = simulated_E_and_B(frequency_shift_maximum)
    errors.append(relative_errors(samples, references))
    final_Ex[frequency_shift_maximum] = Ex_on_plane
    print(
        f"alpha max {frequency_shift_maximum:.0e} S/m: E error {errors[-1][0]:.2e}, B error {errors[-1][1]:.2e}",
        flush=True,
    )
errors = np.array(errors).T
print(f"Done in {time.time() - start_time:.0f} s")

grid_coordinates = cell_size / space_refinement * np.arange(space_refinement * (nodes - 1) + 1) / 1e3
line_coordinate = cell_size * line_index / 1e3
offset_y, offset_z = np.meshgrid(grid_coordinates - line_coordinate, grid_coordinates - line_coordinate, indexing="ij")
with np.errstate(divide="ignore"):
    exact_Ex_on_plane = exact_Ex(1e3 * np.hypot(offset_y, offset_z), run_time)
exact_Ex_on_plane[np.isinf(exact_Ex_on_plane)] = np.nan
layer_edges = cell_size * np.array([layer_cells, nodes - 1 - layer_cells]) / 1e3
interior = (
    (grid_coordinates[:, None] >= layer_edges[0])
    & (grid_coordinates[:, None] <= layer_edges[1])
    & (grid_coordinates[None, :] >= layer_edges[0])
    & (grid_coordinates[None, :] <= layer_edges[1])
)
pml_conductivity_at_face = 3.2 * np.sqrt(vacuum_permittivity / vacuum_permeability) * space_refinement / cell_size
field_limit = 100
difference_limit = 10
color_bins = 10
contour_levels = [-80, -40, -20, -10]
extent = [grid_coordinates[0], grid_coordinates[-1]] * 2


def alpha_label(value):
    exponent = np.log10(value)
    value_text = f"10^{{{exponent:.0f}}}" if exponent == round(exponent) else f"{value:g}"
    return rf"$\alpha_{{\max}} = {value_text}$"


def draw_layer_edge(axes):
    axes.add_patch(
        plt.Rectangle(
            (layer_edges[0], layer_edges[0]),
            layer_edges[1] - layer_edges[0],
            layer_edges[1] - layer_edges[0],
            fill=False,
            linestyle=":",
            linewidth=0.6,
            color="k",
        )
    )
    axes.set_xticks([0, 130, 260])
    axes.set_yticks([0, 130, 260])


figure, all_axes = plt.subplots(2, 5, figsize=(6.5, 3.1), layout="constrained")
panels = [(r"exact", exact_Ex_on_plane)] + [(alpha_label(value), final_Ex[value]) for value in mapped_frequency_shift_maxima]
for column, (title, Ex_on_plane) in enumerate(panels):
    field_axes = all_axes[0, column]
    field_image = field_axes.imshow(Ex_on_plane.T, origin="lower", extent=extent, cmap=matplotlib.colormaps["Blues_r"].resampled(color_bins), vmin=-field_limit, vmax=0)
    field_axes.contour(grid_coordinates, grid_coordinates, Ex_on_plane.T, levels=contour_levels, colors="k", linewidths=0.5, linestyles="solid")
    field_axes.set_title(title, fontsize=7)
    draw_layer_edge(field_axes)
    field_axes.set_xticklabels([])
    if column > 0:
        field_axes.set_yticklabels([])
        difference_axes = all_axes[1, column]
        difference = np.where(interior, Ex_on_plane - exact_Ex_on_plane, np.nan)
        difference_image = difference_axes.imshow(
            difference.T, origin="lower", extent=extent, cmap=matplotlib.colormaps["PuOr_r"].resampled(color_bins), vmin=-difference_limit, vmax=difference_limit
        )
        draw_layer_edge(difference_axes)
        difference_axes.set_xlabel(r"$y$ (km)")
        if column > 1:
            difference_axes.set_yticklabels([])
all_axes[0, 0].set_ylabel(rf"$t_{{60}} = {run_time * 1e3:.2f}$~ms" + "\n" + r"$z$ (km)")
all_axes[1, 1].set_ylabel(r"$z$ (km)")
figure.colorbar(
    field_image, ax=all_axes[0, :], shrink=0.85, ticks=np.linspace(-field_limit, 0, color_bins // 2 + 1), label=r"$E_x$ (V/m)"
)
figure.colorbar(
    difference_image,
    ax=all_axes[1, :],
    shrink=0.85,
    ticks=np.linspace(-difference_limit, difference_limit, color_bins // 2 + 1),
    label=r"$E_x - E_x^{\mathrm{ex}}$ (V/m)",
)
curve_axes = all_axes[1, 0]
curve_axes.loglog(frequency_shift_maxima, errors[0], "o-", markersize=2.5, color="tab:orange", label=r"$e_{\mathbf{E}}$")
curve_axes.loglog(frequency_shift_maxima, errors[1], "s-", markersize=2.5, color="tab:blue", label=r"$e_{\mathbf{B}}$")
curve_axes.axvline(pml_conductivity_at_face, color="k", linestyle=":", linewidth=0.8)
curve_axes.text(pml_conductivity_at_face / 1.5, 3e-2, r"$\sigma_P(0)$", fontsize=6, ha="right")
curve_axes.set_xlabel(r"$\alpha_{\max}$ (S/m)")
curve_axes.set_xticks([1e-10, 1e-6, 1e-2])
curve_axes.set_ylim(1e-3, 1e-1)
curve_axes.grid(True, which="major")
curve_axes.legend(fontsize=6, loc="lower right", handlelength=1.2)
figures_folder = Path(__file__).with_name("results") / "figures"
figures_folder.mkdir(parents=True, exist_ok=True)
figure.savefig(figures_folder / "pml_alpha_test.pdf")
