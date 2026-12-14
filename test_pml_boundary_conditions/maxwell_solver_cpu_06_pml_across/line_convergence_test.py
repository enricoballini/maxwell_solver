import time
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from config import (
    cell_size,
    speed_of_light,
    time_step,
    vacuum_permeability,
)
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
nodes_along_x = 3  # fields independent of x
line_index = layer_cells + 8
excluded_distance = 30e3
sample_times = (1 + np.arange(time_steps)) * time_step
space_refinements = np.array([1, 2, 4, 8, 16, 32])
space_study_time_refinement = 32
time_refinements = np.array([2, 16, 64])
time_study_space_refinement = 2
reference_time_refinement = 256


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


def sample_mask(space_refinement):
    index = np.arange(space_refinement * (nodes - 1) + 1)
    in_interior = (index >= space_refinement * layer_cells) & (index < space_refinement * (nodes - 1 - layer_cells))
    from_line = cell_size / space_refinement * (index - space_refinement * line_index)
    far_from_line = np.hypot(from_line[:, None], from_line[None, :]) >= excluded_distance
    return (
        (np.arange(nodes_along_x) == 1)[:, None, None]
        & in_interior[None, :, None]
        & in_interior[None, None, :]
        & far_from_line[None]
    )


def exact_E_and_B(space_refinement):
    size = cell_size / space_refinement
    from_line = size * (np.argwhere(sample_mask(space_refinement))[:, 1:] - space_refinement * line_index)
    zeros = np.zeros(len(from_line))
    By_offsets = from_line + [0, size / 2]
    Bz_offsets = from_line + [size / 2, 0]
    By_distance, Bz_distance = np.hypot(*By_offsets.T), np.hypot(*Bz_offsets.T)
    for sample_time in sample_times:
        Ex = exact_Ex(np.hypot(*from_line.T), sample_time)
        By = -exact_B_around_line(By_distance, sample_time) * By_offsets[:, 1] / By_distance
        Bz = exact_B_around_line(Bz_distance, sample_time) * Bz_offsets[:, 0] / Bz_distance
        yield np.array([[Ex, zeros, zeros], [zeros, By, Bz]])


def sampled_E_and_B(space_refinement, time_refinement):
    shape = (nodes_along_x,) + (space_refinement * (nodes - 1) + 1,) * 2
    size, step_size = cell_size / space_refinement, time_step / time_refinement
    line = space_refinement * line_index
    sampled_nodes = sample_mask(space_refinement)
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
        number_cells=space_refinement * layer_cells,
    )
    H_pml_memory, E_pml_memory = np.zeros((3, 3, *shape)), np.zeros((3, 3, *shape))
    for step in range(time_refinement * time_steps + 1):
        curl_E = curl_with_pml(curl_E_parts, E, H_pml_profiles, H_pml_memory)
        H[updated_H] -= (step_size / vacuum_permeability * curl_E)[updated_H]
        if step > 0 and step % time_refinement == 0:
            yield np.array([sampled_E, (previous_B + vacuum_permeability * H[:, sampled_nodes]) / 2])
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


def relative_errors(samples_in_time, references_in_time):
    difference_maximum, reference_maximum = np.zeros(2), np.zeros(2)
    for samples, reference in zip(samples_in_time, references_in_time, strict=True):
        difference_maximum = np.maximum(difference_maximum, np.linalg.norm(samples - reference, axis=1).max(axis=1))
        reference_maximum = np.maximum(reference_maximum, np.linalg.norm(reference, axis=1).max(axis=1))
    return difference_maximum / reference_maximum


if __name__ == "__main__":
    start_time = time.time()
    space_errors = []
    for space_refinement in space_refinements:
        samples = sampled_E_and_B(space_refinement, space_study_time_refinement)
        space_errors.append(relative_errors(samples, exact_E_and_B(space_refinement)))
        print(
            f"cell size {cell_size / space_refinement / 1e3:g} km, time step {time_step / space_study_time_refinement * 1e6:.3g} us:"
            f" E error {space_errors[-1][0]:.2e}, B error {space_errors[-1][1]:.2e}",
            flush=True,
        )
    references = list(sampled_E_and_B(time_study_space_refinement, reference_time_refinement))
    time_errors = []
    for time_refinement in time_refinements:
        time_errors.append(relative_errors(sampled_E_and_B(time_study_space_refinement, time_refinement), references))
        print(
            f"cell size {cell_size / time_study_space_refinement / 1e3:g} km, time step {time_step / time_refinement * 1e6:.3g} us:"
            f" E error {time_errors[-1][0]:.2e}, B error {time_errors[-1][1]:.2e}",
            flush=True,
        )
    space_errors, time_errors = np.array(space_errors).T, np.array(time_errors).T
    for name, errors, refinements in (("space", space_errors, space_refinements), ("time", time_errors, time_refinements)):
        orders = np.log(errors[:, :-1] / errors[:, 1:]) / np.log(refinements[1:] / refinements[:-1])
        print(f"    {name} orders E {orders[0].round(2)}, B {orders[1].round(2)}")
    print(f"Done in {time.time() - start_time:.0f} s")

    cell_sizes = cell_size / space_refinements / 1e3
    time_steps_in_microseconds = time_step / time_refinements * 1e6
    figure, (space_axes, time_axes) = plt.subplots(1, 2, figsize=(3.1, 1.75), sharey=True, layout="constrained")
    for axes, steps, errors, refinements in (
        (space_axes, cell_sizes, space_errors, space_refinements),
        (time_axes, time_steps_in_microseconds, time_errors, time_refinements),
    ):
        axes.loglog(steps, errors[0], "o-", markersize=3, color="tab:orange", label=r"$\mathbf{E}$")
        axes.loglog(steps, errors[1], "s-", markersize=3, color="tab:blue", label=r"$\mathbf{B}$")
        axes.loglog(steps, errors[0, 0] * (refinements[0] / refinements) ** 2, "k--", label=r"order 2")
        ticks = steps[:: len(steps) // 3]
        axes.set_xticks(ticks)
        axes.set_xticklabels([f"{tick:.3g}" for tick in ticks])
        axes.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        axes.grid(True, which="major")
    space_axes.set_xlabel(r"$\Delta$ (km)")
    space_axes.set_title(rf"$\Delta t = {time_step / space_study_time_refinement * 1e6:.3g}~\mu$s", fontsize=8)
    time_axes.set_xlabel(r"$\Delta t$ ($\mu$s)")
    time_axes.set_title(rf"$\Delta = {cell_size / time_study_space_refinement / 1e3:g}$ km", fontsize=8)
    space_axes.set_ylabel(r"$e$")
    space_axes.set_ylim(1e-9, 10)
    figures_folder = Path(__file__).with_name("results") / "figures"
    figures_folder.mkdir(parents=True, exist_ok=True)
    figure.savefig(figures_folder / "line_convergence_test.pdf")
    legend_figure = plt.figure(figsize=(3.1, 0.25))
    legend_figure.legend(*space_axes.get_legend_handles_labels(), loc="center", ncols=3, frameon=False)
    legend_figure.savefig(figures_folder / "line_convergence_legend.pdf")
