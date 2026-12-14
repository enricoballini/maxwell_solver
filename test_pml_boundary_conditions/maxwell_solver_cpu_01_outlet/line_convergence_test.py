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
    vacuum_permittivity,
)
from fdtd import (
    E_update_coefficients,
    curl_matrices,
    existing_edges_and_faces,
    outlet_conductivity,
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

space_refinements = np.array([1, 2, 4])
space_study_time_refinement = 16
time_refinements = np.array([2, 16, 64])
time_study_space_refinement = 2
reference_time_refinement = 256

all_faces = (0, 1, 2)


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
        * (
            (times**2 + 2 * travel_time**2) * crossed
            - 3 * times * travel_time**2 * stretch
        )
    )


def sample_mask(space_refinement):
    index = np.arange(space_refinement * (nodes - 1) + 1)
    in_interior = (index >= space_refinement * layer_cells) & (
        index < space_refinement * (nodes - 1 - layer_cells)
    )
    from_line = cell_size / space_refinement * (index - space_refinement * line_index)
    far_from_line = (
        np.hypot(from_line[:, None], from_line[None, :]) >= excluded_distance
    )
    return (
        in_interior[:, None, None]
        & in_interior[None, :, None]
        & in_interior[None, None, :]
        & far_from_line[None]
    )


def exact_E_and_B(space_refinement):
    size = cell_size / space_refinement
    from_line = size * (
        np.argwhere(sample_mask(space_refinement))[:, 1:]
        - space_refinement * line_index
    )
    zeros = np.zeros(len(from_line))
    By_offsets = from_line + [0, size / 2]
    Bz_offsets = from_line + [size / 2, 0]
    By_distance, Bz_distance = np.hypot(*By_offsets.T), np.hypot(*Bz_offsets.T)
    for sample_time in sample_times:
        Ex = exact_Ex(np.hypot(*from_line.T), sample_time)
        By = (
            -exact_B_around_line(By_distance, sample_time)
            * By_offsets[:, 1]
            / By_distance
        )
        Bz = (
            exact_B_around_line(Bz_distance, sample_time)
            * Bz_offsets[:, 0]
            / Bz_distance
        )
        yield np.array([[Ex, zeros, zeros], [zeros, By, Bz]])


def x_face_outlet_data(shape, size, line):
    indices = np.arange(shape[1]) - line
    y_of_Ey, z_of_Ey = np.meshgrid(
        (indices + 0.5) * size, indices * size, indexing="ij"
    )
    y_of_Ez, z_of_Ez = np.meshgrid(
        indices * size, (indices + 0.5) * size, indexing="ij"
    )
    outward_normal_x = np.array([-1, 1])[:, None, None]
    one_face_conductivity = (
        2
        / (np.sqrt(vacuum_permeability / vacuum_permittivity) * size)
        * existing_edges_and_faces(shape)[0][1:, [0, -1]]
    )

    def outlet_terms(time):
        distance_of_Ey, distance_of_Ez = (
            np.hypot(y_of_Ey, z_of_Ey),
            np.hypot(y_of_Ez, z_of_Ez),
        )
        Bz_at_Ey = exact_B_around_line(distance_of_Ey, time) * y_of_Ey / distance_of_Ey
        By_at_Ez = -exact_B_around_line(distance_of_Ez, time) * z_of_Ez / distance_of_Ez
        return (
            one_face_conductivity
            * speed_of_light
            * np.array([-outward_normal_x * Bz_at_Ey, outward_normal_x * By_at_Ez])
        )

    return outlet_terms


def sampled_E_and_B(space_refinement, time_refinement):
    shape = (space_refinement * (nodes - 1) + 1,) * 3
    size, step_size = cell_size / space_refinement, time_step / time_refinement
    line = space_refinement * line_index
    sampled_nodes = sample_mask(space_refinement)
    E, H = np.zeros((3, *shape)), np.zeros((3, *shape))
    E_decay, curl_H_coefficient = E_update_coefficients(
        step_size,
        relative_permittivity=np.ones((3, *shape)),
        conductivity=outlet_conductivity(shape, size, outlet_axes=all_faces),
    )
    curl_E, curl_H = curl_matrices(shape, size, outlet_axes=all_faces)
    outlet_terms = x_face_outlet_data(shape, size, line)
    for step in range(time_refinement * time_steps + 1):
        H -= step_size / vacuum_permeability * (curl_E @ E.ravel()).reshape(H.shape)
        if step > 0 and step % time_refinement == 0:
            yield np.array(
                [
                    sampled_E,
                    (previous_B + vacuum_permeability * H[:, sampled_nodes]) / 2,
                ]
            )
        if step == time_refinement * time_steps:
            break
        if (step + 1) % time_refinement == 0:
            previous_B = vacuum_permeability * H[:, sampled_nodes]
        E = E_decay * E + curl_H_coefficient * (curl_H @ H.ravel()).reshape(E.shape)
        E[1:, [0, -1]] += curl_H_coefficient[1:, [0, -1]] * outlet_terms(
            (step + 0.5) * step_size
        )
        E[0, :-1, line, line] -= (
            curl_H_coefficient[0, :-1, line, line]
            * current((step + 0.5) * step_size)
            / size**2
        )
        if (step + 1) % time_refinement == 0:
            sampled_E = E[:, sampled_nodes]


def relative_errors(samples_in_time, references_in_time):
    difference_maximum, reference_maximum = np.zeros(2), np.zeros(2)
    for samples, reference in zip(samples_in_time, references_in_time, strict=True):
        difference_maximum = np.maximum(
            difference_maximum, np.linalg.norm(samples - reference, axis=1).max(axis=1)
        )
        reference_maximum = np.maximum(
            reference_maximum, np.linalg.norm(reference, axis=1).max(axis=1)
        )
    return difference_maximum / reference_maximum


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
references = list(
    sampled_E_and_B(time_study_space_refinement, reference_time_refinement)
)
time_errors = []
for time_refinement in time_refinements:
    time_errors.append(
        relative_errors(
            sampled_E_and_B(time_study_space_refinement, time_refinement), references
        )
    )
    print(
        f"cell size {cell_size / time_study_space_refinement / 1e3:g} km, time step {time_step / time_refinement * 1e6:.3g} us:"
        f" E error {time_errors[-1][0]:.2e}, B error {time_errors[-1][1]:.2e}",
        flush=True,
    )
space_errors, time_errors = np.array(space_errors).T, np.array(time_errors).T
for name, errors, refinements in (
    ("space", space_errors, space_refinements),
    ("time", time_errors, time_refinements),
):
    orders = np.log(errors[:, :-1] / errors[:, 1:]) / np.log(
        refinements[1:] / refinements[:-1]
    )
    print(f"    {name} orders E {orders[0].round(2)}, B {orders[1].round(2)}")
print(f"Done in {time.time() - start_time:.0f} s")

cell_sizes = cell_size / space_refinements / 1e3
time_steps_in_microseconds = time_step / time_refinements * 1e6
figure, (space_axes, time_axes) = plt.subplots(
    1, 2, figsize=(3.1, 1.75), sharey=True, layout="constrained"
)
for axes, steps, errors, refinements in (
    (space_axes, cell_sizes, space_errors, space_refinements),
    (time_axes, time_steps_in_microseconds, time_errors, time_refinements),
):
    axes.loglog(steps, errors[0], "o-", markersize=3, color="tab:orange", label=r"$\mathbf{E}$")
    axes.loglog(steps, errors[1], "s-", markersize=3, color="tab:blue", label=r"$\mathbf{B}$")
    axes.loglog(
        steps,
        errors[0, 0] * (refinements[0] / refinements) ** 2,
        "k--",
        label=r"order 2",
    )
    ticks = steps[:: len(steps) // 3]
    axes.set_xticks(ticks)
    axes.set_xticklabels([f"{tick:.3g}" for tick in ticks])
    axes.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    axes.grid(True, which="major")
space_axes.set_xlabel(r"$\Delta$ (km)")
space_axes.set_title(
    rf"$\Delta t = {time_step / space_study_time_refinement * 1e6:.3g}~\mu$s",
    fontsize=8,
)
time_axes.set_xlabel(r"$\Delta t$ ($\mu$s)")
time_axes.set_title(
    rf"$\Delta = {cell_size / time_study_space_refinement / 1e3:g}$ km", fontsize=8
)
space_axes.set_ylabel(r"$e$")
space_axes.set_ylim(1e-9, 10)
figures_folder = Path(__file__).with_name("results") / "figures"
figures_folder.mkdir(parents=True, exist_ok=True)
figure.savefig(figures_folder / "line_convergence_test.pdf")
legend_figure = plt.figure(figsize=(3.1, 0.25))
legend_figure.legend(
    *space_axes.get_legend_handles_labels(), loc="center", ncols=3, frameon=False
)
legend_figure.savefig(figures_folder / "line_convergence_legend.pdf")
