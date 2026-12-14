import time
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from config import (
    cell_size,
    pml_frequency_shift_maximum,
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
line_index = layer_cells + 8
interior_cells = nodes - 1 - 2 * layer_cells
segment_tips = line_index + np.array([-1, 1]) * (interior_cells // 4)
excluded_distance = 30e3
sample_times = (1 + np.arange(time_steps)) * time_step
space_refinements = np.array([1, 2, 4, 8])
space_study_time_refinement = 16
time_refinements = np.array([2, 16, 64])
time_study_space_refinement = 2
reference_time_refinement = 256


def current(time):
    return peak_current * (np.maximum(time, 0) / run_time) ** 3


def charge(time):
    return peak_current * run_time / 4 * (np.maximum(time, 0) / run_time) ** 4


def clipped_offsets_along_line(points, times):
    from_line = points[:, 1:] - cell_size * line_index
    distance_from_line = np.hypot(*from_line.T)
    reach = np.sqrt(np.maximum((speed_of_light * times) ** 2 - distance_from_line**2, 0))
    offsets = [np.clip(tip - points[:, 0], -reach, reach) for tip in cell_size * segment_tips]
    distances = [np.hypot(offset, distance_from_line) for offset in offsets]
    return from_line, distance_from_line, offsets, distances


def exact_E_at(points, times):
    _, distance_from_line, (start_offset, end_offset), (start_distance, end_distance) = clipped_offsets_along_line(
        points, times
    )
    start_sign, end_sign = np.sign(start_offset), np.sign(end_offset)
    angle_difference = (
        end_sign * np.log(np.abs(end_offset) + end_distance)
        - start_sign * np.log(np.abs(start_offset) + start_distance)
        - (end_sign - start_sign) * np.log(np.where(end_sign != start_sign, distance_from_line, 1))
    )
    E = np.zeros((len(times), 3, len(points)))
    E[:, 0] = (
        -3
        * vacuum_permeability
        * peak_current
        / (4 * np.pi * run_time**3)
        * (
            (times**2 + distance_from_line**2 / (2 * speed_of_light**2)) * angle_difference
            - 2 * times * (end_offset - start_offset) / speed_of_light
            + (end_offset * end_distance - start_offset * start_distance) / (2 * speed_of_light**2)
        )
    )
    for sign, tip in zip((-1, 1), cell_size * segment_tips):
        from_tip = points - [tip, cell_size * line_index, cell_size * line_index]
        distance_from_tip = np.linalg.norm(from_tip, axis=1)
        retarded_time = times - distance_from_tip / speed_of_light
        tip_field = (
            vacuum_permeability
            / (4 * np.pi)
            * (
                speed_of_light**2 * charge(retarded_time) / distance_from_tip**2
                + speed_of_light * current(retarded_time) / distance_from_tip
            )
        )
        E += sign * tip_field[:, None, :] * (from_tip / distance_from_tip[:, None]).T
    return E


def exact_B_at(points, times):
    from_line, distance_from_line, offsets, distances = clipped_offsets_along_line(points, times)
    start_primitive, end_primitive = (
        times**3 * offset / (distance_from_line**2 * distance)
        - 3 * times * np.arcsinh(offset / distance_from_line) / speed_of_light**2
        + 2 * offset / speed_of_light**3
        for offset, distance in zip(offsets, distances)
    )
    B_around_line = (
        vacuum_permeability
        * peak_current
        / (4 * np.pi * run_time**3)
        * distance_from_line
        * (end_primitive - start_primitive)
    )
    return np.stack(
        [
            np.zeros_like(B_around_line),
            -B_around_line * from_line[:, 1] / distance_from_line,
            B_around_line * from_line[:, 0] / distance_from_line,
        ],
        axis=1,
    )


def sample_mask(space_refinement):
    index = np.arange(space_refinement * (nodes - 1) + 1)
    in_interior = (index >= space_refinement * layer_cells) & (index < space_refinement * (nodes - 1 - layer_cells))
    position = cell_size / space_refinement * index
    from_segment_along_x = position - np.clip(position, *(cell_size * segment_tips))
    from_line = position - cell_size * line_index
    distance_from_segment = np.sqrt(
        from_segment_along_x[:, None, None] ** 2 + from_line[None, :, None] ** 2 + from_line[None, None, :] ** 2
    )
    return (
        in_interior[:, None, None]
        & in_interior[None, :, None]
        & in_interior[None, None, :]
        & (distance_from_segment >= excluded_distance)
    )


def exact_E_and_B(space_refinement):
    size = cell_size / space_refinement
    sample_points = size * np.argwhere(sample_mask(space_refinement))
    E_points = sample_points + size / 2 * np.eye(3)[:, None]
    B_points = sample_points + size / 2 * (1 - np.eye(3))[:, None]
    for sample_time in sample_times:
        times = np.array([[sample_time]])
        E = [exact_E_at(points, times)[0, component] for component, points in enumerate(E_points)]
        B = [exact_B_at(points, times)[0, component] for component, points in enumerate(B_points)]
        yield np.array([E, B])


def sampled_E_and_B(space_refinement, time_refinement):
    shape = (space_refinement * (nodes - 1) + 1,) * 3
    size, step_size = cell_size / space_refinement, time_step / time_refinement
    line = space_refinement * line_index
    segment = np.s_[space_refinement * segment_tips[0] : space_refinement * segment_tips[1]]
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
        pml_frequency_shift_maximum,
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
        E[0, segment, line, line] -= (
            curl_H_coefficient[0, segment, line, line] * current((step + 0.5) * step_size) / size**2
        )
        if (step + 1) % time_refinement == 0:
            sampled_E = E[:, sampled_nodes]


def relative_errors(samples_in_time, references_in_time):
    difference_maximum, reference_maximum = np.zeros(2), np.zeros(2)
    for samples, reference in zip(samples_in_time, references_in_time, strict=True):
        difference_maximum = np.maximum(difference_maximum, np.linalg.norm(samples - reference, axis=1).max(axis=1))
        reference_maximum = np.maximum(reference_maximum, np.linalg.norm(reference, axis=1).max(axis=1))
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
figure, (space_axes, time_axes) = plt.subplots(1, 2, figsize=(3.1, 2.0), sharey=True, layout="constrained")
for axes, steps, errors, refinements in (
    (space_axes, cell_sizes, space_errors, space_refinements),
    (time_axes, time_steps_in_microseconds, time_errors, time_refinements),
):
    axes.loglog(steps, errors[0], "o-", markersize=3, color="tab:orange", label=r"$\mathbf{E}$")
    axes.loglog(steps, errors[1], "s-", markersize=3, color="tab:blue", label=r"$\mathbf{B}$")
    axes.loglog(steps, errors[0, 0] * (refinements[0] / refinements) ** 2, "k--", label=r"order 2")
    axes.set_xticks(steps)
    axes.set_xticklabels([f"{step:.3g}" for step in steps])
    axes.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    axes.grid(True, which="major")
space_axes.set_xlabel(r"$\Delta$ (km)")
space_axes.set_title(rf"$\Delta t = {time_step / space_study_time_refinement * 1e6:.3g}~\mu$s", fontsize=8)
time_axes.set_xlabel(r"$\Delta t$ ($\mu$s)")
time_axes.set_title(rf"$\Delta = {cell_size / time_study_space_refinement / 1e3:g}$ km", fontsize=8)
space_axes.set_ylabel(r"$e$")
space_axes.set_ylim(1e-9, 1)
figure.legend(*space_axes.get_legend_handles_labels(), loc="outside lower center", ncols=3, frameon=False)
figures_folder = Path(__file__).with_name("results") / "figures"
figures_folder.mkdir(parents=True, exist_ok=True)
figure.savefig(figures_folder / "segment_convergence_test.pdf")
