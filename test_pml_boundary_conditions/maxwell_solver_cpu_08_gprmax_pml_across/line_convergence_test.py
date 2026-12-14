import time
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

import gprMax
from gprMax.updates.cpu_updates import CPUUpdates
from config import (
    cell_size,
    speed_of_light,
    time_step,
    vacuum_permeability,
)

matplotlib.use("Agg")
plt.rcParams.update({"text.usetex": True, "font.family": "serif", "font.size": 8})

results_folder = Path(__file__).with_name("results")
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
    scene = gprMax.Scene()

    def position(node):
        return tuple(float(index * size) for index in node)

    scene.add(gprMax.Domain(p1=position(np.array(shape) - 1)))
    scene.add(gprMax.Discretisation(p1=(size, size, size)))
    scene.add(gprMax.TimeStepStabilityFactor(f=0.99 * space_refinement / time_refinement))
    scene.add(gprMax.TimeWindow(iterations=time_refinement * time_steps + 2))
    pml_cells = space_refinement * layer_cells
    scene.add(gprMax.PMLThickness(thickness=(0, pml_cells, pml_cells, 0, pml_cells, pml_cells)))
    source_times = (np.arange(time_refinement * time_steps + 2) + 0.5) * step_size
    scene.add(
        gprMax.Waveform(
            wave_type="user",
            user_values=current(source_times),
            user_time=source_times,
            fill_value="extrapolate",
            id="line_current",
        )
    )
    for x_index in range(nodes_along_x - 1):
        scene.add(gprMax.HertzianDipole(polarisation="x", p1=position((x_index, line, line)), waveform_id="line_current"))
    sampled_nodes = sample_mask(space_refinement)
    output_iterations = set((time_refinement * (1 + np.arange(time_steps))).tolist())
    stored_E, stored_H = {}, {}

    def store_fields(updates, iteration):
        grid = updates.grid
        if iteration in output_iterations:
            stored_E[iteration] = np.array([grid.Ex[sampled_nodes], grid.Ey[sampled_nodes], grid.Ez[sampled_nodes]])
        if iteration in output_iterations or iteration - 1 in output_iterations:
            stored_H[iteration] = np.array([grid.Hx[sampled_nodes], grid.Hy[sampled_nodes], grid.Hz[sampled_nodes]])

    CPUUpdates.store_outputs = store_fields

    output_name = "gprmax_pml_across_line_convergence"
    gprMax.run(
        scenes=[scene],
        outputfile=str(results_folder / output_name),
        cpu_precision="double",
        log_level=30,
        hide_progress_bars=True,
    )
    (results_folder / f"{output_name}.h5").unlink(missing_ok=True)
    for iteration in sorted(output_iterations):
        yield np.array([stored_E[iteration], vacuum_permeability * (stored_H[iteration] + stored_H[iteration + 1]) / 2])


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
