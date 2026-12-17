# ruff: noqa: I001
import os
import time

import domain  # puts the folder of src and utils on the path
import numpy as np
from src import fdtd, time_stepping
from utils import preprocess
from utils.grid import Grid

# problem setup and data: ---------------------------------------------------


def sheet_current(time):
    return peak_sheet_current * (np.maximum(time, 0) / run_time) ** 3  # A/m


def source_current(x, y, z, time, cell_size):
    """J (A/m^2) at (x, y, z): the sheet as its mean over a dual face of height cell_size."""
    current_density = np.zeros((3, *np.broadcast(x, y, z).shape))
    current_density[0] = (
        sheet_current(time) / cell_size * (np.abs(z - sheet_z) < cell_size / 2)
    )
    return current_density


def potential(x, y, z):
    """phi (V): a cos^2 bump of radius bump_radius, zero outside it, max |grad phi| = peak_potential_gradient."""
    distance = np.sqrt(
        (x - bump_center[0]) ** 2
        + (y - bump_center[1]) ** 2
        + (z - bump_center[2]) ** 2
    )
    peak_potential = peak_potential_gradient * 2 * bump_radius / np.pi
    return np.where(
        distance < bump_radius,
        peak_potential * np.cos(np.pi * distance / (2 * bump_radius)) ** 2,
        0,
    )


def discrete_gradient(node_values):
    """grad_h phi on the E edges, (component, i, j, k): (phi_{i+1} - phi_i) / cell_size along each axis."""
    gradient = np.zeros((3, *node_values.shape))
    for axis in range(3):
        edges_before_far_face = [slice(None)] * 3
        edges_before_far_face[axis] = slice(0, -1)
        gradient[(axis, *edges_before_far_face)] = (
            np.diff(node_values, axis=axis) / domain.cell_size
        )
    return gradient


speed_of_light = 299_792_458  # m/s
vacuum_permeability = 4e-7 * np.pi  # H/m
vacuum_permittivity = 1 / (vacuum_permeability * speed_of_light**2)  # F/m
electric_offsets = 0.5 * np.eye(3)  # E and J components, in cells from the node

run_time = 2e-4  # s
time_step_max_for_stability = domain.cell_size / (np.sqrt(3) * speed_of_light)
step_count = int(np.ceil(run_time / (0.99 * time_step_max_for_stability)))
time_step = run_time / step_count  # s

# PML
alpha_max = 1e-8
pml_grading_order = 3
pml_alpha_grading_order = 1
pml_kappa_max = 1
pml_sigma_max_factor = 0.8

# current sheet along x, on all J_x nodes of one z plane, PML included
peak_sheet_current = 1  # A/m, reached at run_time
sheet_z = domain.pml_width + 0.3 * domain.domain_z_length  # m, on J_x nodes

# uniform medium; charge relaxation time tau = eps0 / sigma
relative_permittivity = 1
conductivity = 2e-7  # S/m
relaxation_time = vacuum_permittivity / conductivity  # s

# phi: bump in the middle of the domain, zero on the PML
bump_center = (
    domain.pml_width + domain.domain_x_length / 2,
    domain.pml_width + domain.domain_y_length / 2,
    domain.pml_width + domain.domain_z_length / 2,
)  # m
bump_radius = 30_000  # m
peak_potential_gradient = 1e4  # V/m

# full fields of every snapshot_interval-th sample are saved for ParaView
snapshot_interval = 2

# the plane x = bump_center[0] of the figures, and the physical domain of the distances
slice_node_x = domain.node_index(bump_center[0])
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


# ---------------------------------------------------------------------------------------


def node_positions(offset):
    return np.meshgrid(
        *[
            domain.cell_size * (np.arange(n) + shift)
            for n, shift in zip(domain.grid_shape, offset)
        ],
        indexing="ij",
    )


def l2_norm(field):
    """||field||_{L^2} over the physical domain, (component, i, j, k)."""
    return np.sqrt(domain.cell_size**3) * np.linalg.norm(
        field[(slice(None), *physical_region)]
    )


def run(run_number, first_run_samples):
    """Simulation number run_number; run 2 gets E^1 + grad_h phi, on top of run 1.

    Returns the fields of every sample in the physical domain (for the next run) and the results.
    """
    assert (sheet_z / domain.cell_size).is_integer(), "sheet not on J_x nodes"
    current_hook = time_stepping.make_current_source_hook(
        source_current=source_current,
        current_positions=[node_positions(offset) for offset in electric_offsets],
        time_step=time_step,
        cell_size=domain.cell_size,
    )
    potential_gradient = discrete_gradient(potential(*node_positions((0, 0, 0))))
    # add_current_density does E -= 2 dt / (2 eps0 + sigma dt) J: this J adds grad_h phi to E
    gradient_current = (
        -potential_gradient
        * (2 * vacuum_permittivity * relative_permittivity + conductivity * time_step)
        / (2 * time_step)
    )

    def add_sources_hook(simulation, step):
        current_hook(simulation, step)
        if run_number == 2 and step == 0:
            for component in range(3):
                fdtd.add_current_density(
                    simulation, "xyz"[component], (0, 0, 0), gradient_current[component]
                )

    samples, electric_field_slices, magnetic_field_slices = [], [], []
    distances = []  # ||E2 - E1||, ||B2 - B1||, ||E1||, ||B1||

    def save_output(time_step_idx, electric_field, magnetic_field):
        if (time_step_idx - 1) % snapshot_interval == 0:
            np.savez(f"results/fields_run{run_number}_{time_step_idx:04d}.npz", E=electric_field, B=magnetic_field)
        electric_field_slices.append(electric_field[:, slice_node_x])
        magnetic_field_slices.append(magnetic_field[:, slice_node_x])
        if first_run_samples is None:
            samples.append(
                (electric_field[(slice(None), *physical_region)], magnetic_field[(slice(None), *physical_region)])
            )
        else:
            first_E, first_B = first_run_samples[time_step_idx - 1]
            distances.append(
                [
                    np.linalg.norm(electric_field[(slice(None), *physical_region)] - first_E),
                    np.linalg.norm(magnetic_field[(slice(None), *physical_region)] - first_B),
                    np.linalg.norm(first_E),
                    np.linalg.norm(first_B),
                ]
            )

    preprocess.check_domain_lengths(
        (domain.domain_x_length, domain.domain_y_length, domain.domain_z_length),
        domain.cell_size,
    )
    preprocess.check_alpha_max(alpha_max)
    preprocess.check_time_step(
        time_step,
        domain.cell_size,
        (relative_permittivity,) * 3,
        vacuum_permeability,
        vacuum_permittivity,
    )
    grid = Grid(
        cell_size=domain.cell_size,
        domain_xyz_lengths=tuple(
            (n - 2 * domain.pml_layer_count) * domain.cell_size for n in domain.grid_shape
        ),
        boundary_condition_x_low="pml",
        boundary_condition_x_high="pml",
        boundary_condition_y_low="pml",
        boundary_condition_y_high="pml",
        boundary_condition_z_low="pml",
        boundary_condition_z_high="pml",
        pml_layer_count=domain.pml_layer_count,
    )
    tic = time.time()
    time_stepping.run_simulation(
        vacuum_permeability=vacuum_permeability,
        vacuum_permittivity=vacuum_permittivity,
        conductivity=(conductivity,) * 3,
        relative_permittivity=(relative_permittivity,) * 3,
        add_sources_hook=add_sources_hook,
        grid=grid,
        time_step=time_step,
        step_count=step_count,
        boundary_condition_data_per_face={},
        first_ex_edge_with_pml_memory=0,
        alpha_max=alpha_max,
        pml_grading_order=pml_grading_order,
        pml_alpha_grading_order=pml_alpha_grading_order,
        pml_kappa_max=pml_kappa_max,
        pml_sigma_max_factor=pml_sigma_max_factor,
        steps_between_progress_prints=step_count,
        steps_between_output_saves=1,
        save_output=save_output,
    )
    print(
        f"grid {domain.grid_shape}, {step_count} steps, {time.time() - tic:.3e} s",
        flush=True,
    )
    results = {
        "E_slices": np.array(electric_field_slices),
        "B_slices": np.array(magnetic_field_slices),
        "potential_gradient_norm": l2_norm(potential_gradient),
        "physical_node_ranges": np.array(
            [[axis.start, axis.stop] for axis in physical_region]
        ),
    }
    if distances:
        results["distances"] = np.sqrt(domain.cell_size**3) * np.array(distances)
    return samples, results


if __name__ == "__main__":
    fdtd.reset_gpu()
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    os.makedirs("results", exist_ok=True)
    print(
        f"time step {time_step:.3e} s, relaxation time {relaxation_time:.3e} s "
        f"= {relaxation_time / time_step:.2f} time steps",
        flush=True,
    )

    tic = time.time()
    first_run_samples, first_results = run(1, None)
    np.savez("results/run_1.npz", **first_results)
    _, second_results = run(2, first_run_samples)
    np.savez("results/run_2.npz", **second_results)

    distances = second_results["distances"]
    decay_per_step = (
        2 * vacuum_permittivity * relative_permittivity - conductivity * time_step
    ) / (2 * vacuum_permittivity * relative_permittivity + conductivity * time_step)
    for sample in (1, 2, round(relaxation_time / time_step) + 1, step_count):
        elapsed = (sample - 1) * time_step
        print(
            f"t_n - t_1 = {elapsed:.3e} s: ||E2 - E1|| {distances[sample - 1, 0]:.3e}, "
            f"||grad_h phi|| exp(-(t_n - t_1)/tau) "
            f"{second_results['potential_gradient_norm'] * np.exp(-elapsed / relaxation_time):.3e}, "
            f"||grad_h phi|| g^(n-1) "
            f"{second_results['potential_gradient_norm'] * decay_per_step ** (sample - 1):.3e}, "
            f"||E1|| {distances[sample - 1, 2]:.3e}, "
            f"||B2 - B1|| / max_t ||B1|| {distances[sample - 1, 1] / distances[:, 3].max():.3e}",
            flush=True,
        )
    print("Elapsed time is %e seconds." % (time.time() - tic))

    fdtd.reset_gpu()

    print("Done!")
