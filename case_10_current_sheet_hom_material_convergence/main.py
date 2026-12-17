import math
import os
import sys
import time

import numpy as np
from scipy.special import i0e, i1e

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import fdtd, time_stepping  # noqa: E402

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


def reference_solution(x, y, z, time):
    """E (V/m) and B (T) of the sheet in the unbounded medium, eq:sheet-exact of the notes."""
    height = np.broadcast_to(z - sheet_z, np.broadcast(x, y, z).shape)
    permittivity = relative_permittivity * vacuum_permittivity
    wave_speed = 1 / math.sqrt(vacuum_permeability * permittivity)
    damping_rate = conductivity / (2 * permittivity)
    arrival_time = np.abs(height) / wave_speed

    # Gauss-Legendre quadrature of the tail over the delays from arrival_time to time
    quadrature_nodes, quadrature_weights = np.polynomial.legendre.leggauss(
        quadrature_points_reference_solution
    )
    since_arrival = np.maximum(time - arrival_time, 0)[..., None]
    delay = arrival_time[..., None] + since_arrival * (quadrature_nodes + 1) / 2
    root = np.sqrt(np.maximum(delay**2 - arrival_time[..., None] ** 2, 0))
    damping = np.exp(
        -damping_rate * (delay - root)
    )  # damping * i0e = e^(-a delay) I_0(a root)
    bessel_1_over_root = np.divide(
        damping * i1e(damping_rate * root),
        root,
        out=np.zeros_like(root),
        where=root > 0,
    )
    weighted_current = (
        sheet_current(time - delay) * since_arrival * quadrature_weights / 2
    )

    front = np.exp(-damping_rate * arrival_time) * sheet_current(time - arrival_time)
    electric, magnetic = np.zeros((2, 3, *height.shape))
    electric[0] = (
        -vacuum_permeability
        * wave_speed
        / 2
        * (
            front
            - damping_rate
            * np.sum(
                (damping * i0e(damping_rate * root) - delay * bessel_1_over_root)
                * weighted_current,
                axis=-1,
            )
        )
    )
    magnetic[1] = (
        -vacuum_permeability
        / 2
        * np.sign(height)
        * (
            front
            + damping_rate
            * arrival_time
            * np.sum(bessel_1_over_root * weighted_current, axis=-1)
        )
    )
    return electric, magnetic


def node_index(position, space_refinement):
    return round(position * space_refinement / cell_size)


def grid_shape(space_refinement):
    return tuple(
        node_index(domain_length + 2 * pml_width, space_refinement) + 1
        for domain_length in (domain_x_length, domain_y_length, domain_z_length)
    )


def error_nodes(space_refinement):
    """The domain: one x node in the middle, all y and z nodes."""
    return (
        np.array([node_index(pml_width + domain_x_length / 2, space_refinement)]),
        np.arange(
            node_index(pml_width, space_refinement),
            node_index(pml_width + domain_y_length, space_refinement),
        ),
        np.arange(
            node_index(pml_width, space_refinement),
            node_index(pml_width + domain_z_length, space_refinement),
        ),
    )


def node_positions(cell_size, node_indices, offset):
    return np.meshgrid(
        *[
            cell_size * (indices + shift)
            for indices, shift in zip(node_indices, offset)
        ],
        indexing="ij",
    )


def exact_samples(space_refinement):
    refined_cell_size = cell_size / space_refinement
    error_node_indices = error_nodes(space_refinement)
    for sample in range(1, step_count + 1):
        yield np.array(
            [
                [
                    reference_solution(
                        *node_positions(refined_cell_size, error_node_indices, offset),
                        sample * time_step,
                    )[field][component, 0]
                    for component, offset in enumerate(offsets)
                ]
                for field, offsets in enumerate([electric_offsets, magnetic_offsets])
            ]
        )


def relative_errors(samples_in_time, references_in_time):  # e_E, e_B
    difference_maximum, reference_maximum = np.zeros(2), np.zeros(2)
    for samples, reference in zip(samples_in_time, references_in_time, strict=True):
        difference_maximum = np.maximum(
            difference_maximum,
            np.linalg.norm(samples - reference, axis=1).max(axis=(1, 2)),
        )
        reference_maximum = np.maximum(
            reference_maximum, np.linalg.norm(reference, axis=1).max(axis=(1, 2))
        )
    return difference_maximum / reference_maximum


speed_of_light = 299_792_458  # m/s
vacuum_permeability = 4e-7 * math.pi  # H/m
vacuum_permittivity = 1 / (vacuum_permeability * speed_of_light**2)  # F/m
electric_offsets = 0.5 * np.eye(3)  # E and J components, in cells from the node
magnetic_offsets = 0.5 - electric_offsets

# grid of refinement 1; refinement m divides cell_size by m and keeps the faces in place
cell_size = 2_000  # m # same cell size in each direction x,y,z
run_time = 1e-4  # s
# time steps of refinement 1, the fields are compared after each
time_step_max_for_stability = cell_size / (math.sqrt(3) * speed_of_light)
print(f"\ntime_step_max_for_stability = {time_step_max_for_stability:.6e}")
step_count = math.ceil(run_time / (0.99 * time_step_max_for_stability))
time_step = run_time / step_count  # s

# domain between the PML layers of refinement 1
domain_x_length = 100_000  # m
domain_y_length = 100_000  # m
domain_z_length = 100_000  # m

# PML
pml_layer_count = 10  # node layers on every side, at every refinement
alpha_max = 1e-8
pml_grading_order = 3
pml_alpha_grading_order = 1
pml_kappa_max = 1
pml_sigma_max_factor = 0.8
pml_width = (pml_layer_count - 1) * cell_size  # m, at refinement 1

# current sheet along x, on all J_x nodes of one z plane, PML included
peak_sheet_current = 1  # A/m, reached at run_time
sheet_z = pml_width + domain_z_length / 2  # m, on J_x nodes at every refinement

# uniform medium
relative_permittivity = 1
conductivity = 2e-7  # S/m

# convergence studies: factors dividing cell_size and time_step
# space study: errors against the exact solution
space_study_time_refinement = 16
space_refinements = (1, 2, 4)

# time study: errors against the numerical solution with time_step divided by
# numerical_reference_time_refinement on the same grid, not the exact solution:
# the space error is the same in both and cancels, only the time error remains
time_study_space_refinement = 1
time_refinements = (1, 2, 4)
numerical_reference_time_refinement = 64

quadrature_points_reference_solution = 32


# ---------------------------------------------------------------------------------------


def run_refinement(space_refinement, time_refinement, save_full_fields=False):
    refined_cell_size = cell_size / space_refinement
    refined_time_step = time_step / time_refinement
    refined_step_count = step_count * time_refinement
    refined_grid_shape = grid_shape(space_refinement)
    assert (sheet_z / refined_cell_size).is_integer(), "sheet not on J_x nodes"
    error_region = np.ix_(range(3), *error_nodes(space_refinement))
    E_samples, B_samples = [], []

    def store_sample(sample, E, B):
        E_samples.append(E[error_region][:, 0])
        B_samples.append(B[error_region][:, 0])
        if save_full_fields:
            np.savez(
                f"results/fields_space{space_refinement}_{sample:04d}.npz", E=E, B=B
            )

    before_magnetic_update_hook, after_magnetic_update_hook = (
        time_stepping.make_sampling_hooks(
            sample_interval=time_refinement,
            vacuum_permeability=vacuum_permeability,
            store_sample=store_sample,
        )
    )
    add_sources_hook = time_stepping.make_current_source_hook(
        source_current=source_current,
        current_positions=[
            node_positions(
                refined_cell_size, [np.arange(n) for n in refined_grid_shape], offset
            )
            for offset in electric_offsets
        ],
        time_step=refined_time_step,
        cell_size=refined_cell_size,
    )
    tic = time.time()
    time_stepping.run_simulation(
        cell_size=refined_cell_size,
        time_step=refined_time_step,
        vacuum_permeability=vacuum_permeability,
        vacuum_permittivity=vacuum_permittivity,
        step_count=refined_step_count,
        grid_shape=refined_grid_shape,
        domain_lengths=(domain_x_length, domain_y_length, domain_z_length),
        pml_layer_count=pml_layer_count,
        alpha_max=alpha_max,
        first_ex_edge_with_pml_memory=0,
        pml_grading_order=pml_grading_order,
        pml_alpha_grading_order=pml_alpha_grading_order,
        pml_kappa_max=pml_kappa_max,
        pml_sigma_max_factor=pml_sigma_max_factor,
        conductivity=(conductivity,) * 3,
        relative_permittivity=(relative_permittivity,) * 3,
        face_types={face: "pml" for face in fdtd.face_names},
        face_data={},
        before_magnetic_update_hook=before_magnetic_update_hook,
        after_magnetic_update_hook=after_magnetic_update_hook,
        add_sources_hook=add_sources_hook,
    )
    np.savez(
        f"results/run_space{space_refinement}_time{time_refinement}.npz",
        E=E_samples,
        B=B_samples,
    )
    print(
        f"cell size {refined_cell_size:.3e} m, "
        f"time step {refined_time_step:.3e} s: "
        f"grid {refined_grid_shape}, {refined_step_count} steps, "
        f"{time.time() - tic:.3e} s",
        flush=True,
    )
    return np.stack([E_samples, B_samples], axis=1)


if __name__ == "__main__":
    fdtd.reset_gpu()
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    os.makedirs("results", exist_ok=True)

    tic = time.time()
    for space_refinement in space_refinements:
        errors = relative_errors(
            run_refinement(
                space_refinement, space_study_time_refinement, save_full_fields=True
            ),
            exact_samples(space_refinement),
        )
        print(
            "    against the exact solution: "
            f"E error {errors[0]:.3e}, B error {errors[1]:.3e}",
            flush=True,
        )
    numerical_reference = run_refinement(
        time_study_space_refinement, numerical_reference_time_refinement
    )
    for time_refinement in time_refinements:
        errors = relative_errors(
            run_refinement(time_study_space_refinement, time_refinement),
            numerical_reference,
        )
        print(
            "    against the numerical solution with time step / "
            f"{numerical_reference_time_refinement}: "
            f"E error {errors[0]:.3e}, B error {errors[1]:.3e}",
            flush=True,
        )
    print("Elapsed time is %e seconds." % (time.time() - tic))

    fdtd.reset_gpu()

    print("Done!")
