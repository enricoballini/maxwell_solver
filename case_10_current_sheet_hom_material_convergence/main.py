# ruff: noqa: I001
import os
import time

import domain  # puts the folder of src and utils on the path
import numpy as np
from scipy.special import i0e, i1e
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


def reference_solution(x, y, z, time):
    """E (V/m) and B (T) of the sheet in the unbounded medium, eq:sheet-exact of the notes."""
    height = np.broadcast_to(z - sheet_z, np.broadcast(x, y, z).shape)
    permittivity = relative_permittivity * vacuum_permittivity
    wave_speed = 1 / np.sqrt(vacuum_permeability * permittivity)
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


def error_nodes(space_refinement):
    """The domain: one x node in the middle, all y and z nodes."""
    return (
        np.array(
            [
                domain.node_index(
                    domain.pml_width + domain.domain_x_length / 2, space_refinement
                )
            ]
        ),
        np.arange(
            domain.node_index(domain.pml_width, space_refinement),
            domain.node_index(
                domain.pml_width + domain.domain_y_length, space_refinement
            ),
        ),
        np.arange(
            domain.node_index(domain.pml_width, space_refinement),
            domain.node_index(
                domain.pml_width + domain.domain_z_length, space_refinement
            ),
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
    refined_cell_size = domain.cell_size / space_refinement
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
vacuum_permeability = 4e-7 * np.pi  # H/m
vacuum_permittivity = 1 / (vacuum_permeability * speed_of_light**2)  # F/m
electric_offsets = 0.5 * np.eye(3)  # E and J components, in cells from the node
magnetic_offsets = 0.5 - electric_offsets

# time
run_time = 1e-4  # s
# time steps of refinement 1, the fields are compared after each
time_step_max_for_stability = domain.cell_size / (np.sqrt(3) * speed_of_light)
print(f"\ntime_step_max_for_stability = {time_step_max_for_stability:.6e}")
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
sheet_z = (
    domain.pml_width + domain.domain_z_length / 2
)  # m, on J_x nodes at every refinement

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
    refined_cell_size = domain.cell_size / space_refinement
    refined_time_step = time_step / time_refinement
    refined_step_count = step_count * time_refinement
    refined_grid_shape = domain.grid_shape(space_refinement)
    refined_grid = Grid(
        cell_size=refined_cell_size,
        domain_xyz_lengths=tuple(
            (n - 2 * domain.pml_layer_count) * refined_cell_size for n in refined_grid_shape
        ),
        boundary_condition_x_low="pml",
        boundary_condition_x_high="pml",
        boundary_condition_y_low="pml",
        boundary_condition_y_high="pml",
        boundary_condition_z_low="pml",
        boundary_condition_z_high="pml",
        pml_layer_count=domain.pml_layer_count,
    )
    assert (sheet_z / refined_cell_size).is_integer(), "sheet not on J_x nodes"
    error_region = np.ix_(range(3), *error_nodes(space_refinement))
    electric_field_samples, magnetic_field_samples = [], []

    def save_output(time_step_idx, electric_field, magnetic_field):
        electric_field_samples.append(electric_field[error_region][:, 0])
        magnetic_field_samples.append(magnetic_field[error_region][:, 0])
        if save_full_fields:
            sample = time_step_idx // time_refinement
            np.savez(
                f"results/fields_space{space_refinement}_{sample:04d}.npz", E=electric_field, B=magnetic_field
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
    preprocess.check_domain_lengths(
        (domain.domain_x_length, domain.domain_y_length, domain.domain_z_length),
        refined_cell_size,
    )
    preprocess.check_alpha_max(alpha_max)
    preprocess.check_time_step(
        refined_time_step,
        refined_cell_size,
        (relative_permittivity,) * 3,
        vacuum_permeability,
        vacuum_permittivity,
    )
    tic = time.time()
    time_stepping.run_simulation(
        vacuum_permeability=vacuum_permeability,
        vacuum_permittivity=vacuum_permittivity,
        conductivity=(conductivity,) * 3,
        relative_permittivity=(relative_permittivity,) * 3,
        add_sources_hook=add_sources_hook,
        grid=refined_grid,
        time_step=refined_time_step,
        step_count=refined_step_count,
        boundary_condition_data_per_face={},
        first_ex_edge_with_pml_memory=0,
        alpha_max=alpha_max,
        pml_grading_order=pml_grading_order,
        pml_alpha_grading_order=pml_alpha_grading_order,
        pml_kappa_max=pml_kappa_max,
        pml_sigma_max_factor=pml_sigma_max_factor,
        steps_between_progress_prints=refined_step_count,
        steps_between_output_saves=time_refinement,
        save_output=save_output,
    )
    np.savez(
        f"results/run_space{space_refinement}_time{time_refinement}.npz",
        E=electric_field_samples,
        B=magnetic_field_samples,
    )
    print(
        f"cell size {refined_cell_size:.3e} m, "
        f"time step {refined_time_step:.3e} s: "
        f"grid {refined_grid_shape}, {refined_step_count} steps, "
        f"{time.time() - tic:.3e} s",
        flush=True,
    )
    return np.stack([electric_field_samples, magnetic_field_samples], axis=1)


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
