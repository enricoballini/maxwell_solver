"""The leapfrog time loop; each case plugs into it through hooks."""

import time

import numpy as np
from src import fdtd
from utils import preprocess


def run_simulation(
    cell_size,
    time_step,
    vacuum_permeability,
    vacuum_permittivity,
    step_count,
    grid_shape,
    domain_lengths,
    pml_layer_count,
    alpha_max,
    first_ex_edge_with_pml_memory,
    pml_grading_order,
    pml_alpha_grading_order,
    pml_kappa_max,
    pml_sigma_max_factor,
    conductivity,
    relative_permittivity,
    face_types,
    face_data,
    before_magnetic_update_hook,
    after_magnetic_update_hook,
    add_sources_hook,
):
    """Leapfrog, n = 0 ... step_count: step_count + 1 magnetic, step_count electric updates.

    Each hook is called as hook(simulation, n). before_magnetic_update_hook sees E^n, H^{n-1/2};
    after_magnetic_update_hook sees E^n, H^{n+1/2}; add_sources_hook adds J^{n+1/2} after the electric
    update. domain_lengths (m): x, y, z between the PML layers, checked against cell_size.
    face_types: dict from every name of fdtd.face_names to "pml" or "pmc" (fdtd.set_boundary_conditions);
    the grid has pml_layer_count node layers on a "pml" face and one on a "pmc" face.
    face_data: dict from the name of every "pmc" face to a function data(n) that gives the
    tangential H (A/m) of that face at t_{n+1/2} as the pair of arrays of
    fdtd.set_tangential_magnetic_field; it is set after the update of H, so the hooks
    after_magnetic_update_hook and the electric update see it.
    conductivity (S/m) and relative_permittivity: one value per axis (x, y, z), each a number
    or an array on the grid. time_step (s) is checked against the CFL limit.
    vacuum_permeability (H/m) and vacuum_permittivity (F/m): mu_0 and epsilon_0.
    PML: pml_layer_count node layers on every "pml" face; sigma and kappa grow with the depth as a
    polynomial of order pml_grading_order, up to pml_kappa_max and
    sigma_max = pml_sigma_max_factor (pml_grading_order + 1) / (eta_0 cell_size); alpha grows
    as a polynomial of order pml_alpha_grading_order, up to alpha_max (S/m).
    """
    pmc_faces = [name for name in fdtd.face_names if face_types[name] == "pmc"]
    if set(face_data) != set(pmc_faces):
        raise ValueError(f"face_data: one function for each PMC face, {pmc_faces}")
    preprocess.check_domain_lengths(domain_lengths, cell_size)
    preprocess.check_alpha_max(alpha_max)
    preprocess.check_time_step(
        time_step,
        cell_size,
        relative_permittivity,
        vacuum_permeability,
        vacuum_permittivity,
    )
    simulation = fdtd.create_simulation()
    fdtd.set_vacuum(simulation, vacuum_permeability, vacuum_permittivity)
    fdtd.set_pml(
        simulation,
        pml_layer_count,
        alpha_max,
        first_ex_edge_with_pml_memory,
        pml_grading_order,
        pml_alpha_grading_order,
        pml_kappa_max,
        pml_sigma_max_factor,
    )
    fdtd.set_boundary_conditions(simulation, face_types)
    fdtd.set_grid(simulation, cell_size, time_step, grid_shape)
    for axis, axis_conductivity, axis_relative_permittivity in zip(
        "xyz", conductivity, relative_permittivity
    ):
        fdtd.set_conductivity(simulation, axis, axis_conductivity)
        fdtd.set_relative_permittivity(simulation, axis, axis_relative_permittivity)
    fdtd.prepare_time_stepping(simulation)
    for step in range(step_count + 1):
        before_magnetic_update_hook(simulation, step)
        fdtd.update_magnetic_field(simulation)
        fdtd.add_pml_correction_to_magnetic_field(simulation)
        for name in pmc_faces:
            fdtd.set_tangential_magnetic_field(simulation, name, *face_data[name](step))
        after_magnetic_update_hook(simulation, step)
        if step == step_count:
            break
        fdtd.update_electric_field(simulation)
        fdtd.add_pml_correction_to_electric_field(simulation)
        add_sources_hook(simulation, step)
    fdtd.delete_simulation(simulation)


def do_nothing_hook(simulation, step):
    """A hook for the moments a case does not use."""


def read_vector_field(simulation, field_symbol):
    """E or H, by field_symbol, as an array indexed (component, i, j, k)."""
    return np.array(
        [fdtd.read_field(simulation, field_symbol + axis) for axis in "xyz"]
    )


def is_sample(step, sample_interval):
    """True at the steps n = sample_interval, 2 sample_interval, ... (not at n = 0)."""
    return step > 0 and step % sample_interval == 0


def make_sampling_hooks(sample_interval, vacuum_permeability, store_sample):
    """Hooks (before_magnetic_update_hook, after_magnetic_update_hook) that sample E^n and B^n.

    At every sampled step n they call store_sample(n // sample_interval, E^n, B^n),
    arrays indexed (component, i, j, k), with B^n = mu0 (H^{n-1/2} + H^{n+1/2}) / 2.
    """
    previous_H = None

    def keep_previous_H_hook(simulation, step):
        nonlocal previous_H
        if is_sample(step, sample_interval):
            previous_H = read_vector_field(simulation, "H")  # H^{n-1/2}

    def sample_fields_hook(simulation, step):
        if is_sample(step, sample_interval):
            E = read_vector_field(simulation, "E")  # E^n
            B = (  # B^n
                vacuum_permeability
                * (previous_H + read_vector_field(simulation, "H"))
                / 2
            )
            store_sample(step // sample_interval, E, B)

    return keep_previous_H_hook, sample_fields_hook


def make_current_source_hook(source_current, current_positions, time_step, cell_size):
    """add_sources_hook: adds J^{n+1/2} on the nodes of each current component.

    The components are J^{n+1/2} = source_current(x, y, z, (n + 1/2) time_step,
    cell_size)[component], with x, y, z = current_positions[component] in m.
    """

    def add_sources_hook(simulation, step):
        for component, positions in enumerate(current_positions):
            current_density = source_current(  # J^{n+1/2}
                *positions, (step + 0.5) * time_step, cell_size
            )[component]
            if current_density.any():
                fdtd.add_current_density(
                    simulation, "xyz"[component], (0, 0, 0), current_density
                )

    return add_sources_hook


def make_box_current_hook(current_axis, box_indices, current_series, cell_size):
    """add_sources_hook: J^{n+1/2} = current_series[n] / cell_size^2 on a box of nodes.

    box_indices = [i0, i1, j0, j1, k0, k1]: first and last node of the box along x, y, z.
    J (A/m^2) points along current_axis; current_series (A): the current through one cell
    face at t_{n+1/2}.
    """
    first_node = box_indices[::2]
    box_shape = np.subtract(box_indices[1::2], first_node) + 1

    def add_sources_hook(simulation, step):
        fdtd.add_current_density(
            simulation,
            current_axis,
            first_node,
            np.full(box_shape, current_series[step] / cell_size**2),  # J^{n+1/2}
        )

    return add_sources_hook


def make_progress_and_snapshot_hook(
    step_count, progress_interval, snapshot_interval, save_snapshot
):
    """before_magnetic_update_hook: prints the progress, calls save_snapshot(simulation, i).

    At n = i + 1 it sees E^{i+1}, H^{i+1/2}, the state at the end of iteration i (the one that
    adds J^{i+1/2}). It acts at i = 0, interval, 2 interval, ... (progress_interval,
    snapshot_interval).
    """
    tic = time.time()

    def report_progress_and_save_snapshot(simulation, step):
        iteration = step - 1
        if iteration < 0:
            return
        if iteration % progress_interval == 0:
            print(
                f"step {iteration}/{step_count}, elapsed {time.time() - tic:.1f} s",
                flush=True,
            )
        if iteration % snapshot_interval == 0:
            save_snapshot(simulation, iteration)

    return report_progress_and_save_snapshot
