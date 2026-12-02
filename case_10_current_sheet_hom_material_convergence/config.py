import math

import numpy as np
from scipy.special import i0e, i1e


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


def run_file(space_refinement, time_refinement):
    return f"results/run_space{space_refinement}_time{time_refinement}.npz"


def fields_file(space_refinement, sample):
    return f"results/fields_space{space_refinement}_{sample:04d}.npz"


def paraview_folder(space_refinement):
    return f"results/paraview/space{space_refinement}"


speed_of_light = 299792458  # m/s
vacuum_permeability = 4e-7 * math.pi  # H/m
vacuum_permittivity = 1 / (vacuum_permeability * speed_of_light**2)  # F/m
electric_offsets = 0.5 * np.eye(3)  # E and J components, in cells from the node
magnetic_offsets = 0.5 - electric_offsets

# grid of refinement 1; refinement m divides cell_size by m and keeps the faces in place
cell_size = 10_000  # m
time_step = 0.99 * cell_size / (math.sqrt(3) * speed_of_light)  # s
step_count = 20  # time steps of refinement 1, the fields are compared after each
run_time = step_count * time_step  # s

# domain between the PML layers of refinement 1
domain_x_length = 200_000  # m
domain_y_length = 200_000  # m
domain_z_length = 200_000  # m

# PML
pml_layer_count = 10  # node layers on every side, at every refinement
alpha_max = 1e-8
pml_width = (pml_layer_count - 1) * cell_size  # m, at refinement 1

# current sheet along x, on all J_x nodes of one z plane, PML included
peak_sheet_current = 1  # A/m, reached at run_time
sheet_z = pml_width + domain_z_length / 2  # m, on J_x nodes at every refinement

# uniform medium
relative_permittivity = 1
conductivity = (
    2 * relative_permittivity * vacuum_permittivity / run_time
)  # S/m, a run_time = 1

# convergence studies: factors dividing cell_size and time_step
space_refinements = (1, 2, 4)
space_study_time_refinement = 16
time_study_space_refinement = 2
time_refinements = (2, 4, 8)
reference_time_refinement = 64
quadrature_points_reference_solution = 32

# solver
center_frequency = 5.5e9  # Hz, stored by the solver but unused
antenna_count = 0
