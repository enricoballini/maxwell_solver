from pdb import set_trace as st

import numpy as np
from scipy import sparse

from config import (
    layer_cells,
    pml_frequency_shift_maximum,
    vacuum_permeability,
    vacuum_permittivity,
)


def forward_derivative_matrix(shape, axis, cell_size):
    factors = [sparse.eye_array(nodes) for nodes in shape]
    factors[axis] = (
        sparse.eye_array(shape[axis], k=1) - sparse.eye_array(shape[axis])
    ) / cell_size
    return sparse.kron(sparse.kron(factors[0], factors[1]), factors[2])


def curl_matrix_parts(shape, cell_size):
    d_dx, d_dy, d_dz = (
        forward_derivative_matrix(shape, axis, cell_size) for axis in range(3)
    )
    zero = sparse.csr_array(d_dx.shape)
    return [
        sparse.block_array(
            [[zero, zero, zero], [zero, zero, -d_dx], [zero, d_dx, zero]], format="csr"
        ),
        sparse.block_array(
            [[zero, zero, d_dy], [zero, zero, zero], [-d_dy, zero, zero]], format="csr"
        ),
        sparse.block_array(
            [[zero, -d_dz, zero], [d_dz, zero, zero], [zero, zero, zero]], format="csr"
        ),
    ]


def E_update_coefficients(time_step, relative_permittivity, conductivity):
    twice_permittivity, sigma = (
        2 * vacuum_permittivity * np.array(relative_permittivity),
        np.array(conductivity),
    )
    E_decay = (twice_permittivity - sigma * time_step) / (
        twice_permittivity + sigma * time_step
    )
    curl_H_coefficient = 2 * time_step / (twice_permittivity + sigma * time_step)
    curl_H_coefficient[:, -1] = (
        0  # E frozen on i = Nx-1: den_ex = 0 there in simulation.h
    )
    return E_decay, curl_H_coefficient


def updated_nodes(shape):
    updated_H, updated_E = (
        np.zeros((3, *shape), dtype=bool),
        np.zeros((3, *shape), dtype=bool),
    )
    updated_H[:, :-1, :-1, :-1] = True
    updated_E[0, :, 1:, 1:] = updated_E[1, 1:, :, 1:] = updated_E[2, 1:, 1:, :] = True
    return updated_H, updated_E


def cpml_coefficients_at_depth(
    depth, cell_size, time_step, frequency_shift_maximum, number_cells
):
    vacuum_impedance = np.sqrt(vacuum_permeability / vacuum_permittivity)
    pml_conductivity = (
        0.8
        * (3 + 1)
        / (vacuum_impedance * cell_size)
        * ((number_cells - 1 - depth) / (number_cells - 1)) ** 3
    )
    frequency_shift = frequency_shift_maximum * depth / (number_cells - 1)
    memory_decay = np.exp(
        -(pml_conductivity + frequency_shift) * time_step / vacuum_permittivity
    )
    derivative_weight = (
        pml_conductivity / (pml_conductivity + frequency_shift) * (memory_decay - 1)
    )
    return memory_decay, derivative_weight


def cpml_profile(
    axis,
    node_offset,
    shape,
    cell_size,
    time_step,
    frequency_shift_maximum,
    number_cells,
):
    nodes = shape[axis]
    memory_decay, derivative_weight = np.zeros(nodes), np.zeros(nodes)
    for i in range(nodes):
        depth = min(
            i + node_offset, nodes - 1 - (i + node_offset)
        )  # cells from the boundary
        if 0 <= depth <= number_cells - 1:
            memory_decay[i], derivative_weight[i] = cpml_coefficients_at_depth(
                depth, cell_size, time_step, frequency_shift_maximum, number_cells
            )
    shape_along_axis = [nodes if other_axis == axis else 1 for other_axis in range(3)]
    return np.array(
        [
            memory_decay.reshape(shape_along_axis),
            derivative_weight.reshape(shape_along_axis),
        ]
    )


def inner_planes_of_other_axes(shape, axis):
    inner_planes = np.zeros(shape)
    inner_planes[
        tuple(
            slice(None) if other_axis == axis else slice(1, -1)
            for other_axis in range(3)
        )
    ] = 1
    return inner_planes


def cpml_profiles(shape, cell_size, time_step, number_cells=layer_cells):
    H_profiles, E_profiles = (
        [
            cpml_profile(
                axis,
                node_offset,
                shape,
                cell_size,
                time_step,
                pml_frequency_shift_maximum,
                number_cells,
            )
            for axis in range(3)
        ]
        for node_offset in (0.5, 0.0)
    )
    # as TIGR: no memory of E on the outer planes of the other two axes
    E_profiles = [
        profile * inner_planes_of_other_axes(shape, axis)
        for axis, profile in enumerate(E_profiles)
    ]
    return H_profiles, E_profiles


def curl_with_pml(curl_parts, field, pml_profiles, pml_memory):
    curl = np.zeros_like(field)
    for part_matrix, (memory_decay, derivative_weight), memory in zip(
        curl_parts, pml_profiles, pml_memory
    ):
        part = (part_matrix @ field.ravel()).reshape(field.shape)
        memory[...] = memory_decay * memory + derivative_weight * part
        curl += part + memory
    return curl
