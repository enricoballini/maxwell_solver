from pdb import set_trace as st

import numpy as np
from scipy import sparse

from config import vacuum_permeability, vacuum_permittivity


def forward_derivative_matrix(shape, axis, cell_size):
    factors = [sparse.eye_array(nodes) for nodes in shape]
    factors[axis] = (
        sparse.eye_array(shape[axis], k=1) - sparse.eye_array(shape[axis])
    ) / cell_size
    return sparse.kron(sparse.kron(factors[0], factors[1]), factors[2])


def plane(axis, index):
    return tuple(index if other_axis == axis else slice(None) for other_axis in range(3))


def existing_edges_and_faces(shape):
    existing_edges, existing_faces = (
        np.ones((3, *shape), dtype=bool),
        np.ones((3, *shape), dtype=bool),
    )
    for axis in range(3):
        existing_edges[axis][plane(axis, -1)] = False
        for component in range(3):
            if component != axis:
                existing_faces[component][plane(axis, -1)] = False
    return existing_edges, existing_faces


def edges_on_boundary(shape, axis):
    on_boundary = np.zeros((3, *shape), dtype=bool)
    for component in range(3):
        if component != axis:
            on_boundary[component][plane(axis, 0)] = True
            on_boundary[component][plane(axis, -1)] = True
    return on_boundary


def curl_matrices(shape, cell_size, outlet_axes):
    d_dx, d_dy, d_dz = (
        forward_derivative_matrix(shape, axis, cell_size) for axis in range(3)
    )
    zero = sparse.csr_array(d_dx.shape)
    existing_edges, existing_faces = existing_edges_and_faces(shape)
    curl_E = (
        sparse.diags_array(existing_faces.ravel().astype(float))
        @ sparse.block_array(
            [[zero, -d_dz, d_dy], [d_dz, zero, -d_dx], [-d_dy, d_dx, zero]]
        )
        @ sparse.diags_array(existing_edges.ravel().astype(float))
    ).tocsr()
    updated_edges = existing_edges.copy()
    dual_face_fraction, dual_edge_fraction = np.ones((3, *shape)), np.ones((3, *shape))
    for axis in range(3):
        dual_face_fraction[edges_on_boundary(shape, axis)] /= 2
        dual_edge_fraction[axis][plane(axis, 0)] = 0.5
        dual_edge_fraction[axis][plane(axis, -1)] = 0.5
        if axis not in outlet_axes:
            updated_edges &= ~edges_on_boundary(shape, axis)
    curl_H = (
        sparse.diags_array((updated_edges / dual_face_fraction).ravel())
        @ curl_E.T
        @ sparse.diags_array(dual_edge_fraction.ravel())
    ).tocsr()
    return curl_E, curl_H


def outlet_conductivity(shape, cell_size, outlet_axes):
    return (
        2
        / (np.sqrt(vacuum_permeability / vacuum_permittivity) * cell_size)
        * sum(edges_on_boundary(shape, axis) for axis in outlet_axes)
    )


def E_update_coefficients(time_step, relative_permittivity, conductivity):
    twice_permittivity, sigma = (
        2 * vacuum_permittivity * np.array(relative_permittivity),
        np.array(conductivity),
    )
    E_decay = (twice_permittivity - sigma * time_step) / (
        twice_permittivity + sigma * time_step
    )
    curl_H_coefficient = 2 * time_step / (twice_permittivity + sigma * time_step)
    return E_decay, curl_H_coefficient
