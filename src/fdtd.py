"""Python front end of the CUDA solver: one function per C function of libfdtd.so."""

import ctypes
import os

import numpy as np

_library = ctypes.CDLL(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "libfdtd.so")
)
_fortran_ordered_float32_array = np.ctypeslib.ndpointer(
    dtype=np.float32, flags="F_CONTIGUOUS"
)
_axis_indices = {"x": 0, "y": 1, "z": 2}
face_names = ("x_low", "x_high", "y_low", "y_high", "z_low", "z_high")
_face_type_codes = {"pml": 0, "pmc": 1}
_field_indices = {"Ex": 0, "Ey": 1, "Ez": 2, "Hx": 3, "Hy": 4, "Hz": 5}
for _function_name, _argument_types in {
    "create_simulation": [],
    "delete_simulation": [ctypes.c_void_p],
    "set_vacuum": [ctypes.c_void_p, ctypes.c_double, ctypes.c_double],
    "set_pml": [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_float,
        *[ctypes.c_double] * 4,
    ],
    "set_boundary_conditions": [
        ctypes.c_void_p,
        np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS"),
    ],
    "set_threads_per_block": [ctypes.c_void_p, ctypes.c_size_t],
    "set_grid": [
        ctypes.c_void_p,
        ctypes.c_float,
        ctypes.c_float,
        *[ctypes.c_size_t] * 3,
    ],
    "node_count_along": [ctypes.c_void_p, ctypes.c_int],
    "set_conductivity": [ctypes.c_void_p, ctypes.c_int, _fortran_ordered_float32_array],
    "set_relative_permittivity": [
        ctypes.c_void_p,
        ctypes.c_int,
        _fortran_ordered_float32_array,
    ],
    "prepare_time_stepping": [ctypes.c_void_p],
    "update_magnetic_field": [ctypes.c_void_p],
    "add_pml_correction_to_magnetic_field": [ctypes.c_void_p],
    "update_electric_field": [ctypes.c_void_p],
    "add_pml_correction_to_electric_field": [ctypes.c_void_p],
    "add_current_density": [
        ctypes.c_void_p,
        ctypes.c_int,
        *[ctypes.c_size_t] * 6,
        _fortran_ordered_float32_array,
    ],
    "set_tangential_magnetic_field": [
        ctypes.c_void_p,
        ctypes.c_int,
        _fortran_ordered_float32_array,
        _fortran_ordered_float32_array,
    ],
    "copy_field_to_host": [
        ctypes.c_void_p,
        ctypes.c_int,
        _fortran_ordered_float32_array,
    ],
    "reset_gpu": [],
}.items():
    getattr(_library, _function_name).argtypes = _argument_types
    getattr(_library, _function_name).restype = None
_library.create_simulation.restype = ctypes.c_void_p
_library.node_count_along.restype = ctypes.c_size_t


def create_simulation():
    return _library.create_simulation()


def delete_simulation(gpu_solver_pointer):
    _library.delete_simulation(gpu_solver_pointer)


def set_vacuum(gpu_solver_pointer, vacuum_permeability, vacuum_permittivity):
    _library.set_vacuum(
        gpu_solver_pointer, float(vacuum_permeability), float(vacuum_permittivity)
    )


def set_pml(
    gpu_solver_pointer,
    layer_count,
    pml_alpha_max,
    grading_order,
    alpha_grading_order,
    kappa_max,
    sigma_max_factor,
):
    _library.set_pml(
        gpu_solver_pointer,
        int(layer_count),
        float(pml_alpha_max),
        float(grading_order),
        float(alpha_grading_order),
        float(kappa_max),
        float(sigma_max_factor),
    )


def set_boundary_conditions(gpu_solver_pointer, boundary_condition_per_face):
    """boundary_condition_per_face: dict from every name of face_names to "pml" or "pmc".

    The domain is a box. A "pml" face has the PML layers of set_pml; the outermost node layer is a
    perfect electric conductor. A "pmc" face is a perfect magnetic conductor with the data of
    set_tangential_magnetic_field, with one outer node layer that the solution does not use.
    """
    if set(boundary_condition_per_face) != set(face_names):
        raise ValueError(f"boundary_condition_per_face: one type for each of {face_names}")
    _library.set_boundary_conditions(
        gpu_solver_pointer,
        np.array(
            [_face_type_codes[boundary_condition_per_face[name]] for name in face_names], dtype=np.int32
        ),
    )


def set_threads_per_block(gpu_solver_pointer, threads_per_block):
    _library.set_threads_per_block(gpu_solver_pointer, int(threads_per_block))


def set_grid(gpu_solver_pointer, cell_size, time_step, node_counts):
    _library.set_grid(
        gpu_solver_pointer,
        float(cell_size),
        float(time_step),
        *(int(count) for count in node_counts),
    )


def set_conductivity(gpu_solver_pointer, axis, conductivity):
    _library.set_conductivity(
        gpu_solver_pointer, _axis_indices[axis], _on_grid(gpu_solver_pointer, conductivity)
    )


def set_relative_permittivity(gpu_solver_pointer, axis, relative_permittivity):
    _library.set_relative_permittivity(
        gpu_solver_pointer, _axis_indices[axis], _on_grid(gpu_solver_pointer, relative_permittivity)
    )


def prepare_time_stepping(gpu_solver_pointer):
    _library.prepare_time_stepping(gpu_solver_pointer)


def update_magnetic_field(gpu_solver_pointer):
    _library.update_magnetic_field(gpu_solver_pointer)


def add_pml_correction_to_magnetic_field(gpu_solver_pointer):
    _library.add_pml_correction_to_magnetic_field(gpu_solver_pointer)


def update_electric_field(gpu_solver_pointer):
    _library.update_electric_field(gpu_solver_pointer)


def add_pml_correction_to_electric_field(gpu_solver_pointer):
    _library.add_pml_correction_to_electric_field(gpu_solver_pointer)


def add_current_density(gpu_solver_pointer, axis, first_node, current_density):
    current_density = np.asfortranarray(current_density, dtype=np.float32)
    if current_density.ndim != 3 or any(
        first < 0 or first + count > node_count
        for first, count, node_count in zip(
            first_node, current_density.shape, _node_counts(gpu_solver_pointer)
        )
    ):
        raise ValueError("current_density: a 3D box of nodes inside the grid")
    _library.add_current_density(
        gpu_solver_pointer,
        _axis_indices[axis],
        *(int(index) for index in first_node),
        *current_density.shape,
        current_density,
    )


def set_tangential_magnetic_field(gpu_solver_pointer, face, Hx, Hy, Hz):
    """Data H (A/m) at t_{n+1/2} on the PMC face face (a name of face_names), after the update of H of
    step n. The component normal to the face is None (Hx for an x face, Hy for a y face, Hz for a
    z face); the other two are arrays with one value per node of the plane of the face."""
    face_index = face_names.index(face)
    face_normal_axis = face_index // 2
    node_counts = _node_counts(gpu_solver_pointer)
    plane_shape = tuple(
        count for axis, count in enumerate(node_counts) if axis != face_normal_axis
    )
    H_components = (Hx, Hy, Hz)
    if H_components[face_normal_axis] is not None:
        raise ValueError(
            f"set_tangential_magnetic_field: H{'xyz'[face_normal_axis]} is normal to the face {face}, give None"
        )
    tangential_components = [
        np.asfortranarray(component, dtype=np.float32)
        for axis, component in enumerate(H_components)
        if axis != face_normal_axis
    ]
    if any(component.shape != plane_shape for component in tangential_components):
        raise ValueError(
            f"set_tangential_magnetic_field: arrays of shape {plane_shape}"
        )
    _library.set_tangential_magnetic_field(gpu_solver_pointer, face_index, *tangential_components)


def read_field(gpu_solver_pointer, field_name):
    field = np.empty(_node_counts(gpu_solver_pointer), dtype=np.float32, order="F")
    _library.copy_field_to_host(gpu_solver_pointer, _field_indices[field_name], field)
    return field


def reset_gpu():
    _library.reset_gpu()


def _node_counts(gpu_solver_pointer):
    return tuple(_library.node_count_along(gpu_solver_pointer, axis) for axis in range(3))


def _on_grid(gpu_solver_pointer, values):
    return np.asfortranarray(
        np.broadcast_to(values, _node_counts(gpu_solver_pointer)), dtype=np.float32
    )
