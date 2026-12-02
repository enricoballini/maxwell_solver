"""Python interface to the CUDA solver: each function calls the C function of the
same name in libfdtd.so (built by build_library.sh from python_interface.cu)."""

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
_field_indices = {"Ex": 0, "Ey": 1, "Ez": 2, "Hx": 3, "Hy": 4, "Hz": 5}
for _function_name, _argument_types in {
    "create_simulation": [],
    "delete_simulation": [ctypes.c_void_p],
    "set_vacuum": [ctypes.c_void_p, ctypes.c_double, ctypes.c_double],
    "set_pml": [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_float,
        ctypes.c_size_t,
        *[ctypes.c_double] * 4,
    ],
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


def delete_simulation(simulation):
    _library.delete_simulation(simulation)


def set_vacuum(simulation, vacuum_permeability, vacuum_permittivity):
    _library.set_vacuum(
        simulation, float(vacuum_permeability), float(vacuum_permittivity)
    )


def set_pml(
    simulation,
    layer_count,
    alpha_max,
    first_ex_edge_with_pml_memory,
    grading_order,
    alpha_grading_order,
    kappa_max,
    sigma_max_factor,
):
    _library.set_pml(
        simulation,
        int(layer_count),
        float(alpha_max),
        int(first_ex_edge_with_pml_memory),
        float(grading_order),
        float(alpha_grading_order),
        float(kappa_max),
        float(sigma_max_factor),
    )


def set_grid(simulation, cell_size, time_step, node_counts):
    _library.set_grid(
        simulation,
        float(cell_size),
        float(time_step),
        *(int(count) for count in node_counts),
    )


def set_conductivity(simulation, axis, conductivity):
    _library.set_conductivity(
        simulation, _axis_indices[axis], _on_grid(simulation, conductivity)
    )


def set_relative_permittivity(simulation, axis, relative_permittivity):
    _library.set_relative_permittivity(
        simulation, _axis_indices[axis], _on_grid(simulation, relative_permittivity)
    )


def prepare_time_stepping(simulation):
    _library.prepare_time_stepping(simulation)


def update_magnetic_field(simulation):
    _library.update_magnetic_field(simulation)


def add_pml_correction_to_magnetic_field(simulation):
    _library.add_pml_correction_to_magnetic_field(simulation)


def update_electric_field(simulation):
    _library.update_electric_field(simulation)


def add_pml_correction_to_electric_field(simulation):
    _library.add_pml_correction_to_electric_field(simulation)


def add_current_density(simulation, axis, first_node, current_density):
    current_density = np.asfortranarray(current_density, dtype=np.float32)
    if current_density.ndim != 3 or any(
        first < 0 or first + count > node_count
        for first, count, node_count in zip(
            first_node, current_density.shape, _node_counts(simulation)
        )
    ):
        raise ValueError("current_density: a 3D box of nodes inside the grid")
    _library.add_current_density(
        simulation,
        _axis_indices[axis],
        *(int(index) for index in first_node),
        *current_density.shape,
        current_density,
    )


def read_field(simulation, field_name):
    field = np.empty(_node_counts(simulation), dtype=np.float32, order="F")
    _library.copy_field_to_host(simulation, _field_indices[field_name], field)
    return field


def reset_gpu():
    _library.reset_gpu()


def _node_counts(simulation):
    return tuple(_library.node_count_along(simulation, axis) for axis in range(3))


def _on_grid(simulation, values):
    return np.asfortranarray(
        np.broadcast_to(values, _node_counts(simulation)), dtype=np.float32
    )
