// The C functions that fdtd.py calls through ctypes; build_library.sh compiles this file into libfdtd.so.
#include "simulation.cuh"

static simulation &simulation_at(void *handle) { return *static_cast<simulation *>(handle); }

extern "C"
{
    void *create_simulation() { return new simulation; }
    void delete_simulation(void *handle) { delete static_cast<simulation *>(handle); }

    void set_vacuum(void *handle, double vacuum_permeability, double vacuum_permittivity)
    {
        simulation_at(handle).set_vacuum(vacuum_permeability, vacuum_permittivity);
    }

    void set_pml(void *handle, size_t pml_layer_count, real pml_alpha_max,
                 double pml_grading_order, double pml_alpha_grading_order, double pml_kappa_max,
                 double pml_sigma_max_factor)
    {
        simulation_at(handle).set_pml(pml_layer_count, pml_alpha_max,
                                      pml_grading_order, pml_alpha_grading_order, pml_kappa_max,
                                      pml_sigma_max_factor);
    }

    void set_boundary_conditions(void *handle, const int *face_types)
    {
        simulation_at(handle).set_boundary_conditions(face_types);
    }

    void set_threads_per_block(void *handle, size_t threads_per_block)
    {
        simulation_at(handle).set_threads_per_block(threads_per_block);
    }

    void set_grid(void *handle, real cell_size, real time_step, size_t node_count_x, size_t node_count_y,
                  size_t node_count_z)
    {
        simulation_at(handle).set_grid(cell_size, time_step, node_count_x, node_count_y, node_count_z);
    }

    size_t node_count_along(void *handle, int axis) { return simulation_at(handle).node_count_along(axis); }

    void set_conductivity(void *handle, int axis, const real *values)
    {
        simulation_at(handle).set_conductivity(axis, values);
    }

    void set_relative_permittivity(void *handle, int axis, const real *values)
    {
        simulation_at(handle).set_relative_permittivity(axis, values);
    }

    void prepare_time_stepping(void *handle) { simulation_at(handle).prepare_time_stepping(); }
    void update_magnetic_field(void *handle) { simulation_at(handle).update_magnetic_field(); }
    void add_pml_correction_to_magnetic_field(void *handle) { simulation_at(handle).add_pml_correction_to_magnetic_field(); }
    void update_electric_field(void *handle) { simulation_at(handle).update_electric_field(); }
    void add_pml_correction_to_electric_field(void *handle) { simulation_at(handle).add_pml_correction_to_electric_field(); }

    void add_current_density(void *handle, int axis, size_t first_i, size_t first_j, size_t first_k,
                             size_t box_node_count_x, size_t box_node_count_y, size_t box_node_count_z,
                             const real *current_density)
    {
        simulation_at(handle).add_current_density(axis, first_i, first_j, first_k, box_node_count_x, box_node_count_y,
                                                  box_node_count_z, current_density);
    }

    void set_tangential_magnetic_field(void *handle, int face, const real *H_data_along_first_axis_tangent_to_face,
                                       const real *H_data_along_second_axis_tangent_to_face,
                                       const real *H_data_normal_to_face)
    {
        simulation_at(handle).set_tangential_magnetic_field(face, H_data_along_first_axis_tangent_to_face,
                                                            H_data_along_second_axis_tangent_to_face,
                                                            H_data_normal_to_face);
    }

    void copy_field_to_host(void *handle, int field, real *destination)
    {
        simulation_at(handle).copy_field_to_host(field, destination);
    }

    void reset_gpu() { cudaDeviceReset(); }
}
