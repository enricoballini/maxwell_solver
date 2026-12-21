#ifndef SIMULATION_CUH
#define SIMULATION_CUH
#include "kernels.cuh"
#include <algorithm>
#include <initializer_list>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <vector>

using real = float;
constexpr size_t bytes_per_real = sizeof(real);

[[noreturn]] inline void exit_with_error(const char *message)
{
  fprintf(stderr, "%s\n", message);
  exit(1);
}

// Order of the calls: set_vacuum, set_pml, set_boundary_conditions and set_grid, then set_conductivity and
// set_relative_permittivity for the three axes, prepare_time_stepping, then the time steps. Every parameter
// comes from the caller.
//
// The domain is a box with six faces, numbered 0 to 5: x low, x high, y low, y high, z low, z high (the
// low face of an axis is at index 0, the high face at the last index). Face type 0, perfect electric
// conductor behind pml_layer_count CPML layers: the layers are the first and last pml_layer_count node
// layers of the axis and the outer node layer holds E tangential = 0. Face type 1, perfect magnetic
// conductor with data (set_tangential_magnetic_field): the first (low face) or last (high face) node layer
// of the axis is a ghost layer with E tangential = 0 that the solution never uses; the wall is the E node
// plane next to it (index 1, or node_count - 2) and the data are the tangential H in the half cell
// between the ghost layer and the wall and the H normal to the face on the wall (in this copy the normal H
// is set too, which makes the problem ill posed).
class simulation
{
public:
  simulation() { cudaStreamCreate(&stream); }
  simulation(const simulation &) = delete;
  simulation &operator=(const simulation &) = delete;

  ~simulation()
  {
    for (real *device_array :
         {Ex_device, Ey_device, Ez_device, Hx_device, Hy_device, Hz_device,
          Ex_decay_device, Ey_decay_device, Ez_decay_device,
          Ex_curl_H_coefficient_device, Ey_curl_H_coefficient_device, Ez_curl_H_coefficient_device,
          Ey_pml_memory_in_x_layers_device, Ez_pml_memory_in_x_layers_device,
          Hy_pml_memory_in_x_layers_device, Hz_pml_memory_in_x_layers_device,
          Ex_pml_memory_in_y_layers_device, Ez_pml_memory_in_y_layers_device,
          Hx_pml_memory_in_y_layers_device, Hz_pml_memory_in_y_layers_device,
          Ex_pml_memory_in_z_layers_device, Ey_pml_memory_in_z_layers_device,
          Hx_pml_memory_in_z_layers_device, Hy_pml_memory_in_z_layers_device,
          memory_decay_E_device, derivative_weight_E_device, memory_decay_H_device, derivative_weight_H_device,
          current_density_device, face_data_device})
      cudaFree(device_array);
    cudaStreamDestroy(stream);
  }

  // mu_0 (H/m) and epsilon_0 (F/m)
  void set_vacuum(double vacuum_permeability, double vacuum_permittivity)
  {
    this->vacuum_permeability = vacuum_permeability;
    this->vacuum_permittivity = vacuum_permittivity;
    vacuum_is_set = true;
  }

  // sigma and kappa grow with the depth as a polynomial of order pml_grading_order, up to
  // sigma_max = pml_sigma_max_factor (pml_grading_order + 1) / (eta_0 cell_size) and pml_kappa_max;
  // alpha grows as a polynomial of order pml_alpha_grading_order, up to pml_alpha_max
  void set_pml(size_t pml_layer_count, real pml_alpha_max,
               double pml_grading_order, double pml_alpha_grading_order, double pml_kappa_max,
               double pml_sigma_max_factor)
  {
    this->pml_layer_count = pml_layer_count;
    this->pml_alpha_max = pml_alpha_max;
    this->pml_grading_order = pml_grading_order;
    this->pml_alpha_grading_order = pml_alpha_grading_order;
    this->pml_kappa_max = pml_kappa_max;
    this->pml_sigma_max_factor = pml_sigma_max_factor;
    pml_is_set = true;
  }

  // face_types: 6 values, 0 for a PML face, 1 for a PMC face
  void set_boundary_conditions(const int *face_types)
  {
    for (int face_idx = 0; face_idx < 6; face_idx++)
    {
      if (face_types[face_idx] != 0 && face_types[face_idx] != 1)
        exit_with_error("set_boundary_conditions: face types are 0 (PML) or 1 (PMC).");
      face_is_pmc[face_idx] = face_types[face_idx] == 1;
    }
    boundary_conditions_are_set = true;
  }

  // How many GPU threads work together in one block, a multiple of 32 up to 1024; it changes the speed only
  void set_threads_per_block(size_t threads_per_block)
  {
    if (threads_per_block == 0 || threads_per_block > 1024 || threads_per_block % 32 != 0)
      exit_with_error("set_threads_per_block: a multiple of 32, at most 1024.");
    this->threads_per_block = threads_per_block;
  }

  void set_grid(real cell_size, real time_step, size_t node_count_x, size_t node_count_y, size_t node_count_z)
  {
    if (grid_is_set)
      exit_with_error("set_grid: already called.");
    grid_is_set = true;
    this->cell_size = cell_size;
    this->time_step = time_step;
    this->node_count_x = node_count_x;
    this->node_count_y = node_count_y;
    this->node_count_z = node_count_z;
    nodes_per_z_layer = node_count_x * node_count_y;
    node_count = nodes_per_z_layer * node_count_z;
  }

  size_t node_count_along(int axis) const
  {
    const size_t node_counts[] = {node_count_x, node_count_y, node_count_z};
    return node_counts[axis];
  }

  // axis 0, 1, 2: the values at the Ex, Ey, Ez edges, one per node, i fastest
  void set_conductivity(int axis, const real *values)
  {
    if (!grid_is_set)
      exit_with_error("set_conductivity: call set_grid first.");
    conductivity_at_E[axis].assign(values, values + node_count);
  }

  void set_relative_permittivity(int axis, const real *values)
  {
    if (!grid_is_set)
      exit_with_error("set_relative_permittivity: call set_grid first.");
    relative_permittivity_at_E[axis].assign(values, values + node_count);
  }

  // Allocates the fields and the PML memory (all zero) and computes the update coefficients.
  void prepare_time_stepping()
  {
    if (!grid_is_set)
      exit_with_error("prepare_time_stepping: call set_grid first.");
    if (!vacuum_is_set)
      exit_with_error("prepare_time_stepping: call set_vacuum first.");
    if (!pml_is_set)
      exit_with_error("prepare_time_stepping: call set_pml first.");
    if (!boundary_conditions_are_set)
      exit_with_error("prepare_time_stepping: call set_boundary_conditions first.");
    if (threads_per_block == 0)
      exit_with_error("prepare_time_stepping: call set_threads_per_block first.");
    for (int axis = 0; axis < 3; axis++)
      if (conductivity_at_E[axis].empty() || relative_permittivity_at_E[axis].empty())
        exit_with_error("prepare_time_stepping: call set_conductivity and set_relative_permittivity for every axis first.");
    if (time_stepping_is_prepared)
      exit_with_error("prepare_time_stepping: already called.");
    time_stepping_is_prepared = true;
    allocate_fields_and_pml_memory();
    std::vector<real> kappa_at_E_depth(pml_layer_count);
    upload_pml_coefficients(kappa_at_E_depth);
    upload_E_coefficients(kappa_at_E_depth);

    H_curl_E_coefficient = time_step / vacuum_permeability / cell_size;
  }

  void update_magnetic_field()
  {
    update_magnetic_field_kernel<<<blocks_for(node_count), threads_per_block, 0, stream>>>(
        Hx_device, Hy_device, Hz_device, Ex_device, Ey_device, Ez_device,
        H_curl_E_coefficient, node_count_x, node_count_y, node_count_z, nodes_per_z_layer);
  }

  void add_pml_correction_to_magnetic_field()
  {
    add_pml_correction_to_H_in_y_layers<<<blocks_for(pml_memory_size_y), threads_per_block, 0, stream>>>(
        Hx_device, Hz_device, Ex_device, Ez_device,
        Hx_pml_memory_in_y_layers_device, Hz_pml_memory_in_y_layers_device,
        memory_decay_H_device, derivative_weight_H_device, pml_layer_count, H_curl_E_coefficient, cell_size,
        node_count_x, node_count_y, node_count_z, nodes_per_z_layer,
        !face_is_pmc[2], !face_is_pmc[3]);
    add_pml_correction_to_H_in_x_layers<<<blocks_for(pml_memory_size_x), threads_per_block, 0, stream>>>(
        Hy_device, Hz_device, Ey_device, Ez_device,
        Hy_pml_memory_in_x_layers_device, Hz_pml_memory_in_x_layers_device,
        memory_decay_H_device, derivative_weight_H_device, pml_layer_count, H_curl_E_coefficient, cell_size,
        node_count_x, node_count_y, node_count_z, nodes_per_z_layer,
        !face_is_pmc[0], !face_is_pmc[1]);
    add_pml_correction_to_H_in_z_layers<<<blocks_for(pml_memory_size_z), threads_per_block, 0, stream>>>(
        Hx_device, Hy_device, Ex_device, Ey_device,
        Hx_pml_memory_in_z_layers_device, Hy_pml_memory_in_z_layers_device,
        memory_decay_H_device, derivative_weight_H_device, pml_layer_count, H_curl_E_coefficient, cell_size,
        node_count_x, node_count_y, node_count_z, nodes_per_z_layer,
        !face_is_pmc[4], !face_is_pmc[5]);
  }

  void update_electric_field()
  {
    update_electric_field_kernel<<<blocks_for(node_count), threads_per_block, 0, stream>>>(
        Ex_device, Ey_device, Ez_device,
        Ex_decay_device, Ex_curl_H_coefficient_device,
        Ey_decay_device, Ey_curl_H_coefficient_device,
        Ez_decay_device, Ez_curl_H_coefficient_device,
        Hx_device, Hy_device, Hz_device, node_count_x, node_count_y, node_count_z, nodes_per_z_layer);
  }

  void add_pml_correction_to_electric_field()
  {
    add_pml_correction_to_E_in_y_layers<<<blocks_for(pml_memory_size_y), threads_per_block, 0, stream>>>(
        Hx_device, Hz_device, Ex_device, Ez_device,
        Ex_pml_memory_in_y_layers_device, Ez_pml_memory_in_y_layers_device,
        memory_decay_E_device, derivative_weight_E_device,
        Ex_curl_H_coefficient_device, Ez_curl_H_coefficient_device, pml_layer_count, cell_size,
        node_count_x, node_count_y, node_count_z, nodes_per_z_layer,
        !face_is_pmc[2], !face_is_pmc[3]);
    add_pml_correction_to_E_in_z_layers<<<blocks_for(pml_memory_size_z), threads_per_block, 0, stream>>>(
        Hx_device, Hy_device, Ex_device, Ey_device,
        Ex_pml_memory_in_z_layers_device, Ey_pml_memory_in_z_layers_device,
        memory_decay_E_device, derivative_weight_E_device,
        Ex_curl_H_coefficient_device, Ey_curl_H_coefficient_device, pml_layer_count, cell_size,
        node_count_x, node_count_y, node_count_z, nodes_per_z_layer,
        !face_is_pmc[4], !face_is_pmc[5]);
    add_pml_correction_to_E_in_x_layers<<<blocks_for(pml_memory_size_x), threads_per_block, 0, stream>>>(
        Hy_device, Hz_device, Ey_device, Ez_device,
        Ey_pml_memory_in_x_layers_device, Ez_pml_memory_in_x_layers_device,
        memory_decay_E_device, derivative_weight_E_device,
        Ey_curl_H_coefficient_device, Ez_curl_H_coefficient_device, pml_layer_count, cell_size,
        node_count_x, node_count_y, node_count_z, nodes_per_z_layer,
        !face_is_pmc[0], !face_is_pmc[1]);
  }

  // Current density J (A/m^2) at n+1/2 on the edges of one component (axis 0, 1, 2 for x, y, z)
  // in the box of nodes that starts at (first_i, first_j, first_k): one value per node of the box, i fastest
  void add_current_density(int axis, size_t first_i, size_t first_j, size_t first_k,
                           size_t box_node_count_x, size_t box_node_count_y, size_t box_node_count_z,
                           const real *current_density)
  {
    if (first_i + box_node_count_x > node_count_x || first_j + box_node_count_y > node_count_y ||
        first_k + box_node_count_z > node_count_z)
      exit_with_error("add_current_density: box not inside the grid.");
    const size_t box_node_count = box_node_count_x * box_node_count_y * box_node_count_z;
    cudaMemcpyAsync(current_density_device, current_density, box_node_count * bytes_per_real,
                    cudaMemcpyHostToDevice, stream);
    cudaStreamSynchronize(stream); // the caller may overwrite current_density on return
    real *const E_component_device[] = {Ex_device, Ey_device, Ez_device};
    real *const curl_H_coefficient_device[] = {Ex_curl_H_coefficient_device, Ey_curl_H_coefficient_device,
                                               Ez_curl_H_coefficient_device};
    add_current_density_kernel<<<blocks_for(box_node_count), threads_per_block, 0, stream>>>(
        E_component_device[axis], curl_H_coefficient_device[axis], current_density_device, cell_size,
        node_count_x, node_count_y, node_count_z, first_i, first_j, first_k,
        box_node_count_x, box_node_count_y, box_node_count_z);
  }

  void set_tangential_magnetic_field(int face_idx, const real *H_data_along_first_axis_tangent_to_face,
                                     const real *H_data_along_second_axis_tangent_to_face,
                                     const real *H_data_normal_to_face)
  {
    if (!face_is_pmc[face_idx])
      exit_with_error("set_tangential_magnetic_field: the face is not a PMC face.");
    const size_t face_normal_axis = face_idx / 2; // faces come in pairs per axis: 0/2 = 1/2 = 0, 2/2 = 3/2 = 1, 4/2 = 5/2 = 2
    const size_t first_axis_tangent_to_face = face_normal_axis == 0 ? 1 : 0;
    const size_t second_axis_tangent_to_face = face_normal_axis == 2 ? 1 : 2;
    const size_t plane_node_count = node_count_along(first_axis_tangent_to_face) * node_count_along(second_axis_tangent_to_face);
    const size_t face_layer_idx = face_idx % 2 == 0 ? 0 : node_count_along(face_normal_axis) - 2;
    cudaMemcpyAsync(face_data_device, H_data_along_first_axis_tangent_to_face, plane_node_count * bytes_per_real, cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(face_data_device + plane_node_count, H_data_along_second_axis_tangent_to_face, plane_node_count * bytes_per_real,
                    cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(face_data_device + 2 * plane_node_count, H_data_normal_to_face, plane_node_count * bytes_per_real,
                    cudaMemcpyHostToDevice, stream);
    cudaStreamSynchronize(stream); // the caller may overwrite the arrays on return
    real *const H_component_device[] = {Hx_device, Hy_device, Hz_device};
    set_tangential_magnetic_field_kernel<<<blocks_for(plane_node_count), threads_per_block, 0, stream>>>(
        H_component_device[first_axis_tangent_to_face], H_component_device[second_axis_tangent_to_face],
        H_component_device[face_normal_axis],
        face_data_device, face_data_device + plane_node_count, face_data_device + 2 * plane_node_count,
        face_normal_axis, face_layer_idx,
        node_count_x, node_count_y, node_count_z, nodes_per_z_layer);
  }

  // field 0 to 5: Ex, Ey, Ez, Hx, Hy, Hz; destination: one value per node, i fastest
  void copy_field_to_host(int field, real *destination)
  {
    real *const field_device[] = {Ex_device, Ey_device, Ez_device, Hx_device, Hy_device, Hz_device};
    cudaMemcpyAsync(destination, field_device[field], node_count * bytes_per_real, cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
  }

private:
  real *allocate_zeros_on_device(size_t length)
  {
    real *device_array;
    cudaMalloc((void **)&device_array, length * bytes_per_real);
    cudaMemsetAsync(device_array, 0, length * bytes_per_real, stream);
    return device_array;
  }

  real *upload(const std::vector<real> &host_array)
  {
    real *device_array;
    cudaMalloc((void **)&device_array, host_array.size() * bytes_per_real);
    cudaMemcpyAsync(device_array, host_array.data(), host_array.size() * bytes_per_real, cudaMemcpyHostToDevice,
                    stream);
    cudaStreamSynchronize(stream);
    return device_array;
  }

  void allocate_fields_and_pml_memory()
  {
    for (real **field_device : {&Ex_device, &Ey_device, &Ez_device, &Hx_device, &Hy_device, &Hz_device})
      *field_device = allocate_zeros_on_device(node_count);
    pml_memory_size_x = 2 * pml_layer_count * node_count_y * node_count_z;
    pml_memory_size_y = 2 * node_count_x * pml_layer_count * node_count_z;
    pml_memory_size_z = 2 * node_count_x * node_count_y * pml_layer_count;
    for (real **memory_device : {&Ey_pml_memory_in_x_layers_device, &Ez_pml_memory_in_x_layers_device,
                                 &Hy_pml_memory_in_x_layers_device, &Hz_pml_memory_in_x_layers_device})
      *memory_device = allocate_zeros_on_device(pml_memory_size_x);
    for (real **memory_device : {&Ex_pml_memory_in_y_layers_device, &Ez_pml_memory_in_y_layers_device,
                                 &Hx_pml_memory_in_y_layers_device, &Hz_pml_memory_in_y_layers_device})
      *memory_device = allocate_zeros_on_device(pml_memory_size_y);
    for (real **memory_device : {&Ex_pml_memory_in_z_layers_device, &Ey_pml_memory_in_z_layers_device,
                                 &Hx_pml_memory_in_z_layers_device, &Hy_pml_memory_in_z_layers_device})
      *memory_device = allocate_zeros_on_device(pml_memory_size_z);
    cudaMalloc((void **)&current_density_device, node_count * bytes_per_real);
    const size_t largest_face_node_count = std::max({node_count_x * node_count_y, node_count_y * node_count_z, node_count_x * node_count_z});
    cudaMalloc((void **)&face_data_device, 3 * largest_face_node_count * bytes_per_real);
  }

  // CPML grading along the layers of every axis, at the E depths (integer, 0 on the outer face)
  // and the H depths (half-integer). Index of the coefficients: the depth in the low layer,
  // mirrored in the high layer.
  void upload_pml_coefficients(std::vector<real> &kappa_at_E_depth)
  {
    const real sigma_max = pml_sigma_max_factor * (pml_grading_order + 1.0) / (sqrt(vacuum_permeability / vacuum_permittivity) * cell_size);
    std::vector<real> memory_decay_E(2 * pml_layer_count, 0.0);
    std::vector<real> derivative_weight_E(2 * pml_layer_count, 0.0);
    std::vector<real> memory_decay_H(2 * pml_layer_count, 0.0);
    std::vector<real> derivative_weight_H(2 * pml_layer_count, 0.0);

    for (size_t depth = 0; depth < pml_layer_count; depth++)
    {
      const real sigma = sigma_max * pow(((pml_layer_count - depth - 1) / (pml_layer_count - 1.0)), pml_grading_order);
      const real alpha = pml_alpha_max * pow(((depth + 1 - 1.0) / (pml_layer_count - 1.0)), pml_alpha_grading_order);
      const real kappa = 1.0 + (pml_kappa_max - 1.0) * pow(((pml_layer_count - depth - 1) / (pml_layer_count - 1.0)), pml_grading_order);
      const real memory_decay = exp(-(sigma / kappa + alpha) * time_step / vacuum_permittivity);
      real derivative_weight;
      if ((sigma == 0.0) && (alpha == 0.0) && ((depth + 1) == (pml_layer_count - 1)))
        derivative_weight = 0.0;
      else
        derivative_weight = sigma / kappa / (sigma + kappa * alpha) * (memory_decay - 1.0);
      memory_decay_E[depth] = memory_decay;
      memory_decay_E[2 * pml_layer_count - 1 - depth] = memory_decay;
      derivative_weight_E[depth] = derivative_weight;
      derivative_weight_E[2 * pml_layer_count - 1 - depth] = derivative_weight;
      kappa_at_E_depth[depth] = kappa;
    }

    for (size_t depth = 0; depth + 1 < pml_layer_count; depth++)
    {
      const real sigma = sigma_max * pow(((pml_layer_count - depth - 1 - 0.5) / (pml_layer_count - 1.0)), pml_grading_order);
      const real alpha = pml_alpha_max * pow(((depth + 1 - 0.5) / (pml_layer_count - 1.0)), pml_alpha_grading_order);
      const real kappa = 1.0 + (pml_kappa_max - 1.0) * pow(((pml_layer_count - depth - 1 - 0.5) / (pml_layer_count - 1.0)), pml_grading_order);
      const real memory_decay = exp(-(sigma / kappa + alpha) * time_step / vacuum_permittivity);
      const real derivative_weight = sigma / kappa / (sigma + kappa * alpha) * (memory_decay - 1.0);
      memory_decay_H[depth] = memory_decay;
      memory_decay_H[2 * pml_layer_count - 2 - depth] = memory_decay;
      derivative_weight_H[depth] = derivative_weight;
      derivative_weight_H[2 * pml_layer_count - 2 - depth] = derivative_weight;
    }

    memory_decay_E_device = upload(memory_decay_E);
    derivative_weight_E_device = upload(derivative_weight_E);
    memory_decay_H_device = upload(memory_decay_H);
    derivative_weight_H_device = upload(derivative_weight_H);
  }

  // 1 / (kappa * cell_size), with kappa of the x layers, at every node; 0 on the face i = node_count_x - 1
  std::vector<real> inverse_stretched_cell_sizes(const std::vector<real> &kappa_at_E_depth) const
  {
    std::vector<real> inverse_stretched_cell_size(node_count, 0.0);
    size_t depth_from_high_face = pml_layer_count - 1;
    for (size_t i = 0; i < node_count_x - 1; i++)
    {
      real value;
      if (i < pml_layer_count && !face_is_pmc[0])
        value = 1.0 / (cell_size * kappa_at_E_depth[i]);
      else if (i >= node_count_x - pml_layer_count && !face_is_pmc[1])
      {
        value = 1.0 / (cell_size * kappa_at_E_depth[depth_from_high_face]);
        depth_from_high_face = depth_from_high_face - 1;
      }
      else
        value = 1.0 / cell_size;
      for (size_t k = 0; k < node_count_z; k++)
        for (size_t j = 0; j < node_count_y; j++)
          inverse_stretched_cell_size[i + j * node_count_x + k * nodes_per_z_layer] = value;
    }
    return inverse_stretched_cell_size;
  }

  void upload_E_coefficients(const std::vector<real> &kappa_at_E_depth)
  {
    const std::vector<real> inverse_stretched_cell_size = inverse_stretched_cell_sizes(kappa_at_E_depth);
    std::vector<real> decay[3];
    std::vector<real> curl_H_coefficient[3];
    for (int axis = 0; axis < 3; axis++)
    {
      decay[axis].resize(node_count);
      curl_H_coefficient[axis].resize(node_count);
      for (size_t node = 0; node < node_count; node++)
      {
        const real relative_permittivity = relative_permittivity_at_E[axis][node];
        const real conductivity = conductivity_at_E[axis][node];
        decay[axis][node] = (2 * vacuum_permittivity * relative_permittivity - conductivity * time_step) /
                            (2 * vacuum_permittivity * relative_permittivity + conductivity * time_step);
        curl_H_coefficient[axis][node] =
            2 * time_step / (2 * vacuum_permittivity * relative_permittivity + conductivity * time_step) *
            inverse_stretched_cell_size[node];
      }
    }
    zero_curl_coefficients_on_pec_faces(curl_H_coefficient);

    Ex_decay_device = upload(decay[0]);
    Ey_decay_device = upload(decay[1]);
    Ez_decay_device = upload(decay[2]);
    Ex_curl_H_coefficient_device = upload(curl_H_coefficient[0]);
    Ey_curl_H_coefficient_device = upload(curl_H_coefficient[1]);
    Ez_curl_H_coefficient_device = upload(curl_H_coefficient[2]);
  }

  // PEC on all six boundary faces: curl coefficient 0 on every tangential E edge of a face, so E stays 0
  // there under the field updates and the sources. Also 0 on the unused entries behind the far faces.
  void zero_curl_coefficients_on_pec_faces(std::vector<real> (&curl_H_coefficient)[3]) const
  {
    for (size_t k = 0; k < node_count_z; k++)
      for (size_t j = 0; j < node_count_y; j++)
        for (size_t i = 0; i < node_count_x; i++)
        {
          const size_t node = i + j * node_count_x + k * nodes_per_z_layer;
          const bool on_x_face = i == 0 || i == node_count_x - 1;
          const bool on_y_face = j == 0 || j == node_count_y - 1;
          const bool on_z_face = k == 0 || k == node_count_z - 1;
          if (on_y_face || on_z_face || i == node_count_x - 1)
            curl_H_coefficient[0][node] = 0;
          if (on_x_face || on_z_face || j == node_count_y - 1)
            curl_H_coefficient[1][node] = 0;
          if (on_x_face || on_y_face || k == node_count_z - 1)
            curl_H_coefficient[2][node] = 0;
        }
  }

  size_t blocks_for(size_t thread_count) const
  {
    return (thread_count + threads_per_block - 1) / threads_per_block;
  }

  cudaStream_t stream;
  size_t threads_per_block = 0;
  bool grid_is_set = false;
  bool vacuum_is_set = false;
  bool pml_is_set = false;
  bool boundary_conditions_are_set = false;
  bool time_stepping_is_prepared = false;
  bool face_is_pmc[6] = {false, false, false, false, false, false};

  double vacuum_permeability = 0;
  double vacuum_permittivity = 0;

  size_t pml_layer_count = 0;
  real pml_alpha_max = 0;
  double pml_grading_order = 0;
  double pml_alpha_grading_order = 0;
  double pml_kappa_max = 0;
  double pml_sigma_max_factor = 0;

  real cell_size = 0;
  real time_step = 0;
  size_t node_count_x = 0;
  size_t node_count_y = 0;
  size_t node_count_z = 0;
  size_t nodes_per_z_layer = 0;
  size_t node_count = 0;
  size_t pml_memory_size_x = 0;
  size_t pml_memory_size_y = 0;
  size_t pml_memory_size_z = 0;

  std::vector<real> conductivity_at_E[3];
  std::vector<real> relative_permittivity_at_E[3];
  real H_curl_E_coefficient = 0;

  real *Ex_device = nullptr;
  real *Ey_device = nullptr;
  real *Ez_device = nullptr;
  real *Hx_device = nullptr;
  real *Hy_device = nullptr;
  real *Hz_device = nullptr;

  real *Ex_decay_device = nullptr;
  real *Ey_decay_device = nullptr;
  real *Ez_decay_device = nullptr;
  real *Ex_curl_H_coefficient_device = nullptr;
  real *Ey_curl_H_coefficient_device = nullptr;
  real *Ez_curl_H_coefficient_device = nullptr;

  real *memory_decay_E_device = nullptr;
  real *derivative_weight_E_device = nullptr;
  real *memory_decay_H_device = nullptr;
  real *derivative_weight_H_device = nullptr;

  real *Ey_pml_memory_in_x_layers_device = nullptr;
  real *Ez_pml_memory_in_x_layers_device = nullptr;
  real *Hy_pml_memory_in_x_layers_device = nullptr;
  real *Hz_pml_memory_in_x_layers_device = nullptr;
  real *Ex_pml_memory_in_y_layers_device = nullptr;
  real *Ez_pml_memory_in_y_layers_device = nullptr;
  real *Hx_pml_memory_in_y_layers_device = nullptr;
  real *Hz_pml_memory_in_y_layers_device = nullptr;
  real *Ex_pml_memory_in_z_layers_device = nullptr;
  real *Ey_pml_memory_in_z_layers_device = nullptr;
  real *Hx_pml_memory_in_z_layers_device = nullptr;
  real *Hy_pml_memory_in_z_layers_device = nullptr;

  real *current_density_device = nullptr;
  real *face_data_device = nullptr;
};
#endif // SIMULATION_CUH
