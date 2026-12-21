#ifndef KERNELS_CUH
#define KERNELS_CUH
#include <cuda_runtime.h>

// Node (i, j, k) has the index i + j * node_count_x + k * nodes_per_z_layer in every field array.
// *_pml_memory: the CPML memory variables psi, one value per node of the two layers of an axis
// (low layer first); memory_decay and derivative_weight: the CPML coefficients b and c, one value
// per node along the axis of the layers.

__device__ inline size_t index_1d_from_ijk(size_t i, size_t j, size_t k, size_t node_count_x, size_t nodes_per_z_layer)
{
    return i + j * node_count_x + k * nodes_per_z_layer;
}

__device__ inline size_t i_from_index_1d(size_t node, size_t node_count_x)
{
    return node % node_count_x;
}

__device__ inline size_t j_from_index_1d(size_t node, size_t node_count_x, size_t nodes_per_z_layer)
{
    return (node % nodes_per_z_layer) / node_count_x;
}

__device__ inline size_t k_from_index_1d(size_t node, size_t nodes_per_z_layer)
{
    return node / nodes_per_z_layer;
}

template <typename T>
__global__ void update_magnetic_field_kernel(
    T *__restrict__ Hx, T *__restrict__ Hy, T *__restrict__ Hz,
    const T *__restrict__ Ex, const T *__restrict__ Ey, const T *__restrict__ Ez,
    const T H_curl_E_coefficient,
    const size_t node_count_x, const size_t node_count_y, const size_t node_count_z,
    const size_t nodes_per_z_layer)
{
    const size_t node = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t i = i_from_index_1d(node, node_count_x);
    const size_t j = j_from_index_1d(node, node_count_x, nodes_per_z_layer);
    const size_t k = k_from_index_1d(node, nodes_per_z_layer);
    const size_t next_i = node + 1;
    const size_t next_j = node + node_count_x;
    const size_t next_k = node + nodes_per_z_layer;

    if ((k < node_count_z - 1) && (i < node_count_x - 1) && (j < node_count_y - 1))
    {
        T Ex_here = Ex[node];
        T Ey_here = Ey[node];
        T Ez_here = Ez[node];

        Hx[node] = Hx[node] + H_curl_E_coefficient * (-(Ez[next_j] - Ez_here) + (Ey[next_k] - Ey_here));
        Hy[node] = Hy[node] + H_curl_E_coefficient * (-(Ex[next_k] - Ex_here) + (Ez[next_i] - Ez_here));
        Hz[node] = Hz[node] + H_curl_E_coefficient * (-(Ey[next_i] - Ey_here) + (Ex[next_j] - Ex_here));
    }
}

template <typename T>
__global__ void update_electric_field_kernel(
    T *__restrict__ Ex, T *__restrict__ Ey, T *__restrict__ Ez,
    const T *__restrict__ Ex_decay, const T *__restrict__ Ex_curl_H_coefficient,
    const T *__restrict__ Ey_decay, const T *__restrict__ Ey_curl_H_coefficient,
    const T *__restrict__ Ez_decay, const T *__restrict__ Ez_curl_H_coefficient,
    const T *__restrict__ Hx, const T *__restrict__ Hy, const T *__restrict__ Hz,
    const size_t node_count_x, const size_t node_count_y, const size_t node_count_z,
    const size_t nodes_per_z_layer)
{
    const size_t node = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t i = i_from_index_1d(node, node_count_x);
    const size_t j = j_from_index_1d(node, node_count_x, nodes_per_z_layer);
    const size_t k = k_from_index_1d(node, nodes_per_z_layer);
    const size_t previous_i = node - 1;
    const size_t previous_j = node - node_count_x;
    const size_t previous_k = node - nodes_per_z_layer;

    if ((k < node_count_z) && (i < node_count_x) && (j < node_count_y))
    {
        T Hx_here = Hx[node];
        T Hy_here = Hy[node];
        T Hz_here = Hz[node];
        if (j != 0 && k != 0)
        {
            Ex[node] = Ex_decay[node] * Ex[node] + Ex_curl_H_coefficient[node] * (+(Hz_here - Hz[previous_j]) - (Hy_here - Hy[previous_k]));
        }
        if (i != 0 && k != 0)
        {
            Ey[node] = Ey_decay[node] * Ey[node] + Ey_curl_H_coefficient[node] * (+(Hx_here - Hx[previous_k]) - (Hz_here - Hz[previous_i]));
        }
        if (i != 0 && j != 0)
        {
            Ez[node] = Ez_decay[node] * Ez[node] + Ez_curl_H_coefficient[node] * (+(Hy_here - Hy[previous_i]) - (Hx_here - Hx[previous_j]));
        }
    }
}

// E -= curl_H_coefficient * cell_size * J on the edges of one component in a box of nodes;
// current_density: J (A/m^2) at n+1/2, one value per node of the box, i fastest
template <typename T>
__global__ void add_current_density_kernel(
    T *__restrict__ E_component, const T *__restrict__ curl_H_coefficient,
    const T *__restrict__ current_density, const T cell_size,
    const size_t node_count_x, const size_t node_count_y, const size_t node_count_z,
    const size_t first_i, const size_t first_j, const size_t first_k,
    const size_t box_node_count_x, const size_t box_node_count_y, const size_t box_node_count_z)
{
    const size_t box_index = blockIdx.x * blockDim.x + threadIdx.x;

    if (box_index < box_node_count_x * box_node_count_y * box_node_count_z)
    {
        const size_t i = first_i + box_index % box_node_count_x;
        const size_t j = first_j + (box_index / box_node_count_x) % box_node_count_y;
        const size_t k = first_k + box_index / (box_node_count_x * box_node_count_y);

        if ((i < node_count_x) && (j < node_count_y) && (k < node_count_z))
        {
            const size_t node = index_1d_from_ijk(i, j, k, node_count_x, node_count_x * node_count_y);
            E_component[node] = E_component[node] - curl_H_coefficient[node] * cell_size * current_density[box_index];
        }
    }
}

template <typename T>
__global__ void add_pml_correction_to_H_in_x_layers(
    T *__restrict__ Hy, T *__restrict__ Hz, const T *__restrict__ Ey, const T *__restrict__ Ez,
    T *__restrict__ Hy_pml_memory, T *__restrict__ Hz_pml_memory,
    const T *__restrict__ memory_decay, const T *__restrict__ derivative_weight,
    const size_t pml_layer_count, const T H_curl_E_coefficient, const T cell_size,
    const size_t node_count_x, const size_t node_count_y, const size_t node_count_z,
    const size_t nodes_per_z_layer,
    const bool low_layer_enabled, const bool high_layer_enabled)
{
    const size_t memory_index = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t memory_per_z_layer = 2 * pml_layer_count * node_count_y;
    const size_t k = memory_index / memory_per_z_layer;
    const size_t j = (memory_index - k * memory_per_z_layer) / (2 * pml_layer_count);
    const size_t index_in_layers = memory_index - k * memory_per_z_layer - j * 2 * pml_layer_count;
    const bool in_low_layer = low_layer_enabled && (k < node_count_z - 1) && (index_in_layers < pml_layer_count) && (j < node_count_y - 1);
    const bool in_high_layer = high_layer_enabled && (k < node_count_z - 1) && (j < node_count_y - 1) && (index_in_layers >= pml_layer_count) && (index_in_layers < 2 * pml_layer_count - 1);
    const size_t node = in_low_layer    ? index_1d_from_ijk(index_in_layers, j, k, node_count_x, nodes_per_z_layer)
                        : in_high_layer ? index_1d_from_ijk(node_count_x - 2 * pml_layer_count + index_in_layers, j, k, node_count_x, nodes_per_z_layer)
                                        : 0;
    if (in_low_layer || in_high_layer)
    {
        Hy_pml_memory[memory_index] = memory_decay[index_in_layers] * Hy_pml_memory[memory_index] + derivative_weight[index_in_layers] * (Ez[node + 1] - Ez[node]) / cell_size;
        Hy[node] = Hy[node] + H_curl_E_coefficient * Hy_pml_memory[memory_index] * cell_size;
        Hz_pml_memory[memory_index] = memory_decay[index_in_layers] * Hz_pml_memory[memory_index] + derivative_weight[index_in_layers] * (Ey[node + 1] - Ey[node]) / cell_size;
        Hz[node] = Hz[node] - H_curl_E_coefficient * Hz_pml_memory[memory_index] * cell_size;
    }
}

template <typename T>
__global__ void add_pml_correction_to_H_in_y_layers(
    T *__restrict__ Hx, T *__restrict__ Hz, const T *__restrict__ Ex, const T *__restrict__ Ez,
    T *__restrict__ Hx_pml_memory, T *__restrict__ Hz_pml_memory,
    const T *__restrict__ memory_decay, const T *__restrict__ derivative_weight,
    const size_t pml_layer_count, const T H_curl_E_coefficient, const T cell_size,
    const size_t node_count_x, const size_t node_count_y, const size_t node_count_z,
    const size_t nodes_per_z_layer,
    const bool low_layer_enabled, const bool high_layer_enabled)
{
    const size_t memory_index = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t memory_per_z_layer = node_count_x * 2 * pml_layer_count;
    const size_t k = memory_index / memory_per_z_layer;
    const size_t index_in_layers = (memory_index - k * memory_per_z_layer) / node_count_x;
    const size_t i = memory_index - k * memory_per_z_layer - index_in_layers * node_count_x;
    const bool in_low_layer = low_layer_enabled && (k < node_count_z - 1) && (i < node_count_x - 1) && (index_in_layers < pml_layer_count);
    const bool in_high_layer = high_layer_enabled && (k < node_count_z - 1) && (i < node_count_x - 1) && (index_in_layers >= pml_layer_count) && (index_in_layers < 2 * pml_layer_count - 1);
    const size_t node = in_low_layer    ? index_1d_from_ijk(i, index_in_layers, k, node_count_x, nodes_per_z_layer)
                        : in_high_layer ? index_1d_from_ijk(i, index_in_layers + node_count_y - 2 * pml_layer_count, k, node_count_x, nodes_per_z_layer)
                                        : 0;
    if (in_low_layer || in_high_layer)
    {
        Hx_pml_memory[memory_index] = memory_decay[index_in_layers] * Hx_pml_memory[memory_index] + derivative_weight[index_in_layers] * (Ez[node + node_count_x] - Ez[node]) / cell_size;
        Hx[node] = Hx[node] - H_curl_E_coefficient * Hx_pml_memory[memory_index] * cell_size;

        Hz_pml_memory[memory_index] = memory_decay[index_in_layers] * Hz_pml_memory[memory_index] + derivative_weight[index_in_layers] * (Ex[node + node_count_x] - Ex[node]) / cell_size;
        Hz[node] = Hz[node] + H_curl_E_coefficient * Hz_pml_memory[memory_index] * cell_size;
    }
}

template <typename T>
__global__ void add_pml_correction_to_H_in_z_layers(
    T *__restrict__ Hx, T *__restrict__ Hy, const T *__restrict__ Ex, const T *__restrict__ Ey,
    T *__restrict__ Hx_pml_memory, T *__restrict__ Hy_pml_memory,
    const T *__restrict__ memory_decay, const T *__restrict__ derivative_weight,
    const size_t pml_layer_count, const T H_curl_E_coefficient, const T cell_size,
    const size_t node_count_x, const size_t node_count_y, const size_t node_count_z,
    const size_t nodes_per_z_layer,
    const bool low_layer_enabled, const bool high_layer_enabled)
{
    const size_t memory_index = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t index_in_layers = memory_index / nodes_per_z_layer;
    const size_t j = (memory_index - index_in_layers * nodes_per_z_layer) / node_count_x;
    const size_t i = memory_index - index_in_layers * nodes_per_z_layer - j * node_count_x;
    const bool in_low_layer = low_layer_enabled && (index_in_layers < pml_layer_count) && (i < node_count_x - 1) && (j < node_count_y - 1);
    const bool in_high_layer = high_layer_enabled && (index_in_layers < 2 * pml_layer_count - 1) && (index_in_layers > pml_layer_count - 1) && (i < node_count_x - 1) && (j < node_count_y - 1);
    const size_t node = in_low_layer    ? index_1d_from_ijk(i, j, index_in_layers, node_count_x, nodes_per_z_layer)
                        : in_high_layer ? index_1d_from_ijk(i, j, index_in_layers + node_count_z - 2 * pml_layer_count, node_count_x, nodes_per_z_layer)
                                        : 0;
    if (in_low_layer || in_high_layer)
    {
        Hx_pml_memory[memory_index] = memory_decay[index_in_layers] * Hx_pml_memory[memory_index] + derivative_weight[index_in_layers] * (Ey[node + nodes_per_z_layer] - Ey[node]) / cell_size;
        Hx[node] = Hx[node] + H_curl_E_coefficient * Hx_pml_memory[memory_index] * cell_size;
        Hy_pml_memory[memory_index] = memory_decay[index_in_layers] * Hy_pml_memory[memory_index] + derivative_weight[index_in_layers] * (Ex[node + nodes_per_z_layer] - Ex[node]) / cell_size;
        Hy[node] = Hy[node] - H_curl_E_coefficient * Hy_pml_memory[memory_index] * cell_size;
    }
}

template <typename T>
__global__ void add_pml_correction_to_E_in_x_layers(
    const T *__restrict__ Hy, const T *__restrict__ Hz, T *__restrict__ Ey, T *__restrict__ Ez,
    T *__restrict__ Ey_pml_memory, T *__restrict__ Ez_pml_memory,
    const T *__restrict__ memory_decay, const T *__restrict__ derivative_weight,
    const T *__restrict__ Ey_curl_H_coefficient, const T *__restrict__ Ez_curl_H_coefficient,
    const size_t pml_layer_count, const T cell_size,
    const size_t node_count_x, const size_t node_count_y, const size_t node_count_z,
    const size_t nodes_per_z_layer,
    const bool low_layer_enabled, const bool high_layer_enabled)
{
    const size_t memory_index = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t memory_per_z_layer = 2 * pml_layer_count * node_count_y;
    const size_t k = memory_index / memory_per_z_layer;
    const size_t j = (memory_index - k * memory_per_z_layer) / (2 * pml_layer_count);
    const size_t index_in_layers = memory_index - k * memory_per_z_layer - j * 2 * pml_layer_count;
    const bool in_low_layer = low_layer_enabled && (k < node_count_z - 1) && (j < node_count_y - 1) && (index_in_layers > 0) && (index_in_layers < pml_layer_count);
    const bool in_high_layer = high_layer_enabled && (k < node_count_z - 1) && (j < node_count_y - 1) && (index_in_layers >= pml_layer_count) && (index_in_layers < 2 * pml_layer_count);
    const size_t node = in_low_layer    ? index_1d_from_ijk(index_in_layers, j, k, node_count_x, nodes_per_z_layer)
                        : in_high_layer ? index_1d_from_ijk(node_count_x - 2 * pml_layer_count + index_in_layers, j, k, node_count_x, nodes_per_z_layer)
                                        : 1;
    if ((in_low_layer || in_high_layer) && (k > 0))
    {
        Ey_pml_memory[memory_index] = memory_decay[index_in_layers] * Ey_pml_memory[memory_index] + derivative_weight[index_in_layers] * (Hz[node] - Hz[node - 1]) / cell_size;
        Ey[node] = Ey[node] - Ey_curl_H_coefficient[node] * Ey_pml_memory[memory_index] * cell_size;
    }
    if ((in_low_layer || in_high_layer) && (j > 0))
    {
        Ez_pml_memory[memory_index] = memory_decay[index_in_layers] * Ez_pml_memory[memory_index] + derivative_weight[index_in_layers] * (Hy[node] - Hy[node - 1]) / cell_size;
        Ez[node] = Ez[node] + Ez_curl_H_coefficient[node] * Ez_pml_memory[memory_index] * cell_size;
    }
}

template <typename T>
__global__ void add_pml_correction_to_E_in_y_layers(
    const T *__restrict__ Hx, const T *__restrict__ Hz, T *__restrict__ Ex, T *__restrict__ Ez,
    T *__restrict__ Ex_pml_memory, T *__restrict__ Ez_pml_memory,
    const T *__restrict__ memory_decay, const T *__restrict__ derivative_weight,
    const T *__restrict__ Ex_curl_H_coefficient, const T *__restrict__ Ez_curl_H_coefficient,
    const size_t pml_layer_count, const T cell_size,
    const size_t node_count_x, const size_t node_count_y, const size_t node_count_z,
    const size_t nodes_per_z_layer,
    const bool low_layer_enabled, const bool high_layer_enabled)
{
    const size_t memory_index = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t memory_per_z_layer = node_count_x * 2 * pml_layer_count;
    const size_t k = memory_index / memory_per_z_layer;
    const size_t index_in_layers = (memory_index - k * memory_per_z_layer) / node_count_x;
    const size_t i = memory_index - k * memory_per_z_layer - index_in_layers * node_count_x;
    const bool in_low_layer = low_layer_enabled && (k < node_count_z - 1) && (i < node_count_x - 1) && (index_in_layers > 0) && (index_in_layers < pml_layer_count);
    const bool in_high_layer = high_layer_enabled && (k < node_count_z - 1) && (i < node_count_x - 1) && (index_in_layers >= pml_layer_count) && (index_in_layers < 2 * pml_layer_count);
    const size_t node = in_low_layer    ? index_1d_from_ijk(i, index_in_layers, k, node_count_x, nodes_per_z_layer)
                        : in_high_layer ? index_1d_from_ijk(i, index_in_layers + node_count_y - 2 * pml_layer_count, k, node_count_x, nodes_per_z_layer)
                                        : node_count_x;
    if ((in_low_layer || in_high_layer) && (k > 0))
    {
        Ex_pml_memory[memory_index] = memory_decay[index_in_layers] * Ex_pml_memory[memory_index] + derivative_weight[index_in_layers] * (Hz[node] - Hz[node - node_count_x]) / cell_size;
        Ex[node] = Ex[node] + Ex_curl_H_coefficient[node] * Ex_pml_memory[memory_index] * cell_size;
    }
    if ((in_low_layer || in_high_layer) && (i > 0))
    {
        Ez_pml_memory[memory_index] = memory_decay[index_in_layers] * Ez_pml_memory[memory_index] + derivative_weight[index_in_layers] * (Hx[node] - Hx[node - node_count_x]) / cell_size;
        Ez[node] = Ez[node] - Ez_curl_H_coefficient[node] * Ez_pml_memory[memory_index] * cell_size;
    }
}

template <typename T>
__global__ void add_pml_correction_to_E_in_z_layers(
    const T *__restrict__ Hx, const T *__restrict__ Hy, T *__restrict__ Ex, T *__restrict__ Ey,
    T *__restrict__ Ex_pml_memory, T *__restrict__ Ey_pml_memory,
    const T *__restrict__ memory_decay, const T *__restrict__ derivative_weight,
    const T *__restrict__ Ex_curl_H_coefficient, const T *__restrict__ Ey_curl_H_coefficient,
    const size_t pml_layer_count, const T cell_size,
    const size_t node_count_x, const size_t node_count_y, const size_t node_count_z,
    const size_t nodes_per_z_layer,
    const bool low_layer_enabled, const bool high_layer_enabled)
{
    const size_t memory_index = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t index_in_layers = memory_index / nodes_per_z_layer;
    const size_t j = (memory_index - index_in_layers * nodes_per_z_layer) / node_count_x;
    const size_t i = memory_index - index_in_layers * nodes_per_z_layer - j * node_count_x;
    const bool in_low_layer = low_layer_enabled && (index_in_layers < pml_layer_count) && (index_in_layers >= 1) && (i < node_count_x - 1) && (j < node_count_y - 1);
    const bool in_high_layer = high_layer_enabled && (index_in_layers < 2 * pml_layer_count) && (index_in_layers >= pml_layer_count) && (i < node_count_x - 1) && (j < node_count_y - 1);
    const size_t node = in_low_layer    ? index_1d_from_ijk(i, j, index_in_layers, node_count_x, nodes_per_z_layer)
                        : in_high_layer ? index_1d_from_ijk(i, j, index_in_layers + node_count_z - 2 * pml_layer_count, node_count_x, nodes_per_z_layer)
                                        : nodes_per_z_layer;
    if ((in_low_layer || in_high_layer) && (j > 0))
    {
        Ex_pml_memory[memory_index] = memory_decay[index_in_layers] * Ex_pml_memory[memory_index] + derivative_weight[index_in_layers] * (Hy[node] - Hy[node - nodes_per_z_layer]) / cell_size;
        Ex[node] = Ex[node] - Ex_curl_H_coefficient[node] * Ex_pml_memory[memory_index] * cell_size;
    }
    if ((in_low_layer || in_high_layer) && (i > 0))
    {
        Ey_pml_memory[memory_index] = memory_decay[index_in_layers] * Ey_pml_memory[memory_index] + derivative_weight[index_in_layers] * (Hx[node] - Hx[node - nodes_per_z_layer]) / cell_size;
        Ey[node] = Ey[node] + Ey_curl_H_coefficient[node] * Ey_pml_memory[memory_index] * cell_size;
    }
}

template <typename T>
__global__ void set_tangential_magnetic_field_kernel(
    T *__restrict__ H_along_first_axis_tangent_to_face, T *__restrict__ H_along_second_axis_tangent_to_face,
    T *__restrict__ H_normal_to_face,
    const T *__restrict__ H_data_along_first_axis_tangent_to_face, const T *__restrict__ H_data_along_second_axis_tangent_to_face,
    const T *__restrict__ H_data_normal_to_face,
    const size_t face_normal_axis, const size_t face_layer_idx,
    const size_t node_count_x, const size_t node_count_y, const size_t node_count_z,
    const size_t nodes_per_z_layer)
{
    const size_t node_counts[3] = {node_count_x, node_count_y, node_count_z};
    const size_t first_axis_tangent_to_face = face_normal_axis == 0 ? 1 : 0;
    const size_t second_axis_tangent_to_face = face_normal_axis == 2 ? 1 : 2;
    const size_t node_count_along_first_axis_tangent_to_face = node_counts[first_axis_tangent_to_face];
    const size_t node_count_along_second_axis_tangent_to_face = node_counts[second_axis_tangent_to_face];
    const size_t node_idx_in_face = blockIdx.x * blockDim.x + threadIdx.x;

    if (node_idx_in_face < node_count_along_first_axis_tangent_to_face * node_count_along_second_axis_tangent_to_face)
    {
        const size_t idx_along_first_axis_tangent_to_face = node_idx_in_face % node_count_along_first_axis_tangent_to_face;
        const size_t idx_along_second_axis_tangent_to_face = node_idx_in_face / node_count_along_first_axis_tangent_to_face;
        size_t node_ijk[3];
        node_ijk[face_normal_axis] = face_layer_idx;
        node_ijk[first_axis_tangent_to_face] = idx_along_first_axis_tangent_to_face;
        node_ijk[second_axis_tangent_to_face] = idx_along_second_axis_tangent_to_face;
        const size_t node = index_1d_from_ijk(node_ijk[0], node_ijk[1], node_ijk[2], node_count_x, nodes_per_z_layer);

        const bool H_along_first_axis_tangent_to_face_is_set =
            (idx_along_first_axis_tangent_to_face >= 1) &&
            (idx_along_first_axis_tangent_to_face < node_count_along_first_axis_tangent_to_face - 1) &&
            (idx_along_second_axis_tangent_to_face < node_count_along_second_axis_tangent_to_face - 1);
        const bool H_along_second_axis_tangent_to_face_is_set =
            (idx_along_second_axis_tangent_to_face >= 1) &&
            (idx_along_second_axis_tangent_to_face < node_count_along_second_axis_tangent_to_face - 1) &&
            (idx_along_first_axis_tangent_to_face < node_count_along_first_axis_tangent_to_face - 1);
        const bool H_normal_to_face_is_set =
            (idx_along_first_axis_tangent_to_face < node_count_along_first_axis_tangent_to_face - 1) &&
            (idx_along_second_axis_tangent_to_face < node_count_along_second_axis_tangent_to_face - 1);
        if (H_along_first_axis_tangent_to_face_is_set)
            H_along_first_axis_tangent_to_face[node] = H_data_along_first_axis_tangent_to_face[node_idx_in_face];
        if (H_along_second_axis_tangent_to_face_is_set)
            H_along_second_axis_tangent_to_face[node] = H_data_along_second_axis_tangent_to_face[node_idx_in_face];
        if (H_normal_to_face_is_set)
            H_normal_to_face[node] = H_data_normal_to_face[node_idx_in_face];
    }
}
#endif // KERNELS_CUH
