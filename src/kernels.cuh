#ifndef KERNELS_CUH
#define KERNELS_CUH
#include <cuda_runtime.h>

// Node (i, j, k) has the index i + j * node_count_x + k * nodes_per_z_layer in every field array.
// *_pml_memory: the CPML memory variables psi, one value per node of the two layers of an axis
// (low layer first); memory_decay and derivative_weight: the CPML coefficients b and c, one value
// per node along the axis of the layers.

template <typename T>
__global__ void update_magnetic_field_kernel(
    T *__restrict__ Hx, T *__restrict__ Hy, T *__restrict__ Hz,
    const T *__restrict__ Ex, const T *__restrict__ Ey, const T *__restrict__ Ez,
    const T H_curl_E_coefficient,
    const size_t node_count_x, const size_t node_count_y, const size_t node_count_z,
    const size_t nodes_per_z_layer)
{
    const size_t node = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t k = node / nodes_per_z_layer;
    const size_t j = (node - k * nodes_per_z_layer) / node_count_x;
    const size_t i = node - k * nodes_per_z_layer - j * node_count_x;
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
    const size_t k = node / nodes_per_z_layer;
    const size_t j = (node - k * nodes_per_z_layer) / node_count_x;
    const size_t i = node - k * nodes_per_z_layer - j * node_count_x;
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
            const size_t node = i + j * node_count_x + k * node_count_x * node_count_y;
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
    const size_t node = in_low_layer    ? index_in_layers + j * node_count_x + k * nodes_per_z_layer
                        : in_high_layer ? node_count_x - 2 * pml_layer_count + index_in_layers + j * node_count_x + k * nodes_per_z_layer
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
    const size_t node = in_low_layer    ? i + index_in_layers * node_count_x + k * nodes_per_z_layer
                        : in_high_layer ? i + (index_in_layers + node_count_y - 2 * pml_layer_count) * node_count_x + k * nodes_per_z_layer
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
    const size_t node = in_low_layer    ? i + j * node_count_x + index_in_layers * nodes_per_z_layer
                        : in_high_layer ? i + j * node_count_x + (index_in_layers + node_count_z - 2 * pml_layer_count) * nodes_per_z_layer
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
    const bool in_low_layer = low_layer_enabled && (k < node_count_z - 1) && (k >= 1) && (index_in_layers > 0) && (index_in_layers < pml_layer_count) && (j > 0) && (j < node_count_y - 1);
    const bool in_high_layer = high_layer_enabled && (k < node_count_z - 1) && (k >= 1) && (index_in_layers < 2 * pml_layer_count) && (index_in_layers >= pml_layer_count) && (j < node_count_y - 1) && (j > 0);
    const size_t node = in_low_layer    ? index_in_layers + j * node_count_x + k * nodes_per_z_layer
                        : in_high_layer ? index_in_layers + node_count_x - 2 * pml_layer_count + j * node_count_x + k * nodes_per_z_layer
                                        : 1;
    if (in_low_layer || in_high_layer)
    {
        Ey_pml_memory[memory_index] = memory_decay[index_in_layers] * Ey_pml_memory[memory_index] + derivative_weight[index_in_layers] * (Hz[node] - Hz[node - 1]) / cell_size;
        Ey[node] = Ey[node] - Ey_curl_H_coefficient[node] * Ey_pml_memory[memory_index] * cell_size;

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
    const size_t nodes_per_z_layer, const size_t first_Ex_edge_with_pml_memory,
    const bool low_layer_enabled, const bool high_layer_enabled)
{
    const size_t memory_index = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t memory_per_z_layer = node_count_x * 2 * pml_layer_count;
    const size_t k = memory_index / memory_per_z_layer;
    const size_t index_in_layers = (memory_index - k * memory_per_z_layer) / node_count_x;
    const size_t i = memory_index - k * memory_per_z_layer - index_in_layers * node_count_x;
    const bool in_low_layer = low_layer_enabled && (k < node_count_z - 1) && (k >= 1) && (i < node_count_x - 1) && (index_in_layers > 0) && (index_in_layers < pml_layer_count);
    const bool in_high_layer = high_layer_enabled && (k < node_count_z - 1) && (k >= 1) && (i < node_count_x - 1) && (index_in_layers >= pml_layer_count) && (index_in_layers < 2 * pml_layer_count);
    const size_t node = in_low_layer    ? i + index_in_layers * node_count_x + k * nodes_per_z_layer
                        : in_high_layer ? i + (index_in_layers + node_count_y - 2 * pml_layer_count) * node_count_x + k * nodes_per_z_layer
                                        : node_count_x;
    if ((in_low_layer || in_high_layer) && (i >= first_Ex_edge_with_pml_memory))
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
    const size_t nodes_per_z_layer, const size_t first_Ex_edge_with_pml_memory,
    const bool low_layer_enabled, const bool high_layer_enabled)
{
    const size_t memory_index = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t index_in_layers = memory_index / nodes_per_z_layer;
    const size_t j = (memory_index - index_in_layers * nodes_per_z_layer) / node_count_x;
    const size_t i = memory_index - index_in_layers * nodes_per_z_layer - j * node_count_x;
    const bool in_low_layer = low_layer_enabled && (index_in_layers < pml_layer_count) && (index_in_layers >= 1) && (i < node_count_x - 1) && (j < node_count_y - 1) && (j > 0);
    const bool in_high_layer = high_layer_enabled && (index_in_layers < 2 * pml_layer_count) && (index_in_layers >= pml_layer_count) && (i < node_count_x - 1) && (j < node_count_y - 1) && (j > 0);
    const size_t node = in_low_layer    ? i + j * node_count_x + index_in_layers * nodes_per_z_layer
                        : in_high_layer ? i + j * node_count_x + (index_in_layers + node_count_z - 2 * pml_layer_count) * nodes_per_z_layer
                                        : nodes_per_z_layer;
    if ((in_low_layer || in_high_layer) && (i >= first_Ex_edge_with_pml_memory))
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

// Writes the data of a perfect magnetic conductor face into the slab of the two tangential H components
// at index slab_index along face_axis (0, 1, 2 for x, y, z). The slab is a plane of nodes with the two
// other axes first_plane_axis < second_plane_axis; first_data and second_data hold one value per node of
// the plane, first_plane_axis fastest. The first component is the H component along first_plane_axis, the
// second the one along second_plane_axis. A component is written only where the update of H changes it:
// its node layers on the two outer faces of its own axis keep H = 0 (normal to a PEC face).
template <typename T>
__global__ void set_tangential_magnetic_field_kernel(
    T *__restrict__ first_H, T *__restrict__ second_H,
    const T *__restrict__ first_data, const T *__restrict__ second_data,
    const size_t face_axis, const size_t slab_index,
    const size_t node_count_x, const size_t node_count_y, const size_t node_count_z,
    const size_t nodes_per_z_layer)
{
    const size_t node_counts[3] = {node_count_x, node_count_y, node_count_z};
    const size_t first_plane_axis = face_axis == 0 ? 1 : 0;
    const size_t second_plane_axis = face_axis == 2 ? 1 : 2;
    const size_t first_count = node_counts[first_plane_axis];
    const size_t second_count = node_counts[second_plane_axis];
    const size_t plane_index = blockIdx.x * blockDim.x + threadIdx.x;

    if (plane_index < first_count * second_count)
    {
        const size_t first_position = plane_index % first_count;
        const size_t second_position = plane_index / first_count;
        size_t indices[3];
        indices[face_axis] = slab_index;
        indices[first_plane_axis] = first_position;
        indices[second_plane_axis] = second_position;
        const size_t node = indices[0] + indices[1] * node_count_x + indices[2] * nodes_per_z_layer;

        const bool first_is_updated = (first_position >= 1) && (first_position < first_count - 1) && (second_position < second_count - 1);
        const bool second_is_updated = (second_position >= 1) && (second_position < second_count - 1) && (first_position < first_count - 1);
        if (first_is_updated)
            first_H[node] = first_data[plane_index];
        if (second_is_updated)
            second_H[node] = second_data[plane_index];
    }
}
#endif // KERNELS_CUH
