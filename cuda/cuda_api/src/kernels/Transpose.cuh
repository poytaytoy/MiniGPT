#pragma once 

#include "Ptr.hpp"

namespace Transpose{ 

namespace{
inline std::size_t INDEX(
    std::size_t row,
    std::size_t col,
    std::size_t width
) noexcept {
    return row * width + col;
}
} // namespace 

constexpr int BLOCK_X = 8; 
constexpr int BLOCK_Y = 32; 
constexpr int COARSE_GRID_SIZE = 4;  

template<typename T> 
__global__ void transpose_simt(BorrowedDevicePtr<T> A, BorrowedDevicePtr<T> A_out) {
    constexpr int CORASE_GRID_SIZE = 4;
        
    __shared__ T t_store[BLOCK_X * CORASE_GRID_SIZE][BLOCK_Y + 1]; // flipped because it is transposed and +1 is to avoid bank conflicts

    const unsigned int warp_starter_index_x = blockIdx.x * BLOCK_X * CORASE_GRID_SIZE;
    const unsigned int real_index_y = (threadIdx.y + blockDim.y * blockIdx.y);

    for (int i = 0; i < CORASE_GRID_SIZE; ++i) {
        const unsigned int x = warp_starter_index_x + threadIdx.x + i * BLOCK_X;
        const unsigned int y = real_index_y;

        T value = 0;

        if (x < A.width && y < A.length) {
            value = A.data[INDEX(y, x, A.width)];
        }

        t_store[threadIdx.x + i * BLOCK_X][threadIdx.y] = value;
    }

    __syncthreads();

    const unsigned int start = BLOCK_X * CORASE_GRID_SIZE * threadIdx.y;
    const unsigned int block_real_transposed_y = blockDim.x * CORASE_GRID_SIZE * blockIdx.x;
    const unsigned int block_real_transposed_x = blockDim.y * blockIdx.y;

    for (int i = 0; i < CORASE_GRID_SIZE; ++i) {
        const unsigned int index = start + BLOCK_X * i + threadIdx.x;

        const unsigned int x = index % BLOCK_Y;
        const unsigned int y = index / BLOCK_Y;

        const unsigned int output_y = block_real_transposed_y + y;
        const unsigned int output_x = block_real_transposed_x + x;

        if (output_x < A.length && output_y < A.width) {
            A_out.data[INDEX(output_y, output_x, A.length)] = t_store[y][x];
        }
    }
}

} // namespace Transpose 