#pragma once 

#include "Ptr.hpp"

namespace Transpose{ 

namespace{
inline std::size_t row_major_index(
    std::size_t row,
    std::size_t column,
    std::size_t column_count
) noexcept {
    return row * column_count + column;
}
} // namespace 

constexpr int BLOCK_X = 8; 
constexpr int BLOCK_Y = 32; 
constexpr int COARSE_GRID_SIZE = 4;  

template<typename T> 
__global__ void transpose_simt(BorrowedDevicePtr<T> A, BorrowedDevicePtr<T> A_out) {
    __shared__ T t_store[BLOCK_X * COARSE_GRID_SIZE][BLOCK_Y + 1]; // flipped because it is transposed and +1 is to avoid bank conflicts

    const unsigned int input_column_start = blockIdx.x * BLOCK_X * COARSE_GRID_SIZE;
    const unsigned int input_row = threadIdx.y + blockDim.y * blockIdx.y;

    for (int i = 0; i < COARSE_GRID_SIZE; ++i) {
        const unsigned int input_column = input_column_start + threadIdx.x + i * BLOCK_X;

        T value = 0;

        if (input_row < A.rows && input_column < A.columns) {
            value = A.data[row_major_index(input_row, input_column, A.columns)];
        }

        t_store[threadIdx.x + i * BLOCK_X][threadIdx.y] = value;
    }

    __syncthreads();

    const unsigned int start = BLOCK_X * COARSE_GRID_SIZE * threadIdx.y;
    const unsigned int output_row_start = blockDim.x * COARSE_GRID_SIZE * blockIdx.x;
    const unsigned int output_column_start = blockDim.y * blockIdx.y;

    for (int i = 0; i < COARSE_GRID_SIZE; ++i) {
        const unsigned int index = start + BLOCK_X * i + threadIdx.x;

        const unsigned int local_column = index % BLOCK_Y;
        const unsigned int local_row = index / BLOCK_Y;

        const unsigned int output_row = output_row_start + local_row;
        const unsigned int output_column = output_column_start + local_column;

        if (output_row < A.columns && output_column < A.rows) {
            A_out.data[row_major_index(output_row, output_column, A.rows)] =
                t_store[local_row][local_column];
        }
    }
}

} // namespace Transpose
