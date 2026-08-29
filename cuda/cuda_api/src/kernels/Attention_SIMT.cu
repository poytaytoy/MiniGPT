#include "Tensor.cuh"
#include <cuda_fp16.h>
#include <cmath>
#include <mma.h>

namespace{
    using TensorDevice2D = Tensor::Tensor<half, Tensor::Device, 2>; 
    using B_TensorDevice2D = Tensor::BorrowedTensor<half, Tensor::Device, 2>;
    using M_TensorDevice2D = Tensor::MutableBorrowedTensor<half, Tensor::Device, 2>;
}

constexpr int M = 1200; 
constexpr int d = 1256; 
constexpr int B_c = (M + 4 * d - 1) / 4 * d;
constexpr int B_r = std::min(B_c, d); 
constexpr int COARSE_SIZE = 4; 

template<int tile_rows, int tile_columns, bool casual, bool dropout>
__global__ void flash_attention(
    B_TensorDevice2D Q,
    B_TensorDevice2D K,
    B_TensorDevice2D V, 
    M_TensorDevice2D O,
    int N,
    uint64_t seed = 0u
){  
    const int T_c = (N + B_c - 1) / B_c;
    const int T_r = (N + B_r - 1) / B_r;

    __shared__ half K_j[B_c][d]; // flipped because it is transposed and +1 is to avoid bank conflicts
    __shared__ half V_j[B_c][d]; 

    //loading K_j and V_j 
    int start_index = blockId.x * B_c * d;
    int end_index = start_index + B_c * d;  

    for (int i = 0; i < COARSE_SIZE; i++){

        int coarse_shift = i * blockDim.x; 

        K_j[threadId.x + coarse_shift] = K.data[start_index + threadId.x + coarse_shift]; 
        V_j[threadId.x + coarse_shift] = V.data[start_index + threadId.x + coarse_shift]; 
    }
    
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