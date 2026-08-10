#include "matrix.cuh"
#include <cublas_v2.h>

bool gemm_kernel_sanity_check(
    const Matrix_device_ptr& A,
    bool transpose_A, 
    const Matrix_device_ptr& B, 
    bool transpose_B,  
    const Matrix_device_ptr& C
) {
    if (A.data == nullptr || B.data == nullptr || C.data == nullptr) {
        return false; 
    }

    uint64_t A_rows = transpose_A ? A.width : A.length; 
    uint64_t A_cols = transpose_A ? A.length : A.width; 

    uint64_t B_rows = transpose_B ? B.width : B.length; 
    uint64_t B_cols = transpose_B ? B.length : B.width; 

    if (A_cols != B_rows) {
        return false; 
    }

    if (C.length != A_rows || C.width != B_cols) {
        return false; 
    }

    return true; 
}


/*
    This is a simple SIMT version of the GEMM kernel. It's pretty bad, but it is a good starting point 
    in getting familiar with CUDA programming! 

*/

// C = alpha * op(A) * op(B) + beta * C
__global__ void gemm_kernel_simt(
    const Matrix_device_ptr& A,
    bool transpose_A,
    const Matrix_device_ptr& B,
    bool transpose_B,
    float scalar_AB,
    Matrix_device_ptr& C,
    float scalar_C
)
{
    constexpr int BLOCK_X = 32;
    constexpr int BLOCK_Y = 8;

    constexpr int THREAD_TILE_SIZE = 4;

    constexpr int TILE_M = BLOCK_Y * THREAD_TILE_SIZE; // 32
    constexpr int TILE_N = BLOCK_X * THREAD_TILE_SIZE; // 128
    constexpr int TILE_K = 32;
    
    
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;

    // Thread's top-left output coordinate
    const int row = blockIdx.y * TILE_M + ty * THREAD_TILE_SIZE;
    const int col = blockIdx.x * TILE_N + tx * THREAD_TILE_SIZE;


    // 4x4 register tile
    float acc[THREAD_TILE_SIZE][THREAD_TILE_SIZE] = {0.0f};


    // Shared memory tiles
    __shared__ float A_tile[TILE_M][TILE_K];
    __shared__ float B_tile[TILE_K][TILE_N];


    // Loop over K dimension
    for (int k_tile = 0; k_tile < A.width; k_tile += TILE_K)
    {
        for (int i = ty; i < TILE_M; i += BLOCK_Y)
        {
            for (int k = tx; k < TILE_K; k += BLOCK_X)
            {
                int global_row = blockIdx.y * TILE_M + i;
                int global_col = k_tile + k;

                if (global_row < A.length &&
                    global_col < A.width)
                {
                    A_tile[i][k] =
                        transpose_A
                        ? A.data[global_col * A.length + global_row]
                        : A.data[global_row * A.width + global_col];
                }
                else
                {
                    A_tile[i][k] = 0.0f;
                }
            }
        }

        for (int k = ty; k < TILE_K; k += BLOCK_Y)
        {
            for (int j = tx; j < TILE_N; j += BLOCK_X)
            {
                int global_row = k_tile + k;
                int global_col = blockIdx.x * TILE_N + j;

                if (global_row < B.length &&
                    global_col < B.width)
                {
                    B_tile[k][j] =
                        transpose_B
                        ? B.data[global_col * B.length + global_row]
                        : B.data[global_row * B.width + global_col];
                }
                else
                {
                    B_tile[k][j] = 0.0f;
                }
            }
        }

        __syncthreads();

        for (int k = 0; k < TILE_K; k++)
        {
            for (int i = 0; i < THREAD_TILE_SIZE; i++)
            {
                for (int j = 0; j < THREAD_TILE_SIZE; j++)
                {
                    acc[i][j] +=
                        A_tile[ty * THREAD_TILE_SIZE + i][k] *
                        B_tile[k][tx * THREAD_TILE_SIZE + j];
                }
            }
        }

        __syncthreads();
    }

    // Write output
    for (int i = 0; i < THREAD_TILE_SIZE; i++)
    {
        for (int j = 0; j < THREAD_TILE_SIZE; j++)
        {
            int out_row = row + i;
            int out_col = col + j;

            if (out_row < C.length &&
                out_col < C.width)
            {
                C.data[out_row * C.width + out_col] =
                    scalar_AB * acc[i][j] + scalar_C * C.data[out_row * C.width + out_col];
            }
        }
    }
}

__global__ void gemm_kernel_mma(
    const Matrix_device_ptr& A,
    bool transpose_A,
    const Matrix_device_ptr& B,
    bool transpose_B,
    float scalar_AB,
    Matrix_device_ptr& C,
    float scalar_C
) {


}