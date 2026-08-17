#include "matrix.cuh"
#include <__clang_cuda_builtin_vars.h>
#include <cstdint>
#include <cublas_v2.h>
#include <ranges>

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

    unsigned int A_rows = transpose_A ? A.width : A.length; 
    unsigned int A_cols = transpose_A ? A.length : A.width; 

    unsigned int B_rows = transpose_B ? B.width : B.length; 
    unsigned int B_cols = transpose_B ? B.length : B.width; 

    if (A_cols != B_rows) {
        return false; 
    }

    if (C.length != A_rows || C.width != B_cols) {
        return false; 
    }

    return true; 
}


constexpr int BLOCK_X = 32;
constexpr int BLOCK_Y = 8;

constexpr int THREAD_TILE_SIZE = 4;

/*
    This is a simple SIMT version of the GEMM kernel. It's pretty bad, but it is a good starting point 
    in getting familiar with CUDA programming! 

*/

// C = alpha * op(A) * op(B) + beta * C
__global__ void gemm_kernel_simt(
    BorrowedDevicePtr<half> A,
    bool transpose_A,
    BorrowedDevicePtr<half> B,
    bool transpose_B,
    half scalar_AB,
    BorrowedDevicePtr<half> C,
    half scalar_C
)
{
    constexpr int TILE_M = BLOCK_Y * THREAD_TILE_SIZE; // 32
    constexpr int TILE_N = BLOCK_X * THREAD_TILE_SIZE; // 128
    constexpr int TILE_K = 32;
    
    
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;

    // Thread's top-left output coordinate
    const int row = blockIdx.y * TILE_M + ty * THREAD_TILE_SIZE;
    const int col = blockIdx.x * TILE_N + tx * THREAD_TILE_SIZE;


    // 4x4 register tile
    half acc[THREAD_TILE_SIZE][THREAD_TILE_SIZE] = {half{0}};


    // Shared memory tiles
    __shared__ half A_tile[TILE_M][TILE_K];
    __shared__ half B_tile[TILE_K][TILE_N];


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
                    A_tile[i][k] = half{0};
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
                    B_tile[k][j] = half{0};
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

void gemm(
    const Matrix_device_ptr& A,
    bool transpose_A,
    const Matrix_device_ptr& B,
    bool transpose_B,
    half scalar_AB,
    Matrix_device_ptr& C,
    half scalar_C
) {
    if (!gemm_kernel_sanity_check(
            A,
            transpose_A,
            B,
            transpose_B,
            C)) {
        throw GemmError(GemmError::InvalidDimensions);
    }

    const int M = transpose_A ? A.width  : A.length;
    const int K = transpose_A ? A.length : A.width;
    const int N = transpose_B ? B.length : B.width;

    cublasHandle_t handle;

    cublasStatus_t status = cublasCreate(&handle);

    if (status != CUBLAS_STATUS_SUCCESS) {
        throw GemmError(GemmError::CublasCreateFailed);
    }

    /*
        cuBLAS uses column-major matrices.

        Our matrices are row-major, so:

            C = op(A) * op(B)

        is evaluated by cuBLAS as:

            C^T = op(B)^T * op(A)^T

        Therefore A/B are swapped in the cuBLAS call.
    */

    cublasOperation_t op_A = transpose_A ? CUBLAS_OP_T : CUBLAS_OP_N;

    cublasOperation_t op_B = transpose_B ? CUBLAS_OP_T : CUBLAS_OP_N;

    /*
        Because of row-major -> column-major reinterpretation,
        the transpose operations are reversed when the operands
        are swapped.
    */

    cublasOperation_t cublas_op_B = transpose_B ? CUBLAS_OP_T : CUBLAS_OP_N;

    cublasOperation_t cublas_op_A = transpose_A ? CUBLAS_OP_T : CUBLAS_OP_N;

    status = cublasGemmEx(
        handle,

        cublas_op_B,
        cublas_op_A,

        N,      // rows of C^T
        M,      // columns of C^T
        K,

        &scalar_AB,

        B.data,
        CUDA_R_16F,
        B.width,

        A.data,
        CUDA_R_16F,
        A.width,

        &scalar_C,

        C.data,
        CUDA_R_16F,
        C.width,

        CUBLAS_COMPUTE_16F,
        CUBLAS_GEMM_DEFAULT
    );

    cublasDestroy(handle);

    if (status != CUBLAS_STATUS_SUCCESS) {
        throw GemmError(GemmError::CublasGemmFailed);
    }
}

__device__ unsigned int  grid_thread_id(){
    const unsigned int true_x = blockIdx.x * blockDim.x; 
    const unsigned int true_y = blockIdx.y * blockDim.y;
    
    return true_x + gridDim.x * true_y;  
}

__device__ unsigned int block_thread_id(){ 
    return threadIdx.x + blockDim.x * threadIdx.y;
}

//TODO Benchmark it 
//! You probably want a 8 by 32 block size instead for better coalescing 

#define INDEX(row, col, width) ((row) * (width) + (col))

__global__ void transpose_simt(
    BorrowedDevicePtr<half> A, 
    BorrowedDevicePtr<half> A_out 
) { 
    constexpr int COLLECT_AT_ONCE = 4;  
    __shared__ half t_store[BLOCK_X * COLLECT_AT_ONCE][BLOCK_Y + 1]; // flipped because it is transposed and +1 is to avoid bank conflicts 

    const unsigned int warp_starter_index_x = blockIdx.x * BLOCK_X * COLLECT_AT_ONCE;  
    const unsigned int real_index_y = (threadIdx.y + blockDim.y * blockIdx.y);

    for (int i = 0; i < COLLECT_AT_ONCE; ++i){ 
        const unsigned int x = warp_starter_index_x  + threadIdx.x + i * BLOCK_X; 
        const unsigned int y = real_index_y; 

        half value = 0; 

        if (x < A.width && y < A.length){
            value = A.data[INDEX(y, x, A.width)]; 
        }

        t_store[threadIdx.x + i * BLOCK_X][threadIdx.y] = value;
    }

    __syncthreads(); 

    const unsigned int start = BLOCK_X * COLLECT_AT_ONCE * threadIdx.y;
    const unsigned int block_real_transposed_y = blockDim.x * COLLECT_AT_ONCE * blockIdx.x; 
    const unsigned int block_real_transposed_x = blockDim.y * blockIdx.y; 

    for (int i = 0; i < COLLECT_AT_ONCE; ++i){ 
        const unsigned int index = start + BLOCK_X * i + threadIdx.x; 

        const unsigned int x = index % BLOCK_Y; 
        const unsigned int y = index / BLOCK_Y; 
        
        const unsigned int output_y = block_real_transposed_y + y; 
        const unsigned int output_x = block_real_transposed_x + x; 

        if (output_x < A.length && output_y < A.width){
            A_out.data[INDEX(output_y, output_x, A.length)] = t_store[y][x];
        }
    }
}
