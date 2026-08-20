#pragma once 

#include "Ptr.hpp"
#include "cuda_fp16.h"
#include <cublas_v2.h>
#include <type_traits>

// namespace{
// bool gemm_kernel_sanity_check (
//     const BorrowedDevicePtr<half>& A,
//     bool transpose_A,
//     const BorrowedDevicePtr<half>& B,
//     bool transpose_B,
//     const BorrowedDevicePtr<half>& C
// ) {
    
//     if (A.data == nullptr || B.data == nullptr || C.data == nullptr) {
//         return false;
//     }

//     unsigned int A_rows = transpose_A ? A.width : A.length;
//     unsigned int A_cols = transpose_A ? A.length : A.width;

//     unsigned int B_rows = transpose_B ? B.width : B.length;
//     unsigned int B_cols = transpose_B ? B.length : B.width;

//     if (A_cols != B_rows) {
//         return false;
//     }

//     if (C.length != A_rows || C.width != B_cols) {
//         return false;
//     }

//     return true;
// }
// } // namespace

// constexpr int THREAD_TILE_SIZE = 4;

/*
    This is a simple SIMT version of the GEMM kernel. It's pretty bad, but it is a good starting point
    in getting familiar with CUDA programming!

*/

// C = alpha * op(A) * op(B) + beta * C
// __global__ void gemm_kernel_simt(BorrowedDevicePtr<half> A,
//                                  bool transpose_A,
//                                  BorrowedDevicePtr<half> B,
//                                  bool transpose_B,
//                                  half scalar_AB,
//                                  BorrowedDevicePtr<half> C,
//                                  half scalar_C) {
//     constexpr int TILE_M = BLOCK_Y * THREAD_TILE_SIZE; // 32
//     constexpr int TILE_N = BLOCK_X * THREAD_TILE_SIZE; // 128
//     constexpr int TILE_K = 32;

//     const int tx = threadIdx.x;
//     const int ty = threadIdx.y;

//     // Thread's top-left output coordinate
//     const int row = blockIdx.y * TILE_M + ty * THREAD_TILE_SIZE;
//     const int col = blockIdx.x * TILE_N + tx * THREAD_TILE_SIZE;

//     // 4x4 register tile
//     half acc[THREAD_TILE_SIZE][THREAD_TILE_SIZE] = {half{0}};

//     // Shared memory tiles
//     __shared__ half A_tile[TILE_M][TILE_K];
//     __shared__ half B_tile[TILE_K][TILE_N];

//     // Loop over K dimension
//     for (int k_tile = 0; k_tile < A.width; k_tile += TILE_K) {
//         for (int i = ty; i < TILE_M; i += BLOCK_Y) {
//             for (int k = tx; k < TILE_K; k += BLOCK_X) {
//                 int global_row = blockIdx.y * TILE_M + i;
//                 int global_col = k_tile + k;

//                 if (global_row < A.length && global_col < A.width) {
//                     A_tile[i][k] = transpose_A ? A.data[global_col * A.length + global_row]
//                                                : A.data[global_row * A.width + global_col];
//                 } else {
//                     A_tile[i][k] = half{0};
//                 }
//             }
//         }

//         for (int k = ty; k < TILE_K; k += BLOCK_Y) {
//             for (int j = tx; j < TILE_N; j += BLOCK_X) {
//                 int global_row = k_tile + k;
//                 int global_col = blockIdx.x * TILE_N + j;

//                 if (global_row < B.length && global_col < B.width) {
//                     B_tile[k][j] = transpose_B ? B.data[global_col * B.length + global_row]
//                                                : B.data[global_row * B.width + global_col];
//                 } else {
//                     B_tile[k][j] = half{0};
//                 }
//             }
//         }

//         __syncthreads();

//         for (int k = 0; k < TILE_K; k++) {
//             for (int i = 0; i < THREAD_TILE_SIZE; i++) {
//                 for (int j = 0; j < THREAD_TILE_SIZE; j++) {
//                     acc[i][j] += A_tile[ty * THREAD_TILE_SIZE + i][k] * B_tile[k][tx * THREAD_TILE_SIZE + j];
//                 }
//             }
//         }

//         __syncthreads();
//     }

//     // Write output
//     for (int i = 0; i < THREAD_TILE_SIZE; i++) {
//         for (int j = 0; j < THREAD_TILE_SIZE; j++) {
//             int out_row = row + i;
//             int out_col = col + j;

//             if (out_row < C.length && out_col < C.width) {
//                 C.data[out_row * C.width + out_col] =
//                     scalar_AB * acc[i][j] + scalar_C * C.data[out_row * C.width + out_col];
//             }
//         }
//     }
// }

// This is a template to allow variaous differnet input output of different GEMM kernels 
// and also different accumulations 

namespace GEMM{

template<typename Input_T, typename Output_T>
void GEMM (
    const BorrowedDevicePtr<Input_T>& A,
    bool transpose_A,
    const BorrowedDevicePtr<Input_T>& B,
    bool transpose_B,
    half scalar_AB,
    BorrowedDevicePtr<Output_T>& C,
    half scalar_C
) {

    static_assert(
        std::is_same_v<Input_T, float> ||
        std::is_same_v<Input_T, half>,
        "Input_T must be float or half"
    );

    static_assert(
        std::is_same_v<Output_T, float> ||
        std::is_same_v<Output_T, half>,
        "Output_T must be float or half"
    );


    const cudaDataType_t input_datatype = (std::is_same_v<Input_T, half>) ? CUDA_R_16F : CUDA_R_32F;
    const cudaDataType_t output_datatype = (std::is_same_v<Input_T, half>) ? CUDA_R_16F : CUDA_R_32F;
    const cublasComputeType_t output_compute_datatype = (std::is_same_v<Input_T, half>) ? CUBLAS_COMPUTE_16F : CUBLAS_COMPUTE_32F; 

    const int M = transpose_A ? A.width : A.length;
    const int K = transpose_A ? A.length : A.width;
    const int N = transpose_B ? B.length : B.width;

    cublasHandle_t handle;
    cublasStatus_t status = cublasCreate(&handle);

    //Need to flip this because CUBLAS is column-major where as my code is column major
    cublasOperation_t cublas_op_B = transpose_B ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasOperation_t cublas_op_A = transpose_A ? CUBLAS_OP_T : CUBLAS_OP_N;

    status = cublasGemmEx(
        handle,

        cublas_op_B,
        cublas_op_A,

        N, // rows of C^T
        M, // columns of C^T
        K,

        &scalar_AB,

        B.data,
        input_datatype,
        B.width,

        A.data,
        input_datatype,
        A.width,

        &scalar_C,

        C.data,
        output_datatype,
        C.width,

        output_compute_datatype,
        CUBLAS_GEMM_DEFAULT
    );

    cublasDestroy(handle);
}

} //namespace GEMM 