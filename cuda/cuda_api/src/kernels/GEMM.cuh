#pragma once 

#include "Tensor.cuh"
#include "cuda_fp16.h"
#include <cublasLt.h>
#include <cublas_v2.h>
#include <type_traits>

namespace GEMM{

template<typename Input_T, typename Output_T>
cublasStatus_t GEMM (
    const Tensor::Tensor<Input_T, T_DEVICE, 2>& A,
    bool transpose_A,
    const Tensor::Tensor<Input_T, T_DEVICE, 2>& B,
    bool transpose_B,
    float scalar_AB,
    Tensor::Tensor<Output_T, T_DEVICE, 2>& C,
    float scalar_C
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


    const cudaDataType_t input_datatype = std::is_same_v<Input_T, half> ? CUDA_R_16F : CUDA_R_32F;
    const cudaDataType_t output_datatype = std::is_same_v<Output_T, half> ? CUDA_R_16F : CUDA_R_32F;

    // Tensor dimensions are stored as {rows, columns} for rank-2 tensors.
    const int A_rows = A.dim[0];
    const int A_columns = A.dim[1];
    const int B_rows = B.dim[0];
    const int B_columns = B.dim[1];

    const int output_rows = transpose_A ? A_columns : A_rows;
    const int inner_dimension = transpose_A ? A_rows : A_columns;
    const int B_operation_rows = transpose_B ? B_columns : B_rows;
    const int output_columns = transpose_B ? B_rows : B_columns;

    if (A.data == nullptr || B.data == nullptr || C.data == nullptr ||
        inner_dimension != B_operation_rows ||
        C.dim[0] != output_rows ||
        C.dim[1] != output_columns) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }

    cublasHandle_t handle;
    cublasStatus_t status = cublasCreate(&handle);

    if (status != CUBLAS_STATUS_SUCCESS) {
        return status;
    }

    // Reverse A and B because cuBLAS is column-major while Tensor is row-major.
    cublasOperation_t cublas_op_B = transpose_B ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasOperation_t cublas_op_A = transpose_A ? CUBLAS_OP_T : CUBLAS_OP_N;

    status = cublasGemmEx(
        handle,

        cublas_op_B,
        cublas_op_A,

        output_columns, // rows of C^T
        output_rows,    // columns of C^T
        inner_dimension,

        &scalar_AB,

        B.data,
        input_datatype,
        B_columns,

        A.data,
        input_datatype,
        A_columns,

        &scalar_C,

        C.data,
        output_datatype,
        C.dim[1],

        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT
    );

    const cublasStatus_t destroy_status = cublasDestroy(handle);
    return status == CUBLAS_STATUS_SUCCESS ? destroy_status : status;
}

template<typename Input_T, typename Output_T>
cublasStatus_t GEMMWithRowwiseEpilogue(
    const Tensor::Tensor<Input_T, T_DEVICE, 2>& A,
    bool transpose_A,
    const Tensor::Tensor<Input_T, T_DEVICE, 2>& B,
    bool transpose_B,
    float scalar_AB,
    Tensor::Tensor<Output_T, T_DEVICE, 2>& C,
    float scalar_C,
    const Tensor::Tensor<Output_T, T_DEVICE, 1>& bias,
    cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_BIAS
) {
    static_assert(
        std::is_same_v<Input_T, float> || std::is_same_v<Input_T, half>,
        "Input_T must be float or half"
    );
    static_assert(
        std::is_same_v<Output_T, float> || std::is_same_v<Output_T, half>,
        "Output_T must be float or half"
    );

    const int A_rows = A.dim[0];
    const int A_columns = A.dim[1];
    const int B_rows = B.dim[0];
    const int B_columns = B.dim[1];

    const int output_rows = transpose_A ? A_columns : A_rows;
    const int inner_dimension = transpose_A ? A_rows : A_columns;
    const int B_operation_rows = transpose_B ? B_columns : B_rows;
    const int output_columns = transpose_B ? B_rows : B_columns;

    if (A.data == nullptr || B.data == nullptr || C.data == nullptr || bias.data == nullptr ||
        inner_dimension != B_operation_rows ||
        C.dim[0] != output_rows ||
        C.dim[1] != output_columns ||
        bias.dim[0] != output_columns) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }

    const cudaDataType_t input_datatype =
        std::is_same_v<Input_T, half> ? CUDA_R_16F : CUDA_R_32F;
    const cudaDataType_t output_datatype =
        std::is_same_v<Output_T, half> ? CUDA_R_16F : CUDA_R_32F;

    cublasLtHandle_t handle = nullptr;
    cublasLtMatmulDesc_t operation = nullptr;
    cublasLtMatrixLayout_t B_layout = nullptr;
    cublasLtMatrixLayout_t A_layout = nullptr;
    cublasLtMatrixLayout_t C_layout = nullptr;

    cublasStatus_t status = cublasLtCreate(&handle);

    if (status == CUBLAS_STATUS_SUCCESS) {
        status = cublasLtMatmulDescCreate(&operation, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    }

    // Row-major C[output_rows, output_columns] is presented as
    // column-major C^T[output_columns, output_rows].
    const cublasOperation_t operation_B = transpose_B ? CUBLAS_OP_T : CUBLAS_OP_N;
    const cublasOperation_t operation_A = transpose_A ? CUBLAS_OP_T : CUBLAS_OP_N;

    if (status == CUBLAS_STATUS_SUCCESS) {
        status = cublasLtMatmulDescSetAttribute(
            operation,
            CUBLASLT_MATMUL_DESC_TRANSA,
            &operation_B,
            sizeof(operation_B)
        );
    }
    if (status == CUBLAS_STATUS_SUCCESS) {
        status = cublasLtMatmulDescSetAttribute(
            operation,
            CUBLASLT_MATMUL_DESC_TRANSB,
            &operation_A,
            sizeof(operation_A)
        );
    }
    if (status == CUBLAS_STATUS_SUCCESS) {
        status = cublasLtMatmulDescSetAttribute(
            operation,
            CUBLASLT_MATMUL_DESC_EPILOGUE,
            &epilogue,
            sizeof(epilogue)
        );
    }

    const void* bias_pointer = bias.data;
    if (status == CUBLAS_STATUS_SUCCESS) {
        status = cublasLtMatmulDescSetAttribute(
            operation,
            CUBLASLT_MATMUL_DESC_BIAS_POINTER,
            &bias_pointer,
            sizeof(bias_pointer)
        );
    }

    // B and A are reversed because their row-major storage represents B^T and A^T.
    if (status == CUBLAS_STATUS_SUCCESS) {
        status = cublasLtMatrixLayoutCreate(
            &B_layout,
            input_datatype,
            B_columns,
            B_rows,
            B_columns
        );
    }
    if (status == CUBLAS_STATUS_SUCCESS) {
        status = cublasLtMatrixLayoutCreate(
            &A_layout,
            input_datatype,
            A_columns,
            A_rows,
            A_columns
        );
    }
    if (status == CUBLAS_STATUS_SUCCESS) {
        status = cublasLtMatrixLayoutCreate(
            &C_layout,
            output_datatype,
            output_columns,
            output_rows,
            output_columns
        );
    }
    if (status == CUBLAS_STATUS_SUCCESS) {
        status = cublasLtMatmul(
            handle,
            operation,
            &scalar_AB,
            B.data,
            B_layout,
            A.data,
            A_layout,
            &scalar_C,
            C.data,
            C_layout,
            C.data,
            C_layout,
            nullptr,
            nullptr,
            0,
            nullptr
        );
    }

    // Cleanup

    if (C_layout != nullptr) {
        cublasLtMatrixLayoutDestroy(C_layout);
    }
    if (A_layout != nullptr) {
        cublasLtMatrixLayoutDestroy(A_layout);
    }
    if (B_layout != nullptr) {
        cublasLtMatrixLayoutDestroy(B_layout);
    }
    if (operation != nullptr) {
        cublasLtMatmulDescDestroy(operation);
    }
    if (handle != nullptr) {
        cublasLtDestroy(handle);
    }

    return status;
}

} //namespace GEMM
