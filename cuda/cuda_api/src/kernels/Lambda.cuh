#pragma once

#include "Ptr.hpp"
#include "cuda_fp16.h"
#include "vector"

namespace Lambda {

constexpr int COARSE_SIZE = 4;
constexpr int BLOCK_SIZE = 1024;

template<typename T> struct Scale {
    T scalar;

    __device__ __forceinline__ T operator()(T value) const {
        return scalar * value;
    }
};

struct SquareDistance {
    float mean;

    __device__ __forceinline__ half operator()(half value) const {
        const float difference = __half2float(value) - mean;
        return __float2half(difference * difference);
    }
};

struct Normalize {
    float variance; 
    float mean;
    __device__ __forceinline__ half operator()(half value) const {
        constexpr float epsilon = 1e-5f;
        return __float2half((__half2float(value) - mean) / sqrtf(variance + epsilon));
    }
};

struct Exponentiate {
    float maximum;

    __device__ __forceinline__ half operator()(half value) const {
        return __float2half(expf(__half2float(value) - maximum));
    }
};

struct Divide {
    float denominator;

    __device__ __forceinline__ half operator()(half value) const {
        return __float2half(__half2float(value) / denominator);
    }
};

struct Gelu {
    __device__ __forceinline__ half operator()(half value) const {
        constexpr float coefficient = 0.7978845608f;
        const float x = __half2float(value);
        return __float2half(0.5f * x * (1.0f + tanhf(coefficient * (x + 0.044715f * x * x * x))));
    }
};

template<typename T, typename Func>
__global__ void lambda(T* input, unsigned int length, Func func) {
    const unsigned int global_index = blockDim.x * blockIdx.x + threadIdx.x;

    for (int stride = 0; stride < COARSE_SIZE; stride++) {
        const unsigned int index = global_index + stride * blockDim.x * gridDim.x;

        if (index < length) {
            const T output = func(input[index]);
            input[index] = output;
        }
    }
}

template<typename Input_T, typename Output_T = Input_T, typename FuncGenerator>
void apply_lambda_with_lambda_generator(BorrowedDevicePtr<Input_T>& A, FuncGenerator func) {
    std::vector<cudaStream_t> stream_vec(A.rows);

    const unsigned int blocks_per_row =
        (A.columns + BLOCK_SIZE * COARSE_SIZE - 1) / (BLOCK_SIZE * COARSE_SIZE);

    for (unsigned int row = 0; row < A.rows; ++row) {
        cudaStreamCreate(&stream_vec[row]);

        lambda<<<blocks_per_row, BLOCK_SIZE, 0, stream_vec[row]>>>(
                A.data + row * A.columns,
                A.columns,
                func(row)
            );
    }

    cudaDeviceSynchronize();

    for (auto stream : stream_vec) {
        cudaStreamDestroy(stream);
    }
}

template<typename Input_T, typename Output_T = Input_T, typename Func>
void apply_lambda(BorrowedDevicePtr<Input_T>& A, Func func) {
    const unsigned int element_count = A.rows * A.columns;
    const unsigned int block_needed =
        (element_count + BLOCK_SIZE * COARSE_SIZE - 1) / (BLOCK_SIZE * COARSE_SIZE);

    lambda<<<block_needed, BLOCK_SIZE, 0>>>(A.data, element_count, func);

    cudaDeviceSynchronize();
}

template<typename T> void scale(BorrowedDevicePtr<T>& A, T scaler) {
    apply_lambda(A, Scale<T>{scaler});
}

} // namespace Lambda
