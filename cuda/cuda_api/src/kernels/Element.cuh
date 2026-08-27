#pragma once 

#include "Ptr.hpp"
#include "Tensor.cuh"
#include "cuda_fp16.h"

namespace Element{

constexpr int BLOCK_SIZE = 1024;
constexpr int COARSE_SIZE = 4;

template<typename Operation, typename T, int Rank, int otherRank>
__global__ void uniform_element_operate(
    Tensor::MutableBorrowedTensor<T, T_DEVICE, Rank> A, 
    Tensor::BorrowedTensor<T, T_DEVICE, otherRank> B, 
    Operation op
){
    const unsigned int global_index = blockDim.x * blockIdx.x + threadIdx.x;

    for (int stride = 0; stride < COARSE_SIZE; stride++) {
        const unsigned int index = global_index + stride * blockDim.x * gridDim.x;

        if (index < A.size) {
            A.mutable_data[index] = op(A.data[index], B.data[index]);
        }
    }
}

template<typename Operation, typename T, int Rank, int otherRank>
void apply_uniform_element_operate(
    Tensor::Tensor<T, T_DEVICE, Rank>& A, 
    const Tensor::Tensor<T, T_DEVICE, otherRank>& B,
    Operation op
){
    static_assert(Rank == otherRank, "Uniform elementwise operands must have the same rank");

    for (int dimension = 0; dimension < Rank; ++dimension) {
        if (A.dim[dimension] != B.dim[dimension]) {
            throw std::invalid_argument("Elementwise tensor dimensions do not match");
        }
    }

    const size_t element_count = A.size;

    if (element_count == 0) {
        return;
    }

    const unsigned int block_needed =
        (element_count + BLOCK_SIZE * COARSE_SIZE - 1) / (BLOCK_SIZE * COARSE_SIZE);

    Tensor::MutableBorrowedTensor<T, T_DEVICE, Rank> borrowed_A{A};
    Tensor::BorrowedTensor<T, T_DEVICE, otherRank> borrowed_B{B};

    uniform_element_operate<<<block_needed, BLOCK_SIZE, 0>>>(borrowed_A, borrowed_B, op);
    cudaDeviceSynchronize();
}

template<typename Operation, typename T, int Rank, int OtherRank>
__global__ void row_element_operate(
    Tensor::MutableBorrowedTensor<T, T_DEVICE, Rank> A,
    Tensor::BorrowedTensor<T, T_DEVICE, OtherRank> B,
    Operation op
) {
    const unsigned int global_index = blockDim.x * blockIdx.x + threadIdx.x;

    for (int stride = 0; stride < COARSE_SIZE; stride++) {
        const unsigned int index = global_index + stride * blockDim.x * gridDim.x;

        if (index < A.size) {
            const size_t b_index = index % B.size;
            A.mutable_data[index] = op(A.data[index], B.data[b_index]);
        }
    }
}

template<typename Operation, typename T, int Rank, int OtherRank>
void apply_row_element_operate(
    Tensor::MutableBorrowedTensor<T, T_DEVICE, Rank> A,
    Tensor::BorrowedTensor<T, T_DEVICE, OtherRank> B,
    Operation op
) {
    static_assert(Rank > OtherRank, "Rank must be larger than OtherRank");

    for (int i = 0; i < OtherRank; ++i) {
        if (A.dim[Rank - OtherRank + i] != B.dim[i]) {
            throw std::invalid_argument("Broadcast dimensions do not match");
        }
    }

    const size_t element_count = A.size;

    if (element_count == 0) {
        return;
    }

    const unsigned int block_needed =
        (element_count + BLOCK_SIZE * COARSE_SIZE - 1) / (BLOCK_SIZE * COARSE_SIZE);

    row_element_operate<<<block_needed, BLOCK_SIZE, 0>>>(A, B, op);
    cudaDeviceSynchronize();
}

template<typename T, int Rank, int OtherRank, typename Operate>
void apply_element_operate(
    Tensor::Tensor<T, T_DEVICE, Rank>& A, 
    const Tensor::Tensor<T, T_DEVICE, OtherRank>& B, 
    Operate op
) {
    if constexpr (Rank == OtherRank) {
        Element::apply_uniform_element_operate(A, B, op);
    } else if constexpr (Rank > OtherRank) {
        Tensor::MutableBorrowedTensor<T, T_DEVICE, Rank> borrowed_A{A};
        Tensor::BorrowedTensor<T, T_DEVICE, OtherRank> borrowed_B{B};
        Element::apply_row_element_operate(borrowed_A, borrowed_B, op);
    } 
}

template<typename T>
struct Add {
    __device__ __forceinline__ T operator()(T a, T b) const {
        return a + b;
    }
};

template<typename T>
struct Mult {
    __device__ __forceinline__ T operator()(T a, T b) const {
        return a * b;
    }
};

} // namespace Element
