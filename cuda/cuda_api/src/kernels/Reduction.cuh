#pragma once

#include "Ptr.hpp"
#include "cuda_fp16.h"
#include "vector"

namespace Reduction {

struct Sum {
    __device__ __forceinline__ float operator()(float old_value, float new_value) const {
        return old_value + new_value;
    }
};

struct AtomicSum {
    __device__ __forceinline__ void operator()(float* output, float value) const {
        atomicAdd(output, value);
    }
};

struct Maximum {
    __device__ __forceinline__ float operator()(float old_value, float new_value) const {
        return fmaxf(old_value, new_value);
    }
};

namespace{
    // Source: https://stackoverflow.com/a/72461459
    // Posted by timothygiraffe
    // Retrieved 2026-08-16, License: CC BY-SA 4.0
    __device__ __forceinline__ float atomicMaxFloat(float* addr, float value) {
        float old;
        old = !signbit(value) ? __int_as_float(atomicMax((int*)addr, __float_as_int(value)))
                            : __uint_as_float(atomicMin((unsigned int*)addr, __float_as_uint(value)));

        return old;
    }
}

struct AtomicMaximum {
    __device__ __forceinline__ void operator()(float* output, float value) const {
        atomicMaxFloat(output, value);
    }
};

constexpr int COARSE_SIZE = 4;
constexpr int BLOCK_SIZE = 1024; 

template<typename Reduction, typename AtomicReduction, typename Input_T, typename Output_T>
__global__ void reduction(
    Input_T* input, unsigned int length, Output_T identity, Reduction op, AtomicReduction atomic_op, Output_T* output) {
    const unsigned int global_index = blockDim.x * blockIdx.x + threadIdx.x;
    const unsigned int t = threadIdx.x;

    __shared__ Output_T local_store[BLOCK_SIZE];

    Output_T store = identity;

    for (int i = 0; i < COARSE_SIZE; i++) {
        const unsigned int index = global_index + blockDim.x * gridDim.x * i;

        if (index < length) {
            store = op(store, input[index]);
        }
    }

    local_store[t] = store;

    __syncthreads();

    for (unsigned int stride = blockDim.x / 2; stride >= 1; stride /= 2) {
        if (t < stride) {
            local_store[t] = op(local_store[t], local_store[t + stride]);
        }

        __syncthreads();
    }

    if (t == 0) {
        atomic_op(output, local_store[0]);
    }
}


//Do take note that you should only allocate enough blocks to not have a block acessing out of bounds memory 
template<typename Reduction, typename AtomicReduction, typename Input_T, typename Output_T>
__global__ void reduction_batched(
    Input_T* input,
    unsigned int column_count,
    Output_T identity,
    Reduction op,
    AtomicReduction atomic_op,
    Output_T* output
) {
    const unsigned int t = threadIdx.x;
    
    constexpr unsigned int processing_per_block = BLOCK_SIZE * COARSE_SIZE; 
    const unsigned int blocks_per_row = (column_count + processing_per_block - 1) / processing_per_block;
    
    const unsigned int row = blockIdx.x / blocks_per_row;
    const unsigned int block_in_row = blockIdx.x % blocks_per_row;

    __shared__ Output_T local_store[BLOCK_SIZE];

    Output_T store = identity;
    const unsigned int row_index = block_in_row * processing_per_block + threadIdx.x;

    for (int i = 0; i < COARSE_SIZE; i++) { 
         
        const unsigned coarse_row_index = row_index + i * BLOCK_SIZE; 

        if (coarse_row_index < column_count) {
            store = op(store, input[row * column_count + coarse_row_index]);
        }
    }

    local_store[t] = store;

    __syncthreads();

    for (unsigned int stride = blockDim.x / 2; stride >= 1; stride /= 2) {
        if (t < stride) {
            local_store[t] = op(local_store[t], local_store[t + stride]);
        }

        __syncthreads();
    }

    if (t == 0) {
        atomic_op(output + row, local_store[0]);
    }
}

template<typename Input_T, typename Output_T, typename ReductionGenerator, typename AtomicReductionGenerator>
LocalDevicePtr<Output_T> apply_reduction_impl(const BorrowedDevicePtr<Input_T>& A,
                                              Output_T identity,
                                              ReductionGenerator op,
                                              AtomicReductionGenerator atomic_op) {
    std::vector<cudaStream_t> stream_vec(A.rows);

    Output_T* outputs = nullptr;
    cudaMalloc(&outputs, sizeof(Output_T) * A.rows);

    {
        std::vector<Output_T> initial_values(A.rows, identity);
        cudaMemcpy(outputs, initial_values.data(), sizeof(Output_T) * A.rows, cudaMemcpyHostToDevice);
    }

    const unsigned int blocks_per_row =
        (A.columns + BLOCK_SIZE * COARSE_SIZE - 1) / (BLOCK_SIZE * COARSE_SIZE);

    //! This will create a shit ton of CUDA STREAMS that'll likely explode it for batch processing. 
    for (unsigned int row = 0; row < A.rows; ++row) {
        cudaStreamCreate(&stream_vec[row]);

        reduction<<<blocks_per_row, BLOCK_SIZE, 0, stream_vec[row]>>>(
            A.data + row * A.columns,
            A.columns,
            identity,
            op(row),
            atomic_op(row),
            outputs + row
        );
    }

    cudaDeviceSynchronize();

    for (auto stream : stream_vec) {
        cudaStreamDestroy(stream);
    }

    return LocalDevicePtr<Output_T>{outputs, A.rows, 1};
}

template<typename Input_T, typename Output_T, typename Reduction, typename AtomicReduction>
LocalDevicePtr<Output_T>
apply_reduction(const BorrowedDevicePtr<Input_T>& A, Output_T identity, Reduction op, AtomicReduction atomic_op) {
    return apply_reduction_impl<Input_T, Output_T>(
        A, identity, [op](int) { return op; }, [atomic_op](int) { return atomic_op; });
}

template<typename Input_T, typename Output_T, typename ReductionGenerator, typename AtomicReductionGenerator>
LocalDevicePtr<Output_T> apply_reduction_with_lambda_generator(const BorrowedDevicePtr<Input_T>& A,
                                                               Output_T identity,
                                                               ReductionGenerator op,
                                                               AtomicReductionGenerator atomic_op) {
    return apply_reduction_impl<Input_T, Output_T>(A, identity, op, atomic_op);
}

} // namespace Reduction 
