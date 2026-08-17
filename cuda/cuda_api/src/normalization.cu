#include "global_def.cuh"
#include <limits>
#include <vector>

constexpr int BLOCK_SIZE = 1024;
constexpr int COARSE_SIZE = 4;

// Source: https://stackoverflow.com/a/72461459
// Posted by timothygiraffe
// Retrieved 2026-08-16, License: CC BY-SA 4.0
__device__ __forceinline__ float atomicMaxFloat(float* addr, float value) {
    float old;
    old = !signbit(value) ? __int_as_float(atomicMax((int*)addr, __float_as_int(value)))
                          : __uint_as_float(atomicMin((unsigned int*)addr, __float_as_uint(value)));

    return old;
}

namespace REDUCTION_OP {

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

struct AtomicMaximum {
    __device__ __forceinline__ void operator()(float* output, float value) const {
        atomicMaxFloat(output, value);
    }
};

} // namespace REDUCTION_OP

namespace LAMBDA_OP {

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

} // namespace LAMBDA_OP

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

template<typename Input_T, typename Output_T, typename Func>
__global__ void lambda(Input_T* input, unsigned int length, Func func) {
    const unsigned int global_index = blockDim.x * blockIdx.x + threadIdx.x;

    for (int stride = 0; stride < COARSE_SIZE; stride++) {
        const unsigned int index = global_index + stride * blockDim.x * gridDim.x;

        if (index < length) {
            const Output_T output = func(input[index]);
            input[index] = static_cast<Input_T>(output);
        }
    }
}

template<typename Input_T, typename Output_T, typename ReductionGenerator, typename AtomicReductionGenerator>
LocalDevicePtr<Output_T> apply_reduction_impl(const BorrowedDevicePtr<Input_T>& A,
                                              Output_T identity,
                                              ReductionGenerator op,
                                              AtomicReductionGenerator atomic_op) {
    std::vector<cudaStream_t> stream_vec(A.length);

    Output_T* outputs = nullptr;
    cudaMalloc(&outputs, sizeof(Output_T) * A.length);

    {
        std::vector<Output_T> initial_values(A.length, identity);
        cudaMemcpy(outputs, initial_values.data(), sizeof(Output_T) * A.length, cudaMemcpyHostToDevice);
    }

    const unsigned int block_needed = (A.width + BLOCK_SIZE * COARSE_SIZE - 1) / (BLOCK_SIZE * COARSE_SIZE);

    for (int i = 0; i < A.length; ++i) {
        cudaStreamCreate(&stream_vec[i]);

        reduction<<<block_needed, BLOCK_SIZE, 0, stream_vec[i]>>>(
            A.data + i * A.width, A.width, identity, op(i), atomic_op(i), outputs + i);
    }

    cudaDeviceSynchronize();

    for (auto stream : stream_vec) {
        cudaStreamDestroy(stream);
    }

    return LocalDevicePtr<Output_T>{outputs, A.length, 1};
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

template<typename Input_T, typename Output_T = Input_T, typename FuncGenerator>
void apply_lambda_with_lambda_generator(BorrowedDevicePtr<Input_T>& A, FuncGenerator func) {
    std::vector<cudaStream_t> stream_vec(A.length);

    const unsigned int block_needed = (A.width + BLOCK_SIZE * COARSE_SIZE - 1) / (BLOCK_SIZE * COARSE_SIZE);

    for (int i = 0; i < A.length; i++) {
        cudaStreamCreate(&stream_vec[i]);

        lambda<Input_T, Output_T>
            <<<block_needed, BLOCK_SIZE, 0, stream_vec[i]>>>(A.data + i * A.width, A.width, func(i));
    }

    cudaDeviceSynchronize();

    for (auto stream : stream_vec) {
        cudaStreamDestroy(stream);
    }
}

template<typename Input_T, typename Output_T = Input_T, typename Func>
void apply_lambda(BorrowedDevicePtr<Input_T>& A, Func func) {
    const unsigned int length = A.length * A.width;
    const unsigned int block_needed = (length + BLOCK_SIZE * COARSE_SIZE - 1) / (BLOCK_SIZE * COARSE_SIZE);

    lambda<Input_T, Output_T><<<block_needed, BLOCK_SIZE, 0>>>(A.data, length, func);

    cudaDeviceSynchronize();
}

template<typename T> void scale(BorrowedDevicePtr<T>& A, T scaler) {
    apply_lambda(A, LAMBDA_OP::Scale<T>{scaler});
}

ExternalDevicePtr<half> LayerNorm(BorrowedDevicePtr<half> A) {
    const float width = A.width;

    REDUCTION_OP::Sum sum;
    REDUCTION_OP::AtomicSum atomic_sum;

    LocalHostPtr<float> total{apply_reduction(A, 0.0f, sum, atomic_sum)};

    auto variance_generator = [&total, width](int index) {
        const float row_mean = total.data[index] / width;
        return LAMBDA_OP::SquareDistance{row_mean};
    };

    LocalHostPtr<float> variance;
    {
        LocalDevicePtr<half> copy{A};
        apply_lambda_with_lambda_generator(copy, variance_generator);

        variance = LocalHostPtr<float>{apply_reduction(copy, 0.0f, sum, atomic_sum)};
    }

    auto normalization_generator = [&total, &variance, width](int index) {
        const float local_variance = variance.data[index] / width;
        const float local_mean = total.data[index] / width;

        return LAMBDA_OP::Normalize{local_variance, local_mean};
    };

    apply_lambda_with_lambda_generator(A, normalization_generator);

    return A;
}

ExternalDevicePtr<half> SoftMax(BorrowedDevicePtr<half> A) {
    REDUCTION_OP::Maximum max;
    REDUCTION_OP::AtomicMaximum atomic_max;

    LocalHostPtr<float> max_output{apply_reduction(A, -std::numeric_limits<float>::infinity(), max, atomic_max)};

    auto exponentiate = [&max_output](int index) {
        const float max = max_output.data[index];
        return LAMBDA_OP::Exponentiate{max};
    };

    apply_lambda_with_lambda_generator(A, exponentiate);

    REDUCTION_OP::Sum sum;
    REDUCTION_OP::AtomicSum atomic_sum;

    LocalHostPtr<float> total{apply_reduction(A, 0.0f, sum, atomic_sum)};

    auto average = [&total](int index) {
        const float local_total = total.data[index];
        return LAMBDA_OP::Divide{local_total};
    };

    apply_lambda_with_lambda_generator(A, average);

    return A;
}

ExternalDevicePtr<half> GeLU(BorrowedDevicePtr<half> A) {
    apply_lambda(A, LAMBDA_OP::Gelu{});

    return A;
}
