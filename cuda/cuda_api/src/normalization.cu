#include "global_def.cuh"
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

constexpr int BLOCK_SIZE = 1024; 
constexpr int COARSE_SIZE = 4; 

template<typename Reduction, typename AtomicReduction>
__global__ void reduction(
    half* input,
    unsigned int length,
    float identity, 
    Reduction op, 
    AtomicReduction atomic_op, 
    float* output
) { 
    const unsigned int global_index = blockDim.x * blockIdx.x + threadIdx.x; 
    const unsigned int t = threadIdx.x; 

    __shared__ float local_store[BLOCK_SIZE]; 

    float store = identity; 

    for (int i = 0; i < COARSE_SIZE; i++){ 
        const unsigned int index = global_index + blockDim.x * gridDim.x * i; 
        if (index < length){
            store = op(store, input[index]); 
        } 
    }

    local_store[t] = store; 

    __syncthreads(); 

    for (unsigned int stride = blockDim.x/2; stride >= 1; stride /= 2){

        if (t < stride){
            local_store[t] = op(local_store[t], local_store[t + stride]);
        }
        
        __syncthreads(); 
    }

    if (t == 0){
        atomic_op(output, local_store[0]);
    }
}

template<typename Func>
__global__ void lambda(
    half* input,
    unsigned int length, 
    Func func  
){
    const unsigned int global_index = blockDim.x * blockIdx.x + threadIdx.x; 

    for (int stride = 0; stride < COARSE_SIZE; stride++){
        const unsigned int index = global_index + stride * blockDim.x * gridDim.x; 
        
        if (index < length){
            input[index] = func(input[index]); 
        }
    }
}

template<typename ReductionGenerator, typename AtomicReductionGenerator>
LocalDevicePtr<float> apply_reduction_impl(
    const BorrowedDevicePtr<half>& A,
    float identity,
    ReductionGenerator op,
    AtomicReductionGenerator atomic_op
) {
    std::vector<cudaStream_t> stream_vec(A.length);

    
    float* outputs = nullptr;
    cudaMalloc(&outputs, sizeof(float) * A.length);
    
    {
        std::vector<float> initial_values(A.length, identity);
        cudaMemcpy(
            outputs,
            initial_values.data(),
            sizeof(float) * A.length,
            cudaMemcpyHostToDevice
        );
    }

    const unsigned int block_needed = (A.width + BLOCK_SIZE * COARSE_SIZE - 1) / (BLOCK_SIZE * COARSE_SIZE);

    for (int i = 0; i < A.length; ++i) {
        cudaStreamCreate(&stream_vec[i]);

        reduction<<<block_needed, BLOCK_SIZE, 0, stream_vec[i]>>>(
            A.data + i * A.width,
            A.width,
            identity, 
            op(i),
            atomic_op(i),
            outputs + i 
        );
    }

    cudaDeviceSynchronize();

    for (auto stream : stream_vec)
        cudaStreamDestroy(stream);

    return LocalDevicePtr<float>{outputs, A.length, 1};
}

template<typename Reduction, typename AtomicReduction>
LocalDevicePtr<float> apply_reduction(
    const BorrowedDevicePtr<half>& A,
    float identity,
    Reduction op,
    AtomicReduction atomic_op
) {
    return apply_reduction_impl(
        A,
        identity,
        [op](int) { return op; },
        [atomic_op](int) { return atomic_op; }
    );
}

template<typename ReductionGenerator, typename AtomicReductionGenerator>
LocalDevicePtr<float> apply_reduction_with_lambda_generator(
    const BorrowedDevicePtr<half>& A,
    float identity,
    ReductionGenerator op,
    AtomicReductionGenerator atomic_op
) {
    return apply_reduction_impl(A, identity, op, atomic_op);
}

template<typename FuncGenerator>
void apply_lambda_with_lambda_generator(BorrowedDevicePtr<half>& A, FuncGenerator func) {
    std::vector<cudaStream_t> stream_vec(A.length);  

    const unsigned int block_needed = (A.width + BLOCK_SIZE * COARSE_SIZE - 1) / (BLOCK_SIZE * COARSE_SIZE);

    for (int i = 0; i < A.length; i++){
        cudaStreamCreate(&stream_vec[i]);
        lambda<<<block_needed, BLOCK_SIZE, 0, stream_vec[i]>>>(
            A.data + i * A.width,
            A.width,
            func(i)
        );
    }

    cudaDeviceSynchronize();

    for (auto stream : stream_vec)
        cudaStreamDestroy(stream);
}

template<typename Func>
void apply_lambda(BorrowedDevicePtr<half>& A, Func func) {
    const unsigned int length = A.length * A.width; 
    const unsigned int block_needed = (length + BLOCK_SIZE * COARSE_SIZE - 1) / (BLOCK_SIZE * COARSE_SIZE);

    lambda<<<block_needed, BLOCK_SIZE, 0>>>(A.data, length, func);
    cudaDeviceSynchronize();
}

template<typename T>
void scale(BorrowedDevicePtr<T>& A, T scaler){ 
    auto scale = [scaler] __device__ (T x) { 
        return scaler * x; 
    };

    apply_lambda(A, scale); 
}

ExternalDevicePtr<half> LayerNorm(BorrowedDevicePtr<half> A){ 
    
    const float width = A.width; 
    
    auto sum = [] __device__ (float old_value, float new_value) { 
        return old_value + new_value; 
    };

    auto atomic_sum = [] __device__ (float* output, float value) { 
        atomicAdd(output, value);  
    };
    
    LocalHostPtr<float> total{apply_reduction(A, 0, sum, atomic_sum)}; 

    auto variance_generator = [&total, width] (int index) { 
        const float row_mean = total.data[index] / width;
        return [row_mean] __device__ (half x) {
            float diff = __half2float(x) - row_mean;
            return __float2half(diff * diff);
        };
    };  

    LocalHostPtr<float> variance;
    {
        LocalDevicePtr<half> copy{A}; 
        apply_lambda_with_lambda_generator(copy, variance_generator); 

        variance = LocalHostPtr<float>{
            apply_reduction(copy, 0, sum, atomic_sum)
        };
    }

    auto normalization_generator = [&total, &variance, width] (int index) { 
        const float local_variance = variance.data[index] / width; 
        const float local_mean = total.data[index] / width;
        
        return [local_variance, local_mean] __device__ (half x) { 
            constexpr float epsilon = 1e-5f;
            
            return __float2half(
                (__half2float(x) - local_mean) / sqrtf(local_variance + epsilon)
            ); 
        };
    };

    apply_lambda_with_lambda_generator(A, normalization_generator); 

    return A; 
}

// Source - https://stackoverflow.com/a/72461459
// Posted by timothygiraffe
// Retrieved 2026-08-16, License - CC BY-SA 4.0

__device__ __forceinline__ float atomicMaxFloat(float* addr, float value) {
    float old;
    old = !signbit(value) ? __int_as_float(atomicMax((int*)addr, __float_as_int(value))) :
        __uint_as_float(atomicMin((unsigned int*)addr, __float_as_uint(value)));

    return old;
}

ExternalDevicePtr<half> SoftMax(BorrowedDevicePtr<half> A){
    
    auto max = [] __device__ (float old_value, float new_value) { 
        return fmaxf(old_value, new_value); 
    };

    auto atomic_max = [] __device__ (float* output, float value) { 
        atomicMaxFloat(output, value);  
    };

    LocalHostPtr<float> max_output{apply_reduction(A, -std::numeric_limits<float>::infinity(), max, atomic_max)}; 
    
    auto exponentiate = [&max_output] (int index) { 
        const float max = max_output.data[index]; 
        return [max] __device__ (half x) { 
            return __float2half(expf(__half2float(x) - max)); 
        }; 
    };

    apply_lambda_with_lambda_generator(A, exponentiate); 

    auto sum = [] __device__ (float old_value, float new_value) { 
        return old_value + new_value; 
    };

    auto atomic_sum = [] __device__ (float* output, float value) { 
        atomicAdd(output, value);  
    };
    
    LocalHostPtr<float> total{apply_reduction(A, 0, sum, atomic_sum)}; 

    auto average = [&total] (int index) { 
        const float local_total = total.data[index]; 
        return [local_total] __device__ (half x) { 
            return __float2half(__half2float(x) / local_total); 
        }; 
    };

    apply_lambda_with_lambda_generator(A, average);

    return A; 
}

ExternalDevicePtr<half> GeLU (BorrowedDevicePtr<half> A){
    auto gelu = [] __device__ (half entry) {
        constexpr float c = 0.7978845608f; // sqrt(2 / pi)
        const float x = __half2float(entry); 
        const float gelu = 0.5f * x * (1.0f + tanhf(c * (x + 0.044715f * x * x * x)));

        return __float2half(gelu); 
    }; 

    apply_lambda(A, gelu); 

    return A; 
}

