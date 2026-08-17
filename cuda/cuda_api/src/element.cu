#include "global_def.cuh"

constexpr int BLOCK_SIZE = 1024; 
constexpr int COARSE_SIZE = 4; 

template<typename Operation, typename T>
__global__ void element_operate(
    BorrowedDevicePtr<T> A,
    BorrowedDevicePtr<T> B,
    Operation op  
){
    const unsigned int global_index = blockDim.x * blockIdx.x + threadIdx.x; 

    for (int stride = 0; stride < COARSE_SIZE; stride++){
        const unsigned int index = global_index + stride * blockDim.x * gridDim.x; 
        
        if (index < A.length * A.width){
            A.data[index] = op(A.data[index], B.data[index]); 
        }
    }
}

template<typename Operation, typename T> 
void apply_element_operate(
    BorrowedDevicePtr<T>& A, 
    BorrowedDevicePtr<T>& B,
    Operation op 
) { 
    const unsigned int length = A.length * A.width; 
    const unsigned int block_needed = (length + BLOCK_SIZE * COARSE_SIZE - 1) / (BLOCK_SIZE * COARSE_SIZE);

    element_operate<<<block_needed, BLOCK_SIZE, 0>>>(A, B, op);
    cudaDeviceSynchronize();
}

template<typename Operation, typename T> 
__global__ void row_element_operate(
    BorrowedDevicePtr<T> A, 
    BorrowedDevicePtr<T> B_row,
    Operation op  
){
    const unsigned int global_index = blockDim.x * blockIdx.x + threadIdx.x; 

    for (int stride = 0; stride < COARSE_SIZE; stride++){
        const unsigned int index = global_index + stride * blockDim.x * gridDim.x; 
        
        if (index < A.length * A.width){
            const unsigned int b_index = index % A.width; 
            A.data[index] = op(A.data[index], B_row.data[b_index]); 
        }
    }
}

template<typename Operation, typename T> 
void apply_row_element_operate(
    BorrowedDevicePtr<T>& A, 
    BorrowedDevicePtr<T>& B_row,
    Operation op  
) { 
    const unsigned int length = A.length * A.width; 
    const unsigned int block_needed = (length + BLOCK_SIZE * COARSE_SIZE - 1) / (BLOCK_SIZE * COARSE_SIZE);

    row_element_operate<<<block_needed, BLOCK_SIZE, 0>>>(A, B_row, op);
    cudaDeviceSynchronize();
}

namespace ELEM_OP {

struct ADD_H {
    __device__ __forceinline__
    half operator()(half a, half b) const {
        return a + b;
    }
};

struct MULT_H {
    __device__ __forceinline__
    half operator()(half a, half b) const {
        return a * b;
    }
};

struct ADD_F {
    __device__ __forceinline__
    float operator()(float a, float b) const {
        return a + b;
    }
};

struct MULT_F {
    __device__ __forceinline__
    float operator()(float a, float b) const {
        return a * b;
    }
};

}