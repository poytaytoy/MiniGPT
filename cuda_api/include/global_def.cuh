#include <cstdint>
#include "cuda.h"
#include "cuda_fp16.h"

using device_ptr = float*;

struct Matrix_device_ptr{ 
    device_ptr data;
    uint64_t length;
    uint64_t width;
};

struct Matrix_host_ptr{ 
    float* data;
    uint64_t length;
    uint64_t width; 
};

// This function is necessary because we need to call it via C ABI 
extern "C" {

Matrix_device_ptr matrix_device_create(
    device_ptr data,
    uint64_t length,
    uint64_t width
) {
    return Matrix_device_ptr{data, length, width};
}

Matrix_host_ptr matrix_host_create(
    float* data,
    uint64_t length,
    uint64_t width
) {
    return Matrix_host_ptr{data, length, width};
}

}
