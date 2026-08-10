#include "memory.cuh"


Matrix_device_ptr copy_host_to_device(Matrix_host_ptr ptr){
    uint64_t size = ptr.length * ptr.width;
    Matrix_device_ptr output_ptr; 
    output_ptr.data = nullptr; 

    cudaMalloc(&output_ptr.data, size * sizeof(float));
    cudaMemcpy(output_ptr.data, ptr.data, size * sizeof(float), cudaMemcpyHostToDevice);

    output_ptr.length = ptr.length;
    output_ptr.width = ptr.width;

    return output_ptr; 
}

Matrix_host_ptr copy_device_to_host(const Matrix_device_ptr ptr) {
    uint64_t size = ptr.length * ptr.width; 
    Matrix_host_ptr output_ptr; 
    output_ptr.data = (float*) malloc(size * sizeof(float)); 
    output_ptr.length = ptr.length;
    output_ptr.width = ptr.width;

    cudaMemcpy(output_ptr.data, ptr.data, size * sizeof(float), cudaMemcpyDeviceToHost );

    return output_ptr; 
}


Matrix_device_ptr copy_device_to_device(const Matrix_device_ptr ptr) {
    uint64_t size = ptr.length * ptr.width; 
    Matrix_device_ptr output_ptr; 
    output_ptr.data = nullptr;   

    cudaMalloc(&output_ptr.data, size * sizeof(float));
    cudaMemcpy(output_ptr.data, ptr.data, size * sizeof(float), cudaMemcpyDeviceToDevice);
    output_ptr.length = ptr.length;
    output_ptr.width = ptr.width;

    return output_ptr; 
}

void free_device_ptr(Matrix_device_ptr ptr) {
    cudaFree(ptr.data);
}

