#include "memory.cuh"

BorrowedDevicePtr<half> copy_host_to_device(BorrowedHostPtr<half> ptr){
    unsigned int size = ptr.length * ptr.width;
    BorrowedDevicePtr<half> output_ptr(
        nullptr, 
        ptr.length, 
        ptr.width);

    cudaMalloc(&output_ptr.data, size * sizeof(half));
    cudaMemcpy(output_ptr.data, ptr.data, size * sizeof(half), cudaMemcpyHostToDevice);

    return output_ptr; 
}

BorrowedHostPtr<half> copy_device_to_host(const BorrowedDevicePtr<half> ptr) {
    unsigned int size = ptr.length * ptr.width; 
    BorrowedHostPtr<half> output_ptr(
        (half*) malloc(size * sizeof(half)), 
        ptr.length, 
        ptr.width);

    cudaMemcpy(output_ptr.data, ptr.data, size * sizeof(half), cudaMemcpyDeviceToHost );

    return output_ptr; 
}


BorrowedDevicePtr<half> copy_device_to_device(const BorrowedDevicePtr<half> ptr) {
    unsigned int size = ptr.length * ptr.width; 
    BorrowedDevicePtr<half> output_ptr(
        nullptr, 
        ptr.length, 
        ptr.width);   

    cudaMalloc(&output_ptr.data, size * sizeof(half));
    cudaMemcpy(output_ptr.data, ptr.data, size * sizeof(half), cudaMemcpyDeviceToDevice);

    return output_ptr; 
}

BorrowedDevicePtr<half> alloc_device(unsigned int length, unsigned int width) { 
    
    BorrowedDevicePtr<half> output_ptr(
        nullptr, 
        length, 
        width); 
    cudaMalloc(&output_ptr.data, length * width * sizeof(half));

    return output_ptr;
}

BorrowedDevicePtr<half> alloc_device_zero(unsigned int length, unsigned int width) { 
    
    BorrowedDevicePtr<half> output_ptr(
        nullptr, 
        length, 
        width); 

    cudaMalloc(&output_ptr.data, length * width * sizeof(half));
    cudaMemset(output_ptr.data, 0, length * width * sizeof(half));

    return output_ptr;
}

void free_device_ptr(device_ptr ptr) {
    cudaFree(ptr);
}
