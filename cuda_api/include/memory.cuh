#pragma once

#include "global_def.cuh"


extern "C" {
    
    Matrix_device_ptr copy_host_to_device(const Matrix_host_ptr ptr);
    
    Matrix_host_ptr copy_device_to_host(const Matrix_device_ptr ptr);
    
    Matrix_device_ptr copy_device_to_device(const Matrix_device_ptr ptr);
    
    void free_device_ptr(device_ptr ptr);

}