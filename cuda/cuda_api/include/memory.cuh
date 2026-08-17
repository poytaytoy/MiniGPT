#pragma once

#include "global_def.cuh"


extern "C" {
    
    BorrowedDevicePtr<half> copy_host_to_device(const BorrowedHostPtr<half> ptr);
    
    BorrowedHostPtr<half> copy_device_to_host(const BorrowedDevicePtr<half> ptr);
    
    BorrowedDevicePtr<half> copy_device_to_device(const BorrowedDevicePtr<half> ptr);
    
    void free_device_ptr(device_ptr ptr);

}
