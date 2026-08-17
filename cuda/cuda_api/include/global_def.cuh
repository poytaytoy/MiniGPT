#pragma once

#include "cuda.h"
#include "cuda_fp16.h"

#include <cstddef>
#include <cstdlib>
#include <cstring>

using half = __half;
using host_ptr = half*;
using device_ptr = half*;

template<typename T>
struct BorrowedHostPtr {
    T* data{nullptr};
    unsigned int length{0};
    unsigned int width{0};

    BorrowedHostPtr() = default;
    BorrowedHostPtr(T* data, unsigned int length, unsigned int width)
        : data{data}, length{length}, width{width} {}
};

template<typename T>
struct BorrowedDevicePtr {
    T* data{nullptr};
    unsigned int length{0};
    unsigned int width{0};

    BorrowedDevicePtr() = default;
    BorrowedDevicePtr(T* data, unsigned int length, unsigned int width)
        : data{data}, length{length}, width{width} {}
};

template<typename T>
using ExternalHostPtr = BorrowedHostPtr<T>;

template<typename T>
using ExternalDevicePtr = BorrowedDevicePtr<T>;

template<typename T>
class LocalHostPtr;

template<typename T>
class LocalDevicePtr : public BorrowedDevicePtr<T> {
public:
    using BorrowedDevicePtr<T>::BorrowedDevicePtr;

    explicit LocalDevicePtr(const BorrowedDevicePtr<T>& borrowed)
        : BorrowedDevicePtr<T>{nullptr, borrowed.length, borrowed.width} {
        cudaMalloc(&this->data, byte_size(borrowed.length, borrowed.width));
        cudaMemcpy(
            this->data,
            borrowed.data,
            byte_size(this->length, this->width),
            cudaMemcpyDeviceToDevice
        );
    }

    explicit LocalDevicePtr(const LocalHostPtr<T>& host)
        : BorrowedDevicePtr<T>{nullptr, host.length, host.width} {
        cudaMalloc(&this->data, byte_size(host.length, host.width));
        cudaMemcpy(
            this->data,
            host.data,
            byte_size(this->length, this->width),
            cudaMemcpyHostToDevice
        );
    }

    LocalDevicePtr(const LocalDevicePtr&) = delete;
    LocalDevicePtr& operator=(const LocalDevicePtr&) = delete;

    LocalDevicePtr(LocalDevicePtr&& other) noexcept
        : BorrowedDevicePtr<T>{other.data, other.length, other.width} {
        other.data = nullptr;
        other.length = 0;
        other.width = 0;
    }

    LocalDevicePtr& operator=(LocalDevicePtr&& other) noexcept {
        if (this != &other) {
            cudaFree(this->data);
            this->data = other.data;
            this->length = other.length;
            this->width = other.width;
            other.data = nullptr;
            other.length = 0;
            other.width = 0;
        }
        return *this;
    }

    ~LocalDevicePtr() {
        cudaFree(this->data);
    }

private:
    static constexpr std::size_t byte_size(unsigned int length, unsigned int width) {
        return sizeof(T) * static_cast<std::size_t>(length) * width;
    }
};

template<typename T>
class LocalHostPtr : public BorrowedHostPtr<T> {
public:
    using BorrowedHostPtr<T>::BorrowedHostPtr;

    explicit LocalHostPtr(const BorrowedHostPtr<T>& borrowed)
        : BorrowedHostPtr<T>{allocate(borrowed.length, borrowed.width), borrowed.length, borrowed.width} {
        std::memcpy(this->data, borrowed.data, byte_size(this->length, this->width));
    }

    explicit LocalHostPtr(const LocalDevicePtr<T>& device)
        : BorrowedHostPtr<T>{allocate(device.length, device.width), device.length, device.width} {
        cudaMemcpy(
            this->data,
            device.data,
            byte_size(this->length, this->width),
            cudaMemcpyDeviceToHost
        );
    }

    LocalHostPtr(const LocalHostPtr&) = delete;
    LocalHostPtr& operator=(const LocalHostPtr&) = delete;

    LocalHostPtr& operator=(const BorrowedHostPtr<T>& borrowed) {
        T* cloned_data = allocate(borrowed.length, borrowed.width);
        std::memcpy(cloned_data, borrowed.data, byte_size(borrowed.length, borrowed.width));

        std::free(this->data);
        this->data = cloned_data;
        this->length = borrowed.length;
        this->width = borrowed.width;
        return *this;
    }

    LocalHostPtr(LocalHostPtr&& other) noexcept
        : BorrowedHostPtr<T>{other.data, other.length, other.width} {
        other.data = nullptr;
        other.length = 0;
        other.width = 0;
    }

    LocalHostPtr& operator=(LocalHostPtr&& other) noexcept {
        if (this != &other) {
            std::free(this->data);
            this->data = other.data;
            this->length = other.length;
            this->width = other.width;
            other.data = nullptr;
            other.length = 0;
            other.width = 0;
        }
        return *this;
    }

    ~LocalHostPtr() {
        std::free(this->data);
    }

private:
    static constexpr std::size_t byte_size(unsigned int length, unsigned int width) {
        return sizeof(T) * static_cast<std::size_t>(length) * width;
    }

    static T* allocate(unsigned int length, unsigned int width) {
        return static_cast<T*>(std::malloc(byte_size(length, width)));
    }
};

using Matrix_host_ptr = BorrowedHostPtr<half>;
using Matrix_device_ptr = BorrowedDevicePtr<half>;

extern "C" {
inline BorrowedDevicePtr<half> matrix_device_create(
    half* data,
    unsigned int length,
    unsigned int width
) {
    return {data, length, width};
}

inline BorrowedHostPtr<half> matrix_host_create(
    half* data,
    unsigned int length,
    unsigned int width
) {
    return {data, length, width};
}
}
