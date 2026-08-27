#pragma once

#include <cstddef>
#include <cstdlib>
#include <cstring>

// All 2D buffers are row-major and described as (rows, columns).
template<typename T> struct BorrowedHostPtr {
    T* data{nullptr};
    unsigned int rows{0};
    unsigned int columns{0};

    BorrowedHostPtr() = default;
    BorrowedHostPtr(T* data, unsigned int rows, unsigned int columns)
        : data{data}, rows{rows}, columns{columns} {}
};

template<typename T> struct BorrowedDevicePtr {
    T* data{nullptr};
    unsigned int rows{0};
    unsigned int columns{0};

    BorrowedDevicePtr() = default;
    BorrowedDevicePtr(T* data, unsigned int rows, unsigned int columns)
        : data{data}, rows{rows}, columns{columns} {
    }
};

template<typename T> using ExternalHostPtr = BorrowedHostPtr<T>;
template<typename T> using ExternalDevicePtr = BorrowedDevicePtr<T>;

template<typename T> class LocalHostPtr;

template<typename T> class LocalDevicePtr : public BorrowedDevicePtr<T> {
  public:
    using BorrowedDevicePtr<T>::BorrowedDevicePtr;

    explicit LocalDevicePtr(const BorrowedDevicePtr<T>& borrowed)
        : BorrowedDevicePtr<T>{nullptr, borrowed.rows, borrowed.columns} {
        cudaMalloc(&this->data, byte_size(borrowed.rows, borrowed.columns));
        cudaMemcpy(this->data, borrowed.data, byte_size(this->rows, this->columns), cudaMemcpyDeviceToDevice);
    }

    explicit LocalDevicePtr(const LocalHostPtr<T>& host) : BorrowedDevicePtr<T>{nullptr, host.rows, host.columns} {
        cudaMalloc(&this->data, byte_size(host.rows, host.columns));
        cudaMemcpy(this->data, host.data, byte_size(this->rows, this->columns), cudaMemcpyHostToDevice);
    }

    LocalDevicePtr(const LocalDevicePtr&) = delete;
    LocalDevicePtr& operator=(const LocalDevicePtr&) = delete;

    LocalDevicePtr(LocalDevicePtr&& other) noexcept : BorrowedDevicePtr<T>{other.data, other.rows, other.columns} {
        other.data = nullptr;
        other.rows = 0;
        other.columns = 0;
    }

    LocalDevicePtr& operator=(LocalDevicePtr&& other) noexcept {
        if (this != &other) {
            cudaFree(this->data);
            this->data = other.data;
            this->rows = other.rows;
            this->columns = other.columns;
            other.data = nullptr;
            other.rows = 0;
            other.columns = 0;
        }
        return *this;
    }

    ~LocalDevicePtr() {
        cudaFree(this->data);
    }

  private:
    static constexpr std::size_t byte_size(unsigned int rows, unsigned int columns) {
        return sizeof(T) * static_cast<std::size_t>(rows) * columns;
    }
};

template<typename T> class LocalHostPtr : public BorrowedHostPtr<T> {
  public:
    using BorrowedHostPtr<T>::BorrowedHostPtr;

    explicit LocalHostPtr(const BorrowedHostPtr<T>& borrowed)
        : BorrowedHostPtr<T>{allocate(borrowed.rows, borrowed.columns), borrowed.rows, borrowed.columns} {
        std::memcpy(this->data, borrowed.data, byte_size(this->rows, this->columns));
    }

    explicit LocalHostPtr(const LocalDevicePtr<T>& device)
        : BorrowedHostPtr<T>{allocate(device.rows, device.columns), device.rows, device.columns} {
        cudaMemcpy(this->data, device.data, byte_size(this->rows, this->columns), cudaMemcpyDeviceToHost);
    }

    LocalHostPtr(const LocalHostPtr&) = delete;
    LocalHostPtr& operator=(const LocalHostPtr&) = delete;

    LocalHostPtr& operator=(const BorrowedHostPtr<T>& borrowed) {
        T* cloned_data = allocate(borrowed.rows, borrowed.columns);
        std::memcpy(cloned_data, borrowed.data, byte_size(borrowed.rows, borrowed.columns));

        std::free(this->data);
        this->data = cloned_data;
        this->rows = borrowed.rows;
        this->columns = borrowed.columns;
        return *this;
    }

    LocalHostPtr(LocalHostPtr&& other) noexcept : BorrowedHostPtr<T>{other.data, other.rows, other.columns} {
        other.data = nullptr;
        other.rows = 0;
        other.columns = 0;
    }

    LocalHostPtr& operator=(LocalHostPtr&& other) noexcept {
        if (this != &other) {
            std::free(this->data);
            this->data = other.data;
            this->rows = other.rows;
            this->columns = other.columns;
            other.data = nullptr;
            other.rows = 0;
            other.columns = 0;
        }
        return *this;
    }

    ~LocalHostPtr() {
        std::free(this->data);
    }

  private:
    static constexpr std::size_t byte_size(unsigned int rows, unsigned int columns) {
        return sizeof(T) * static_cast<std::size_t>(rows) * columns;
    }

    static T* allocate(unsigned int rows, unsigned int columns) {
        return static_cast<T*>(std::malloc(byte_size(rows, columns)));
    }
};
