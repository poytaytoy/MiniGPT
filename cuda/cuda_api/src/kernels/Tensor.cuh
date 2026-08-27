#pragma once 

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <new>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

#include <cuda_runtime_api.h>

namespace Tensor {

enum DeviceType { 
    Device,
    Host
};

// We a struct here so the array doesn't decay to a pointer and compatible with the C ABI 
template<int Rank>
struct Dimension {
    // Rank-2 dimensions are always ordered as {rows, columns}.
    int dim[Rank]{0};
    static constexpr int rank = Rank;

    template<typename... Args>
    requires(sizeof... (Args) == Rank) && (std::convertible_to<Args, int> && ...)
    Dimension(Args... args): dim{static_cast<int>(args)...}{}

    int& operator[](size_t i) {
        return dim[i];
    }

    const int& operator[](size_t i) const {
        return dim[i];
    }
};

template<typename ... Args>
Dimension(Args...) -> Dimension<sizeof... (Args)>;

template<typename T, DeviceType deviceType, int Rank> 
struct Tensor { 
    T* data;     
    size_t size{1}; 
    
    Dimension<Rank> dim; 
    
    DeviceType type{deviceType}; 

    Tensor(T* data, const Dimension<Rank>& dim, DeviceType type): data{data}, dim{dim} {
        for (int i = 0; i < dim.rank; i++){
            if (dim[i] < 0) {
                throw std::invalid_argument("Tensor dimensions cannot be negative");
            }

            size *= static_cast<size_t>(dim[i]);
        }
    }; 

    static Tensor zeros(const Dimension<Rank>& dim) {
        Tensor result{nullptr, dim, deviceType};

        if (result.size == 0) {
            return result;
        }

        if constexpr (deviceType == DeviceType::Device) {
            cudaError_t status = cudaMalloc(
                reinterpret_cast<void**>(&result.data),
                result.size * sizeof(T)
            );

            if (status == cudaSuccess) {
                status = cudaMemset(result.data, 0, result.size * sizeof(T));
            }

            if (status != cudaSuccess) {
                throw std::runtime_error(cudaGetErrorString(status));
            }
        } else {
            result.data = static_cast<T*>(std::calloc(result.size, sizeof(T)));

            if (result.data == nullptr) {
                throw std::bad_alloc{};
            }
        }

        return result;
    }

    static Tensor random(const Dimension<Rank>& dim) {
        Tensor result{nullptr, dim, deviceType};

        if (result.size == 0) {
            return result;
        }

        std::vector<T> values(result.size);
        std::mt19937 generator{std::random_device{}()};
        std::uniform_real_distribution<float> distribution{-1.0F, 1.0F};

        for (T& value : values) {
            value = static_cast<T>(distribution(generator));
        }

        if constexpr (deviceType == DeviceType::Device) {
            cudaError_t status = cudaMalloc(
                reinterpret_cast<void**>(&result.data),
                result.size * sizeof(T)
            );

            if (status == cudaSuccess) {
                status = cudaMemcpy(
                    result.data,
                    values.data(),
                    result.size * sizeof(T),
                    cudaMemcpyHostToDevice
                );
            }

            if (status != cudaSuccess) {
                throw std::runtime_error(cudaGetErrorString(status));
            }
        } else {
            result.data = static_cast<T*>(std::malloc(result.size * sizeof(T)));

            if (result.data == nullptr) {
                throw std::bad_alloc{};
            }

            std::memcpy(result.data, values.data(), result.size * sizeof(T));
        }

        return result;
    }

    Tensor(Tensor<T, deviceType, Rank>&& other): data{other.data}, size{other.size}, dim{other.dim}{
        other.data = nullptr; 
    }

    Tensor(Tensor<T, deviceType, Rank>& other): data{nullptr}, size{other.size}, dim{other.dim}{
        if constexpr (deviceType == DeviceType::Device){
            cudaMemcpy(data, other.data, other.size * sizeof(T), cudaMemcpyDeviceToDevice); 
        }else{
            memcpy(data, other.data, other.size * sizeof(T)); 
        }
    }

    Tensor& operator=(Tensor<T, deviceType, Rank>&& other){
        std::swap(data, other.data);
        std::swap(size, other.size);  
        std::swap(dim, other.dim); 
        
        return *this; 
    }

    Tensor& operator=(const Tensor<T, deviceType, Rank>& other){
        Tensor tmp{other}; 
        *this = std::move(tmp); 
        return *this;
    }

    ~Tensor(){
        if constexpr (deviceType == DeviceType::Device) { 
            cudaFree(data); 
        } else { 
            free(data); 
        }
    }
}; 

// Implementation of Tesnor that borrows data from another tensor   
template<typename T, DeviceType deviceType, int Rank>
struct BorrowedTensor { 
    const T* __restrict__ data;
    size_t size; 
    
    Dimension<Rank> dim; 
    
    DeviceType type{deviceType}; 

    BorrowedTensor(const T* data, const Dimension<Rank>& dim, size_t size): data{data}, dim{dim}, size{size} {};

    BorrowedTensor(const Tensor<T, deviceType, Rank>& tensor): data{tensor.data}, size{tensor.size}, dim{tensor.dim}, type{tensor.type}{}
};

template<typename T, DeviceType deviceType, int Rank>
struct MutableBorrowedTensor : BorrowedTensor<T, deviceType, Rank>
{
    // Holds a mutable version of the data pointer, allowing for modification of the underlying data.
    T* __restrict__ mutable_data;

    using Base = BorrowedTensor<T, deviceType, Rank>;

    MutableBorrowedTensor(T* data, const Dimension<Rank>& dim, size_t size): Base{data, dim, size}, mutable_data{data} {}

    MutableBorrowedTensor(Tensor<T, deviceType, Rank>& tensor): Base{tensor}, mutable_data{tensor.data} {}
};

} // namespace Tensor 

constexpr Tensor::DeviceType T_DEVICE = Tensor::DeviceType::Device; 
constexpr Tensor::DeviceType T_HOST = Tensor::DeviceType::Host;
