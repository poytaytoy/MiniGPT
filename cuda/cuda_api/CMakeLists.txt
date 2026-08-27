cmake_minimum_required(VERSION 3.24)

set(CMAKE_CXX_COMPILER clang++-18)
set(CMAKE_CUDA_COMPILER "/usr/local/cuda/bin/nvcc")
set(CMAKE_CUDA_HOST_COMPILER clang++-18)

project(CUDA_API LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CUDA_STANDARD 23)

find_package(CUDAToolkit REQUIRED)

# Specify the target GPU architecture
set(CMAKE_CUDA_ARCHITECTURES 89)

file(GLOB_RECURSE CUDA_SOURCES CONFIGURE_DEPENDS "./src/*.cu")

# Create a library to be linked against
add_library(cuda_api STATIC ${CUDA_SOURCES})

target_compile_options(cuda_api PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--enable-tile>
)

target_include_directories(cuda_api PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(cuda_api PRIVATE CUDA::cublas)

# (Optional) Enable separable compilation if referencing device code across files
set_target_properties(cuda_api PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    POSITION_INDEPENDENT_CODE ON
    ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib 
)

install(TARGETS cuda_api
    ARCHIVE DESTINATION lib
)
