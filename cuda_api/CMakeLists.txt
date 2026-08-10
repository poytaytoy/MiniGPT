cmake_minimum_required(VERSION 3.24)

set(CMAKE_CUDA_COMPILER "/usr/local/cuda/bin/nvcc")

# Enable CUDA along with standard CXX
project(CUDA_API LANGUAGES CXX CUDA)

# Specify the target GPU architecture
set(CMAKE_CUDA_ARCHITECTURES 89)

# Enforce standard C++ and CUDA language features
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CUDA_STANDARD 20)

file(GLOB_RECURSE CUDA_SOURCES CONFIGURE_DEPENDS "./src/*.cu")

# Create a library to be linked against
add_library(cuda_api STATIC ${CUDA_SOURCES})
target_include_directories(cuda_api PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)

# (Optional) Enable separable compilation if referencing device code across files
set_target_properties(cuda_api PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    POSITION_INDEPENDENT_CODE ON
    ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib 
)

install(TARGETS cuda_api
    ARCHIVE DESTINATION lib
)