cmake_minimum_required(VERSION 3.24)
project(HiTNeuralGIPlugin LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(CUDAToolkit REQUIRED)

set(TENSORRT_ROOT "" CACHE PATH "Root directory of TensorRT 10.x SDK (containing include/ and lib/)")
if(NOT TENSORRT_ROOT AND DEFINED ENV{TENSORRT_ROOT})
    set(TENSORRT_ROOT "$ENV{TENSORRT_ROOT}")
endif()
if(NOT TENSORRT_ROOT)
    message(FATAL_ERROR "Set -DTENSORRT_ROOT=/path/to/TensorRT-10.x (or env TENSORRT_ROOT)")
endif()

find_path(TENSORRT_INCLUDE_DIR NvInfer.h
    HINTS "${TENSORRT_ROOT}/include" "${TENSORRT_ROOT}/include/x86_64-linux-gnu"
    REQUIRED
)
find_library(TENSORRT_INFER_LIB NAMES nvinfer_10 nvinfer
    HINTS "${TENSORRT_ROOT}/lib" "${TENSORRT_ROOT}/lib/x64"
    REQUIRED
)

add_library(HiTNeuralGIPlugin SHARED HiTNeuralGIPlugin.cpp)
target_include_directories(HiTNeuralGIPlugin PRIVATE "${TENSORRT_INCLUDE_DIR}")
target_link_libraries(HiTNeuralGIPlugin PRIVATE "${TENSORRT_INFER_LIB}" CUDA::cudart)
if(WIN32)
    target_compile_definitions(HiTNeuralGIPlugin PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
endif()
set_target_properties(HiTNeuralGIPlugin PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_CURRENT_SOURCE_DIR}/bin"
    PREFIX ""
)
