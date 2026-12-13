cmake_minimum_required(VERSION 3.24)
project(julietta LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

find_package(Python3 REQUIRED COMPONENTS Interpreter Development.Module)

# pybind11 (path hinted by setup.py via -Dpybind11_DIR)
find_package(pybind11 CONFIG REQUIRED)

option(JULIETTA_CUDA "Build with CUDA kernels" ON)
option(JULIETTA_REQUIRE_CUDA "Fail instead of falling back to a CPU build" OFF)
if(DEFINED ENV{JULIETTA_DISABLE_CUDA} AND NOT "$ENV{JULIETTA_DISABLE_CUDA}" STREQUAL "0" AND NOT "$ENV{JULIETTA_DISABLE_CUDA}" STREQUAL "")
  set(JULIETTA_CUDA OFF)
  message(STATUS "JULIETTA_DISABLE_CUDA set -> CPU-only build")
endif()

if(JULIETTA_REQUIRE_CUDA AND NOT JULIETTA_CUDA)
  message(FATAL_ERROR "Cannot require and disable CUDA in the same build")
endif()
if(JULIETTA_CUDA AND NOT JULIETTA_REQUIRE_CUDA)
  include(CheckLanguage)
  check_language(CUDA)
  if(NOT CMAKE_CUDA_COMPILER)
    message(STATUS "CUDA compiler not found -> CPU-only build")
    set(JULIETTA_CUDA OFF)
  endif()
endif()

if(JULIETTA_CUDA)
  # choose architectures BEFORE enable_language(CUDA), otherwise CMake
  # initializes CMAKE_CUDA_ARCHITECTURES to the compiler default and the
  # user override below would never apply
  if(DEFINED ENV{JULIETTA_CUDA_ARCH} AND NOT "$ENV{JULIETTA_CUDA_ARCH}" STREQUAL "")
    set(CMAKE_CUDA_ARCHITECTURES "$ENV{JULIETTA_CUDA_ARCH}" CACHE STRING "" FORCE)
  elseif(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    # portable default: SASS for Turing/Ampere + compute_75 PTX so newer GPUs
    # (Ada, Blackwell, ...) work via driver JIT
    set(CMAKE_CUDA_ARCHITECTURES "75-real;75-virtual;86-real" CACHE STRING "" FORCE)
  endif()
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  add_compile_definitions(JULIETTA_CUDA)
  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  message(STATUS "Julietta CUDA enabled (architectures: ${CMAKE_CUDA_ARCHITECTURES})")
endif()

pybind11_add_module(_core MODULE
  src/bindings.cpp
  src/tensor.cpp
  src/autograd.cpp
  src/ops.cpp
  src/cpu_kernels.cpp
  src/optim.cpp
  src/cuda_dispatch.cpp
)
target_include_directories(_core PRIVATE include)
if(NOT DEFINED JULIETTA_VERSION)
  set(JULIETTA_VERSION "0+local")
endif()
target_compile_definitions(_core PRIVATE JULIETTA_VERSION="${JULIETTA_VERSION}")
if(JULIETTA_CUDA)
  target_sources(_core PRIVATE src/cuda/kernels.cu)
  # A CUDA wheel must also import on hosts without a toolkit or a GPU.
  set_target_properties(_core PROPERTIES CUDA_RUNTIME_LIBRARY Static)
  target_link_libraries(_core PRIVATE CUDA::cudart_static)
endif()

find_package(OpenMP)
if(OpenMP_CXX_FOUND)
  target_link_libraries(_core PRIVATE OpenMP::OpenMP_CXX)
endif()

if(MSVC)
  # host-compiler-only flags: bare /options confuse nvcc when forwarded raw
  target_compile_options(_core PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:/O2 /EHsc /bigobj /Zc:__cplusplus>)
endif()

set_target_properties(_core PROPERTIES
  OUTPUT_NAME "_core"
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/julietta"
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/julietta"
)
