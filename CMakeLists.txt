cmake_minimum_required(VERSION 3.20)
project(AiCompiler LANGUAGES CXX C)

set(CMAKE_CXX_STANDARD 17 CACHE STRING "C++ standard")
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(LLVM_BUILD_DIR "${CMAKE_SOURCE_DIR}/../llvm-project/build" CACHE PATH "Path to llvm-project build directory")

set(_mlir_candidate_build_dirs
  "${LLVM_BUILD_DIR}"
  "${CMAKE_SOURCE_DIR}/../llvm-project/llvm-project/build"
  "${CMAKE_SOURCE_DIR}/../llvm-project/build"
)

if(NOT DEFINED MLIR_DIR)
  foreach(_candidate_dir IN LISTS _mlir_candidate_build_dirs)
    if(EXISTS "${_candidate_dir}/lib/cmake/mlir")
      set(MLIR_DIR "${_candidate_dir}/lib/cmake/mlir" CACHE PATH "Path to MLIR CMake config" FORCE)
      break()
    endif()
  endforeach()
endif()

if(NOT DEFINED LLVM_DIR)
  foreach(_candidate_dir IN LISTS _mlir_candidate_build_dirs)
    if(EXISTS "${_candidate_dir}/lib/cmake/llvm")
      set(LLVM_DIR "${_candidate_dir}/lib/cmake/llvm" CACHE PATH "Path to LLVM CMake config" FORCE)
      break()
    endif()
  endforeach()
endif()

find_package(MLIR REQUIRED CONFIG)
find_package(LLVM REQUIRED CONFIG)

message(STATUS "Using MLIRConfig.cmake in: ${MLIR_DIR}")
message(STATUS "Using LLVMConfig.cmake in: ${LLVM_DIR}")

list(APPEND CMAKE_MODULE_PATH "${LLVM_CMAKE_DIR}")
list(APPEND CMAKE_MODULE_PATH "${MLIR_CMAKE_DIR}")
list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake/modules")

include(TableGen)
include(AddLLVM)
include(AddMLIR)
include(HandleLLVMOptions)

include_directories(${LLVM_INCLUDE_DIRS})
include_directories(${MLIR_INCLUDE_DIRS})
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)
include_directories(${CMAKE_CURRENT_BINARY_DIR}/include)
add_definitions(${LLVM_DEFINITIONS})

add_subdirectory(include)
add_subdirectory(lib)
add_subdirectory(tools)
