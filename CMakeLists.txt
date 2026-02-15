cmake_minimum_required(VERSION 3.18)
# give a name to the project
project(imageRectification LANGUAGES CXX CUDA) 

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)

# options
option(FULL_CPU_JACOBIAN "Enable full Jacobian computation on CPU" ON)
option(USE_OPENMP "Enable OpenMP for CPU parallelism" OFF)

if(FULL_CPU_JACOBIAN)
    message(STATUS "Full CPU Jacobian computation enabled")
    add_compile_definitions(FULL_CPU_JACOBIAN)
endif()

#if(USE_OPENMP)
#    find_package(OpenMP REQUIRED COMPONENTS CXX)
#    if(OpenMP_CXX_FOUND)
#        add_compile_definitions(USE_OPENMP)
#        link_libraries(OpenMP::OpenMP_CXX)

#        add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=${OpenMP_CXX_FLAGS}>)
#    endif()
#endif()

# find opencv
set(OpenCV_DIR "C:/OpenCV/")
find_package(OpenCV REQUIRED)

# check opencv version
if(${OpenCV_VERSION} VERSION_LESS 3.0.0)
  message(FATAL_ERROR “OpenCV version is not compatible : ${OpenCV_VERSION}”)
endif()

# include eigen
find_package(Eigen3 REQUIRED)
if(${EIGEN3_FOUND})
  message(STATUS "lib EIGEN3 found")
  message(STATUS "  version " ${EIGEN3_VERSION_STRING})
  message(STATUS "  include " ${EIGEN3_INCLUDE_DIR})
endif()

# compilation flags
if (CMAKE_CXX_COMPILER_ID STREQUAL "GNU" OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wall -g -O2 -std=c++17 -Wno-unused-function")
elseif (CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} /W4 /std:c++17")
endif()

add_compile_definitions(PLATFORM_WINDOWS)
add_compile_definitions(FMT_UNICODE=0)
# CUDA
if(CMAKE_CUDA_COMPILER)
    message(STATUS "CUDA compiler: ${CMAKE_CUDA_COMPILER}")
    message(STATUS "CUDA architectures: ${CMAKE_CUDA_ARCHITECTURES}")

    # Example flags
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Xcompiler -Wall")
endif()

# Further optimization
include(CheckCXXCompilerFlag)
check_cxx_compiler_flag("-mavx2" COMPILER_SUPPORTS_AVX2)
check_cxx_compiler_flag("-mfma" COMPILER_SUPPORTS_FMA)

# the files to compile
file(GLOB SRC_FILES
    "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/*.hpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/*.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cu"
)

# Collect all .cpp and .cu files in common
file(GLOB COMMON_CPP ${PROJECT_SOURCE_DIR}/common/*.cpp)
file(GLOB COMMON_CU ${PROJECT_SOURCE_DIR}/common/*.cu)

# Make available to children
set(COMMON_CPP "${COMMON_CPP}" CACHE INTERNAL "Common cpp files")
set(COMMON_CU "${COMMON_CU}" CACHE INTERNAL "Common cu files")
add_executable(imageRectification ${SRC_FILES} ${COMMON_CPP} ${COMMON_CU})

# dependecy
include_directories(${JPEG_INCLUDE_DIRS})
include_directories(${EIGEN3_INCLUDE_DIR})
target_include_directories(imageRectification PRIVATE
    "C:/Program Files (x86)/Eigen3/include/eigen3"
)

# Add include dirs
include_directories(
    ${PROJECT_SOURCE_DIR}/common
    ${PROJECT_SOURCE_DIR}/external/include
)

 target_compile_definitions(imageRectification PRIVATE
    $<$<CONFIG:Debug>:BUILD_DEBUG>
    $<$<CONFIG:Release>:BUILD_RELEASE>
)

# specify the dependencies  // important for make install
target_link_libraries(imageRectification cuda cudart cusolver)
target_link_libraries(imageRectification ${OpenCV_LIBS})
