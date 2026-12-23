cmake_minimum_required(VERSION 3.18)

project(mace_polar_kokkos
    VERSION 0.1.0
    DESCRIPTION "Standalone C++/Kokkos inference and analytic-gradient library for MACE-POLAR-1"
    LANGUAGES CXX)

if(NOT CMAKE_CXX_STANDARD)
    set(CMAKE_CXX_STANDARD 20)
endif()
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    set(MACE_POLAR_IS_TOP_LEVEL ON)
else()
    set(MACE_POLAR_IS_TOP_LEVEL OFF)
endif()

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(MACE_POLAR_BUILD_TESTS "Build tests" ${MACE_POLAR_IS_TOP_LEVEL})
option(MACE_POLAR_BUILD_APPS  "Build CLI apps" ${MACE_POLAR_IS_TOP_LEVEL})
option(MACE_POLAR_ARCH_NATIVE "Optimize host code with -march=native" ON)
option(MACE_POLAR_USE_BLAS    "Use CBLAS on host builds when available" ON)
option(MACE_POLAR_HOST_OPENMP "Enable OpenMP host space on GPU builds" ON)

set(MACE_POLAR_BACKEND "serial" CACHE STRING "Kokkos backend: serial, openmp, threads, cuda, hip")
set_property(CACHE MACE_POLAR_BACKEND PROPERTY STRINGS serial openmp threads cuda hip)

if(TARGET Kokkos::kokkos)
    foreach(dev CUDA HIP OPENMP THREADS)
        if(Kokkos_ENABLE_${dev} OR "${dev}" IN_LIST Kokkos_DEVICES)
            string(TOLOWER ${dev} MACE_POLAR_BACKEND)
            break()
        endif()
    endforeach()
    set(MACE_POLAR_BACKEND ${MACE_POLAR_BACKEND} CACHE STRING "Kokkos backend" FORCE)
endif()

# Precision mode:
#   fp64  : Net=double, Real=double (exact reference / validation)
#   mixed : Net=float,  Real=double (fast GPU network, fp64 geometry & accumulation)
#   fp32  : Net=float,  Real=float
set(MACE_POLAR_PRECISION "fp64" CACHE STRING "Precision: fp64 | mixed | fp32")
set_property(CACHE MACE_POLAR_PRECISION PROPERTY STRINGS fp64 mixed fp32)

set(MACE_POLAR_WITH_FFT "AUTO" CACHE STRING "Use KokkosFFT for PME: AUTO | ON | OFF")
set_property(CACHE MACE_POLAR_WITH_FFT PROPERTY STRINGS AUTO ON OFF)

if(MACE_POLAR_ARCH_NATIVE AND NOT MACE_POLAR_BACKEND STREQUAL "cuda")
    include(CheckCXXCompilerFlag)
    check_cxx_compiler_flag(-march=native MACE_POLAR_HAS_MARCH_NATIVE)
    if(MACE_POLAR_HAS_MARCH_NATIVE)
        add_compile_options(-march=native)
    endif()
endif()

# --- CPM ---------------------------------------------------------------------
if(NOT DEFINED ENV{CPM_SOURCE_CACHE} AND EXISTS "$ENV{HOME}/.cache/CPM")
    set(CPM_SOURCE_CACHE "$ENV{HOME}/.cache/CPM" CACHE PATH "CPM source cache")
endif()

set(CPM_DOWNLOAD_VERSION 0.40.8)
if(NOT EXISTS "${CMAKE_BINARY_DIR}/cmake/CPM.cmake")
    if(EXISTS "${CPM_SOURCE_CACHE}/cpm/CPM_${CPM_DOWNLOAD_VERSION}.cmake")
        configure_file(
            "${CPM_SOURCE_CACHE}/cpm/CPM_${CPM_DOWNLOAD_VERSION}.cmake"
            "${CMAKE_BINARY_DIR}/cmake/CPM.cmake" COPYONLY)
    else()
        file(DOWNLOAD
            "https://github.com/cpm-cmake/CPM.cmake/releases/download/v${CPM_DOWNLOAD_VERSION}/CPM.cmake"
            "${CMAKE_BINARY_DIR}/cmake/CPM.cmake")
    endif()
endif()
include(${CMAKE_BINARY_DIR}/cmake/CPM.cmake)

# --- Kokkos ------------------------------------------------------------------
if(NOT TARGET Kokkos::kokkos)
    set(Kokkos_ENABLE_SERIAL  ON  CACHE BOOL "" FORCE)
    set(Kokkos_ENABLE_OPENMP  OFF CACHE BOOL "" FORCE)
    set(Kokkos_ENABLE_CUDA    OFF CACHE BOOL "" FORCE)
    set(Kokkos_ENABLE_HIP     OFF CACHE BOOL "" FORCE)
    set(Kokkos_ENABLE_THREADS OFF CACHE BOOL "" FORCE)

    if(MACE_POLAR_BACKEND STREQUAL "openmp")
        set(Kokkos_ENABLE_OPENMP ON CACHE BOOL "" FORCE)
    elseif(MACE_POLAR_BACKEND STREQUAL "threads")
        set(Kokkos_ENABLE_THREADS ON CACHE BOOL "" FORCE)
    elseif(MACE_POLAR_BACKEND STREQUAL "cuda")
        set(Kokkos_ENABLE_CUDA           ON CACHE BOOL "" FORCE)
        set(Kokkos_ENABLE_CUDA_LAMBDA    ON CACHE BOOL "" FORCE)
        set(Kokkos_ENABLE_CUDA_CONSTEXPR ON CACHE BOOL "" FORCE)
        set(Kokkos_ENABLE_OPENMP         ${MACE_POLAR_HOST_OPENMP} CACHE BOOL "" FORCE)
    elseif(MACE_POLAR_BACKEND STREQUAL "hip")
        set(Kokkos_ENABLE_HIP    ON CACHE BOOL "" FORCE)
        set(Kokkos_ENABLE_OPENMP ${MACE_POLAR_HOST_OPENMP} CACHE BOOL "" FORCE)
    elseif(NOT MACE_POLAR_BACKEND STREQUAL "serial")
        message(FATAL_ERROR "MACE_POLAR_BACKEND must be one of: serial, openmp, threads, cuda, hip")
    endif()

    CPMAddPackage(
        NAME Kokkos
        GITHUB_REPOSITORY kokkos/kokkos
        GIT_TAG 5.2.2
    )
else()
    message(STATUS "mace-polar-kokkos: using consumer's Kokkos::kokkos (${MACE_POLAR_BACKEND})")
endif()

# --- nlohmann/json -----------------------------------------------------------
if(NOT TARGET nlohmann_json::nlohmann_json)
    CPMAddPackage(
        NAME nlohmann_json
        VERSION 3.11.3
        GITHUB_REPOSITORY nlohmann/json
        OPTIONS "JSON_BuildTests OFF"
    )
endif()

# --- Optional KokkosFFT (for PME) --------------------------------------------
set(MACE_POLAR_HAVE_FFT OFF)
if(NOT MACE_POLAR_WITH_FFT STREQUAL "OFF")
    if(TARGET KokkosFFT::common)
        set(MACE_POLAR_HAVE_FFT ON)
    else()
        # Only enable automatically on CUDA/HIP or when pocketfft/FFTW is present
        if(MACE_POLAR_WITH_FFT STREQUAL "ON")
            CPMAddPackage(
                NAME KokkosFFT
                GITHUB_REPOSITORY kokkos/kokkos-fft
                GIT_TAG v0.4.0
                OPTIONS "KokkosFFT_ENABLE_TESTS OFF" "KokkosFFT_ENABLE_EXAMPLES OFF"
            )
            if(KokkosFFT_ADDED)
                set(MACE_POLAR_HAVE_FFT ON)
            endif()
        endif()
    endif()
endif()

# --- Warnings ----------------------------------------------------------------
add_library(mace_polar_warnings INTERFACE)
if(NOT MSVC)
    target_compile_options(mace_polar_warnings INTERFACE
        -Wall -Wextra -Wno-unused-parameter -Wno-sign-compare)
endif()
if(MACE_POLAR_BACKEND STREQUAL "hip")
    target_compile_options(mace_polar_warnings INTERFACE -munsafe-fp-atomics)
endif()

add_subdirectory(src)

if(MACE_POLAR_BUILD_APPS)
    add_subdirectory(apps)
endif()

if(MACE_POLAR_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

message(STATUS "mace-polar-kokkos ${PROJECT_VERSION}")
message(STATUS "  backend    : ${MACE_POLAR_BACKEND}")
message(STATUS "  precision  : ${MACE_POLAR_PRECISION}")
message(STATUS "  build type : ${CMAKE_BUILD_TYPE}")
message(STATUS "  fft/pme    : ${MACE_POLAR_HAVE_FFT}")
