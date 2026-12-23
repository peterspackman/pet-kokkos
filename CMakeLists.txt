# mlip-kokkos — pure C++/Kokkos inference & analytic gradients for machine-learning
# interatomic potentials (PET, MACE, and MACE-POLAR), with no libtorch at runtime.
#
# Kokkos and nlohmann/json are fetched via CPM unless the consumer already provides them.
cmake_minimum_required(VERSION 3.18)

project(mlip_kokkos
    VERSION 0.1.0
    DESCRIPTION "Unified Kokkos inference library for PET, MACE, and MACE-POLAR MLIPs"
    LANGUAGES CXX)

if(NOT CMAKE_CXX_STANDARD)
    set(CMAKE_CXX_STANDARD 20)
endif()
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    set(MLIP_IS_TOP_LEVEL ON)
else()
    set(MLIP_IS_TOP_LEVEL OFF)
endif()

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# --- options -----------------------------------------------------------------

option(MLIP_ENABLE_PET     "Build the PET backend (pet::kokkos)"                 ON)
option(MLIP_ENABLE_MACE    "Build the MACE / MACE-POLAR backend (mace::kokkos)"  ON)
option(MLIP_BUILD_TESTS    "Build the test suite"                                ${MLIP_IS_TOP_LEVEL})
option(MLIP_BUILD_APPS     "Build the command-line tools"                        ${MLIP_IS_TOP_LEVEL})
option(MLIP_INSTALL        "Install the libraries and headers"                   ${MLIP_IS_TOP_LEVEL})
option(MLIP_BUILD_METATOMIC "Build the metatomic plugin (requires MLIP_ENABLE_PET)" OFF)
option(MLIP_BUILD_PYTHON    "Build the Python module (requires MLIP_ENABLE_PET)"    OFF)

set(MLIP_WITH_VESIN   "AUTO" CACHE STRING "Use vesin for PET host neighbour lists: AUTO | ON | OFF")
set_property(CACHE MLIP_WITH_VESIN PROPERTY STRINGS AUTO ON OFF)
set(MLIP_WITH_CUTLASS "AUTO" CACHE STRING "Fused PET GEMM kernels on CUTLASS (CUDA only): AUTO | ON | OFF")
set_property(CACHE MLIP_WITH_CUTLASS PROPERTY STRINGS AUTO ON OFF)
set(MLIP_WITH_FFT "AUTO" CACHE STRING "KokkosFFT smooth-PME for MACE-POLAR electrostatics: AUTO | ON | OFF")
set_property(CACHE MLIP_WITH_FFT PROPERTY STRINGS AUTO ON OFF)

option(MLIP_ARCH_NATIVE "Optimize for the building machine's CPU (-march=native)" ON)
option(MLIP_USE_BLAS    "Host builds: route GEMMs through CBLAS when available"   ON)
option(MLIP_HOST_OPENMP "GPU builds: enable OpenMP for the Kokkos host space"     ON)

# Backward-compatible backend / precision fallback when consumed via legacy vars
set(_mlip_default_backend "serial")
if(DEFINED PET_BACKEND AND NOT PET_BACKEND STREQUAL "")
    set(_mlip_default_backend "${PET_BACKEND}")
elseif(DEFINED MACE_POLAR_BACKEND AND NOT MACE_POLAR_BACKEND STREQUAL "")
    set(_mlip_default_backend "${MACE_POLAR_BACKEND}")
endif()
set(MLIP_BACKEND "${_mlip_default_backend}" CACHE STRING "Kokkos backend: serial, openmp, threads, cuda, hip")
set_property(CACHE MLIP_BACKEND PROPERTY STRINGS serial openmp threads cuda hip)

if(TARGET Kokkos::kokkos)
    foreach(dev CUDA HIP OPENMP THREADS)
        if(Kokkos_ENABLE_${dev} OR "${dev}" IN_LIST Kokkos_DEVICES)
            string(TOLOWER ${dev} MLIP_BACKEND)
            break()
        endif()
    endforeach()
    set(MLIP_BACKEND ${MLIP_BACKEND} CACHE STRING "Kokkos backend" FORCE)
endif()

set(_mlip_default_precision "mixed")
if(DEFINED PET_PRECISION AND NOT PET_PRECISION STREQUAL "")
    set(_mlip_default_precision "${PET_PRECISION}")
elseif(DEFINED MACE_POLAR_PRECISION AND NOT MACE_POLAR_PRECISION STREQUAL "")
    set(_mlip_default_precision "${MACE_POLAR_PRECISION}")
endif()
set(MLIP_PRECISION "${_mlip_default_precision}" CACHE STRING "Precision: mixed | fp32 | fp64")
set_property(CACHE MLIP_PRECISION PROPERTY STRINGS mixed fp32 fp64)

if(NOT MLIP_PRECISION MATCHES "^(mixed|fp32|fp64)$")
    message(FATAL_ERROR "MLIP_PRECISION must be one of: mixed, fp32, fp64 (got '${MLIP_PRECISION}')")
endif()

# Mirror unified options into backend-specific variables expected by sub-CMakeLists
set(PET_BACKEND          "${MLIP_BACKEND}")
set(PET_PRECISION        "${MLIP_PRECISION}")
set(PET_USE_BLAS         "${MLIP_USE_BLAS}")
set(PET_HOST_OPENMP      "${MLIP_HOST_OPENMP}")
set(PET_INSTALL          "${MLIP_INSTALL}")
set(PET_BUILD_METATOMIC  "${MLIP_BUILD_METATOMIC}")
set(MACE_POLAR_BACKEND   "${MLIP_BACKEND}")
set(MACE_POLAR_PRECISION "${MLIP_PRECISION}")
set(MACE_POLAR_USE_BLAS  "${MLIP_USE_BLAS}")

if(MLIP_ARCH_NATIVE AND NOT MLIP_BACKEND STREQUAL "cuda")
    include(CheckCXXCompilerFlag)
    check_cxx_compiler_flag(-march=native MLIP_HAS_MARCH_NATIVE)
    if(MLIP_HAS_MARCH_NATIVE)
        add_compile_options(-march=native)
    endif()
endif()

# --- CPM ---------------------------------------------------------------------

set(CPM_DOWNLOAD_VERSION 0.40.8)
if(NOT EXISTS "${CMAKE_BINARY_DIR}/cmake/CPM.cmake")
    file(DOWNLOAD
        "https://github.com/cpm-cmake/CPM.cmake/releases/download/v${CPM_DOWNLOAD_VERSION}/CPM.cmake"
        "${CMAKE_BINARY_DIR}/cmake/CPM.cmake")
endif()
include(${CMAKE_BINARY_DIR}/cmake/CPM.cmake)

# --- Kokkos ------------------------------------------------------------------

if(NOT TARGET Kokkos::kokkos)
    set(Kokkos_ENABLE_SERIAL  ON  CACHE BOOL "" FORCE)
    set(Kokkos_ENABLE_OPENMP  OFF CACHE BOOL "" FORCE)
    set(Kokkos_ENABLE_CUDA    OFF CACHE BOOL "" FORCE)
    set(Kokkos_ENABLE_HIP     OFF CACHE BOOL "" FORCE)
    set(Kokkos_ENABLE_THREADS OFF CACHE BOOL "" FORCE)

    if(MLIP_BACKEND STREQUAL "openmp")
        set(Kokkos_ENABLE_OPENMP ON CACHE BOOL "" FORCE)
    elseif(MLIP_BACKEND STREQUAL "threads")
        set(Kokkos_ENABLE_THREADS ON CACHE BOOL "" FORCE)
    elseif(MLIP_BACKEND STREQUAL "cuda")
        set(Kokkos_ENABLE_CUDA           ON CACHE BOOL "" FORCE)
        set(Kokkos_ENABLE_CUDA_LAMBDA    ON CACHE BOOL "" FORCE)
        set(Kokkos_ENABLE_CUDA_CONSTEXPR ON CACHE BOOL "" FORCE)
        set(Kokkos_ENABLE_OPENMP         ${MLIP_HOST_OPENMP} CACHE BOOL "" FORCE)
    elseif(MLIP_BACKEND STREQUAL "hip")
        set(Kokkos_ENABLE_HIP    ON CACHE BOOL "" FORCE)
        set(Kokkos_ENABLE_OPENMP ${MLIP_HOST_OPENMP} CACHE BOOL "" FORCE)
    elseif(NOT MLIP_BACKEND STREQUAL "serial")
        message(FATAL_ERROR "MLIP_BACKEND must be one of: serial, openmp, threads, cuda, hip")
    endif()

    CPMAddPackage(
        NAME Kokkos
        GITHUB_REPOSITORY kokkos/kokkos
        GIT_TAG 5.2.2
    )
else()
    message(STATUS "mlip-kokkos: using consumer's Kokkos::kokkos (${MLIP_BACKEND})")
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

# --- CUTLASS (optional, PET + CUDA) -----------------------------------------

set(PET_HAVE_CUTLASS OFF)
if(MLIP_ENABLE_PET AND MLIP_BACKEND STREQUAL "cuda" AND NOT MLIP_WITH_CUTLASS STREQUAL "OFF")
    CPMAddPackage(
        NAME cutlass
        GITHUB_REPOSITORY NVIDIA/cutlass
        GIT_TAG v4.8.0
        DOWNLOAD_ONLY YES
    )
    if(cutlass_ADDED)
        set(PET_HAVE_CUTLASS ON)
        message(STATUS "mlip-kokkos: fused PET GEMMs on CUTLASS from ${cutlass_SOURCE_DIR}")
    elseif(MLIP_WITH_CUTLASS STREQUAL "ON")
        message(FATAL_ERROR "mlip-kokkos: MLIP_WITH_CUTLASS=ON but CUTLASS could not be fetched")
    endif()
endif()

# --- vesin (optional, PET) ---------------------------------------------------

set(PET_HAVE_VESIN OFF)
if(MLIP_ENABLE_PET AND NOT MLIP_WITH_VESIN STREQUAL "OFF")
    list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
    if(MLIP_WITH_VESIN STREQUAL "ON")
        find_package(Vesin REQUIRED)
    else()
        find_package(Vesin QUIET)
    endif()
    if(Vesin_FOUND)
        set(PET_HAVE_VESIN ON)
        message(STATUS "mlip-kokkos: vesin neighbour lists from ${Vesin_LIBRARY}")
    elseif(MLIP_WITH_VESIN STREQUAL "AUTO")
        message(STATUS "mlip-kokkos: vesin not found; using built-in host neighbour search")
    endif()
endif()

# --- KokkosFFT (optional, MACE-POLAR smooth-PME) -----------------------------

set(MACE_POLAR_HAVE_FFT OFF)
if(MLIP_ENABLE_MACE AND NOT MLIP_WITH_FFT STREQUAL "OFF")
    if(TARGET KokkosFFT::fft)
        set(MACE_POLAR_HAVE_FFT ON)
        message(STATUS "mlip-kokkos: using consumer's KokkosFFT::fft for MACE-POLAR PME")
    else()
        # KokkosFFT v2.0 requires Kokkos >= 5.0 and C++20 (e.g. skipped under LAMMPS's bundled Kokkos 4.6)
        set(_mlip_fft_kokkos_ok ON)
        if(CMAKE_CXX_STANDARD LESS 20)
            set(_mlip_fft_kokkos_ok OFF)
        elseif(DEFINED Kokkos_VERSION AND Kokkos_VERSION VERSION_LESS 5.0.0)
            set(_mlip_fft_kokkos_ok OFF)
        endif()

        if(_mlip_fft_kokkos_ok)
            set(_mlip_fft_can_fetch OFF)
            if(MLIP_BACKEND STREQUAL "cuda")
                set(KokkosFFT_ENABLE_CUFFT ON  CACHE BOOL "" FORCE)
                set(KokkosFFT_ENABLE_FFTW  OFF CACHE BOOL "" FORCE)
                set(_mlip_fft_can_fetch ON)
            elseif(MLIP_BACKEND STREQUAL "hip")
                set(KokkosFFT_ENABLE_HIPFFT ON  CACHE BOOL "" FORCE)
                set(KokkosFFT_ENABLE_FFTW   OFF CACHE BOOL "" FORCE)
                set(_mlip_fft_can_fetch ON)
            else()
                find_package(PkgConfig QUIET)
                if(PkgConfig_FOUND)
                    pkg_check_modules(FFTW3 QUIET fftw3 fftw3f)
                endif()
                if(FFTW3_FOUND)
                    set(KokkosFFT_ENABLE_FFTW ON CACHE BOOL "" FORCE)
                    set(_mlip_fft_can_fetch ON)
                endif()
            endif()

            if(_mlip_fft_can_fetch)
                CPMAddPackage(
                    NAME KokkosFFT
                    GITHUB_REPOSITORY kokkos/kokkos-fft
                    GIT_TAG v2.0.0
                    OPTIONS
                        "KokkosFFT_ENABLE_INTERNAL_KOKKOS OFF"
                        "KokkosFFT_ENABLE_EXAMPLES OFF"
                        "KokkosFFT_ENABLE_TESTS OFF"
                        "KokkosFFT_ENABLE_BENCHMARK OFF"
                )
                if(TARGET KokkosFFT::fft)
                    set(MACE_POLAR_HAVE_FFT ON)
                    message(STATUS "mlip-kokkos: KokkosFFT v2.0.0 enabled for MACE-POLAR smooth-PME (${MLIP_BACKEND})")
                endif()
            endif()
        endif()

        if(NOT MACE_POLAR_HAVE_FFT)
            if(MLIP_WITH_FFT STREQUAL "ON")
                message(FATAL_ERROR "mlip-kokkos: MLIP_WITH_FFT=ON but KokkosFFT could not be enabled (requires Kokkos >= 5, C++20, and cuFFT/hipFFT/FFTW3)")
            else()
                message(STATUS "mlip-kokkos: KokkosFFT not enabled; MACE-POLAR will use direct Ewald")
            endif()
        endif()
    endif()
endif()

# --- warnings ----------------------------------------------------------------

add_library(mlip_warnings INTERFACE)
if(MSVC)
    target_compile_options(mlip_warnings INTERFACE /W3)
else()
    target_compile_options(mlip_warnings INTERFACE
        -Wall -Wextra -Wno-unused-parameter -Wno-sign-compare)
endif()
add_library(pet_warnings ALIAS mlip_warnings)
add_library(mace_polar_warnings ALIAS mlip_warnings)

# --- libraries, apps, bindings, tests ----------------------------------------

add_subdirectory(src)

if(MLIP_BUILD_APPS)
    add_subdirectory(apps)
endif()

if(MLIP_BUILD_METATOMIC)
    if(NOT MLIP_ENABLE_PET)
        message(FATAL_ERROR "MLIP_BUILD_METATOMIC=ON requires MLIP_ENABLE_PET=ON")
    endif()
    add_subdirectory(metatomic)
endif()

if(MLIP_BUILD_PYTHON)
    if(NOT MLIP_ENABLE_PET)
        message(FATAL_ERROR "MLIP_BUILD_PYTHON=ON requires MLIP_ENABLE_PET=ON")
    endif()
    add_subdirectory(python)
endif()

if(MLIP_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

# --- summary -----------------------------------------------------------------

message(STATUS "mlip-kokkos ${PROJECT_VERSION}")
message(STATUS "  backend    : ${MLIP_BACKEND}")
message(STATUS "  precision  : ${MLIP_PRECISION}")
message(STATUS "  build type : ${CMAKE_BUILD_TYPE}")
message(STATUS "  architectures : PET=${MLIP_ENABLE_PET}  MACE=${MLIP_ENABLE_MACE}")
message(STATUS "  tests      : ${MLIP_BUILD_TESTS}   apps: ${MLIP_BUILD_APPS}")
message(STATUS "  vesin      : ${PET_HAVE_VESIN}   cutlass: ${PET_HAVE_CUTLASS}   fft: ${MACE_POLAR_HAVE_FFT}")
message(STATUS "  metatomic  : ${MLIP_BUILD_METATOMIC}   python: ${MLIP_BUILD_PYTHON}")
