add_library(mace_polar STATIC
    safetensors.cpp
    gemm.cpp
    neighbors.cpp
    checkpoint.cpp
    conv_tp.cpp
    ops.cpp
    electrostatics.cpp
    calculator.cpp
)
add_library(mace_polar::mace_polar ALIAS mace_polar)
add_library(mace::kokkos ALIAS mace_polar)

target_include_directories(mace_polar
    PUBLIC
        $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)

target_link_libraries(mace_polar
    PUBLIC
        Kokkos::kokkos
    PRIVATE
        nlohmann_json::nlohmann_json
        mace_polar_warnings
)

set_target_properties(mace_polar PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_compile_features(mace_polar PUBLIC cxx_std_20)

if(MACE_POLAR_PRECISION STREQUAL "fp64")
    target_compile_definitions(mace_polar PUBLIC MACE_POLAR_FP64)
elseif(MACE_POLAR_PRECISION STREQUAL "fp32")
    target_compile_definitions(mace_polar PUBLIC MACE_POLAR_FP32)
elseif(NOT MACE_POLAR_PRECISION STREQUAL "mixed")
    message(FATAL_ERROR "MACE_POLAR_PRECISION must be fp64, mixed, or fp32")
endif()

if(MACE_POLAR_BACKEND STREQUAL "cuda")
    find_package(CUDAToolkit REQUIRED)
    target_link_libraries(mace_polar PRIVATE CUDA::cublas)
elseif(MACE_POLAR_BACKEND STREQUAL "hip")
    find_package(rocblas REQUIRED)
    target_link_libraries(mace_polar PRIVATE roc::rocblas)
    target_compile_options(mace_polar PRIVATE -munsafe-fp-atomics)
elseif(MACE_POLAR_USE_BLAS)
    find_package(BLAS QUIET)
    if(BLAS_FOUND)
        find_path(CBLAS_INCLUDE_DIR cblas.h PATHS /usr/include /usr/include/x86_64-linux-gnu /usr/local/include)
        if(CBLAS_INCLUDE_DIR)
            message(STATUS "mace_polar: GEMM via CBLAS (${BLAS_LIBRARIES})")
            target_compile_definitions(mace_polar PRIVATE MACE_POLAR_HAVE_CBLAS)
            target_include_directories(mace_polar PRIVATE ${CBLAS_INCLUDE_DIR})
            target_link_libraries(mace_polar PRIVATE ${BLAS_LIBRARIES})
        endif()
    endif()
endif()

if(MACE_POLAR_HAVE_FFT)
    target_compile_definitions(mace_polar PUBLIC MACE_POLAR_HAVE_FFT)
    target_link_libraries(mace_polar PRIVATE KokkosFFT::common)
endif()

if(MLIP_INSTALL)
    include(GNUInstallDirs)
    install(TARGETS mace_polar
            ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
            LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
    install(DIRECTORY ${PROJECT_SOURCE_DIR}/include/mace_polar
            DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
endif()
