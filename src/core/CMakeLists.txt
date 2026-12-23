add_library(mlip_core STATIC
    safetensors.cpp
    blas.cpp
    extxyz.cpp
)
add_library(mlip::core ALIAS mlip_core)

target_include_directories(mlip_core PUBLIC
    $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

target_link_libraries(mlip_core
    PUBLIC
        Kokkos::kokkos
        nlohmann_json::nlohmann_json
    PRIVATE
        mlip_warnings
)

set_target_properties(mlip_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_compile_features(mlip_core PUBLIC cxx_std_17)

if(MLIP_PRECISION STREQUAL "fp64")
    target_compile_definitions(mlip_core PUBLIC MLIP_FP64)
elseif(MLIP_PRECISION STREQUAL "fp32")
    target_compile_definitions(mlip_core PUBLIC MLIP_FP32)
endif()

# Shared vendor BLAS linkage for both PET and MACE / MACE-POLAR.
if(MLIP_BACKEND STREQUAL "cuda")
    find_package(CUDAToolkit REQUIRED)
    target_link_libraries(mlip_core PUBLIC CUDA::cublas CUDA::cublasLt)
    message(STATUS "mlip_core: vendor BLAS via cuBLAS / cuBLASLt")
elseif(MLIP_BACKEND STREQUAL "hip")
    find_package(rocblas REQUIRED)
    target_link_libraries(mlip_core PUBLIC roc::rocblas)
    find_package(hipblaslt QUIET)
    if(hipblaslt_FOUND)
        target_link_libraries(mlip_core PUBLIC roc::hipblaslt)
        target_compile_definitions(mlip_core PUBLIC MLIP_HAVE_HIPBLASLT PET_HAVE_HIPBLASLT)
        message(STATUS "mlip_core: vendor BLAS via rocBLAS + hipBLASLt")
    else()
        message(STATUS "mlip_core: vendor BLAS via rocBLAS")
    endif()
else()
    set(_mlip_cblas FALSE)
    if(MLIP_USE_BLAS)
        find_package(BLAS QUIET)
        find_path(MLIP_CBLAS_INCLUDE_DIR cblas.h PATH_SUFFIXES openblas blis)
        if(BLAS_FOUND AND MLIP_CBLAS_INCLUDE_DIR)
            include(CheckFunctionExists)
            set(CMAKE_REQUIRED_LIBRARIES ${BLAS_LIBRARIES})
            check_function_exists(cblas_sgemm MLIP_BLAS_HAS_CBLAS)
            check_function_exists(openblas_set_num_threads MLIP_BLAS_HAS_OPENBLAS_THREADS)
            unset(CMAKE_REQUIRED_LIBRARIES)
            set(_mlip_cblas ${MLIP_BLAS_HAS_CBLAS})
        endif()
    endif()
    if(_mlip_cblas)
        target_link_libraries(mlip_core PUBLIC BLAS::BLAS)
        target_include_directories(mlip_core PUBLIC $<BUILD_INTERFACE:${MLIP_CBLAS_INCLUDE_DIR}>)
        target_compile_definitions(mlip_core PUBLIC MLIP_HAVE_CBLAS PET_HAVE_CBLAS MACE_POLAR_HAVE_CBLAS)
        if(MLIP_BLAS_HAS_OPENBLAS_THREADS)
            target_compile_definitions(mlip_core PUBLIC MLIP_HAVE_OPENBLAS_THREADS)
        endif()
        message(STATUS "mlip_core: vendor BLAS via CBLAS (${BLAS_LIBRARIES})")
    else()
        message(STATUS "mlip_core: portable Kokkos GEMM fallback (no CBLAS found or MLIP_USE_BLAS=OFF)")
    endif()
endif()

if(MLIP_INSTALL)
    include(GNUInstallDirs)
    install(TARGETS mlip_core
            ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
            LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
endif()
