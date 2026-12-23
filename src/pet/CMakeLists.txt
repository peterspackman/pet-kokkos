# The PET network static library. Shared Kokkos/SafeTensors/BLAS/extxyz live in mlip::core.
add_library(pet_kokkos STATIC
    model.cpp
    ops.cpp
    neighbors.cpp
    device_neighbors.cpp
    attention.cpp
    feedforward.cpp
    residual.cpp
    forces.cpp
    hvp.cpp
    device_geometry.cpp
    device_cell_list.cpp
    calculator.cpp
    d3.cpp
    d3_data.cpp
    checkpoint.cpp
    io/extxyz.cpp
    ozaki.cpp
    gemm_lowp.cpp
    vesin_neighbors.cpp
    fused_gemm.cpp
    fused_gemm_hip.cpp
)
add_library(pet::kokkos ALIAS pet_kokkos)

target_include_directories(pet_kokkos PUBLIC
    $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

target_link_libraries(pet_kokkos
    PUBLIC  mlip::core
    PRIVATE pet_warnings
)

set_target_properties(pet_kokkos PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_compile_features(pet_kokkos PUBLIC cxx_std_17)

# Precision defines (PUBLIC so consumers see the same Net/Real types).
if(PET_PRECISION STREQUAL "fp32")
    target_compile_definitions(pet_kokkos PUBLIC PET_KOKKOS_FP32)
elseif(PET_PRECISION STREQUAL "fp64")
    target_compile_definitions(pet_kokkos PUBLIC PET_KOKKOS_FP64)
elseif(NOT PET_PRECISION STREQUAL "mixed")
    message(FATAL_ERROR "PET_PRECISION must be one of: mixed, fp32, fp64")
endif()

# CUTLASS (optional, CUDA only).
if(PET_HAVE_CUTLASS)
    target_include_directories(pet_kokkos SYSTEM PRIVATE ${cutlass_SOURCE_DIR}/include)
    target_compile_definitions(pet_kokkos PRIVATE PET_HAVE_CUTLASS)
endif()

# vesin (optional).
if(PET_HAVE_VESIN)
    target_link_libraries(pet_kokkos PUBLIC vesin::vesin)
    target_compile_definitions(pet_kokkos PUBLIC PET_HAVE_VESIN)
endif()

target_compile_definitions(pet_kokkos PRIVATE
    PET_KOKKOS_MODEL_DIR="${PROJECT_SOURCE_DIR}/models")

if(PET_INSTALL)
    include(GNUInstallDirs)
    install(TARGETS pet_kokkos
            ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
            LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
    install(DIRECTORY ${PROJECT_SOURCE_DIR}/include/pet
            DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
endif()
