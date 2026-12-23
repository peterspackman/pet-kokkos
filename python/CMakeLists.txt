# The Python package's compiled module, mlip_kokkos._core (nanobind).
# Carries mlip-kokkos (PET, MACE, MACE-POLAR, D3) and Kokkos inside, symbols hidden.

option(MLIP_PYTHON_NVIDIA_WHEELS "Find the CUDA libraries in NVIDIA's pip wheels" OFF)
if(PET_PYTHON_NVIDIA_WHEELS)
    set(MLIP_PYTHON_NVIDIA_WHEELS ON)
endif()

find_package(Python 3.9 REQUIRED COMPONENTS Interpreter Development.Module ${SKBUILD_SABI_COMPONENT})
execute_process(
    COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
    OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE nanobind_ROOT)
find_package(nanobind CONFIG REQUIRED)

# NOMINSIZE: avoid -Os, which nvcc_wrapper rejects on CUDA builds.
nanobind_add_module(_core NB_STATIC STABLE_ABI NOMINSIZE core.cpp)
target_link_libraries(_core PRIVATE mlip::kokkos mlip_warnings)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_link_options(_core PRIVATE "LINKER:--exclude-libs,ALL")
endif()
if(MLIP_PYTHON_NVIDIA_WHEELS)
    set(_nv "$ORIGIN/../nvidia")
    set_target_properties(_core PROPERTIES INSTALL_RPATH
        "${_nv}/cublas/lib;${_nv}/cuda_runtime/lib;${_nv}/cu13/lib")
endif()

install(TARGETS _core LIBRARY DESTINATION mlip_kokkos COMPONENT python)
if(MLIP_BUILD_METATOMIC)
    install(TARGETS pet_metatomic LIBRARY DESTINATION mlip_kokkos COMPONENT python)
endif()
