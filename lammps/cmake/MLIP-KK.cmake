# MLIP-KK: unified pair_style mlip / mlip/kk (and aliases pet / pet/kk) backed
# by mlip-kokkos (PET, MACE, and MACE-POLAR). Installed by
# mlip-kokkos/lammps/patch_lammps.sh.
#
#   MLIP_KOKKOS_DIR  the mlip-kokkos source tree (default: the one that patched this tree)
#
# With PKG_KOKKOS, mlip-kokkos builds on LAMMPS's Kokkos for its target device,
# and pair_style mlip/kk (pet/kk) keeps every step resident on device (C++17 is
# sufficient). Without PKG_KOKKOS, mlip-kokkos fetches Kokkos 5: set MLIP_BACKEND
# (cuda, hip, openmp, serial) and CMAKE_CXX_STANDARD=20. Other mlip-kokkos
# options (MLIP_PRECISION, MLIP_ENABLE_PET, MLIP_ENABLE_MACE, MLIP_WITH_CUTLASS,
# MLIP_WITH_FFT, ...) pass through transparently.
set(MLIP_KOKKOS_DIR "@MLIP_KOKKOS_DIR@" CACHE PATH "mlip-kokkos source tree")
if(NOT EXISTS "${MLIP_KOKKOS_DIR}/CMakeLists.txt")
  message(FATAL_ERROR "MLIP-KK: MLIP_KOKKOS_DIR (${MLIP_KOKKOS_DIR}) is not an mlip-kokkos source tree")
endif()
if(NOT PKG_KOKKOS AND CMAKE_CXX_STANDARD LESS 20)
  message(FATAL_ERROR "MLIP-KK without PKG_KOKKOS fetches Kokkos 5: needs -D CMAKE_CXX_STANDARD=20")
endif()
set(MLIP_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(MLIP_BUILD_APPS OFF CACHE BOOL "" FORCE)
set(MLIP_INSTALL OFF CACHE BOOL "" FORCE)
set(MLIP_BUILD_PYTHON OFF CACHE BOOL "" FORCE)
set(MLIP_BUILD_METATOMIC OFF CACHE BOOL "" FORCE)

# Included right after the KOKKOS package (patch_lammps.sh puts it there), so
# with PKG_KOKKOS=ON mlip-kokkos shares LAMMPS's Kokkos target automatically.
add_subdirectory(${MLIP_KOKKOS_DIR} ${CMAKE_BINARY_DIR}/mlip-kokkos)
target_link_libraries(lammps PRIVATE mlip::kokkos)
