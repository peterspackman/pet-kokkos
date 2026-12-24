# MLIP-KK: unified pair_style mlip / mlip/kk (and aliases pet / pet/kk) backed
# by mlip-kk (PET, MACE, and MACE-POLAR). Installed by
# mlip-kk/lammps/patch_lammps.sh.
#
#   MLIP_KK_DIR  the mlip-kk source tree (default: the one that patched this tree)
#
# With PKG_KOKKOS, mlip-kk builds on LAMMPS's Kokkos for its target device,
# and pair_style mlip/kk (pet/kk) keeps every step resident on device (C++17 is
# sufficient). Without PKG_KOKKOS, mlip-kk fetches Kokkos 5: set MLIP_BACKEND
# (cuda, hip, openmp, serial) and CMAKE_CXX_STANDARD=20. Other mlip-kk
# options (MLIP_PRECISION, MLIP_ENABLE_PET, MLIP_ENABLE_MACE, MLIP_WITH_CUTLASS,
# MLIP_WITH_FFT, ...) pass through transparently.
set(MLIP_KK_DIR "@MLIP_KK_DIR@" CACHE PATH "mlip-kk source tree")
if(NOT EXISTS "${MLIP_KK_DIR}/CMakeLists.txt")
  message(FATAL_ERROR "MLIP-KK: MLIP_KK_DIR (${MLIP_KK_DIR}) is not an mlip-kk source tree")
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
# with PKG_KOKKOS=ON mlip-kk shares LAMMPS's Kokkos target automatically.
add_subdirectory(${MLIP_KK_DIR} ${CMAKE_BINARY_DIR}/mlip-kk)
target_link_libraries(lammps PRIVATE mlip::kk)
