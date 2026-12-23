# ML-MLIP: unified pair_style mlip / mlip/kk (and pet / pet/kk) on mlip-kokkos.
# Installed by mlip-kokkos/lammps/patch_lammps.sh.
set(MLIP_KOKKOS_DIR "@MLIP_KOKKOS_DIR@" CACHE PATH "mlip-kokkos source tree")
if(NOT EXISTS "${MLIP_KOKKOS_DIR}/CMakeLists.txt")
  message(FATAL_ERROR "ML-MLIP: MLIP_KOKKOS_DIR (${MLIP_KOKKOS_DIR}) is not an mlip-kokkos source tree")
endif()
if(NOT PKG_KOKKOS AND CMAKE_CXX_STANDARD LESS 20)
  message(FATAL_ERROR "ML-MLIP without PKG_KOKKOS fetches Kokkos 5: needs -D CMAKE_CXX_STANDARD=20")
endif()
set(MLIP_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(MLIP_BUILD_APPS OFF CACHE BOOL "" FORCE)
set(MLIP_INSTALL OFF CACHE BOOL "" FORCE)

# Included after the KOKKOS package so with PKG_KOKKOS mlip-kokkos uses LAMMPS's Kokkos.
add_subdirectory(${MLIP_KOKKOS_DIR} ${CMAKE_BINARY_DIR}/mlip-kokkos)
target_link_libraries(lammps PRIVATE mlip::kokkos)
