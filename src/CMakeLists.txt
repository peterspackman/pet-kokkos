add_subdirectory(core)

if(MLIP_ENABLE_PET)
    add_subdirectory(pet)
endif()

if(MLIP_ENABLE_MACE)
    add_subdirectory(mace)
endif()

add_library(mlip_kokkos STATIC
    mlip/calculator.cpp
)
add_library(mlip::kokkos ALIAS mlip_kokkos)

target_include_directories(mlip_kokkos PUBLIC
    $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

target_link_libraries(mlip_kokkos
    PUBLIC
        mlip::core
    PRIVATE
        mlip_warnings
)

set_target_properties(mlip_kokkos PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_compile_features(mlip_kokkos PUBLIC cxx_std_20)

if(MLIP_ENABLE_PET)
    target_link_libraries(mlip_kokkos PUBLIC pet_kokkos)
    target_compile_definitions(mlip_kokkos PUBLIC MLIP_HAVE_PET)
endif()

if(MLIP_ENABLE_MACE)
    target_link_libraries(mlip_kokkos PUBLIC mace_polar)
    target_compile_definitions(mlip_kokkos PUBLIC MLIP_HAVE_MACE)
endif()

if(MLIP_INSTALL)
    include(GNUInstallDirs)
    install(TARGETS mlip_kokkos
            ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
            LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
    install(DIRECTORY ${PROJECT_SOURCE_DIR}/include/mlip
            DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
endif()
