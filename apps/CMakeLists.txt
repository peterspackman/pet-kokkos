# Command-line tools. Off when mlip-kokkos is consumed as a subproject.

add_executable(mlip_eval mlip_eval.cpp)
set_target_properties(mlip_eval PROPERTIES OUTPUT_NAME mlip-eval)
target_link_libraries(mlip_eval PRIVATE mlip::kokkos nlohmann_json::nlohmann_json mlip_warnings)

if(MLIP_INSTALL)
    include(GNUInstallDirs)
    install(TARGETS mlip_eval RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
endif()

if(MLIP_ENABLE_PET)
    add_executable(pet_eval pet_eval.cpp)
    set_target_properties(pet_eval PROPERTIES OUTPUT_NAME pet-eval)
    target_link_libraries(pet_eval PRIVATE pet::kokkos mlip_warnings)

    add_executable(pet_batch_probe batch_probe.cpp)
    set_target_properties(pet_batch_probe PROPERTIES OUTPUT_NAME pet-batch-probe)
    target_link_libraries(pet_batch_probe PRIVATE pet::kokkos mlip_warnings)

    if(MLIP_INSTALL)
        install(TARGETS pet_eval RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
    endif()
endif()

if(MLIP_ENABLE_MACE)
    add_executable(mace_polar_eval mace_polar_eval.cpp)
    set_target_properties(mace_polar_eval PROPERTIES OUTPUT_NAME mace-eval)
    target_link_libraries(mace_polar_eval PRIVATE mace::kokkos nlohmann_json::nlohmann_json mlip_warnings)

    if(MLIP_INSTALL)
        install(TARGETS mace_polar_eval RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
    endif()
endif()
