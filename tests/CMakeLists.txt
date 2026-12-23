if(MLIP_ENABLE_PET)
    add_subdirectory(pet)
endif()

if(MLIP_ENABLE_MACE)
    add_subdirectory(mace)
endif()

add_executable(test_mlip_facade test_mlip_facade.cpp)
target_link_libraries(test_mlip_facade PRIVATE
    mlip::kokkos
    nlohmann_json::nlohmann_json
    mlip_warnings
)
target_compile_definitions(test_mlip_facade PRIVATE
    MLIP_TEST_MODELS_DIR="${PROJECT_SOURCE_DIR}/models"
    MLIP_TEST_MACE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/mace"
    MLIP_TEST_PET_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/pet/golden"
)
add_test(NAME mlip_facade COMMAND test_mlip_facade)
