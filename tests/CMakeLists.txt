add_executable(test_golden test_golden.cpp)
target_link_libraries(test_golden PRIVATE mace_polar::mace_polar nlohmann_json::nlohmann_json mace_polar_warnings)

add_executable(test_fd test_fd.cpp)
target_link_libraries(test_fd PRIVATE mace_polar::mace_polar nlohmann_json::nlohmann_json mace_polar_warnings)

add_test(NAME golden_polar_1_s
    COMMAND test_golden
        "${PROJECT_SOURCE_DIR}/models/mace-polar-1-s.json"
        "${PROJECT_SOURCE_DIR}/models/mace-polar-1-s.safetensors"
        "${PROJECT_SOURCE_DIR}/tests/golden_polar_1_s.json")

add_test(NAME golden_polar_1_m
    COMMAND test_golden
        "${PROJECT_SOURCE_DIR}/models/mace-polar-1-m.json"
        "${PROJECT_SOURCE_DIR}/models/mace-polar-1-m.safetensors"
        "${PROJECT_SOURCE_DIR}/tests/golden_polar_1_m.json")

add_test(NAME fd_polar_1_s
    COMMAND test_fd
        "${PROJECT_SOURCE_DIR}/models/mace-polar-1-s.json"
        "${PROJECT_SOURCE_DIR}/models/mace-polar-1-s.safetensors"
        "${PROJECT_SOURCE_DIR}/tests/golden_polar_1_s.json")

add_test(NAME fd_polar_1_m
    COMMAND test_fd
        "${PROJECT_SOURCE_DIR}/models/mace-polar-1-m.json"
        "${PROJECT_SOURCE_DIR}/models/mace-polar-1-m.safetensors"
        "${PROJECT_SOURCE_DIR}/tests/golden_polar_1_m.json")

if(EXISTS "${PROJECT_SOURCE_DIR}/models/mace-polar-1-l.safetensors")
    add_test(NAME golden_polar_1_l
        COMMAND test_golden
            "${PROJECT_SOURCE_DIR}/models/mace-polar-1-l.json"
            "${PROJECT_SOURCE_DIR}/models/mace-polar-1-l.safetensors"
            "${PROJECT_SOURCE_DIR}/tests/golden_polar_1_l.json")
    add_test(NAME fd_polar_1_l
        COMMAND test_fd
            "${PROJECT_SOURCE_DIR}/models/mace-polar-1-l.json"
            "${PROJECT_SOURCE_DIR}/models/mace-polar-1-l.safetensors"
            "${PROJECT_SOURCE_DIR}/tests/golden_polar_1_l.json")
endif()
