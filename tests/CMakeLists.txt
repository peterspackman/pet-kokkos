add_executable(test_golden test_golden.cpp)
target_link_libraries(test_golden PRIVATE mace_polar::mace_polar nlohmann_json::nlohmann_json mace_polar_warnings)

add_executable(test_fd test_fd.cpp)
target_link_libraries(test_fd PRIVATE mace_polar::mace_polar nlohmann_json::nlohmann_json mace_polar_warnings)

add_executable(test_edge_cases test_edge_cases.cpp)
target_link_libraries(test_edge_cases PRIVATE mace_polar::mace_polar mace_polar_warnings)
if(EXISTS "${PROJECT_SOURCE_DIR}/models/mace-polar-1-s.safetensors" AND
   EXISTS "${PROJECT_SOURCE_DIR}/models/mace-off23-small.safetensors")
    add_test(NAME edge_cases
        COMMAND test_edge_cases
            "${PROJECT_SOURCE_DIR}/models/mace-polar-1-s.json"
            "${PROJECT_SOURCE_DIR}/models/mace-polar-1-s.safetensors"
            "${PROJECT_SOURCE_DIR}/models/mace-off23-small.json"
            "${PROJECT_SOURCE_DIR}/models/mace-off23-small.safetensors")
endif()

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

foreach(_m IN ITEMS
    "off23_small:mace-off23-small"
    "off23_medium:mace-off23-medium"
    "off23_large:mace-off23-large"
    "omat_0_medium:mace-omat-0-medium")
    string(REPLACE ":" ";" _parts "${_m}")
    list(GET _parts 0 _tag)
    list(GET _parts 1 _file)
    if(EXISTS "${PROJECT_SOURCE_DIR}/models/${_file}.safetensors" AND
       EXISTS "${PROJECT_SOURCE_DIR}/tests/golden_${_tag}.json")
        add_test(NAME "golden_${_tag}"
            COMMAND test_golden
                "${PROJECT_SOURCE_DIR}/models/${_file}.json"
                "${PROJECT_SOURCE_DIR}/models/${_file}.safetensors"
                "${PROJECT_SOURCE_DIR}/tests/golden_${_tag}.json")
        add_test(NAME "fd_${_tag}"
            COMMAND test_fd
                "${PROJECT_SOURCE_DIR}/models/${_file}.json"
                "${PROJECT_SOURCE_DIR}/models/${_file}.safetensors"
                "${PROJECT_SOURCE_DIR}/tests/golden_${_tag}.json")
    endif()
endforeach()
