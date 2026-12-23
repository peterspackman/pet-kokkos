add_executable(mace_test_golden test_golden.cpp)
target_link_libraries(mace_test_golden PRIVATE mace_polar::mace_polar nlohmann_json::nlohmann_json mace_polar_warnings)

add_executable(mace_test_fd test_fd.cpp)
target_link_libraries(mace_test_fd PRIVATE mace_polar::mace_polar nlohmann_json::nlohmann_json mace_polar_warnings)

add_executable(mace_test_edge_cases test_edge_cases.cpp)
target_link_libraries(mace_test_edge_cases PRIVATE mace_polar::mace_polar mace_polar_warnings)

set(_mace_models "${PROJECT_SOURCE_DIR}/models")
set(_mace_goldens "${CMAKE_CURRENT_SOURCE_DIR}")

if(EXISTS "${_mace_models}/mace-polar-1-s.safetensors" AND
   EXISTS "${_mace_models}/mace-off23-small.safetensors")
    add_test(NAME mace_edge_cases
        COMMAND mace_test_edge_cases
            "${_mace_models}/mace-polar-1-s.json"
            "${_mace_models}/mace-polar-1-s.safetensors"
            "${_mace_models}/mace-off23-small.json"
            "${_mace_models}/mace-off23-small.safetensors")
endif()

foreach(_m IN ITEMS
    "polar_1_s:mace-polar-1-s"
    "polar_1_m:mace-polar-1-m"
    "polar_1_l:mace-polar-1-l"
    "off23_small:mace-off23-small"
    "off23_medium:mace-off23-medium"
    "off23_large:mace-off23-large"
    "omat_0_medium:mace-omat-0-medium")
    string(REPLACE ":" ";" _parts "${_m}")
    list(GET _parts 0 _tag)
    list(GET _parts 1 _file)
    if(EXISTS "${_mace_models}/${_file}.safetensors" AND
       EXISTS "${_mace_goldens}/golden_${_tag}.json")
        add_test(NAME "mace_golden_${_tag}"
            COMMAND mace_test_golden
                "${_mace_models}/${_file}.json"
                "${_mace_models}/${_file}.safetensors"
                "${_mace_goldens}/golden_${_tag}.json")
        add_test(NAME "mace_fd_${_tag}"
            COMMAND mace_test_fd
                "${_mace_models}/${_file}.json"
                "${_mace_models}/${_file}.safetensors"
                "${_mace_goldens}/golden_${_tag}.json")
    endif()
endforeach()
