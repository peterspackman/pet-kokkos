# PET test suite.
#
# Model weights are not in this repository, so the tests that need one SKIP
# rather than fail when it is absent -- a fresh clone must still produce a green
# run. Put a <name>.json / <name>.safetensors pair anywhere on the model search
# path (PET_MODEL_DIR, ./models, ~/.local/share/pet/models, this tree's models/)
# and they start running.

CPMAddPackage(
    NAME Catch2
    GITHUB_REPOSITORY catchorg/Catch2
    VERSION 3.5.2
)

add_executable(pet_tests
    test_main.cpp
    test_neighbors.cpp
    test_io.cpp
    test_golden.cpp
    test_fd.cpp
    test_determinism.cpp
    test_device_vs_host.cpp
    test_ozaki.cpp
    test_gemm_modes.cpp
    test_cell_list.cpp
    test_edges.cpp
    test_hvp.cpp
    test_d3.cpp
    test_d3_calc.cpp
    test_smooth_attention.cpp
)

target_link_libraries(pet_tests PRIVATE
    pet_kokkos
    pet_warnings
    Catch2::Catch2
    nlohmann_json::nlohmann_json
)

target_include_directories(pet_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_definitions(pet_tests PRIVATE
    PET_TEST_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/golden")

add_test(NAME pet_neighbors    COMMAND pet_tests "[neighbors]")
add_test(NAME pet_io           COMMAND pet_tests "[io]")
add_test(NAME pet_golden       COMMAND pet_tests "[golden]")
add_test(NAME pet_finite_diff  COMMAND pet_tests "[fd]")
add_test(NAME pet_determinism  COMMAND pet_tests "[determinism]")
add_test(NAME pet_paths_agree  COMMAND pet_tests "[paths]")
add_test(NAME pet_ozaki        COMMAND pet_tests "[ozaki]")
add_test(NAME pet_gemm_modes   COMMAND pet_tests "[gemm]")
add_test(NAME pet_cell_list    COMMAND pet_tests "[cells]")
add_test(NAME pet_edges        COMMAND pet_tests "[edges]")
add_test(NAME pet_hvp          COMMAND pet_tests "[hvp]")
add_test(NAME pet_d3           COMMAND pet_tests "[d3]")
add_test(NAME pet_smooth_attention COMMAND pet_tests "[smooth]")

set_tests_properties(pet_finite_diff PROPERTIES TIMEOUT 900)
set_tests_properties(pet_golden pet_determinism pet_paths_agree PROPERTIES TIMEOUT 600)
