find_package(Python3 REQUIRED COMPONENTS Interpreter)

# Reuse the existing end-to-end TAE cases without rebuilding unrelated test
# operators.
add_executable(
  sirius_native_tae_unittest
  src/sirius_extension_entry.cpp
  test/cpp/utils/sirius_extension_loader.cpp
  test/cpp/exec/execution_evidence_unittest.cpp
  test/cpp/integration/test_gpu_execution_tae_scan.cpp
  test/cpp/utils/sirius_test_env.cpp)
target_compile_features(sirius_native_tae_unittest PRIVATE cxx_std_20)
target_include_directories(
  sirius_native_tae_unittest
  PRIVATE "${SIRIUS_DUCKDB_SOURCE_DIR}/third_party/catch"
          "${CMAKE_CURRENT_SOURCE_DIR}/test/cpp"
          "${CMAKE_CURRENT_SOURCE_DIR}/src"
          "${CMAKE_CURRENT_SOURCE_DIR}/src"
          "${CMAKE_CURRENT_SOURCE_DIR}/src/compression/simpatico_codegen/src"
          "${CMAKE_CURRENT_SOURCE_DIR}/tae-scanner/include")
target_compile_definitions(
  sirius_native_tae_unittest
  PRIVATE SIRIUS_PROJECT_ROOT="${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(sirius_native_tae_unittest
                      PRIVATE sirius_core duckdb_static Threads::Threads)
sirius_link_duckdb_extensions(sirius_native_tae_unittest PRIVATE)

# Control/credit tests need neither a GPU nor DuckDB initialization. The C
# consumer below separately proves the real static dependency/link boundary.
add_executable(
  sirius_exact_decimal_unittest
  test/cpp/exec/execution_evidence_unittest.cpp
  test/cpp/embedding/test_exact_decimal.cpp
  test/cpp/embedding/test_decimal_aggregate.cpp)
target_compile_features(sirius_exact_decimal_unittest PRIVATE cxx_std_20)
target_include_directories(
  sirius_exact_decimal_unittest
  PRIVATE "${SIRIUS_DUCKDB_SOURCE_DIR}/third_party/catch"
          "${CMAKE_CURRENT_SOURCE_DIR}/src")

add_executable(sirius_exact_decimal_benchmark EXCLUDE_FROM_ALL
               bench/mo_exact_decimal.cpp)
target_compile_features(sirius_exact_decimal_benchmark PRIVATE cxx_std_20)
target_include_directories(sirius_exact_decimal_benchmark
                           PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_link_libraries(sirius_exact_decimal_benchmark PRIVATE sirius_core)

add_executable(
  sirius_native_control_unittest
  test/cpp/exec/execution_evidence_unittest.cpp
  test/cpp/embedding/test_native_control.cpp
  test/cpp/exec/test_multi_index_priority_queue.cpp
  test/cpp/embedding/test_native_input.cpp
  test/cpp/embedding/test_tae_demand.cpp
  test/cpp/embedding/test_native_result.cpp
  src/embedding/control.cpp
  src/embedding/input.cpp
  src/embedding/tae_demand.cpp
  src/embedding/result.cpp)
target_compile_features(sirius_native_control_unittest PRIVATE cxx_std_20)
target_include_directories(
  sirius_native_control_unittest
  PRIVATE "${SIRIUS_DUCKDB_SOURCE_DIR}/third_party/catch"
          "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_link_libraries(sirius_native_control_unittest PRIVATE Threads::Threads)
add_executable(sirius_c_smoke test/cpp/embedding/c_smoke.c)
add_executable(sirius_native_result_integration
               test/cpp/embedding/native_result_integration.cpp)
target_compile_features(sirius_native_result_integration PRIVATE cxx_std_20)
target_include_directories(
  sirius_native_result_integration
  PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src"
          "${SIRIUS_SUBSTRAIT_DIR}/third_party"
          "${SIRIUS_SUBSTRAIT_DIR}/third_party/substrait")
target_link_libraries(sirius_native_result_integration PRIVATE Sirius::embed
                                                               Threads::Threads)
add_executable(
  sirius_native_numeric_unittest test/cpp/exec/execution_evidence_unittest.cpp
                                 test/cpp/embedding/test_native_numeric.cpp)
target_compile_features(sirius_native_numeric_unittest PRIVATE cxx_std_20)
target_include_directories(
  sirius_native_numeric_unittest
  PRIVATE "${SIRIUS_DUCKDB_SOURCE_DIR}/third_party/catch"
          "${SIRIUS_SUBSTRAIT_DIR}/third_party"
          "${SIRIUS_SUBSTRAIT_DIR}/third_party/substrait")
target_link_libraries(sirius_native_numeric_unittest PRIVATE Sirius::embed
                                                             Threads::Threads)

add_executable(
  sirius_native_binding_unittest
  test/cpp/exec/execution_evidence_unittest.cpp
  test/cpp/embedding/test_native_binding.cpp
  test/cpp/embedding/test_decimal_import.cpp
  substrait/test/c/test_extension_import.cpp
  test/cpp/expression/test_function_id.cpp
  test/cpp/helper/test_logical_type.cpp
  src/embedding/plan.cpp)
target_compile_features(sirius_native_binding_unittest PRIVATE cxx_std_20)
target_include_directories(
  sirius_native_binding_unittest
  PRIVATE "${SIRIUS_DUCKDB_SOURCE_DIR}/third_party/catch"
          "${SIRIUS_SUBSTRAIT_DIR}/src/include"
          "${CMAKE_CURRENT_SOURCE_DIR}/src"
          "${CMAKE_CURRENT_SOURCE_DIR}/tae-scanner/include"
          "${SIRIUS_SUBSTRAIT_DIR}/third_party"
          "${SIRIUS_SUBSTRAIT_DIR}/third_party/substrait")
target_link_libraries(sirius_native_binding_unittest PRIVATE sirius_core
                                                             Threads::Threads)
add_executable(
  sirius_native_gpu_unittest
  test/cpp/exec/execution_evidence_unittest.cpp
  test/cpp/embedding/test_native_gpu.cpp
  test/cpp/embedding/test_native_admission.cpp
  test/cpp/embedding/test_native_result_codec.cpp
  test/cpp/embedding/test_exact_decimal_gpu.cpp
  test/cpp/embedding/test_decimal_expression_gpu.cpp
  test/cpp/embedding/test_decimal_aggregate_gpu.cpp
  test/cpp/embedding/test_general_ci_gpu.cpp
  test/cpp/embedding/test_tae_gpu.cpp
  src/embedding/c_api.cpp)
target_compile_features(sirius_native_gpu_unittest PRIVATE cxx_std_20)
target_include_directories(
  sirius_native_gpu_unittest
  PRIVATE "${SIRIUS_DUCKDB_SOURCE_DIR}/third_party/catch"
          "${CMAKE_CURRENT_SOURCE_DIR}/test/cpp"
          "${SIRIUS_SUBSTRAIT_DIR}/src/include"
          "${SIRIUS_SUBSTRAIT_DIR}/third_party"
          "${SIRIUS_SUBSTRAIT_DIR}/third_party/substrait"
          "${CMAKE_CURRENT_SOURCE_DIR}/tae-scanner/include"
          "${CMAKE_CURRENT_SOURCE_DIR}/src"
          "${CMAKE_CURRENT_SOURCE_DIR}/src/compression/simpatico_codegen/src")
target_compile_definitions(
  sirius_native_gpu_unittest
  PRIVATE SIRIUS_PROJECT_ROOT="${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(sirius_native_gpu_unittest
                      PRIVATE sirius_core duckdb_static Threads::Threads)
set_target_properties(sirius_c_smoke PROPERTIES C_STANDARD 99 LINKER_LANGUAGE
                                                              CXX)
target_link_libraries(sirius_c_smoke PRIVATE Sirius::embed)
set_property(
  TARGET sirius_c_smoke
  APPEND
  PROPERTY
    LINK_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/scripts/export_embed_link.py"
    "${CMAKE_CURRENT_SOURCE_DIR}/proto/matrixone/sirius/numeric/v1/exact_decimal.proto"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/sirius_c.h")
add_custom_command(
  TARGET sirius_c_smoke
  POST_BUILD
  COMMAND
    "${Python3_EXECUTABLE}"
    "${CMAKE_CURRENT_SOURCE_DIR}/scripts/export_embed_link.py" --ninja
    "${CMAKE_MAKE_PROGRAM}" --build "${CMAKE_BINARY_DIR}" --consumer
    "$<TARGET_FILE:sirius_c_smoke>" --header
    "${CMAKE_CURRENT_SOURCE_DIR}/src/sirius_c.h" --output
    "${CMAKE_CURRENT_BINARY_DIR}/embedding-sdk"
  VERBATIM)

target_sources(
  sirius_native_control_unittest
  PRIVATE test/cpp/embedding/test_native_execution_stats.cpp
          src/embedding/execution_stats.cpp)

# Match the standalone engine's Catch2 v3 runner and dependency headers.
foreach(
  target
  sirius_native_tae_unittest sirius_exact_decimal_unittest
  sirius_native_control_unittest sirius_native_binding_unittest
  sirius_native_gpu_unittest sirius_native_numeric_unittest)
  target_include_directories(${target} BEFORE
                             PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/test/cpp")
  target_link_libraries(${target} PRIVATE Catch2::Catch2)
endforeach()
target_include_directories(
  sirius_native_control_unittest
  PRIVATE "${SIRIUS_DUCKDB_SOURCE_DIR}/src/include"
          "${CMAKE_CURRENT_SOURCE_DIR}/include")
foreach(target sirius_native_binding_unittest sirius_native_gpu_unittest)
  sirius_link_duckdb_extensions(${target} PRIVATE)
endforeach()
