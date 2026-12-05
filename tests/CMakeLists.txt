# Run with:  source env.sh && ctest --test-dir build --output-on-failure
# The checks are described in docs/test_plan.md. "ctest -L fast" skips the
# slower ones (robust_stability, about a minute).

# Unit tests (AC6): serial, no MPI or OpenMP.
add_executable(unit_tests unit_tests.cpp
  ${PROJECT_SOURCE_DIR}/src/core/par.cpp ${PROJECT_SOURCE_DIR}/src/core/params.cpp
  ${PROJECT_SOURCE_DIR}/src/mesh/grid.cpp ${PROJECT_SOURCE_DIR}/src/mesh/decomp.cpp
  ${PROJECT_SOURCE_DIR}/src/mesh/boundary.cpp
  ${PROJECT_SOURCE_DIR}/src/physics/bssn/adm.cpp
  ${PROJECT_SOURCE_DIR}/src/physics/bssn/point_derivs.cpp
  ${PROJECT_SOURCE_DIR}/src/physics/bssn/psi4.cpp
  ${PROJECT_SOURCE_DIR}/src/physics/bssn/horizon.cpp
  ${PROJECT_SOURCE_DIR}/src/physics/bssn/initial_data/puncture.cpp)
target_include_directories(unit_tests PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_compile_definitions(unit_tests PRIVATE NO_MPI)
target_compile_options(unit_tests PRIVATE -Wno-unknown-pragmas)
add_test(NAME unit COMMAND unit_tests)
set_tests_properties(unit PROPERTIES LABELS fast)

# Regression checks (tests/check.sh).
foreach(t wave_convergence parallel_match gauge_wave_convergence gauge_wave_diag_convergence
          outer_pulse stop_on_nan robust_stability)
  add_test(NAME ${t} COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/check.sh ${t} ${CMAKE_BINARY_DIR} ${CMAKE_SOURCE_DIR})
  if(t STREQUAL robust_stability)
    set_tests_properties(${t} PROPERTIES LABELS slow)
  else()
    set_tests_properties(${t} PROPERTIES LABELS fast)
  endif()
endforeach()
