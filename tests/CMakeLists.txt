# Run with:  source env.sh && ctest --test-dir build --output-on-failure
foreach(t wave_convergence wave_parallel_match gauge_wave_convergence bssn_parallel_match)
  add_test(NAME ${t} COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/check.sh ${t} ${CMAKE_BINARY_DIR} ${CMAKE_SOURCE_DIR})
endforeach()
