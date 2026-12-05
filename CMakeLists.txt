cmake_minimum_required(VERSION 3.20)
project(bssn_solver CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_FLAGS_RELEASE "-O3")

option(NATIVE "Optimise for this machine's CPU (-march=native)" ON)
# -ffp-contract=off keeps floating point results identical between the serial
# and the MPI+OpenMP builds, so we can compare fields bit for bit.
add_compile_options(-Wall -Wextra -ffp-contract=off)
if(NATIVE)
  include(CheckCXXCompilerFlag)
  check_cxx_compiler_flag(-march=native HAS_MARCH_NATIVE)
  if(HAS_MARCH_NATIVE)
    add_compile_options(-march=native)
  endif()
endif()

find_package(MPI REQUIRED COMPONENTS CXX)
find_package(OpenMP REQUIRED COMPONENTS CXX)

set(SOLVER_SOURCES
  src/main.cpp
  src/core/par.cpp src/core/params.cpp
  src/mesh/grid.cpp src/mesh/decomp.cpp src/mesh/halo.cpp src/mesh/boundary.cpp
  src/time/rk4.cpp
  src/output/norms.cpp src/output/fields_io.cpp src/output/run_log.cpp src/output/psi4_file.cpp
  src/output/horizon_file.cpp
  src/driver/simulation.cpp src/driver/tracker.cpp
  src/physics/wave/wave.cpp
  src/physics/bssn/bssn.cpp src/physics/bssn/point_derivs.cpp src/physics/bssn/algebraic.cpp
  src/physics/bssn/adm.cpp src/physics/bssn/sommerfeld.cpp src/physics/bssn/psi4.cpp src/physics/bssn/horizon.cpp
  src/physics/bssn/initial_data/gauge_wave.cpp src/physics/bssn/initial_data/flat_noise.cpp
  src/physics/bssn/initial_data/puncture.cpp src/physics/bssn/initial_data/pulse.cpp)

# Parallel solver: MPI between processes, OpenMP threads inside each.
add_executable(bssn_mpi ${SOLVER_SOURCES})
target_include_directories(bssn_mpi PRIVATE src)
target_link_libraries(bssn_mpi PRIVATE MPI::MPI_CXX OpenMP::OpenMP_CXX)

# Serial baseline T(1): the same code with no MPI and no OpenMP.
add_executable(bssn_serial ${SOLVER_SOURCES})
target_include_directories(bssn_serial PRIVATE src)
target_compile_definitions(bssn_serial PRIVATE NO_MPI)
target_compile_options(bssn_serial PRIVATE -Wno-unknown-pragmas)

enable_testing()
add_subdirectory(tests)
