cmake_minimum_required(VERSION 3.22)
project(gmor_trde_solver)

set(CMAKE_CXX_STANDARD 17)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

find_package(Eigen3 3.4 REQUIRED)
find_package(OpenMP REQUIRED)

find_package(pybind11 QUIET CONFIG)
if(NOT pybind11_FOUND)
    execute_process(
        COMMAND python3 -m pybind11 --cmakedir
        OUTPUT_VARIABLE pybind11_DIR
        OUTPUT_STRIP_TRAILING_WHITESPACE
        RESULT_VARIABLE pybind11_CMD_RESULT
    )
    if(NOT pybind11_CMD_RESULT EQUAL 0)
        message(FATAL_ERROR "pybind11 not found. Install with: pip install pybind11")
    endif()
    find_package(pybind11 REQUIRED CONFIG PATHS ${pybind11_DIR})
endif()

set(SRC_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/..)
set(GMOR_TRDE_SOURCES
    ${SRC_ROOT}/src/gmor.cpp
    ${SRC_ROOT}/src/trde.cpp
    ${SRC_ROOT}/src/gmor_trde_bind.cpp
)

pybind11_add_module(gmor_trde_solver ${GMOR_TRDE_SOURCES})
target_include_directories(gmor_trde_solver PRIVATE ${SRC_ROOT}/include)
target_link_libraries(gmor_trde_solver PRIVATE Eigen3::Eigen OpenMP::OpenMP_CXX)

set(PIPELINE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../../eval)
set_target_properties(gmor_trde_solver PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${PIPELINE_DIR})

message(STATUS "gmor_trde_solver.so will be placed in: ${PIPELINE_DIR}")
