# Builds the on-device Google Test binary (PRD §10.2).
# Cross-compiled with the NDK toolchain, pushed to /data/local/tmp, run via adb.
cmake_minimum_required(VERSION 3.18)
project(vectordb_tests LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(ENGINE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../android/src/main/cpp/vectordb)

# Google Test (vendored under third_party/). Test-only dependency.
set(gtest_force_shared_crt OFF CACHE BOOL "" FORCE)
add_subdirectory(third_party/googletest EXCLUDE_FROM_ALL)

# All engine sources, including the FFI bridge (exercised by test_ffi.cpp).
file(GLOB_RECURSE ENGINE_SOURCES CONFIGURE_DEPENDS ${ENGINE_DIR}/*.cpp)

file(GLOB_RECURSE UNIT_SOURCES CONFIGURE_DEPENDS
  ${CMAKE_CURRENT_SOURCE_DIR}/unit/*.cpp)

add_executable(vectordb_tests ${UNIT_SOURCES} ${ENGINE_SOURCES})
target_include_directories(vectordb_tests PRIVATE ${ENGINE_DIR})
target_link_libraries(vectordb_tests PRIVATE gtest gtest_main)

# Engine code must stay warning-clean; gtest headers are not our concern here.
target_compile_options(vectordb_tests PRIVATE -Wall -Wextra -O2)
