# Host build of the vdb_build tool (PRD §6). Links the same engine sources used
# at runtime so index construction matches query-time behaviour exactly.
cmake_minimum_required(VERSION 3.18)
project(vdb_build LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(ENGINE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../../../android/src/main/cpp/vectordb)

file(GLOB_RECURSE ENGINE_SOURCES CONFIGURE_DEPENDS ${ENGINE_DIR}/*.cpp)
list(FILTER ENGINE_SOURCES EXCLUDE REGEX "ffi_bridge\\.cpp$")

add_library(vdb_engine STATIC ${ENGINE_SOURCES})
target_include_directories(vdb_engine PUBLIC ${ENGINE_DIR})
target_compile_options(vdb_engine PRIVATE -Wall -Wextra -O2)

add_executable(vdb_build vdb_build.cpp)
target_link_libraries(vdb_build PRIVATE vdb_engine)

add_executable(vdb_query vdb_query.cpp)
target_link_libraries(vdb_query PRIVATE vdb_engine)
