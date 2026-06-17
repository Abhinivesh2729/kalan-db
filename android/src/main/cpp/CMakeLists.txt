# VectorDB native engine build.
# Produces libvectordb.so, bundled into the APK by the Flutter Android Gradle plugin.
cmake_minimum_required(VERSION 3.18)

project(vectordb LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# ---- Engine source -----------------------------------------------------------
# Every .cpp under vectordb/ is part of the engine. Globbing keeps the build in
# sync as milestones add modules (hnsw/, bm25/, etc.).
file(GLOB_RECURSE VECTORDB_SOURCES CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/vectordb/*.cpp"
)

add_library(vectordb SHARED ${VECTORDB_SOURCES})

target_include_directories(vectordb PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/vectordb"
)

# Dart FFI lookups require the symbols to be exported and the lib to be loadable.
target_compile_definitions(vectordb PUBLIC DART_SHARED_LIB)

# ---- Warnings (zero-warning policy per PRD §10.1) ----------------------------
target_compile_options(vectordb PRIVATE
  -Wall -Wextra -Werror
)

# ---- Release optimisation (PRD §10.1: -O3 -DNDEBUG -flto) --------------------
target_compile_options(vectordb PRIVATE
  $<$<CONFIG:Release>:-O3 -DNDEBUG -flto>
)
target_link_options(vectordb PRIVATE
  $<$<CONFIG:Release>:-flto>
)

if (ANDROID)
  # Android 15+ requires 16 KB max page size alignment for shared libs.
  target_link_options(vectordb PRIVATE "-Wl,-z,max-page-size=16384")
endif()
