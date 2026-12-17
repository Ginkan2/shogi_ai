cmake_minimum_required(VERSION 3.20)
project(shogi_ai VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(SHOGI_USE_NATIVE "Enable -march=native (AVX2/BMI2/POPCNT) for maximum speed" ON)
option(SHOGI_BUILD_TESTS "Build unit tests" ON)

add_library(shogi_compile_options INTERFACE)
target_compile_options(shogi_compile_options INTERFACE
    -Wall
    -Wextra
    -Wpedantic
    $<$<CONFIG:Release>:-O3>
    $<$<CONFIG:RelWithDebInfo>:-O3>
)

if(SHOGI_USE_NATIVE)
    target_compile_options(shogi_compile_options INTERFACE -march=native)
endif()

# Core Shogi library (board, bitboard, movegen, SFEN, zobrist)
add_library(shogi_core STATIC
    engine/src/core/bitboard.cpp
    engine/src/core/zobrist.cpp
    engine/src/core/position.cpp
    engine/src/core/movegen.cpp
)

target_include_directories(shogi_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/engine/include
)
target_link_libraries(shogi_core PUBLIC shogi_compile_options)

# Main engine executable
add_executable(shogi_engine
    engine/src/main.cpp
)
target_link_libraries(shogi_engine PRIVATE shogi_core)

# Unit tests
if(SHOGI_BUILD_TESTS)
    enable_testing()
    find_package(GTest REQUIRED)
    include(GoogleTest)

    add_executable(shogi_tests
        engine/tests/test_core.cpp
        engine/tests/test_movegen.cpp
        engine/tests/test_perft.cpp
    )
    target_link_libraries(shogi_tests PRIVATE shogi_core GTest::gtest_main)
    gtest_discover_tests(shogi_tests)
endif()
