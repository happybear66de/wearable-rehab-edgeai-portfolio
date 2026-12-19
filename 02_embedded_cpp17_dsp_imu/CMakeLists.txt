cmake_minimum_required(VERSION 3.16)
project(edsp_embedded_cpp17_dsp_imu VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(EDSP_ENABLE_SANITIZERS "Build an additional ASan/UBSan test target" ON)

# Header-only embedded C++17 DSP & IMU library interface target
add_library(edsp INTERFACE)
target_include_directories(edsp INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)
target_compile_features(edsp INTERFACE cxx_std_17)
target_compile_options(edsp INTERFACE
    -Wall -Wextra -Werror
    -fno-exceptions -fno-rtti
)

# Standalone real-time streaming CLI demo
add_executable(edsp_stream_demo src/realtime_stream_demo.cpp)
target_link_libraries(edsp_stream_demo PRIVATE edsp)
target_compile_options(edsp_stream_demo PRIVATE -O2)

# Static zero-heap-allocation symbol audit object
add_library(edsp_static_audit OBJECT tests/static_zero_alloc_audit.cpp)
target_link_libraries(edsp_static_audit PRIVATE edsp)
target_compile_options(edsp_static_audit PRIVATE -O2)

# Verification & microbenchmark suite (-O2, with global operator new audit hook)
find_package(Threads REQUIRED)
enable_testing()

add_executable(test_edsp_suite_opt tests/test_edsp_suite.cpp)
target_link_libraries(test_edsp_suite_opt PRIVATE edsp Threads::Threads)
target_compile_options(test_edsp_suite_opt PRIVATE -O2)
add_test(NAME edsp_suite_opt COMMAND test_edsp_suite_opt)

if(EDSP_ENABLE_SANITIZERS)
    add_executable(test_edsp_suite_asan tests/test_edsp_suite.cpp)
    target_link_libraries(test_edsp_suite_asan PRIVATE edsp Threads::Threads)
    target_compile_options(test_edsp_suite_asan PRIVATE
        -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer
    )
    target_link_options(test_edsp_suite_asan PRIVATE -fsanitize=address,undefined)
    add_test(NAME edsp_suite_asan COMMAND test_edsp_suite_asan)
endif()
