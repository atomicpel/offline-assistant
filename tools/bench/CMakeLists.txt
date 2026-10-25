cmake_minimum_required(VERSION 3.22.1)

# Desktop/CI build of the app's native bridge plus the benchmark tool.
#   cmake -S tools/bench -B build-bench -DLLAMA_DIR=/path/to/llama.cpp
project(bench_bridge LANGUAGES C CXX)

add_subdirectory(${CMAKE_CURRENT_LIST_DIR}/../../android/app/src/main/cpp bridge)

add_executable(bench_bridge bench_bridge.c)
target_include_directories(bench_bridge PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../../android/app/src/main/cpp)
find_package(Threads REQUIRED)
target_link_libraries(bench_bridge PRIVATE llm_bridge Threads::Threads)
