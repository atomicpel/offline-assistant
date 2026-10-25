cmake_minimum_required(VERSION 3.22.1)

project(llm_bridge LANGUAGES C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# llama.cpp sources: android/app/src/main/cpp/llama.cpp (cloned by the CI
# workflow at the tag from LLAMA_CPP_VERSION). If the folder is missing the
# same tag is downloaded at configure time.
set(LLAMA_CPP_TAG "b11751" CACHE STRING "llama.cpp release tag")
set(LLAMA_DIR "${CMAKE_CURRENT_LIST_DIR}/llama.cpp" CACHE PATH "llama.cpp source directory")

# llama.cpp build options (same choices as the official Android example)
set(BUILD_SHARED_LIBS        ON  CACHE BOOL "" FORCE)
set(LLAMA_BUILD_COMMON       ON  CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS        OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS        OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES     OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER       OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_APP          OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_UI           OFF CACHE BOOL "" FORCE)
set(LLAMA_OPENSSL            OFF CACHE BOOL "" FORCE)
set(LLAMA_ALL_WARNINGS       OFF CACHE BOOL "" FORCE)
set(GGML_NATIVE              OFF CACHE BOOL "" FORCE)
set(GGML_BACKEND_DL          ON  CACHE BOOL "" FORCE)
set(GGML_CPU_ALL_VARIANTS    ON  CACHE BOOL "" FORCE)
set(GGML_LLAMAFILE           OFF CACHE BOOL "" FORCE)
option(LLMB_OPENMP   "use OpenMP for llama.cpp threads"            OFF)
option(LLMB_KLEIDIAI "use Arm KleidiAI kernels (Q4_0/Q8_0, arm64)" OFF)
set(GGML_OPENMP              ${LLMB_OPENMP}   CACHE BOOL "" FORCE)
set(GGML_CPU_KLEIDIAI        ${LLMB_KLEIDIAI} CACHE BOOL "" FORCE)
set(GGML_VULKAN              OFF CACHE BOOL "" FORCE)
set(GGML_OPENCL              OFF CACHE BOOL "" FORCE)

if (EXISTS "${LLAMA_DIR}/CMakeLists.txt")
    add_subdirectory("${LLAMA_DIR}" build-llama)
else()
    message(STATUS "llama.cpp not found in ${LLAMA_DIR}, downloading ${LLAMA_CPP_TAG}")
    include(FetchContent)
    FetchContent_Declare(
        llama_cpp
        GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git
        GIT_TAG        ${LLAMA_CPP_TAG}
        GIT_SHALLOW    TRUE
    )
    FetchContent_MakeAvailable(llama_cpp)
endif()

add_library(llm_bridge SHARED llm_bridge.cpp)

target_link_libraries(llm_bridge PRIVATE llama llama-common)

if (ANDROID)
    target_link_libraries(llm_bridge PRIVATE android log)
    # 16 KB page size support (Android 15+ devices)
    target_link_options(llm_bridge PRIVATE "-Wl,-z,max-page-size=16384")
endif()
