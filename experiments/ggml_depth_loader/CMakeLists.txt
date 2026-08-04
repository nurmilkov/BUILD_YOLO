cmake_minimum_required(VERSION 3.20)

project(
    ggml_depth_loader
    LANGUAGES C CXX
)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)

add_subdirectory(
    ../../third_party/ggml
    ggml
)

add_executable(
    ggml_depth_loader
    main.cpp
)

target_link_libraries(
    ggml_depth_loader
    PRIVATE
        ggml
)