cmake_minimum_required(VERSION 3.15)
project(nnengine_cpp VERSION 0.1.0)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED True)

add_library(nnengine STATIC
    src/matrix.cpp
    src/layer.cpp
    src/activation.cpp
)

target_include_directories(nnengine PUBLIC include)

add_executable(xor_example examples/xor_example.cpp)
target_link_libraries(xor_example PRIVATE nnengine)
