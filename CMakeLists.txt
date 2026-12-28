cmake_minimum_required(VERSION 3.15 FATAL_ERROR)

project(HLSLDecompiler LANGUAGES CXX C)

# Set output directories
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_CURRENT_LIST_DIR}/lib")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_LIST_DIR}/bin")
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_LIST_DIR}/bin")

# For clangd 
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Subdirectory
add_subdirectory(HLSLDecompiler)

add_executable(warp_verify tests/warp_verify.cpp)
target_link_libraries(warp_verify PRIVATE d3d12.lib d3d11.lib dxgi.lib d3dcompiler.lib)
set_target_properties(warp_verify PROPERTIES
    CXX_STANDARD 14
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF)