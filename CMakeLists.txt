cmake_minimum_required(VERSION 3.24)

option(BUILD_VIEWER    "Build the OpenGL viewer"    ON)
option(BUILD_GENERATOR "Build the CUDA generator"   ON)
option(BUILD_TESTS     "Build Unit Tests"           ON)

project(GPU_Triangles LANGUAGES C CXX)

if(BUILD_GENERATOR OR BUILD_TESTS)
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    # Use native for optimization, or specific arches for compatibility
    set(CMAKE_CUDA_ARCHITECTURES 60 70 75 80 90)
endif()

set(CMAKE_CXX_STANDARD 17)

# ==========================================
# 1. CORE LIBRARY (Shared code)
# ==========================================
if(BUILD_GENERATOR OR BUILD_TESTS)
    find_package(CUDAToolkit REQUIRED)

    set(CORE_SOURCES
            src/components/mc_tables.cu
            src/components/grid_host.cpp
            src/kernels/mc_kernels.cu
            src/kernels/terrain_gen.cu
            src/utils/io_utils.cpp
    )

    add_library(mc_core STATIC ${CORE_SOURCES})
    target_include_directories(mc_core PUBLIC src)
    target_compile_options(mc_core PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>)
    set_target_properties(mc_core PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
    target_link_libraries(mc_core PUBLIC CUDA::cudart_static)
endif()

# ==========================================
# 2. GENERATOR EXECUTABLE
# ==========================================
if(BUILD_GENERATOR)
    add_executable(generator src/main.cpp)
    target_link_libraries(generator PRIVATE mc_core)
endif()

# ==========================================
# 3. OPENGL VIEWER
# ==========================================
if(BUILD_VIEWER)
    message(STATUS "Configuring Viewer...")
    cmake_policy(SET CMP0072 NEW)
    set(OpenGL_GL_PREFERENCE GLVND)
    find_package(glm REQUIRED)
    find_package(glfw3 REQUIRED)
    find_package(OpenGL REQUIRED)

    add_library(glad STATIC src/glad.c)
    target_include_directories(glad PUBLIC include)

    add_executable(viewer src/viewer.cpp)
    target_include_directories(viewer PRIVATE include ${GLFW_INCLUDE_DIRS})
    target_link_libraries(viewer PRIVATE glad glfw OpenGL::GL dl glm::glm)
endif()

# ==========================================
# 4. GOOGLE TEST SECTION
# ==========================================
if(BUILD_TESTS)
    message(STATUS "Fetching GoogleTest...")
    include(FetchContent)
    FetchContent_Declare(
            googletest
            URL https://github.com/google/googletest/archive/refs/tags/v1.14.0.zip
    )
    # For Windows: Prevent overriding the parent project's compiler/linker settings
    set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(googletest)

    # Enable testing
    enable_testing()

    # Define Test Executable (mix of .cpp and .cu)
    add_executable(run_tests
            tests/test_main.cpp
            tests/test_helpers.cpp
            tests/test_comparison.cu
    )

    # Link against Core and GTest
    target_link_libraries(run_tests PRIVATE mc_core GTest::gtest_main)

    # Allow tests to include headers from src/
    target_include_directories(run_tests PRIVATE src)

    # Add to CTest
    include(GoogleTest)
    gtest_discover_tests(run_tests)
endif()