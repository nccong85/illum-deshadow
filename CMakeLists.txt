cmake_minimum_required(VERSION 3.20)
project(illum_deshadow VERSION 1.0.0 LANGUAGES CXX)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  set(ILLUM_TOP_LEVEL ON)
else()
  set(ILLUM_TOP_LEVEL OFF)
endif()
option(ILLUM_BUILD_TESTS "Build the tests" ${ILLUM_TOP_LEVEL})

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(OpenCV 4.5 REQUIRED COMPONENTS core imgproc imgcodecs dnn)
find_package(Threads REQUIRED)

add_library(illum_deshadow STATIC
  cpp/src/area_shrink.cpp
  cpp/src/deshadow_post.cpp
  cpp/src/pipeline.cpp
  cpp/src/shadow_residual.cpp)
target_include_directories(illum_deshadow PUBLIC cpp/include ${OpenCV_INCLUDE_DIRS} PRIVATE cpp/src)
target_link_libraries(illum_deshadow PUBLIC opencv_core opencv_imgproc opencv_dnn Threads::Threads)

add_executable(illum-deshadow cpp/app/main.cpp)
target_link_libraries(illum-deshadow PRIVATE illum_deshadow opencv_imgcodecs)

if(ILLUM_BUILD_TESTS)
  include(FetchContent)
  set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
  FetchContent_Declare(googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG b514bdc898e2951020cbdca1304b75f5950d1f59)
  FetchContent_MakeAvailable(googletest)
  enable_testing()
  add_executable(illum_deshadow_tests cpp/tests/test_deshadow_post.cpp cpp/tests/test_pipeline.cpp)
  target_include_directories(illum_deshadow_tests PRIVATE cpp/src)
  target_compile_definitions(illum_deshadow_tests PRIVATE
    ILLUM_MODEL_PATH="${CMAKE_CURRENT_SOURCE_DIR}/models/illum_deshadow_256.onnx")
  target_link_libraries(illum_deshadow_tests PRIVATE illum_deshadow GTest::gtest_main)
  include(GoogleTest)
  gtest_discover_tests(illum_deshadow_tests)
endif()
