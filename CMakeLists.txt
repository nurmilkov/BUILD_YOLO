cmake_minimum_required(VERSION 3.20)
project(vision_onnx_starter LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT DEFINED ONNXRUNTIME_ROOT)
    message(FATAL_ERROR
        "ONNXRUNTIME_ROOT is not set. Example: "
        "-DONNXRUNTIME_ROOT=D:/Libraries/onnxruntime-win-x64-1.xx.x")
endif()

find_package(OpenCV REQUIRED)

find_path(
    ONNXRUNTIME_INCLUDE_DIR
    NAMES onnxruntime_cxx_api.h
    PATHS "${ONNXRUNTIME_ROOT}/include"
    NO_DEFAULT_PATH
    REQUIRED
)

find_library(
    ONNXRUNTIME_LIBRARY
    NAMES onnxruntime
    PATHS "${ONNXRUNTIME_ROOT}/lib"
    NO_DEFAULT_PATH
    REQUIRED
)

add_executable(vision_test src/main.cpp)

target_include_directories(
    vision_test
    PRIVATE "${ONNXRUNTIME_INCLUDE_DIR}"
)

target_link_libraries(
    vision_test
    PRIVATE
        ${OpenCV_LIBS}
        "${ONNXRUNTIME_LIBRARY}"
)

if(WIN32)
    add_custom_command(
        TARGET vision_test
        POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${ONNXRUNTIME_ROOT}/lib/onnxruntime.dll"
            "$<TARGET_FILE_DIR:vision_test>/onnxruntime.dll"
        VERBATIM
    )
endif()

add_executable(depth_test
    src/depth_test.cpp
    src/depth_engine.cpp
)

target_include_directories(depth_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${ONNXRUNTIME_ROOT}/include
)

target_link_libraries(depth_test PRIVATE
    ${OpenCV_LIBS}
    "${ONNXRUNTIME_ROOT}/lib/onnxruntime.lib"
)

add_executable(vision_demo
    src/vision_demo.cpp
    src/vision_pipeline.cpp
    src/depth_engine.cpp
)

target_include_directories(vision_demo PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/YOLOs-CPP/include
    ${ONNXRUNTIME_ROOT}/include
)

target_link_libraries(vision_demo PRIVATE
    ${OpenCV_LIBS}
    "${ONNXRUNTIME_ROOT}/lib/onnxruntime.lib"
)

add_executable(vision_camera
    src/vision_camera.cpp
    src/object_detector.cpp
    src/depth_estimator.cpp
    src/vision_fusion.cpp
    src/depth_engine.cpp
    src/midas_small_engine.cpp
)

target_include_directories(vision_camera PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/YOLOs-CPP/include
    ${ONNXRUNTIME_ROOT}/include
)

target_link_libraries(vision_camera PRIVATE
    ${OpenCV_LIBS}
    "${ONNXRUNTIME_ROOT}/lib/onnxruntime.lib"
)

add_executable(object_detector_demo
    src/object_detector_demo.cpp
    src/object_detector.cpp
)

target_include_directories(object_detector_demo PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/YOLOs-CPP/include
    ${ONNXRUNTIME_ROOT}/include
)

target_link_libraries(object_detector_demo PRIVATE
    ${OpenCV_LIBS}
    "${ONNXRUNTIME_ROOT}/lib/onnxruntime.lib"
)

add_executable(depth_estimator_demo
    src/depth_estimator_demo.cpp
    src/depth_estimator.cpp
    src/depth_engine.cpp
    src/midas_small_engine.cpp
)
target_include_directories(depth_estimator_demo PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/YOLOs-CPP/include
    ${ONNXRUNTIME_ROOT}/include
)
target_link_libraries(depth_estimator_demo PRIVATE
    ${OpenCV_LIBS}
    "${ONNXRUNTIME_ROOT}/lib/onnxruntime.lib"
)

add_executable(vision_fusion_demo
    src/vision_fusion_demo.cpp
    src/vision_fusion.cpp
    src/object_detector.cpp
    src/depth_estimator.cpp
    src/depth_engine.cpp
    src/midas_small_engine.cpp
)
target_include_directories(vision_fusion_demo PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/YOLOs-CPP/include
    ${ONNXRUNTIME_ROOT}/include
)

target_link_libraries(vision_fusion_demo PRIVATE
    ${OpenCV_LIBS}
    "${ONNXRUNTIME_ROOT}/lib/onnxruntime.lib"
)

add_executable(inspect_onnx
    src/inspect_onnx.cpp
)

target_include_directories(inspect_onnx PRIVATE
    ${ONNXRUNTIME_ROOT}/include
)

target_link_libraries(inspect_onnx PRIVATE
    "${ONNXRUNTIME_ROOT}/lib/onnxruntime.lib"
)

add_executable(midas_small_demo
    src/midas_small_demo.cpp
    src/midas_small_engine.cpp
)

target_include_directories(midas_small_demo PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${ONNXRUNTIME_ROOT}/include
)

target_link_libraries(midas_small_demo PRIVATE
    ${OpenCV_LIBS}
    "${ONNXRUNTIME_ROOT}/lib/onnxruntime.lib"
)

add_executable(yolo_depth_demo
    src/yolo_depth_demo.cpp
)

target_include_directories(yolo_depth_demo PRIVATE
    ${OpenCV_INCLUDE_DIRS}
    ${ONNXRUNTIME_ROOT}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/YOLOs-CPP/include
)

target_link_libraries(yolo_depth_demo PRIVATE
    ${OpenCV_LIBS}
    ${ONNXRUNTIME_ROOT}/lib/onnxruntime.lib
)
