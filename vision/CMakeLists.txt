project(vision
    VERSION 0.1.0
    DESCRIPTION "YOLO26 segmentation + metric depth perception library"
    LANGUAGES CXX
)


set(VISION_TEST_EXECUTABLE_NAME perception_test)

set(SOURCES
    source/yolo_seg_engine.cpp
    source/yolo_depth_engine.cpp
    source/perception_fusion.cpp
)

set(HEADERS
    include/vision/coco_labels.hpp
    include/vision/perception_types.hpp
    include/vision/yolo_seg_engine.hpp
    include/vision/yolo_depth_engine.hpp
    include/vision/perception_fusion.hpp
)

add_library(${PROJECT_NAME} STATIC)
add_library(Perception::vision ALIAS ${PROJECT_NAME})

target_include_directories(${PROJECT_NAME} PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${yolos-cpp_SOURCE_DIR}/include
)

target_sources(${PROJECT_NAME} PRIVATE ${SOURCES})
target_sources(${PROJECT_NAME} PRIVATE ${HEADERS})

target_compile_features(${PROJECT_NAME} PUBLIC cxx_std_17)

target_link_libraries(${PROJECT_NAME} PUBLIC
    UTIL2::util2
    ONNXRuntime::onnxruntime
    opencv_core
    opencv_imgproc
    opencv_imgcodecs
)

if(VISION_BUILD_TESTS)
    add_executable(${VISION_TEST_EXECUTABLE_NAME} test/perception_test.cpp)
    target_link_libraries(${VISION_TEST_EXECUTABLE_NAME} PRIVATE Perception::vision)
    # Copy every onnxruntime .so* next to the binary -- the loader needs the exact SONAME
    # (e.g. libonnxruntime.so.1), and $ORIGIN (cmake/OutputDir.cmake) only resolves libs that
    # are actually present alongside the executable. Run via ./test.sh (repo root).
    file(GLOB VISION_ORT_SHARED_LIBS "${ORT_INSTALL_DIR}/lib/*.so*")
    add_custom_command(TARGET ${VISION_TEST_EXECUTABLE_NAME} POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            ${VISION_ORT_SHARED_LIBS}
            "$<TARGET_FILE_DIR:${VISION_TEST_EXECUTABLE_NAME}>"
        COMMENT "Copying onnxruntime shared libs next to ${VISION_TEST_EXECUTABLE_NAME}"
    )
endif()
