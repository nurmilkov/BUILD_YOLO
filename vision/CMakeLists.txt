# vision/CMakeLists.txt
set(VISION_TEST_EXECUTABLE_NAME perception_test)

project(vision
    VERSION 0.1.0
    DESCRIPTION "YOLO26 segmentation + metric depth perception library"
    LANGUAGES CXX
)

add_library(${PROJECT_NAME} STATIC
    include/vision/coco_labels.hpp
    include/vision/perception_types.hpp
    include/vision/yolo_seg_engine.hpp
    source/yolo_seg_engine.cpp
    include/vision/yolo_depth_engine.hpp
    source/yolo_depth_engine.cpp
    include/vision/perception_fusion.hpp
    source/perception_fusion.cpp
)
add_library(Perception::vision ALIAS ${PROJECT_NAME})

target_include_directories(${PROJECT_NAME} PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${yolos-cpp_SOURCE_DIR}/include
)

target_compile_features(${PROJECT_NAME} PUBLIC cxx_std_17)

target_link_libraries(${PROJECT_NAME} PUBLIC
    UTIL2::util2
    ONNXRuntime::onnxruntime
    opencv_core
    opencv_imgproc
    opencv_imgcodecs
)

set_target_properties(${PROJECT_NAME} PROPERTIES
    BUILD_RPATH "${ORT_INSTALL_DIR}/lib"
)

if(VISION_BUILD_TESTS)
    add_executable(${VISION_TEST_EXECUTABLE_NAME} test/perception_test.cpp)
    target_link_libraries(${VISION_TEST_EXECUTABLE_NAME} PRIVATE Perception::vision)
    set_target_properties(${VISION_TEST_EXECUTABLE_NAME} PROPERTIES
        BUILD_RPATH "${ORT_INSTALL_DIR}/lib"
    )
    configure_file(
        "${yolos-cpp_SOURCE_DIR}/data/dog.jpg"
        "${CMAKE_CURRENT_BINARY_DIR}/dog.jpg"
        COPYONLY
    )
endif()
