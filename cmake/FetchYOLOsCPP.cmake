# /root/build_yolo/cmake/FetchYOLOsCPP.cmake
include(ExternalProject)

function(yolos_cpp_patch_file FILE_PATH OLD_TEXT NEW_TEXT LABEL)
    file(READ "${FILE_PATH}" FILE_CONTENT)
    string(FIND "${FILE_CONTENT}" "${OLD_TEXT}" MATCH_POS)
    if(MATCH_POS EQUAL -1)
        # Either already patched (idempotent re-configure) or upstream shifted.
        string(FIND "${FILE_CONTENT}" "${NEW_TEXT}" ALREADY_PATCHED_POS)
        if(ALREADY_PATCHED_POS EQUAL -1)
            message(FATAL_ERROR
                "[FetchYOLOsCPP] Patch target for '${LABEL}' not found in ${FILE_PATH}. "
                "Upstream YOLOs-CPP API likely changed — update cmake/FetchYOLOsCPP.cmake.")
        endif()
        return()
    endif()
    string(REPLACE "${OLD_TEXT}" "${NEW_TEXT}" PATCHED_CONTENT "${FILE_CONTENT}")
    file(WRITE "${FILE_PATH}" "${PATCHED_CONTENT}")
    message(STATUS "[FetchYOLOsCPP] Patched ${LABEL}")
endfunction()

function(yolos_cpp_patch_for_thread_cap SOURCE_DIR)
    # --- session_base.hpp: include the spin-disable config key header ---
    yolos_cpp_patch_file(
        "${SOURCE_DIR}/include/yolos/core/session_base.hpp"
        "#include <onnxruntime_cxx_api.h>\n#include <opencv2/opencv.hpp>"
        "#include <onnxruntime_cxx_api.h>\n#include <onnxruntime_session_options_config_keys.h>\n#include <opencv2/opencv.hpp>"
        "session_base.hpp includes"
    )

    # --- session_base.hpp: disable ORT intra-op spinning, cap inter-op threads too ---
    yolos_cpp_patch_file(
        "${SOURCE_DIR}/include/yolos/core/session_base.hpp"
        "        sessionOptions_.SetIntraOpNumThreads(threads);\n        sessionOptions_.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);"
        "        sessionOptions_.SetIntraOpNumThreads(threads);\n        sessionOptions_.SetInterOpNumThreads(threads);\n        sessionOptions_.AddConfigEntry(kOrtSessionOptionsConfigAllowIntraOpSpinning, \"0\");\n        sessionOptions_.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);"
        "session_base.hpp thread config"
    )

    # --- segmentation.hpp: forward numThreads, allow empty labelsPath (ONNX metadata fallback) ---
    yolos_cpp_patch_file(
        "${SOURCE_DIR}/include/yolos/tasks/segmentation.hpp"
        "    YOLOSegDetector(const std::string& modelPath,\n                    const std::string& labelsPath,\n                    bool useGPU = false)\n        : OrtSessionBase(modelPath, useGPU) {\n        \n        // Validate output count for segmentation models\n        if (numOutputNodes_ != 2) {\n            throw std::runtime_error(\"Expected 2 output nodes for segmentation model (output0 and output1)\");\n        }\n        \n        classNames_ = utils::getClassNames(labelsPath);"
        "    YOLOSegDetector(const std::string& modelPath,\n                    const std::string& labelsPath,\n                    bool useGPU = false,\n                    int numThreads = 0)\n        : OrtSessionBase(modelPath, useGPU, numThreads) {\n        \n        // Validate output count for segmentation models\n        if (numOutputNodes_ != 2) {\n            throw std::runtime_error(\"Expected 2 output nodes for segmentation model (output0 and output1)\");\n        }\n        \n        classNames_ = labelsPath.empty() ? getExportedClassNamesFromMetadata() : utils::getClassNames(labelsPath);"
        "segmentation.hpp constructor"
    )

    # --- depth.hpp: forward numThreads ---
    yolos_cpp_patch_file(
        "${SOURCE_DIR}/include/yolos/tasks/depth.hpp"
        "    explicit YOLODepthEstimator(const std::string& modelPath, bool useGPU = false)\n        : OrtSessionBase(modelPath, useGPU) {"
        "    explicit YOLODepthEstimator(const std::string& modelPath, bool useGPU = false, int numThreads = 0)\n        : OrtSessionBase(modelPath, useGPU, numThreads) {"
        "depth.hpp constructor"
    )
endfunction()

macro(DEFINE_LIBRARY_FETCH_OF_YOLOS_CPP)
    # -------------------------------------------------------------------
    # 1. ONNX Runtime — prebuilt CPU tarball (Linux x86_64). No upstream
    #    CMake target exists for it; YOLOs-CPP's own build.sh downloads the
    #    exact same release, we just automate the download instead of
    #    requiring a manually-set ONNXRUNTIME_DIR.
    # -------------------------------------------------------------------
    set(ORT_VERSION "1.20.1")
    set(ORT_ARCHIVE_NAME "onnxruntime-linux-x64-${ORT_VERSION}")
    set(ORT_URL "https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VERSION}/${ORT_ARCHIVE_NAME}.tgz")
    set(ORT_ROOT "${CMAKE_BINARY_DIR}/_deps/onnxruntime")
    set(ORT_ARCHIVE "${CMAKE_BINARY_DIR}/_deps/${ORT_ARCHIVE_NAME}.tgz")

    if(NOT EXISTS "${ORT_ROOT}/${ORT_ARCHIVE_NAME}/include/onnxruntime_cxx_api.h")
        file(MAKE_DIRECTORY "${ORT_ROOT}")
        if(NOT EXISTS "${ORT_ARCHIVE}")
            message(STATUS "[FetchYOLOsCPP] Downloading ONNX Runtime ${ORT_VERSION}...")
            file(DOWNLOAD "${ORT_URL}" "${ORT_ARCHIVE}"
                STATUS ORT_DOWNLOAD_STATUS
                SHOW_PROGRESS
            )
            list(GET ORT_DOWNLOAD_STATUS 0 ORT_DOWNLOAD_CODE)
            if(NOT ORT_DOWNLOAD_CODE EQUAL 0)
                message(FATAL_ERROR "[FetchYOLOsCPP] Failed to download ONNX Runtime: ${ORT_DOWNLOAD_STATUS}")
            endif()
        endif()
        message(STATUS "[FetchYOLOsCPP] Extracting ONNX Runtime...")
        file(ARCHIVE_EXTRACT INPUT "${ORT_ARCHIVE}" DESTINATION "${ORT_ROOT}")
    endif()

    set(ORT_INSTALL_DIR "${ORT_ROOT}/${ORT_ARCHIVE_NAME}")

    add_library(onnxruntime_imported SHARED IMPORTED GLOBAL)
    set_target_properties(onnxruntime_imported PROPERTIES
        IMPORTED_LOCATION             "${ORT_INSTALL_DIR}/lib/libonnxruntime.so"
        INTERFACE_INCLUDE_DIRECTORIES "${ORT_INSTALL_DIR}/include"
    )
    add_library(ONNXRuntime::onnxruntime ALIAS onnxruntime_imported)

    # -------------------------------------------------------------------
    # 2. YOLOs-CPP — headers only. Its own CMakeLists.txt defines no
    #    library target (only 10 demo executables) and FATAL_ERRORs
    #    without a pre-set ONNXRUNTIME_DIR, so DOWNLOAD_ONLY skips
    #    add_subdirectory entirely and we build our own target over its
    #    include/ tree.
    # -------------------------------------------------------------------
    safe_cpm_add_package(
        NAME           yolos-cpp
        GIT_REPOSITORY https://github.com/Geekgineer/YOLOs-CPP.git
        GIT_TAG        2b3b2f640a085c2be8e62d3566117c84d623cee0
        DOWNLOAD_ONLY  YES
    )

    yolos_cpp_patch_for_thread_cap("${yolos-cpp_SOURCE_DIR}")
endmacro()
