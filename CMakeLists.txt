cmake_minimum_required(VERSION 3.16)
project(vision_workspace C CXX)

if(CMAKE_PROJECT_NAME STREQUAL PROJECT_NAME)
    set(VISION_IS_TOP_LEVEL ON)
else()
    set(VISION_IS_TOP_LEVEL OFF)
endif()

include(cmake/FetchCPM.cmake)
include(cmake/SubmoduleUpdate.cmake)
include(cmake/UseCCache.cmake)
include(cmake/ColouredOutput.cmake)
include(cmake/OutputDir.cmake)
include(cmake/WorkspaceOptions.cmake)
include(cmake/BuildDiagnostics.cmake)
include(cmake/FetchYOLOsCPP.cmake)
include_cpm()

enable_coloured_diagnostics_if_available()
use_ccache_program_if_exists()
define_aggregate_output_artifact_directory()
update_submodules_on_cmake_configure("dependencies")

OPTION(VISION_ENABLE_SANITIZER_ADDRESS      "Enable AddressSanitizer"                       OFF)
OPTION(VISION_ENABLE_SANITIZER_UNDEFINED    "Enable UndefinedBehaviorSanitizer"             OFF)
OPTION(VISION_ENABLE_SANITIZER_MEMORY       "Enable MemorySanitizer"                        OFF)
OPTION(VISION_ENABLE_LINK_TIME_OPTIMIZATION "Enable Link-Time/Interprocedural Optimization" OFF)
OPTION(VISION_BUILD_LIBRARY                 "Build the vision perception library"           ON)
OPTION(VISION_BUILD_TESTS                   "Testing correct functionality of the project"  ${VISION_IS_TOP_LEVEL})
OPTION(VISION_BUILD_BENCHMARKS              "Testing performance/accuracy metrics"          ${VISION_IS_TOP_LEVEL})

if(VISION_ENABLE_SANITIZER_ADDRESS AND VISION_ENABLE_SANITIZER_MEMORY)
    message(FATAL_ERROR "ASan and MSan are mutually exclusive.")
endif()

declare_optional_interface_library_different_sanitizers()
declare_optional_interface_library_lto()
declare_optional_interface_default_project_configuration()

find_package(OpenCV REQUIRED)

define_library_fetch_of_yolos_cpp()

safe_cpm_add_package(
    NAME           util2
    GIT_REPOSITORY https://github.com/inonitz/util2.git
    GIT_TAG        main
    GIT_SHALLOW    TRUE
)

if(VISION_BUILD_LIBRARY)
    add_subdirectory(vision)
endif()
