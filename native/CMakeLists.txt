cmake_minimum_required(VERSION 3.20)
project(clearview_native VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(PkgConfig REQUIRED)
find_package(Threads REQUIRED)
find_package(OpenGL REQUIRED)

pkg_check_modules(SDL2 REQUIRED IMPORTED_TARGET sdl2)
pkg_check_modules(FFMPEG REQUIRED IMPORTED_TARGET
  libavformat
  libavcodec
  libswscale
  libavutil
)

# ---------------------------------------------------------------------------
# Dear ImGui (fetched automatically at configure time)
# ---------------------------------------------------------------------------
include(FetchContent)
FetchContent_Declare(
  imgui
  GIT_REPOSITORY https://github.com/ocornut/imgui.git
  GIT_TAG        v1.91.6
  GIT_SHALLOW    TRUE
)
FetchContent_MakeAvailable(imgui)

add_library(imgui STATIC
  ${imgui_SOURCE_DIR}/imgui.cpp
  ${imgui_SOURCE_DIR}/imgui_draw.cpp
  ${imgui_SOURCE_DIR}/imgui_tables.cpp
  ${imgui_SOURCE_DIR}/imgui_widgets.cpp
  ${imgui_SOURCE_DIR}/backends/imgui_impl_sdl2.cpp
  ${imgui_SOURCE_DIR}/backends/imgui_impl_opengl3.cpp
)
target_include_directories(imgui PUBLIC
  ${imgui_SOURCE_DIR}
  ${imgui_SOURCE_DIR}/backends
)
target_link_libraries(imgui PUBLIC PkgConfig::SDL2 OpenGL::GL)

# ---------------------------------------------------------------------------
# Optional ONNX Runtime C++ SDK (ROCm / MIGraphX / CPU)
# Pass -DONNXRUNTIME_ROOT=/path/to/onnxruntime or place in native/third_party/onnxruntime
# ---------------------------------------------------------------------------
set(ONNXRUNTIME_ROOT "" CACHE PATH "Path to extracted ONNX Runtime C++ SDK (include/ and lib/)")
set(_ORT_HINTS
  "${ONNXRUNTIME_ROOT}"
  "$ENV{ONNXRUNTIME_ROOT}"
  "${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime"
  "/usr/local"
  "/usr"
)

find_path(ORT_INCLUDE_DIR
  NAMES onnxruntime_cxx_api.h
  HINTS ${_ORT_HINTS}
  PATH_SUFFIXES include include/onnxruntime include/onnxruntime/core/session
)
find_library(ORT_LIBRARY
  NAMES onnxruntime
  HINTS ${_ORT_HINTS}
  PATH_SUFFIXES lib lib64
)

# ---------------------------------------------------------------------------
# ClearView Native Application
# ---------------------------------------------------------------------------
add_executable(clearview
  src/main.cpp
  src/media/video_reader.cpp
  src/media/url_resolver.cpp
  src/media/video_writer.cpp
  src/media/image_writer.cpp
  src/ai/ort_engine.cpp
  src/ai/restorer_pipeline.cpp
  src/ai/yolo_seg.cpp
  src/engine/stream_engine.cpp
  src/ui/app_ui.cpp
)

target_include_directories(clearview PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(clearview PRIVATE
  imgui
  PkgConfig::SDL2
  PkgConfig::FFMPEG
  OpenGL::GL
  Threads::Threads
)

target_compile_options(clearview PRIVATE -Wall -Wextra -Wno-unused-parameter)

if(ORT_INCLUDE_DIR AND ORT_LIBRARY)
  message(STATUS "ClearView: Found ONNX Runtime -> ${ORT_LIBRARY}")
  target_include_directories(clearview PRIVATE ${ORT_INCLUDE_DIR})
  target_link_libraries(clearview PRIVATE ${ORT_LIBRARY})
  target_compile_definitions(clearview PRIVATE HAVE_ONNXRUNTIME=1)
  get_filename_component(ORT_LIB_DIR "${ORT_LIBRARY}" DIRECTORY)
  set_target_properties(clearview PROPERTIES
    BUILD_RPATH "${ORT_LIB_DIR}"
    INSTALL_RPATH "${ORT_LIB_DIR}"
  )
else()
  message(STATUS "ClearView: ONNX Runtime SDK not found; building with passthrough/fallback AI backend.")
  message(STATUS "           To enable ONNX inference, pass -DONNXRUNTIME_ROOT=/path/to/onnxruntime")
  target_compile_definitions(clearview PRIVATE HAVE_ONNXRUNTIME=0)
endif()
