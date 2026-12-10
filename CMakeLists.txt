cmake_minimum_required(VERSION 3.16)
project(MineClone LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# OpenGL function loader (provides gl* and glX* entry points) and X11 for
# windowing/input. Both come from the system, no vendored code is needed.
find_package(PkgConfig REQUIRED)
pkg_check_modules(EPOXY REQUIRED IMPORTED_TARGET epoxy)
find_package(X11 REQUIRED)

add_executable(mineclone
    src/main.cpp
    src/stb_image_impl.cpp
)

# Vendored single-header libraries (stb_image / stb_image_write).
target_include_directories(mineclone PRIVATE third_party/stb)

# Third-party single-header code (stb): not ours, do not police its warnings.
set_source_files_properties(src/stb_image_impl.cpp PROPERTIES COMPILE_FLAGS "-w")

target_link_libraries(mineclone PRIVATE
    PkgConfig::EPOXY
    X11::X11
)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(mineclone PRIVATE -Wall -Wextra -Wpedantic)
endif()
