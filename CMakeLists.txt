# Builds the compiled part of the package, evbt._core, from every file in cpp/.
# `uv sync` runs this. The settings for it are under [tool.scikit-build] in pyproject.toml.
cmake_minimum_required(VERSION 3.26...4.2)
project(evbt LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(pybind11 CONFIG REQUIRED)

file(GLOB sources CONFIGURE_DEPENDS "${PROJECT_SOURCE_DIR}/cpp/*.cpp")
pybind11_add_module(_core ${sources})

if(NOT MSVC)
  # Without the last option, ARM machines may round a*b+c once instead of twice, and results
  # would differ from Python's in the last digit.
  target_compile_options(_core PRIVATE -Wall -Wextra -ffp-contract=off)
endif()

install(TARGETS _core DESTINATION evbt)
