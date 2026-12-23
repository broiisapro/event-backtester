// The compiled part of evbt, imported in Python as evbt._core.
//
// It's almost empty for now, so that building and installing it can be set up first.

#include <pybind11/pybind11.h>

PYBIND11_MODULE(_core, module) {
    module.doc() = "The compiled part of evbt.";
    module.def(
        "cplusplus", [] { return __cplusplus; },
        "The C++ standard this was built with, for example 202002.");
}
