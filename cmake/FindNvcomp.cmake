# FindNvcomp.cmake — locate nvcomp headers and library
#
# find_package(nvcomp) is broken on Nix (split outputs),
# so we locate headers and library manually.
#
# Creates imported target: nvcomp::nvcomp

include(FindPackageHandleStandardArgs)

find_path(NVCOMP_INCLUDE_DIR NAMES nvcomp.h PATH_SUFFIXES include)

find_library(
    NVCOMP_LIBRARY
    NAMES nvcomp_static nvcomp
    PATH_SUFFIXES lib lib/${CUDAToolkit_VERSION_MAJOR}
)

if(EXISTS "${NVCOMP_INCLUDE_DIR}/nvcomp/version.h")
    foreach(part MAJOR MINOR PATCH)
        file(
            STRINGS "${NVCOMP_INCLUDE_DIR}/nvcomp/version.h"
            line
            REGEX "^#define NVCOMP_VER_${part} [0-9]+$"
        )
        string(REGEX MATCH "[0-9]+$" NVCOMP_VERSION_${part} "${line}")
    endforeach()
    set(NVCOMP_VERSION
        "${NVCOMP_VERSION_MAJOR}.${NVCOMP_VERSION_MINOR}.${NVCOMP_VERSION_PATCH}"
    )
endif()

find_package_handle_standard_args(
    Nvcomp
    REQUIRED_VARS NVCOMP_LIBRARY NVCOMP_INCLUDE_DIR
    VERSION_VAR NVCOMP_VERSION
)

if(Nvcomp_FOUND AND NOT TARGET nvcomp::nvcomp)
    if(NVCOMP_LIBRARY MATCHES "nvcomp_static")
        add_library(nvcomp::nvcomp STATIC IMPORTED)
        set_target_properties(
            nvcomp::nvcomp
            PROPERTIES
                IMPORTED_LOCATION "${NVCOMP_LIBRARY}"
                INTERFACE_INCLUDE_DIRECTORIES "${NVCOMP_INCLUDE_DIR}"
                INTERFACE_COMPILE_DEFINITIONS NVCOMP_STATIC_DEFINE
                # libnvcomp_static.a is C++ and calls driver APIs; tell CMake
                # so consumers (even pure-C ones) pull libstdc++ and libcuda.
                IMPORTED_LINK_INTERFACE_LANGUAGES "CXX"
                INTERFACE_LINK_LIBRARIES "CUDA::cuda_driver"
        )
    else()
        add_library(nvcomp::nvcomp SHARED IMPORTED)
        set_target_properties(
            nvcomp::nvcomp
            PROPERTIES
                IMPORTED_LOCATION "${NVCOMP_LIBRARY}"
                INTERFACE_INCLUDE_DIRECTORIES "${NVCOMP_INCLUDE_DIR}"
        )
    endif()
endif()
