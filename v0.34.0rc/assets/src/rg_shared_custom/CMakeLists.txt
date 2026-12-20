cmake_minimum_required(VERSION 3.12 FATAL_ERROR)
project(aiv_probe LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if (NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE RELEASE)
endif ()
if (NOT SOC_VERSION)
    set(SOC_VERSION "ascend910b4")
endif ()
include(${CONFIG_ASCENDC_CMAKE})
ascendc_library(aiv_probe STATIC
    ${CMAKE_CURRENT_SOURCE_DIR}/probe_kernels.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/probe_aic.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/probe_mix.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/hc_aiv_kernels.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/hc_mix_probe.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/hc_gemv_variants.cpp
)
ascendc_include_directories(aiv_probe PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} /vllm-workspace/vllm-ascend/csrc/third_party/catlass/include)
ascendc_compile_definitions(aiv_probe PRIVATE ASCENDC_DUMP=0 CATLASS_ARCH=2201)
