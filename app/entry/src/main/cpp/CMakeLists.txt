cmake_minimum_required(VERSION 3.5.0)
project(vitsms)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(NATIVERENDER_ROOT_PATH ${CMAKE_CURRENT_SOURCE_DIR})

include_directories(${NATIVERENDER_ROOT_PATH})

# --- OpenHarmony system libs (stubs resolved from /system/lib64 at runtime) ---
find_library(ACE_NAPI_LIB libace_napi.z.so)
find_library(HILOG_LIB libhilog_ndk.z.so)

# --- MindSpore Lite NDK, shipped inside the SDK sysroot ---
#   <sdk>/native/sysroot/usr/lib/<abi>/libmindspore_lite_ndk.so
#   <sdk>/native/sysroot/usr/include/mindspore/*.h
find_library(MINDSPORE_LITE_LIB libmindspore_lite_ndk.so)
if(NOT MINDSPORE_LITE_LIB)
    set(MINDSPORE_LITE_LIB mindspore_lite_ndk)
endif()

# --- ONNX Runtime for OHOS (prebuilt, see docs/HANDOFF.md §20) ---
#   headers: cpp/third_party/onnxruntime/include (1.16.3)
#   lib    : entry/libs/<abi>/libonnxruntime.so (1.16.3, from csukuangfj2/onnxruntime-libs)
# The runtime .so is packaged into the HAP from entry/libs/<abi>/ next to
# libvitsms.so / libortms.so, so the loader finds it without rpath.
set(ORT_ROOT "${NATIVERENDER_ROOT_PATH}/third_party/onnxruntime")
set(ORT_LIB_DIR "${NATIVERENDER_ROOT_PATH}/../../../libs/${OHOS_ARCH}")
set(ORT_LIB "${ORT_LIB_DIR}/libonnxruntime.so")
if(NOT EXISTS "${ORT_LIB}")
    message(FATAL_ERROR "vitsms: missing ${ORT_LIB} (put the OHOS arm64-v8a/x86_64 "
                        "libonnxruntime.so there; see docs/HANDOFF.md §20.1)")
endif()

message(STATUS "vitsms: napi=${ACE_NAPI_LIB} hilog=${HILOG_LIB} mslite=${MINDSPORE_LITE_LIB}")
message(STATUS "vitsms: sysroot=${CMAKE_SYSROOT} abi=${OHOS_ARCH}")
message(STATUS "vitsms: ort=${ORT_LIB}")

add_library(vitsms SHARED vitsms.cpp)

target_link_libraries(vitsms PUBLIC
    ${ACE_NAPI_LIB}
    ${HILOG_LIB}
    ${MINDSPORE_LITE_LIB}
)

# ONNX Runtime engine: a separate .so so a broken/unavailable ORT cannot take
# the MindSpore Lite path down with it (OrtEngine falls back to .ms).
add_library(ortms SHARED ortms.cpp)

target_include_directories(ortms PRIVATE
    ${NATIVERENDER_ROOT_PATH}
    ${ORT_ROOT}/include
)

target_link_libraries(ortms PUBLIC
    ${ACE_NAPI_LIB}
    ${HILOG_LIB}
    ${ORT_LIB}
)
