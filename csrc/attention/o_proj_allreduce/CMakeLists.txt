# SPDX-License-Identifier: Apache-2.0
# This direct-launch operator needs a private HCCL communicator and its own
# registration library. Skip the native RUN and subset declaration scans.
if(NOT PROJECT_NAME STREQUAL "sgl_cann_torch" OR NOT SGL_TORCH_OPTIONAL_DIR
   OR NOT SGL_ARCH_VERSION STREQUAL "2201")
    return()
endif()

# The CI container exports the CANN root. Some SDK installations only
# provide the AscendC CMake files under the host-specific subdirectory.
find_file(SGL_ASCENDC_CMAKE ascendc.cmake
    PATHS "${sdk}" "${sdk}/${CMAKE_SYSTEM_PROCESSOR}-linux"
    PATH_SUFFIXES tools/tikcpp/ascendc_kernel_cmake
        compiler/tikcpp/ascendc_kernel_cmake ascendc_devkit/tikcpp/samples/cmake
    NO_DEFAULT_PATH)
if(NOT SGL_ASCENDC_CMAKE)
    message(STATUS "Skipping o_proj_allreduce (ascendc.cmake not found under ${sdk})")
    return()
endif()
if(NOT EXISTS "${torch_npu_root}/include/torch_npu/csrc/aten/common/from_blob.h")
    message(STATUS "Skipping o_proj_allreduce (missing torch_npu from_blob.h under ${torch_npu_root})")
    return()
endif()

# Check the same headers and libraries used by the target. The A3 PR image
# ships CANN 9.2.0. Keep the check independent of the SDK patch level.
include(CheckCXXSourceCompiles)
set(o_proj_includes "${sdk}/include" "${sdk}/include/hccl" "${sdk}/include/hcomm")
set(o_proj_libraries "${ACL_LIBRARY}" runtime hcomm c_sec)
set(CMAKE_REQUIRED_INCLUDES ${o_proj_includes})
set(CMAKE_REQUIRED_LINK_OPTIONS "-L${sdk}/lib64" "-Wl,-rpath-link,${sdk}/lib64")
set(CMAKE_REQUIRED_LIBRARIES ${o_proj_libraries})
set(CMAKE_REQUIRED_DEFINITIONS -DHCOMM_WEAK_SYMBOL=)
check_cxx_source_compiles([=[
    #include <acl/acl.h>
    #include <hccl/hccl_comm.h>
    int main() {
        HcclRootInfo root{};
        HcclCommConfig config{};
        HcclComm comm = nullptr;
        HcclGetRootInfo(&root);
        HcclCommConfigInit(&config);
        config.hcclBufferSize = 1;
        HcclCommInitRootInfoConfig(2, &root, 0, &config, &comm);
        void *base = nullptr;
        uint64_t size = 0;
        HcclGetHcclBuffer(comm, &base, &size);
        HcclChannelDesc desc{};
        ChannelHandle channel{};
        HcclChannelDescInit(&desc, 1);
        desc.remoteRank = 1;
        desc.channelProtocol = COMM_PROTOCOL_HCCS;
        HcclChannelAcquire(comm, COMM_ENGINE_AICPU_TS, &desc, 1, &channel);
        HcclChannelGetHcclBuffer(comm, channel, &base, &size);
        return HcclCommDestroy(comm);
    }
]=] SGL_HAS_O_PROJ_HCCL_CHANNELS)
if(NOT SGL_HAS_O_PROJ_HCCL_CHANNELS)
    message(STATUS "Skipping o_proj_allreduce (CANN HCCL channel APIs unavailable)")
    return()
endif()

set(ASCEND_HOME_PATH "${sdk}")
set(ASCEND_CANN_PACKAGE_PATH "${sdk}")
set(SOC_VERSION Ascend910_9382)
set(RUN_MODE npu)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
include("${SGL_ASCENDC_CMAKE}")
ascendc_library(o_proj_allreduce_kernel STATIC "${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/o_proj_allreduce.cpp")
if(TARGET o_proj_allreduce_kernel_interface)
    set_property(TARGET o_proj_allreduce_kernel_interface APPEND PROPERTY HOST_COMPILE_OPTIONS -fPIC)
endif()

set(target sgl_kernel_npu_o_proj_allreduce)
add_library(${target} SHARED op_host/torch_binding.cpp op_host/hccl_context.cpp op_host/soc_guard.cpp)
sgl_target_torch_standard(${target} "${torch_version}")
target_compile_options(${target} PRIVATE ${torch_flags})
target_compile_definitions(${target} PRIVATE HCOMM_WEAK_SYMBOL=)
target_include_directories(${target} PRIVATE op_kernel ${o_proj_includes}
    "${torch_npu_root}/include" ${Python3_INCLUDE_DIRS})
target_link_directories(${target} PRIVATE "${sdk}/lib64")
target_link_options(${target} PRIVATE "LINKER:--wrap=aclrtGetSocName")
# Keep the registration-only objects emitted by ascendc_library.
target_link_libraries(${target} PRIVATE
    "-Wl,--whole-archive" o_proj_allreduce_kernel "-Wl,--no-whole-archive"
    ${TORCH_LIBRARIES} "${TORCH_NPU_LIBRARY}" ${o_proj_libraries})
set_target_properties(${target} PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${SGL_TORCH_OPTIONAL_DIR}"
    CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON SKIP_BUILD_RPATH ON INSTALL_RPATH "")
