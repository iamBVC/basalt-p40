cmake_minimum_required(VERSION 3.24)

# Build the Pascal kernel tests independently while the rest of the engine still requires Blackwell.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 61)
endif()
if(NOT CMAKE_CUDA_ARCHITECTURES STREQUAL "61")
  message(FATAL_ERROR "The standalone Pascal tests require CMAKE_CUDA_ARCHITECTURES=61")
endif()
set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)
project(basalt_pascal_qsa LANGUAGES CXX CUDA)

find_package(CUDAToolkit 12.0 REQUIRED)
enable_testing()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(root "${CMAKE_CURRENT_LIST_DIR}/../../../..")
set(kernels "${root}/src/models/qwen4exp/kernels")

add_library(qsa_indexer STATIC
  "${kernels}/qsa_select.cu"
  "${kernels}/qsa_select_wide.cu"
  "${kernels}/qsa_topk_part.cu")
target_include_directories(qsa_indexer PUBLIC "${root}/include")

foreach(test IN ITEMS qsa_topk_parity qsa_topk_active_parity qsa_scores_parity)
  add_executable(${test} "../kernels/${test}.cpp")
  target_link_libraries(${test} PRIVATE qsa_indexer CUDA::cudart)
endforeach()

add_test(NAME qsa_topk_parity COMMAND qsa_topk_parity --selftest)
add_test(NAME qsa_topk_active_parity COMMAND qsa_topk_active_parity)
add_test(NAME qsa_scores_parity COMMAND qsa_scores_parity 20)

add_library(qsa_decode STATIC
  "${kernels}/qsa_dec_attn.cu"
  "${kernels}/qsa_decode_attn.cu"
  "${kernels}/qsa_prompt_attn.cu"
  "${kernels}/qsa_prompt_union.cu")
target_include_directories(qsa_decode PUBLIC "${root}/include")
target_include_directories(qsa_decode PRIVATE "${root}/src")
target_compile_definitions(qsa_decode PUBLIC BASALT_CUDA_CC=${CMAKE_CUDA_ARCHITECTURES})
add_executable(qsa_decode_pascal_parity qsa_decode_parity.cpp)
target_link_libraries(qsa_decode_pascal_parity PRIVATE qsa_decode CUDA::cudart)
add_test(NAME qsa_decode_pascal_parity COMMAND qsa_decode_pascal_parity)

add_executable(moe_combine_pascal_parity
  moe_combine_parity.cpp
  "${kernels}/native_moe.cu"
  "${kernels}/native_router.cu")
target_include_directories(moe_combine_pascal_parity PRIVATE "${root}/include")
target_compile_definitions(moe_combine_pascal_parity PRIVATE BASALT_CUDA_CC=${CMAKE_CUDA_ARCHITECTURES})
target_compile_options(moe_combine_pascal_parity PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math>)
target_link_libraries(moe_combine_pascal_parity PRIVATE CUDA::cudart)
add_test(NAME moe_combine_pascal_parity COMMAND moe_combine_pascal_parity)
set_tests_properties(moe_combine_pascal_parity PROPERTIES TIMEOUT 20)

add_executable(nvfp4_expert_pascal_parity
  nvfp4_expert_parity.cpp
  "${root}/src/kernels/cuda/expert_plan.cu"
  "${root}/src/kernels/cuda/iq_kernels.cu"
  "${root}/src/kernels/cuda/exl3_kernels.cu")
target_include_directories(nvfp4_expert_pascal_parity PRIVATE "${root}/include" "${root}/src")
target_compile_definitions(nvfp4_expert_pascal_parity PRIVATE BASALT_CUDA_CC=${CMAKE_CUDA_ARCHITECTURES})
target_link_libraries(nvfp4_expert_pascal_parity PRIVATE CUDA::cudart)
add_test(NAME nvfp4_expert_pascal_parity COMMAND nvfp4_expert_pascal_parity)
add_test(NAME expert_plan_pascal_parity COMMAND nvfp4_expert_pascal_parity --routing)
set_tests_properties(nvfp4_expert_pascal_parity PROPERTIES TIMEOUT 30)
set_tests_properties(expert_plan_pascal_parity PROPERTIES TIMEOUT 30)

add_executable(region_copy_pascal_parity
  region_copy_parity.cpp
  "${root}/src/core/region_copy.cu")
target_include_directories(region_copy_pascal_parity PRIVATE "${root}/include")
target_compile_definitions(region_copy_pascal_parity PRIVATE BASALT_CUDA_CC=${CMAKE_CUDA_ARCHITECTURES})
target_link_libraries(region_copy_pascal_parity PRIVATE CUDA::cudart)
add_test(NAME region_copy_pascal_parity COMMAND region_copy_pascal_parity)
set_tests_properties(region_copy_pascal_parity PROPERTIES TIMEOUT 30)

add_executable(mhc_prompt_pascal_parity
  mhc_prompt_parity.cpp
  "${root}/src/kernels/cuda/mhc.cu")
target_include_directories(mhc_prompt_pascal_parity PRIVATE "${root}/include")
target_link_libraries(mhc_prompt_pascal_parity PRIVATE CUDA::cudart)
add_test(NAME mhc_prompt_pascal_parity COMMAND mhc_prompt_pascal_parity)
set_tests_properties(mhc_prompt_pascal_parity PROPERTIES TIMEOUT 30)

add_executable(head_topk_pascal_parity
  head_topk_parity.cu
  "${root}/src/kernels/cuda/head_topk.cu")
target_include_directories(head_topk_pascal_parity PRIVATE "${root}/include")
target_compile_definitions(head_topk_pascal_parity PRIVATE BASALT_CUDA_CC=61)
target_link_libraries(head_topk_pascal_parity PRIVATE CUDA::cudart)
add_test(NAME head_topk_pascal_parity COMMAND head_topk_pascal_parity)
set_tests_properties(head_topk_pascal_parity PROPERTIES TIMEOUT 60)

add_executable(gdn_chunk_pascal_parity
  "../prefill/gdn_chunk_parity.cu"
  "${root}/src/kernels/cuda/gdn_prompt.cu")
target_include_directories(gdn_chunk_pascal_parity PRIVATE "${root}/include")
target_compile_definitions(gdn_chunk_pascal_parity PRIVATE BASALT_CUDA_CC=61)
target_compile_options(gdn_chunk_pascal_parity PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math>)
target_link_libraries(gdn_chunk_pascal_parity PRIVATE CUDA::cudart)
add_test(NAME gdn_chunk_pascal_parity COMMAND gdn_chunk_pascal_parity 19)
set_tests_properties(gdn_chunk_pascal_parity PROPERTIES TIMEOUT 120)

add_executable(dense_projection_pascal_parity
  dense_projection_parity.cu
  "${root}/src/kernels/cuda/dense_ops.cu"
  "${root}/src/kernels/cuda/q8_mma.cu"
  "${root}/src/prefill/i8_gemm.cu")
target_include_directories(dense_projection_pascal_parity PRIVATE "${root}/include" "${root}/src")
target_compile_definitions(dense_projection_pascal_parity PRIVATE BASALT_CUDA_CC=61)
target_link_libraries(dense_projection_pascal_parity PRIVATE CUDA::cudart)
add_test(NAME dense_projection_pascal_parity COMMAND dense_projection_pascal_parity)
set_tests_properties(dense_projection_pascal_parity PROPERTIES TIMEOUT 30)
