cmake_minimum_required(VERSION 3.18 FATAL_ERROR)

project(leapct CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

find_package(CUDAToolkit 11.7 REQUIRED)
find_package(OpenMP REQUIRED)

if (WIN32)
  set(CMAKE_SHARED_LIBRARY_PREFIX "lib")
  set(CMAKE_STATIC_LIBRARY_PREFIX "lib")
endif()


set(LEAP_CPP_DIR "${CMAKE_CURRENT_LIST_DIR}/../src_cpp")
set(LEAP_CUDA_DIR "${CMAKE_CURRENT_LIST_DIR}/../src_cuda")
file(GLOB HEADER_CPP CONFIGURE_DEPENDS "${LEAP_CPP_DIR}/include/*.h")
file(GLOB HEADER_CUDA CONFIGURE_DEPENDS "${LEAP_CUDA_DIR}/include/*.h" "${LEAP_CUDA_DIR}/include/*.cuh")
set(HEADER ${HEADER_CPP} ${HEADER_CUDA})

set(SRC_CPP
  tomographic_models.cpp
  list_of_tomographic_models.cpp
  tomographic_models_c_interface.cpp
  parameters.cpp
  projectors.cpp
  filtered_backprojection.cpp
  projectors_SF_cpu.cpp
  projectors_symmetric_cpu.cpp
  projectors_Siddon_cpu.cpp
  sensitivity_cpu.cpp
  ramp_filter_cpu.cpp
  ray_weighting_cpu.cpp
  find_center_cpu.cpp
  sinogram_replacement.cpp
  resample_cpu.cpp
  cpu_utils.cpp
  phantom.cpp
  analytic_ray_tracing.cpp
  rebin.cpp
  file_io.cpp
)
list(TRANSFORM SRC_CPP PREPEND "${LEAP_CPP_DIR}/")

set(SRC_CU
  projectors_SF.cu
  projectors_extendedSF.cu
  projectors_symmetric.cu
  projectors_Siddon.cu
  backprojectors_VD.cu
  sensitivity.cu
  ramp_filter.cu
  resample.cu
  noise_filters.cu
  total_variation.cu
  matching_pursuit.cu
  bilateral_filter.cu
  guided_filter.cu
  geometric_calibration.cu
  ray_weighting.cu
  scatter_models.cu
  analytic_ray_tracing_gpu.cu
  cuda_utils.cu
)
list(TRANSFORM SRC_CU PREPEND "${LEAP_CUDA_DIR}/")

include_directories(
  "${LEAP_CPP_DIR}/include"
  "${LEAP_CUDA_DIR}/include"
)

add_library(leapct SHARED
  ${HEADER}
  ${SRC_CPP}
  ${SRC_CU}
)
target_compile_definitions(leapct PRIVATE PROJECTOR_EXPORTS __INCLUDE_CUFFT)
target_compile_definitions(leapct PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:WIN32>)

# <<<--- Create filters for subfolders for Visual Studio
set_property(GLOBAL PROPERTY USE_FOLDERS ON)

file(GLOB_RECURSE _source_list
  LIST_DIRECTORIES false
  ${HEADER}
  ${SRC_CPP}
  ${SRC_CU}
)

foreach(_source IN ITEMS ${_source_list})
  get_filename_component(_source_path "${_source}" PATH)
  file(RELATIVE_PATH _source_path_rel "${PROJECT_SOURCE_DIR}" "${_source_path}")
  string(REPLACE "/" "\\" _group_path "${_source_path_rel}")
  source_group("${_group_path}" FILES "${_source}")
endforeach()
# --->>>

target_link_libraries(${PROJECT_NAME}
  PRIVATE OpenMP::OpenMP_CXX CUDA::cudart CUDA::cublas CUDA::cufft
)

target_compile_options(leapct PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:
  --use_fast_math
>)

if(CMAKE_VERSION VERSION_GREATER "3.23")
    message("Building for all major cuda architectures")
    set_property(TARGET leapct PROPERTY CUDA_ARCHITECTURES all-major)
endif()


install(TARGETS ${PROJECT_NAME}
  PUBLIC_HEADER DESTINATION include
  RUNTIME DESTINATION bin
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
)
