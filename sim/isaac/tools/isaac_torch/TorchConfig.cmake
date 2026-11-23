# find_package(Torch) for Isaac Sim 6.2's bundled PyTorch, CPU libraries only (GPU session D1-1, 2026-11-23).
#
# Why: legubiao's rl_quadruped_controller runs inside Isaac's process (its in-process controller manager),
# where Isaac has already loaded its own torch (2.11.0+cu128, omni.isaac.ml_archive). Built against our
# libtorch 2.5.0, the plugin's torch calls bound to Isaac's 2.11 and torch::from_blob threw
# "set_stride is not allowed on a Tensor created from .data or .detach()" in on_activate. Built against
# Isaac's torch headers and libraries, all six controllers activate. Isaac's own TorchConfig.cmake needs a
# CUDA toolkit (Caffe2 uses CUDA) that the container doesn't have; the controller uses CPU tensors only.
#
#   Torch_DIR=<repo>/sim/isaac/tools/isaac_torch colcon build ...   (setup_ros_host.sh TORCH_CMAKE=isaac)
if(DEFINED ENV{ISAAC_TORCH})
  set(_isaac_torch $ENV{ISAAC_TORCH})
else()
  set(_isaac_torch /isaac-sim/extsDeprecated/omni.isaac.ml_archive/pip_prebundle/torch)
endif()
if(NOT EXISTS ${_isaac_torch}/lib/libtorch_cpu.so)
  message(FATAL_ERROR "Isaac's torch not found at ${_isaac_torch} (set ISAAC_TORCH)")
endif()
set(TORCH_INCLUDE_DIRS ${_isaac_torch}/include ${_isaac_torch}/include/torch/csrc/api/include)
foreach(_lib torch torch_cpu c10)
  if(NOT TARGET ${_lib})
    add_library(${_lib} SHARED IMPORTED)
    set_target_properties(${_lib} PROPERTIES IMPORTED_LOCATION ${_isaac_torch}/lib/lib${_lib}.so
                          INTERFACE_INCLUDE_DIRECTORIES "${TORCH_INCLUDE_DIRS}")
  endif()
endforeach()
set(TORCH_LIBRARIES torch torch_cpu c10)
set(TORCH_CXX_FLAGS "-D_GLIBCXX_USE_CXX11_ABI=1")       # 2.11 wheels: C++11 ABI (checked: c10 exports __cxx11)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")
set(Torch_FOUND TRUE)
