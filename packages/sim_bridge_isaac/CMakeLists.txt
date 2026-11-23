cmake_minimum_required(VERSION 3.16)
project(sim_bridge_isaac LANGUAGES CXX)

if(CMAKE_CXX_COMPILER_ID MATCHES "(GNU|Clang)")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)
find_package(controller_interface REQUIRED)
find_package(hardware_interface REQUIRED)
find_package(pluginlib REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_lifecycle REQUIRED)

# isaac_pd_chain: loaded by Isaac's in-process controller manager (decisions 2026-11-23)
add_library(isaac_pd_chain SHARED src/isaac_pd_chain.cpp)
target_compile_features(isaac_pd_chain PUBLIC cxx_std_17)
target_include_directories(isaac_pd_chain PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include/${PROJECT_NAME}>)
target_link_libraries(isaac_pd_chain PUBLIC
  controller_interface::controller_interface hardware_interface::hardware_interface
  pluginlib::pluginlib rclcpp::rclcpp rclcpp_lifecycle::rclcpp_lifecycle)
pluginlib_export_plugin_description_file(controller_interface isaac_pd_chain.xml)

install(TARGETS isaac_pd_chain EXPORT export_${PROJECT_NAME}
  ARCHIVE DESTINATION lib LIBRARY DESTINATION lib RUNTIME DESTINATION bin)
install(DIRECTORY include/ DESTINATION include/${PROJECT_NAME})
install(DIRECTORY config launch DESTINATION share/${PROJECT_NAME})
ament_python_install_package(${PROJECT_NAME})   # sim_bridge_isaac/: pure-Python helpers (Mac-tested)
file(GLOB NODE_SCRIPTS ${CMAKE_CURRENT_SOURCE_DIR}/scripts/*.py)   # ROS-side nodes (system Jazzy)
install(PROGRAMS ${NODE_SCRIPTS} DESTINATION lib/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  find_package(controller_manager REQUIRED)
  find_package(ros2_control_test_assets REQUIRED)
  ament_add_gtest(test_isaac_pd_chain test/test_isaac_pd_chain.cpp)
  target_link_libraries(test_isaac_pd_chain isaac_pd_chain controller_manager::controller_manager
    ros2_control_test_assets::ros2_control_test_assets)
endif()

ament_export_targets(export_${PROJECT_NAME} HAS_LIBRARY_TARGET)
ament_export_dependencies(controller_interface hardware_interface pluginlib rclcpp rclcpp_lifecycle)
ament_package()
