# Rules applied: install only fused-pose visualization scripts.
cmake_minimum_required(VERSION 3.0.2)
project(multicam_cube_pose)

find_package(catkin REQUIRED COMPONENTS
  rospy
  message_filters
  sensor_msgs
  visualization_msgs
  geometry_msgs
  tf2_ros
  tf
  cv_bridge
  std_msgs
)

catkin_package()

catkin_install_python(PROGRAMS
  scripts/visualize_cube.py
  scripts/robust_mean_se3.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

if(CATKIN_ENABLE_TESTING)
  catkin_add_nosetests(test)
endif()

install(DIRECTORY config launch rviz
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
)
