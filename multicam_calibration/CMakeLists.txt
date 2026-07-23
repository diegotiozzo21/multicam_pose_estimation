# Rules applied: keep only extrinsic calibration scripts in install list.
cmake_minimum_required(VERSION 3.0.2)
project(multicam_calibration)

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
  scripts/publish_extrinsic_camera_tf.py
  scripts/extrinsic_calibrator_gtsam.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(DIRECTORY config launch rviz
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
)
