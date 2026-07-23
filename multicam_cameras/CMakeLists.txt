# Rules applied: reviewable package install list for public multicam cameras package.
cmake_minimum_required(VERSION 3.0.2)
project(multicam_cameras)

find_package(catkin REQUIRED COMPONENTS
  rospy
  cv_bridge
  sensor_msgs
  geometry_msgs
  std_msgs
  tf
  tf2_ros
  tf2_geometry_msgs
)

catkin_package()

catkin_install_python(PROGRAMS
  scripts/usb_camera_publisher.py
  scripts/list_usb_cameras.py
  scripts/v4l2_usb_bus.py
  scripts/setup_usb_cameras.py
  scripts/setup_usb_cameras_by_video_order.py
  scripts/generate_usb_cameras_launch.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(DIRECTORY launch rviz config
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
)
