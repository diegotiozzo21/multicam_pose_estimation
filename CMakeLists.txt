# Rules applied: portable Catkin toplevel for a source workspace layout.
# Open this repository as the `src` folder of a Catkin workspace, or mount it
# at /workspace/src in the provided devcontainer, then run catkin_make from /workspace.
cmake_minimum_required(VERSION 3.0.2)
project(multicam_pose_estimation)
find_package(catkin REQUIRED)
catkin_workspace()
