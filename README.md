# Multi-Camera ArUco Cube Pose Estimation (ROS Noetic)

ROS 1 workspace for **multi-camera extrinsic calibration** and **robust fused ArUco-cube pose estimation**.

Supported workflows:

1. Live USB multi-camera capture, or replay of existing `/camera_i/image_raw` topics (e.g. rosbag).
2. Extrinsic calibration of N cameras using a physical ArUco cube (GTSAM).
3. Synchronized multi-view cube detection, robust SE(3) fusion, and RViz visualization.

Camera **intrinsics must be supplied** by the user (example placeholders are included).

## Packages

| Package | Role |
|---------|------|
| `multicam_cameras` | USB device mapping, image publishers, launch/RViz generation |
| `multicam_calibration` | Extrinsic calibration, cube geometry, detection params, TF publisher |
| `multicam_cube_pose` | Multi-camera cube detection, robust SE(3) fusion, RViz markers |

## Coordinate frames

- Image topics: `/camera_i/image_raw`, `/camera_i/camera_info`
- Optical frames: `camera_i_optical_frame`
- Extrinsics YAML stores `T_world_cam` as a row-major 4×4 matrix.
  - With `anchored_to_marker: false` (default), `T_world_cam` is `T_ref←cam` in the reference camera optical frame.
- Fused pose is published in `~fixed_frame` (default `camera_0_optical_frame`) as `geometry_msgs/PoseWithCovarianceStamped`.

## Prerequisites

- ROS Noetic, or the provided `.devcontainer`
- OpenCV with ArUco
- GTSAM Python bindings (built in the Dockerfile)
- `manif` / `manifpy` (built in the Dockerfile)
- Per-camera intrinsic YAML files: `multicam_cameras/config/camera_intrinsic_<id>.yaml`
- Physical ArUco cube matching `multicam_calibration/config/extrinsic_cube_calibration.yaml`

### Devcontainer layout

Open this repository as the Catkin `src` folder. The container mounts it at `/workspace/src` and builds in `/workspace`.

```bash
# Host: open the repo folder in VS Code / Cursor and reopen in container.
# After build:
source /workspace/devel/setup.bash
```

Without the container, create a Catkin workspace and place this repo under `src/`, then `catkin_make`.

## 1. Map USB cameras (live mode)

```bash
rosrun multicam_cameras list_usb_cameras.py
rosrun multicam_cameras setup_usb_cameras_by_video_order.py --expect 2 -y
# or: rosrun multicam_cameras setup_usb_cameras.py --expect 2 -y
```

This writes `multicam_cameras/config/camera_devices.yaml` and regenerates:

- `launch/usb_cameras_nodes.generated.launch`
- `rviz/usb_cameras.generated.rviz`

Provide one intrinsic file per camera ID. Example placeholders:

- `config/camera_intrinsic_0.yaml`
- `config/camera_intrinsic_1.yaml`

Regenerate launch/RViz after editing the camera count:

```bash
rosrun multicam_cameras generate_usb_cameras_launch.py -y
```

## 2. Extrinsic calibration

Place the ArUco cube so several cameras see at least one face, then:

```bash
roslaunch multicam_calibration extrinsic_calibration.launch
```

Output: `multicam_calibration/config/camera_extrinsics.yaml`

Inspect calibrated frames:

```bash
roslaunch multicam_calibration visualize_extrinsic_frames.launch
```

Offline frames mode (pre-recorded JPEG folders):

```bash
roslaunch multicam_calibration extrinsic_calibration.launch \
  extrinsic_input_mode:=frames \
  extrinsic_dataset_dir:=/path/to/frames
```

## 3. Fused cube pose estimation

### Live USB cameras

```bash
roslaunch multicam_cube_pose visualize_cube.launch
```

### Rosbag / existing image topics

```bash
# Terminal A: play bag with matching /camera_i/image_raw topics
rosbag play your_recording.bag --clock

# Terminal B
roslaunch multicam_cube_pose visualize_cube.launch \
  launch_usb_cameras:=false \
  use_sim_time:=true
```

Outputs:

- `/visualize_cube/marker_array` — fused cube (opaque) and per-camera cubes
- `/visualize_cube/pose_with_covariance` — robust SE(3) mean pose with 6×6 covariance

## Configuration

| File | Purpose |
|------|---------|
| `multicam_cameras/config/camera_devices.yaml` | Logical camera IDs, USB Bus info, namespaces |
| `multicam_cameras/config/camera_intrinsic_<id>.yaml` | User-supplied intrinsics |
| `multicam_calibration/config/extrinsic_cube_calibration.yaml` | Cube size, marker size, face IDs, dictionary |
| `multicam_calibration/config/cube_pose_detection_params.yaml` | ArUco / PnP thresholds |
| `multicam_calibration/config/camera_extrinsics.yaml` | Calibrated extrinsics (example placeholder shipped) |

## Tests

```bash
# From a sourced Catkin workspace:
catkin_make run_tests_multicam_cube_pose
# Or directly:
nosetests multicam_cube_pose/test
```

## Publication note

Do **not** push this repository until you have explicit authorization to redistribute the code and have chosen a root `LICENSE`. Package manifests currently declare MIT as a placeholder; align them with the rights holder’s decision before publishing.
