# Rules applied: slim ROS Noetic image for multi-camera calibration and pose fusion.
FROM ros:noetic

COPY .devcontainer/patch-gtsam-python-cmake.py /tmp/patch-gtsam-python-cmake.py

ENV DEBIAN_FRONTEND=noninteractive
ENV DISABLE_ROS1_EOL_WARNINGS=1

RUN apt-get update && apt-get install -y \
    git \
    git-lfs \
    bash-completion \
    sudo \
    build-essential \
    python3-rosdep \
    python3-catkin-tools \
    python3-nose \
    ros-noetic-rviz \
    ros-noetic-image-proc \
    ros-noetic-cv-bridge \
    ros-noetic-image-view \
    python3-opencv \
    python3-scipy \
    python3-tf2-geometry-msgs \
    libgl1-mesa-glx \
    libgl1-mesa-dri \
    mesa-utils \
    cmake \
    ninja-build \
    libeigen3-dev \
    libboost-all-dev \
    libtbb-dev \
    python3-dev \
    python3-pip \
    python3-setuptools \
    python3-wheel \
    python3-numpy \
    python3-pyparsing \
    python3-yaml \
    python3-typing-extensions \
    v4l-utils \
    && rm -rf /var/lib/apt/lists/*

# GTSAM is not published as ros-noetic-gtsam on packages.ros.org for Focal; build a stable release.
# Patch 4.2.0 python/CMakeLists.txt (upstream CMake bugs); cap parallel jobs to reduce OOM on pybind compile.
RUN git clone --depth 1 --branch 4.2.0 https://github.com/borglab/gtsam.git /tmp/gtsam \
    && python3 /tmp/patch-gtsam-python-cmake.py \
    && cmake -S /tmp/gtsam -B /tmp/gtsam/build \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_PREFIX=/usr/local \
        -DGTSAM_BUILD_TESTS=OFF \
        -DGTSAM_BUILD_EXAMPLES_ALWAYS=OFF \
        -DGTSAM_USE_SYSTEM_EIGEN=ON \
        -DGTSAM_BUILD_WITH_MARCH_NATIVE=OFF \
        -DGTSAM_BUILD_PYTHON=ON \
    && _j="$(nproc)" && if [ "$_j" -gt 4 ]; then _j=4; fi \
    && cmake --build /tmp/gtsam/build --parallel "$_j" \
    && cmake --install /tmp/gtsam/build \
    && cmake --build /tmp/gtsam/build --parallel "$_j" --target python-install \
    && rm -rf /tmp/gtsam \
    && ldconfig

# manif: https://github.com/artivis/manif (used by robust SE(3) fusion).
RUN git clone --depth 1 https://github.com/artivis/manif.git /tmp/manif \
    && cd /tmp/manif \
    && python3 -m pip install --no-cache-dir . \
    && cd / \
    && rm -rf /tmp/manif

# Non-root user: files created under /workspace/src (bind mount) keep the host UID.
# Set build-arg USER_UID / USER_GID in devcontainer.json if host `id -u` is not 1000.
ARG USERNAME=devuser
ARG USER_UID=1000
ARG USER_GID=1000
RUN groupadd --gid ${USER_GID} ${USERNAME} \
    && useradd --uid ${USER_UID} --gid ${USER_GID} -m -s /bin/bash ${USERNAME} \
    && echo "${USERNAME} ALL=(ALL) NOPASSWD:ALL" > /etc/sudoers.d/${USERNAME} \
    && chmod 0440 /etc/sudoers.d/${USERNAME} \
    && mkdir -p /workspace \
    && chown ${USER_UID}:${USER_GID} /workspace \
    && echo "source /opt/ros/noetic/setup.bash" >> /home/${USERNAME}/.bashrc \
    && echo "[ -f /workspace/devel/setup.bash ] && source /workspace/devel/setup.bash" >> /home/${USERNAME}/.bashrc \
    && runuser -u ${USERNAME} -- git config --global --add safe.directory /workspace/src

USER ${USERNAME}
WORKDIR /workspace
