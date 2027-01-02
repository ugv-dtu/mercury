# Ubuntu 22.04 + ROS 2 Humble + Gazebo Harmonic, for running the lane-memory simulation on any Linux host.
# Build and run it with docker/sim.sh.
FROM osrf/ros:humble-desktop

RUN apt-get update && apt-get install -y curl gnupg lsb-release \
 && curl -fsSL https://packages.osrfoundation.org/gazebo.gpg -o /usr/share/keyrings/pkgs-osrf-archive-keyring.gpg \
 && echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/pkgs-osrf-archive-keyring.gpg] https://packages.osrfoundation.org/gazebo/ubuntu-stable jammy main" \
      > /etc/apt/sources.list.d/gazebo-stable.list \
 && apt-get update && apt-get install -y \
      gz-harmonic ros-humble-ros-gzharmonic \
      ros-humble-navigation2 ros-humble-nav2-mppi-controller \
      ros-humble-robot-localization ros-humble-slam-toolbox \
      ros-humble-ros2-control ros-humble-ros2-controllers ros-humble-controller-manager ros-humble-ros2controlcli \
      ros-humble-rmw-cyclonedds-cpp ros-humble-xacro \
      python3-colcon-common-extensions python3-pip python3-opencv \
      mesa-utils libgl1-mesa-dri libegl-mesa0 \
 && rm -rf /var/lib/apt/lists/*

RUN pip3 install "numpy==1.26.4" "scipy==1.15.3" "onnxruntime==1.23.2" "pytest==6.2.5"

# There is no Humble + Harmonic binary of gz_ros2_control, so build it from source.
ENV GZ_VERSION=harmonic
RUN mkdir -p /opt/gz_control_ws/src && cd /opt/gz_control_ws \
 && git clone --depth 1 -b humble https://github.com/ros-controls/gz_ros2_control.git src/gz_ros2_control \
 && . /opt/ros/humble/setup.sh \
 && colcon build --packages-select gz_ros2_control --cmake-args -DBUILD_TESTING=OFF

# Remaining package dependencies. The skipped keys would pull in Gazebo Fortress, or are hardware only.
COPY src /tmp/deps/src
RUN apt-get update && rosdep update --rosdistro humble \
 && rosdep install --from-paths /tmp/deps/src --ignore-src -r -y --rosdistro humble \
      --skip-keys="rplidar_ros ros_gz ros_gz_sim ros_gz_bridge gz_ros2_control" \
 && apt-get install -y ros-humble-tf-transformations && pip3 install transforms3d \
 && rm -rf /tmp/deps /var/lib/apt/lists/*

# Ubuntu's transforms3d 0.3.1 does not work with NumPy 1.26.
RUN pip3 install --upgrade "transforms3d==0.4.2"

# Same user id as the host, so files written to the repo stay yours.
ARG UID=1000
RUN useradd -m -u ${UID} -s /bin/bash dev \
 && ln -s /opt/gz_control_ws /home/dev/gz_control_ws \
 && mkdir -p /ws/mercury/build /ws/mercury/install /ws/mercury/log && chown -R dev:dev /ws \
 && printf '%s\n' 'source /opt/ros/humble/setup.bash' 'source /opt/gz_control_ws/install/setup.bash' \
      '[ -f /ws/mercury/install/setup.bash ] && source /ws/mercury/install/setup.bash' >> /home/dev/.bashrc
ENV GZ_SIM_SYSTEM_PLUGIN_PATH=/opt/gz_control_ws/install/gz_ros2_control/lib
USER dev
WORKDIR /ws/mercury
