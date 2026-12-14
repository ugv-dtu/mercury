FROM osrf/ros:humble-desktop
SHELL ["/bin/bash", "-c"]

ENV DEBIAN_FRONTEND=noninteractive

RUN apt update && apt install -y \
    python3-colcon-common-extensions \
    python3-rosdep \
    python3-pip \
    python3-venv \
    python3-psutil \
    python3-serial \
    ros-humble-robot-localization \
    ros-humble-slam-toolbox \
    ros-humble-navigation2 \
    ros-humble-nav2-bringup \
    ros-humble-ros-gz \
    ros-humble-gz-ros2-control \
    ros-humble-ros2-control \
    ros-humble-ros2-controllers \
    ros-humble-xacro \
    ros-humble-rplidar-ros \
    ros-humble-realsense2-camera \
    ros-humble-tf-transformations \
    sudo \
    git \
    vim \
    neovim \
    nano \
    && rm -rf /var/lib/apt/lists/*

RUN if [ ! -f /etc/ros/rosdep/sources.list.d/20-default.list ]; then \
        rosdep init; \
    fi && rosdep update

COPY requirements.txt /tmp/requirements.txt
RUN python3 -m venv /root/mercury_venv --system-site-packages \
    && /root/mercury_venv/bin/pip install --no-cache-dir --upgrade pip \
    && /root/mercury_venv/bin/pip install --no-cache-dir -r /tmp/requirements.txt \
    && rm -f /tmp/requirements.txt

RUN echo "source /opt/ros/humble/setup.bash" >> /root/.bashrc \
    && echo "source /root/mercury_venv/bin/activate" >> /root/.bashrc

CMD ["/bin/bash"]