#!/usr/bin/env bash
# Usage: docker/sim.sh image | build | shell | run <command...>
#   image  build the Docker image         build  compile the workspace inside it
#   RMW=rmw_cyclonedds_cpp docker/sim.sh run ./smoke_test.sh   (choose the ROS middleware)
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMG=mercury-sim:humble
RMW="${RMW:-rmw_fastrtps_cpp}"
SLOT="${SLOT:-0}"   # give each parallel simulation its own number, so they cannot hear each other
MEM="${MEM:-2500m}" # hard memory limit per container; a runaway run is killed, not the laptop

in_container() {
  local gpu=() tty=()
  # Intel/AMD rendering through /dev/dri. GPU=nvidia needs nvidia-container-toolkit on the host.
  if [ "${GPU:-dri}" = nvidia ]; then
    gpu=(--gpus all -e NVIDIA_DRIVER_CAPABILITIES=all)
  else
    # Pass only non-NVIDIA cards: without its own driver in the image, Gazebo picks the NVIDIA card and never renders.
    local node dev
    for node in /sys/class/drm/card[0-9]* /sys/class/drm/renderD*; do
      dev=/dev/dri/$(basename "$node")
      [ -e "$dev" ] && [ "$(cat "$node/device/vendor" 2>/dev/null)" != 0x10de ] || continue
      gpu+=(--device "$dev" --group-add "$(stat -c %g "$dev")")
    done
  fi
  [ -t 0 ] && tty=(-it)
  # build/install/log live in Docker volumes, so the host's own copies are never touched.
  docker run --rm --init "${tty[@]}" "${gpu[@]}" --shm-size 1g --memory "$MEM" --memory-swap "$MEM" --name "mercury_${SLOT}_$$" \
    -e ROS_DOMAIN_ID="$SLOT" -e GZ_PARTITION="slot$SLOT" \
    -e RMW_IMPLEMENTATION="$RMW" -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
    -v "$REPO":/ws/mercury \
    -v mercury_build:/ws/mercury/build -v mercury_install:/ws/mercury/install -v mercury_log:/ws/mercury/log \
    "$IMG" "$@"
}

case "${1:-}" in
  image) docker build --build-arg UID="$(id -u)" -t "$IMG" -f "$REPO/docker/Dockerfile" "$REPO" ;;
  build) MEM=6g in_container bash -ic 'colcon build --symlink-install --packages-skip rplidar_ros' ;;
  shell) in_container bash ;;
  run)   shift; in_container bash -ic '"$@"' _ "$@" ;;
  *)     sed -n '2,4p' "$0"; exit 1 ;;
esac
