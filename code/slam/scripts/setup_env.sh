#!/usr/bin/env bash
# ROS 2 Humble + RTAB-Map from RoboStack, no sudo. Run ONE copy only.
# The env goes on the local disk, not network storage: tens of thousands of small files, read at every ROS launch. The package
# cache stays on network storage, so if the local disk is wiped this script rebuilds the env without downloading.
set -uo pipefail
CONDA=/path/to/miniconda3/bin/conda
ENV=/path/to/tmp/lioslam/env
# No CUDA builds: PCL/VTK would otherwise pull gigabytes of CUDA libraries that nothing here uses.
export CONDA_OVERRIDE_CUDA="" CONDA_REMOTE_MAX_RETRIES=8 CONDA_REMOTE_READ_TIMEOUT_SECS=120 CONDA_REMOTE_CONNECT_TIMEOUT_SECS=30
# Retry until the network is available; downloaded packages stay cached between attempts.
for attempt in $(seq 1 12); do
  until curl -s -A "curl/8" -m 20 -r 0-99 -o /dev/null https://conda.anaconda.org/robostack-humble/noarch/repodata.json; do
    echo "no network $(date +%H:%M:%S), waiting"; sleep 60
  done
  echo "=== attempt $attempt $(date +%H:%M:%S)"
  "$CONDA" create -y -p "$ENV" --override-channels --strict-channel-priority \
    -c robostack-humble -c conda-forge \
    ros-humble-ros-base ros-humble-rtabmap-slam ros-humble-rtabmap-sync ros-humble-rtabmap-util \
    ros-humble-pcl-ros ros-humble-pcl-conversions ros-humble-tf2-ros \
    colcon-common-extensions compilers cmake make pkg-config pyzmq numpy scipy && { echo "ENV_CREATE_DONE"; exit 0; }
  sleep 10
done
echo "ENV_CREATE_FAILED"; exit 1
