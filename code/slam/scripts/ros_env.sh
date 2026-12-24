# Source this: the ROS 2 environment for this project, kept off the network and apart from other users.
source /path/to/miniconda3/etc/profile.d/conda.sh
conda activate /path/to/tmp/lioslam/env  # built by setup_env.sh
export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-87} ROS_LOCALHOST_ONLY=1
# Keep ROS logs and RTAB-Map's files out of the home directory.
export ROS_HOME=/path/to/tmp/lioslam/ros_home ROS_LOG_DIR=/path/to/tmp/lioslam/ros_home/log
mkdir -p "$ROS_LOG_DIR"
LIOSLAM=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
[ -f "$LIOSLAM/ws/install/setup.bash" ] && source "$LIOSLAM/ws/install/setup.bash"
export LIOSLAM
