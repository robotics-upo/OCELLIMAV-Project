#!/usr/bin/env bash
# run_geometry.sh <input txt> <output csv> [ocelliopt_node|ocelliopt_node_zeroed]
set -eo pipefail
export ROS_MASTER_URI=${ROS_MASTER_URI:-http://localhost:11311}  # ros::init needs it; no roscore is used
. /opt/ws/devel/setup.sh
export ROS_LOG_DIR=${ROS_LOG_DIR:-$(mktemp -d)}
timeout "${GEOMETRY_TIMEOUT:-3000}" "/opt/ws/devel/lib/ocelli_optimizer/${3:-ocelliopt_node}" "$1" > "$2"
