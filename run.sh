#!/bin/bash
# Starts the solution; the same script for every task and variant (the node reads /sim/task itself).
# GRASP_MODE=side (default) tries side grasps first and falls back to top ones; GRASP_MODE=top does the opposite.
exec ros2 run sorter sorter --ros-args -p use_sim_time:=true -p grasp_mode:="${GRASP_MODE:-side}" \
  -p semantic:="${SORTER_SEMANTIC:-false}"
