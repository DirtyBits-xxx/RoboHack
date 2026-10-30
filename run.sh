#!/bin/bash
# Starts the solution; the same script for every task and variant (the node reads /sim/task itself).
exec ros2 run sorter sorter --ros-args -p use_sim_time:=true
