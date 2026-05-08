#!/bin/bash
# Прямой запуск PX4 SITL + Gazebo с твоим миром
# Минует make-таргет, что обходит зависания sitl_run.sh

set -e

PX4_DIR="$HOME/Navigation/PX4-Autopilot"
WORLD="$PX4_DIR/Tools/simulation/gazebo-classic/sitl_gazebo-classic/worlds/uav_diploma.world"
MODEL="iris_depth_camera"
BUILD_DIR="$PX4_DIR/build/px4_sitl_default"

# Чистка предыдущих процессов
echo "Останавливаю предыдущие процессы..."
pkill -9 -f "gzserver|gzclient|px4 -d|px4 -i" 2>/dev/null || true
sleep 2

# Настройка окружения Gazebo
source /usr/share/gazebo-11/setup.sh
source "$PX4_DIR/Tools/simulation/gazebo-classic/setup_gazebo.bash" "$PX4_DIR" "$BUILD_DIR"

export GAZEBO_PLUGIN_PATH="$GAZEBO_PLUGIN_PATH:$BUILD_DIR/build_gazebo-classic"
export GAZEBO_MODEL_PATH="$GAZEBO_MODEL_PATH:$PX4_DIR/Tools/simulation/gazebo-classic/sitl_gazebo-classic/models"
export LD_LIBRARY_PATH="$LD_LIBRARY_PATH:$BUILD_DIR/build_gazebo-classic"
export PX4_SIM_MODEL="gazebo-classic_${MODEL}"

# Запускаем gazebo (server + client) в фоне
echo "Запускаю Gazebo..."
gazebo --verbose -s libgazebo_ros_init.so -s libgazebo_ros_factory.so "$WORLD" &
GAZEBO_PID=$!

# Даём время загрузиться
sleep 5

# Запускаем PX4
echo "Запускаю PX4..."
mkdir -p "$BUILD_DIR/rootfs"
cd "$BUILD_DIR/rootfs"
"$BUILD_DIR/bin/px4" "$BUILD_DIR/etc"

# Когда PX4 завершится — убиваем Gazebo
echo "Останавливаю Gazebo..."
kill $GAZEBO_PID 2>/dev/null || true
