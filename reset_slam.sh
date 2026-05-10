#!/bin/bash
# Сброс RTAB-Map карты во время полёта (без перезапуска стека).
# Использовать после /slam_crash_alert или когда визуально карта искажена.

set -e

echo "Сброс карты RTAB-Map..."
ros2 service call /rtabmap/reset std_srvs/srv/Empty
echo ""
echo "Готово. Дрон в новой пустой карте."
echo ""
echo "Рекомендация — вернуть дрон в стартовую зону перед новой миссией:"
echo "  ros2 run uav_nav waypoint_publisher --x 0.0 --y 0.0 --z 1.5"
