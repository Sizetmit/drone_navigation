"""
Полная система автономной навигации БПЛА — запуск одной командой.

    ros2 launch uav_nav full_system.launch.py

Запускает:
  ── SLAM-стек (через nav.launch.py) ────────────────────────────────────────
  1. odom_bridge        — PX4 NED/FRD → ROS ENU/FLU + TF odom→base_link
  2. static TF          — base_link → camera_link → camera_optical_frame
  3. rtabmap            — RGB-D SLAM, строит /rtabmap/grid_map

  ── Планировщики ────────────────────────────────────────────────────────────
  4. global_planner     — A* по grid_map, /goal_pose → /global_path
  5. obstacle_localizer — YOLO bbox + depth → /obstacles_3d, /obstacles_map
  6. local_planner      — VFH + /global_path → velocity setpoints → PX4

  ── Восприятие ──────────────────────────────────────────────────────────────
  7. yolo_detector      — /camera/image_raw → /yolo/detections + /yolo/annotated

Параметры запуска:
  use_sim_time       (default true)
  flight_altitude    (default 1.5 м)
  inflation_radius   (default 0.5 м)
  lookahead_dist     (default 2.0 м)
  cruise_speed       (default 2.0 м/с)
  confidence_threshold (default 0.4)
  model_path         (default 'yolov8n.pt')
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():

    pkg = get_package_share_directory('uav_nav')

    # ── Аргументы ─────────────────────────────────────────────────────────────
    args = [
        DeclareLaunchArgument('use_sim_time',          default_value='true'),
        DeclareLaunchArgument('flight_altitude',       default_value='1.5'),
        DeclareLaunchArgument('inflation_radius',      default_value='0.5'),
        DeclareLaunchArgument('lookahead_dist',        default_value='2.0'),
        DeclareLaunchArgument('cruise_speed',          default_value='2.0'),
        DeclareLaunchArgument('confidence_threshold',  default_value='0.4'),
        DeclareLaunchArgument('model_path',            default_value='yolov8n.pt'),
    ]

    use_sim_time         = LaunchConfiguration('use_sim_time')
    flight_altitude      = LaunchConfiguration('flight_altitude')
    inflation_radius     = LaunchConfiguration('inflation_radius')
    lookahead_dist       = LaunchConfiguration('lookahead_dist')
    cruise_speed         = LaunchConfiguration('cruise_speed')
    confidence_threshold = LaunchConfiguration('confidence_threshold')
    model_path           = LaunchConfiguration('model_path')

    # ── 1-4. SLAM + глобальный планировщик (через nav.launch.py) ─────────────
    nav_stack = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(pkg, 'launch', 'nav.launch.py')
        ),
        launch_arguments={
            'use_sim_time':     use_sim_time,
            'flight_altitude':  flight_altitude,
            'inflation_radius': inflation_radius,
        }.items(),
    )

    # ── 5. Полётный контроллер миссии ────────────────────────────────────────
    # Управляет дроном: ARM → TAKEOFF → ждёт /global_path → летит → LAND
    # Это единственный узел, который отправляет setpoints в PX4.
    mission_flight = Node(
        package='uav_nav',
        executable='mission_flight',
        name='mission_flight',
        output='screen',
        parameters=[{
            'use_sim_time':     use_sim_time,
            'flight_altitude':  flight_altitude,
        }],
    )

    # ── 6. YOLO детектор ──────────────────────────────────────────────────────
    yolo_detector = Node(
        package='uav_nav',
        executable='yolo_detector',
        name='yolo_detector',
        output='screen',
        parameters=[{
            'use_sim_time':          use_sim_time,
            'confidence_threshold':  confidence_threshold,
            'model_path':            model_path,
        }],
    )

    # ── 7. Obstacle localizer ─────────────────────────────────────────────────
    obstacle_localizer = Node(
        package='uav_nav',
        executable='obstacle_localizer',
        name='obstacle_localizer',
        output='screen',
        parameters=[{'use_sim_time': use_sim_time}],
    )

    return LaunchDescription(args + [
        nav_stack,
        mission_flight,
        yolo_detector,
        obstacle_localizer,
    ])
