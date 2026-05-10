"""
Навигационный стек БПЛА: SLAM + глобальный планировщик A*.

Запускает:
  1. SLAM-стек (odom_bridge, static TF, rtabmap) — через slam.launch.py
  2. global_planner — A*-планировщик на основе grid_map

Использование:
    ros2 launch uav_nav nav.launch.py

Параметры:
    use_sim_time     — true по умолчанию (симуляция Gazebo)
    flight_altitude  — высота полёта, default 1.5 м
    inflation_radius — раздувание препятствий, default 0.5 м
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

    use_sim_time_arg = DeclareLaunchArgument(
        'use_sim_time',
        default_value='true',
        description='Использовать симуляционное время Gazebo',
    )
    flight_altitude_arg = DeclareLaunchArgument(
        'flight_altitude',
        default_value='1.5',
        description='Высота полёта всех waypoints пути (м)',
    )
    inflation_radius_arg = DeclareLaunchArgument(
        'inflation_radius',
        default_value='0.5',
        description='Радиус раздувания препятствий (м)',
    )

    use_sim_time     = LaunchConfiguration('use_sim_time')
    flight_altitude  = LaunchConfiguration('flight_altitude')
    inflation_radius = LaunchConfiguration('inflation_radius')

    # ── 1. SLAM (odom_bridge + static TF + rtabmap) ───────────────────────────
    slam = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(pkg, 'launch', 'slam.launch.py')
        ),
        launch_arguments={'use_sim_time': use_sim_time}.items(),
    )

    # ── 2. Глобальный планировщик A* ──────────────────────────────────────────
    global_planner = Node(
        package='uav_nav',
        executable='global_planner',
        name='global_planner',
        output='screen',
        parameters=[{
            'use_sim_time':     use_sim_time,
            'flight_altitude':  flight_altitude,
            'inflation_radius': inflation_radius,
            'replan_on_new_map': True,
        }],
    )

    # ── 3. YOLO детектор ──────────────────────────────────────────────────────
    yolo_detector = Node(
        package='uav_nav',
        executable='yolo_detector',
        name='yolo_detector',
        output='screen',
        parameters=[{'use_sim_time': use_sim_time}],
    )

    # ── 4. Локализатор препятствий (YOLO bbox + depth → 3D) ───────────────────
    obstacle_localizer = Node(
        package='uav_nav',
        executable='obstacle_localizer',
        name='obstacle_localizer',
        output='screen',
        parameters=[{'use_sim_time': use_sim_time}],
    )

    # ── 5. Локальный планировщик (VFH, velocity control) ─────────────────────
    local_planner = Node(
        package='uav_nav',
        executable='local_planner',
        name='local_planner',
        output='screen',
        parameters=[{
            'use_sim_time':     use_sim_time,
            'cruise_speed':     2.0,
            'avoid_speed':      1.0,
            'goal_radius':      1.2,
            'safe_dist':        1.5,
            'person_inflation': 2.0,
        }],
    )

    # ── 6. Логгер телеметрии ──────────────────────────────────────────────────
    telemetry_logger = Node(
        package='uav_nav',
        executable='telemetry_logger',
        name='telemetry_logger',
        output='screen',
        parameters=[{'use_sim_time': use_sim_time}],
    )

    # ── 7. Watchdog скачков /odom (защита от крэшей SLAM) ────────────────────
    odometry_watchdog = Node(
        package='uav_nav',
        executable='odometry_watchdog',
        name='odometry_watchdog',
        output='screen',
        parameters=[{'use_sim_time': use_sim_time}],
    )

    return LaunchDescription([
        use_sim_time_arg,
        flight_altitude_arg,
        inflation_radius_arg,
        slam,
        global_planner,
        yolo_detector,
        obstacle_localizer,
        local_planner,
        telemetry_logger,
        odometry_watchdog,
    ])
