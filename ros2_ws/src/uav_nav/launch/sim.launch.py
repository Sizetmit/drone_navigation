"""
Запуск всех ROS2-нод симуляции одной командой:
    ros2 launch uav_nav sim.launch.py

Чтобы добавить новую ноду — скопируй блок Node(...) ниже и раскомментируй.
PX4 SITL и DDS-агент запускаются отдельно через start_sim.sh.
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():

    conf_arg = DeclareLaunchArgument(
        'confidence_threshold',
        default_value='0.4',
        description='Минимальная уверенность YOLO (0.0–1.0)',
    )
    model_arg = DeclareLaunchArgument(
        'model_path',
        default_value='yolov8n.pt',
        description='Путь к .pt файлу YOLOv8',
    )

    camera_viewer = Node(
        package='uav_nav',
        executable='camera_viewer',
        name='camera_viewer',
        output='screen',
    )

    yolo_detector = Node(
        package='uav_nav',
        executable='yolo_detector',
        name='yolo_detector',
        output='screen',
        parameters=[{
            'confidence_threshold': LaunchConfiguration('confidence_threshold'),
            'model_path': LaunchConfiguration('model_path'),
        }],
    )

    # --- Шаблон для будущих нод ---
    # square_flight = Node(
    #     package='uav_nav',
    #     executable='square_flight',
    #     name='square_flight',
    #     output='screen',
    # )

    return LaunchDescription([
        conf_arg,
        model_arg,
        camera_viewer,
        yolo_detector,
        # square_flight,   # ← раскомментируй когда нужно
    ])
