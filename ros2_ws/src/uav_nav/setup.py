from glob import glob

from setuptools import find_packages, setup

package_name = 'uav_nav'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.py')),
        ('share/' + package_name + '/config', glob('config/*')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='glesenb',
    maintainer_email='glesenb@todo.todo',
    description='UAV autonomous navigation',
    license='MIT',
    entry_points={
        'console_scripts': [
            'offboard_control = uav_nav.offboard_control:main',
            'square_flight = uav_nav.square_flight:main',
            'triangle_flight = uav_nav.triangle_flight:main',
            'heartbeat = uav_nav.heartbeat:main',
            'counter_subscriber = uav_nav.counter_subscriber:main',
            'camera_viewer = uav_nav.camera_viewer:main',
            'yolo_detector = uav_nav.yolo_detector:main',
            'odom_bridge = uav_nav.odom_bridge:main',
            'global_planner = uav_nav.global_planner:main',
            'mission_flight = uav_nav.mission_flight:main',
            'obstacle_localizer = uav_nav.obstacle_localizer:main',
            'local_planner = uav_nav.local_planner:main',
            'position_monitor = uav_nav.position_monitor:main',
            'telemetry_logger = uav_nav.telemetry_logger:main',
            'waypoint_publisher = uav_nav.waypoint_publisher:main',
            'odometry_watchdog = uav_nav.odometry_watchdog:main',
        ],
    },
)
