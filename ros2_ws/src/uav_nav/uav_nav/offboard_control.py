#!/usr/bin/env python3
"""
Offboard-контроллер для PX4 v1.17 + ROS2 Humble
Топики: vehicle_status_v4, vehicle_local_position_v1
Классы px4_msgs: VehicleStatus, VehicleLocalPosition (без суффиксов)
"""

import rclpy
from rclpy.node import Node
from rclpy.clock import Clock
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy

from px4_msgs.msg import (
    OffboardControlMode,
    TrajectorySetpoint,
    VehicleCommand,
    VehicleLocalPosition,
    VehicleStatus,
)


class OffboardController(Node):

    def __init__(self):
        super().__init__('offboard_controller')

        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )

        # Публикаторы → PX4
        self.pub_mode = self.create_publisher(
            OffboardControlMode, '/fmu/in/offboard_control_mode', qos)
        self.pub_sp = self.create_publisher(
            TrajectorySetpoint, '/fmu/in/trajectory_setpoint', qos)
        self.pub_cmd = self.create_publisher(
            VehicleCommand, '/fmu/in/vehicle_command', qos)

        # Подписчики ← PX4
        # Топики с суффиксами _v4/_v1, но классы без суффиксов!
        self.create_subscription(
            VehicleLocalPosition,
            '/fmu/out/vehicle_local_position_v1',
            self.position_cb, qos)
        self.create_subscription(
            VehicleStatus,
            '/fmu/out/vehicle_status_v4',
            self.status_cb, qos)

        self.pos = [0.0, 0.0, 0.0]
        self.arming_state = 0
        self.counter = 0

        self.timer = self.create_timer(0.1, self.tick)
        self.get_logger().info('Контроллер запущен')

    def position_cb(self, msg):
        self.pos = [msg.x, msg.y, msg.z]

    def status_cb(self, msg):
        self.arming_state = msg.arming_state

    def tick(self):
        self.publish_offboard_mode()

        if self.counter == 10:
            self.set_offboard_mode()
            self.arm()

        self.publish_setpoint(x=0.0, y=0.0, z=-5.0)

        if self.counter % 20 == 0:
            armed = "ARMED" if self.arming_state == 2 else "DISARMED"
            self.get_logger().info(
                f'[{armed}] Высота: {-self.pos[2]:.2f}м'
            )

        self.counter += 1

    def publish_offboard_mode(self):
        msg = OffboardControlMode()
        msg.position = True
        msg.velocity = False
        msg.acceleration = False
        msg.timestamp = int(Clock().now().nanoseconds / 1000)
        self.pub_mode.publish(msg)

    def publish_setpoint(self, x, y, z, yaw=0.0):
        msg = TrajectorySetpoint()
        msg.position = [float(x), float(y), float(z)]
        msg.yaw = float(yaw)
        msg.timestamp = int(Clock().now().nanoseconds / 1000)
        self.pub_sp.publish(msg)

    def arm(self):
        self.send_command(
            VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, param1=1.0)
        self.get_logger().info('ARM отправлен')

    def set_offboard_mode(self):
        self.send_command(
            VehicleCommand.VEHICLE_CMD_DO_SET_MODE,
            param1=1.0, param2=6.0)
        self.get_logger().info('OFFBOARD MODE отправлен')

    def send_command(self, cmd, param1=0.0, param2=0.0):
        msg = VehicleCommand()
        msg.command = cmd
        msg.param1 = param1
        msg.param2 = param2
        msg.target_system = 1
        msg.target_component = 1
        msg.source_system = 1
        msg.source_component = 1
        msg.from_external = True
        msg.timestamp = int(Clock().now().nanoseconds / 1000)
        self.pub_cmd.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = OffboardController()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info('Остановка — дизарм')
        node.send_command(
            VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, param1=0.0)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
