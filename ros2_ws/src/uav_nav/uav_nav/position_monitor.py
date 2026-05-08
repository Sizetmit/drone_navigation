#!/usr/bin/env python3
"""Описание что делает узел."""

# 1. Импорты
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from px4_msgs.msg import VehicleLocalPosition


# 2. Класс узла
class PositionMonitor(Node):
    def __init__(self):
        super().__init__('position_monitor')

        # 3. QoS для PX4
        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )

        # 4. Атрибуты
        self.position = [0.0, 0.0, 0.0]

        # 5. Подписчик
        self.create_subscription(
            VehicleLocalPosition,
            '/fmu/out/vehicle_local_position_v1',
            self.position_callback,
            qos
        )

        # 6. Таймер

        # ЗАДАНИЕ: создай таймер на 1 секунду который вызывает self.print_position
        # Подсказка: self.create_timer(period, callback)

        self.get_logger().info('Position Monitor запущен')

    def position_callback(self, msg):
        # ЗАДАНИЕ: сохрани msg.x, msg.y, msg.z в self.position
        pass

    def print_position(self):
        # ЗАДАНИЕ: выведи позицию через self.get_logger().info(...)
        # Не забудь конвертировать z (NED → высота): высота = -z
        # Используй f-string с форматом {value:.2f}
        pass


# 7. main
def main(args=None):
    rclpy.init(args=args)
    node = PositionMonitor()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()