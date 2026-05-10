"""
Watchdog скачков visual odometry.

Подписывается на /odom (visual odometry от RTAB-Map) и публикует Bool=True
в /slam_crash_alert когда поза дрона "прыгает" больше JUMP_SPEED_THR м/с
между соседними сообщениями. Это индикатор внутренней корректировки
RTAB-Map (graph optimization после ложного loop closure) — обычно для дрона
неприятный сигнал, но не катастрофа.

Mission_flight подписан на /slam_crash_alert и при тревоге переходит в HOVER
для безопасной паузы. Карту автоматически НЕ сбрасывает — это решение
пользователя через ~/Navigation/reset_slam.sh.

Запуск:
    ros2 run uav_nav odometry_watchdog
"""

import math

import rclpy
from nav_msgs.msg import Odometry
from std_msgs.msg import Bool


# Порог скорости при котором считаем что произошёл крэш SLAM.
# Норма: cruise=2 м/с + дрейф ≤3 м/с пиково.
# Графовая оптимизация после false loop closure обычно даёт скачок
# 2-4 м за один тик /odom (≈10 Гц) → 20-40 м/с — сильно выше порога.
JUMP_SPEED_THR = 8.0   # м/с

# Минимальный интервал между alert-ами, чтобы один скачок не публиковал
# тревогу несколько раз подряд (rclpy при бэклоге может догонять).
ALERT_COOLDOWN_S = 2.0


def main():
    rclpy.init()
    node = rclpy.create_node('odometry_watchdog')

    state = {
        'last_pos':       None,
        'last_time':      None,
        'last_alert_t':   0.0,
        'alert_pub':      None,
    }

    def odom_cb(msg: Odometry) -> None:
        p = msg.pose.pose.position
        cur_pos  = (p.x, p.y, p.z)
        cur_time = node.get_clock().now()

        if state['last_pos'] is not None and state['last_time'] is not None:
            dx = cur_pos[0] - state['last_pos'][0]
            dy = cur_pos[1] - state['last_pos'][1]
            dz = cur_pos[2] - state['last_pos'][2]
            jump = math.sqrt(dx * dx + dy * dy + dz * dz)
            dt = (cur_time - state['last_time']).nanoseconds / 1e9

            if dt > 1e-3:
                speed = jump / dt
                if speed > JUMP_SPEED_THR:
                    now = cur_time.nanoseconds / 1e9
                    if now - state['last_alert_t'] >= ALERT_COOLDOWN_S:
                        node.get_logger().error(
                            f'SLAM CRASH detected: позиция прыгнула {jump:.2f}м '
                            f'за {dt:.3f}с (скорость {speed:.1f} м/с) — '
                            f'от {state["last_pos"]} до {cur_pos}'
                        )
                        alert = Bool()
                        alert.data = True
                        state['alert_pub'].publish(alert)
                        state['last_alert_t'] = now

        state['last_pos']  = cur_pos
        state['last_time'] = cur_time

    state['alert_pub'] = node.create_publisher(Bool, '/slam_crash_alert', 10)
    node.create_subscription(Odometry, '/odom', odom_cb, 10)

    node.get_logger().info(
        f'Watchdog запущен. Порог: {JUMP_SPEED_THR} м/с (~{JUMP_SPEED_THR*0.1:.1f}м/тик при 10 Гц)'
    )

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info('Прервано пользователем.')
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
