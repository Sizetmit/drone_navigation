#!/usr/bin/env python3
"""
CLI-инструмент задания waypoints без RViz.

Использование:
    ros2 run uav_nav waypoint_publisher --x 5.0 --y 0.0
    ros2 run uav_nav waypoint_publisher --preset test3_full_route
    ros2 run uav_nav waypoint_publisher --file ~/Navigation/missions/route_full.yaml
    ros2 run uav_nav waypoint_publisher --interactive

Публикует geometry_msgs/PoseStamped в /goal_pose (тот же топик что RViz).
Ждёт достижения каждой точки перед переходом к следующей.
"""

import argparse
import math
import os
import sys
import time

import yaml
import rclpy
from geometry_msgs.msg import PoseStamped
from px4_msgs.msg import VehicleLocalPosition
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy

# Достижение цели проверяем по PX4 EKF NED, а НЕ по /odom — RTAB-Map отвергает
# loop closures, и визуальная одометрия может разойтись с реальной позицией на ~1.5м.
_PX4_QOS = QoSProfile(
    reliability=ReliabilityPolicy.BEST_EFFORT,
    durability=DurabilityPolicy.TRANSIENT_LOCAL,
    history=HistoryPolicy.KEEP_LAST,
    depth=1,
)

# ── Пресеты ───────────────────────────────────────────────────────────────────
PRESETS: dict[str, list[tuple[float, float]]] = {
    'test1_straight':    [(5.0, 0.0)],
    'test2_around_car':  [(8.0, 3.0)],
    'test3_full_route':  [
        (5.0,  0.0),
        (8.0,  3.0),
        (15.0, 0.0),
        (20.0, 0.0),
        (25.0, 0.0),
        (30.0, 0.0),
    ],
    'test4_zigzag': [
        (5.0,  0.0),
        (5.0,  5.0),
        (10.0, 0.0),
        (10.0, 5.0),
        (15.0, 0.0),
    ],
}


def _load_yaml(path: str) -> list[tuple[float, float]]:
    with open(os.path.expanduser(path)) as f:
        data = yaml.safe_load(f)
    return [(float(p['x']), float(p['y'])) for p in data['waypoints']]


def _make_goal(node, x: float, y: float, z: float) -> PoseStamped:
    msg = PoseStamped()
    msg.header.frame_id = 'map'
    msg.header.stamp    = node.get_clock().now().to_msg()
    msg.pose.position.x = float(x)
    msg.pose.position.y = float(y)
    msg.pose.position.z = float(z)
    msg.pose.orientation.w = 1.0
    return msg


def main():
    # ── Argparse ──────────────────────────────────────────────────────────────
    parser = argparse.ArgumentParser(
        description='Задание waypoints без RViz'
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--x',           type=float,
                      help='X координата цели (одна точка)')
    mode.add_argument('--preset',      choices=list(PRESETS.keys()),
                      help='Готовый маршрут')
    mode.add_argument('--file',        metavar='PATH',
                      help='YAML файл с маршрутом')
    mode.add_argument('--interactive', action='store_true',
                      help='Интерактивный ввод координат')

    parser.add_argument('--y',               type=float, default=0.0,
                        help='Y координата (только с --x)')
    parser.add_argument('--z',               type=float, default=1.5,
                        help='Высота полёта, м (default 1.5, ниже крыш машин для теста obstacle avoidance)')
    parser.add_argument('--wait-tolerance',  type=float, default=1.0,
                        metavar='M',
                        help='Радиус достижения waypoint, м (default 1.0)')
    parser.add_argument('--timeout',         type=float, default=90.0,
                        metavar='S',
                        help='Таймаут ожидания одной точки, с (default 90)')
    parser.add_argument('--pause',           type=float, default=1.0,
                        metavar='S',
                        help='Пауза между waypoints, с (default 1.0)')

    args = parser.parse_args()

    # ── Инициализация ROS2 ────────────────────────────────────────────────────
    rclpy.init()
    node   = rclpy.create_node('waypoint_publisher')
    pub    = node.create_publisher(PoseStamped, '/goal_pose', 10)

    # Sentinel None — wait_for_first_msg ниже различает "позиция не пришла"
    # от "позиция реально (0,0)". Без этого goal=(0,0) сравнивался с pos=[0,0]
    # → dist=0 → "достигнута за 0.1с" ещё до прибытия PX4 callback.
    pos = [None, None]   # ENU (x=East, y=North)

    def px4_pos_cb(msg: VehicleLocalPosition):
        # NED → ENU: enu_x = ned_y, enu_y = ned_x
        pos[0] = float(msg.y)
        pos[1] = float(msg.x)

    node.create_subscription(
        VehicleLocalPosition,
        '/fmu/out/vehicle_local_position_v1',
        px4_pos_cb,
        _PX4_QOS,
    )

    # Ждём первое сообщение PX4 до 3с (на холодном старте DDS может быть медленно)
    t_wait = time.monotonic()
    while pos[0] is None and time.monotonic() - t_wait < 3.0:
        rclpy.spin_once(node, timeout_sec=0.1)
    if pos[0] is None:
        node.get_logger().warn(
            'PX4 позиция не получена за 3с — отказ от запуска. '
            'Проверь что MicroXRCEAgent работает и PX4 публикует /fmu/out/vehicle_local_position_v1.'
        )
        node.destroy_node()
        rclpy.shutdown()
        sys.exit(2)
    node.get_logger().info(
        f'PX4 позиция получена: ({pos[0]:.2f}, {pos[1]:.2f}) ENU'
    )

    # ── Функция отправки и ожидания ───────────────────────────────────────────
    def send_and_wait(x: float, y: float, label: str = '') -> bool:
        """Публикует goal, ждёт достижения или таймаута. Возвращает True при успехе."""
        goal_msg = _make_goal(node, x, y, args.z)
        pub.publish(goal_msg)
        node.get_logger().info(
            f'{label}Goal → ({x:.2f}, {y:.2f}, z={args.z:.1f})'
        )

        t0 = time.monotonic()
        last_pub = t0
        while time.monotonic() - t0 < args.timeout:
            rclpy.spin_once(node, timeout_sec=0.1)
            # Переотправляем goal каждые 2с: первый publish может быть потерян
            # если DDS discovery ещё не завершился (WSL2 latency).
            if time.monotonic() - last_pub >= 2.0:
                pub.publish(goal_msg)
                last_pub = time.monotonic()
            dist = math.hypot(pos[0] - x, pos[1] - y)
            if dist < args.wait_tolerance:
                elapsed = time.monotonic() - t0
                node.get_logger().info(
                    f'  ✓ достигнута за {elapsed:.1f}с '
                    f'(дрон: {pos[0]:.2f}, {pos[1]:.2f})'
                )
                return True

        elapsed = time.monotonic() - t0
        node.get_logger().warn(
            f'  ✗ таймаут {elapsed:.0f}с — '
            f'дрон в ({pos[0]:.2f}, {pos[1]:.2f}), '
            f'до цели {math.hypot(pos[0]-x, pos[1]-y):.1f}м'
        )
        return False

    # ── Формирование списка точек ─────────────────────────────────────────────
    if args.x is not None:
        points = [(args.x, args.y)]

    elif args.preset:
        points = PRESETS[args.preset]
        node.get_logger().info(
            f'Пресет "{args.preset}": {len(points)} точек'
        )

    elif args.file:
        try:
            points = _load_yaml(args.file)
            node.get_logger().info(
                f'Файл "{args.file}": {len(points)} точек'
            )
        except (FileNotFoundError, KeyError, TypeError) as e:
            node.get_logger().error(f'Ошибка чтения файла: {e}')
            node.destroy_node()
            rclpy.shutdown()
            sys.exit(1)

    elif args.interactive:
        print('Введи координаты "x y" (пустая строка или Ctrl+C — выход):')
        node.get_logger().info('Интерактивный режим. Каждая точка отправляется немедленно.')
        points = None  # обрабатываем прямо в цикле

    # ── Полёт по маршруту ─────────────────────────────────────────────────────
    if args.interactive:
        idx = 1
        while True:
            try:
                line = input(f'Точка {idx} (x y): ').strip()
            except (KeyboardInterrupt, EOFError):
                print()
                break
            if not line:
                break
            try:
                x_str, y_str = line.split()
                wx, wy = float(x_str), float(y_str)
            except (ValueError, TypeError):
                print('  Неверный формат. Введи два числа через пробел.')
                continue
            send_and_wait(wx, wy, label=f'[{idx}] ')
            idx += 1
            if args.pause > 0:
                time.sleep(args.pause)

        node.get_logger().info('Интерактивный режим завершён.')
    else:
        success = 0
        for i, (wx, wy) in enumerate(points):
            ok = send_and_wait(wx, wy, label=f'[{i+1}/{len(points)}] ')
            if ok:
                success += 1
            if i < len(points) - 1 and args.pause > 0:
                time.sleep(args.pause)

        node.get_logger().info(
            f'Маршрут завершён: {success}/{len(points)} точек достигнуто.'
        )

    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
