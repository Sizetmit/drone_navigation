#!/usr/bin/env python3
"""
Логгер телеметрии миссий БПЛА.

При получении нового /goal_pose создаёт директорию и CSV-файл,
затем каждые 100 мс записывает строку с метриками полёта.
При достижении цели (< 1 м) закрывает файл и выводит итоговую сводку.

CSV: ~/Navigation/test_data/run_{YYYYMMDD_HHMMSS}/metrics.csv

Запуск:
    ros2 run uav_nav telemetry_logger
"""

import csv
import math
import os
import time
from datetime import datetime

import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry, Path
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy

from px4_msgs.msg import VehicleStatus

DATA_ROOT = os.path.expanduser('~/Navigation/test_data')

PX4_QOS = QoSProfile(
    reliability=ReliabilityPolicy.BEST_EFFORT,
    durability=DurabilityPolicy.TRANSIENT_LOCAL,
    history=HistoryPolicy.KEEP_LAST,
    depth=1,
)

_ARMING_NAMES = {0: 'INIT', 1: 'STANDBY', 2: 'ARMED', 3: 'STANDBY_ERR'}

GOAL_REACH_DIST = 1.0   # м — расстояние "цель достигнута"


def _quat_to_yaw(q) -> float:
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny_cosp, cosy_cosp)


def _path_length_2d(poses) -> float:
    total = 0.0
    for i in range(1, len(poses)):
        p0 = poses[i - 1].pose.position
        p1 = poses[i].pose.position
        total += math.hypot(p1.x - p0.x, p1.y - p0.y)
    return total


def main(args=None):
    rclpy.init(args=args)
    node = rclpy.create_node('telemetry_logger')

    s = {
        'goal':             None,     # (x, y) ENU
        'drone':            (0.0, 0.0, 0.0),   # (x, y, yaw) ENU
        'prev_xy':          None,     # предыдущая позиция для интеграции пути
        'planned_len':      0.0,      # длина текущего пути от A*
        'actual_len':       0.0,      # накопленный фактический путь
        'replans':          0,
        'first_path_seen':  False,    # первый путь после goal = initial plan
        'arming':           1,
        'start_t':          None,     # time.monotonic()
        'csv_path':         None,
        'csv_writer':       None,
        'csv_fd':           None,
        'goal_reached':     False,
        'last_goal_xy':     None,
    }

    # ── Вспомогательные функции ───────────────────────────────────────────────

    def _close_csv():
        if s['csv_fd']:
            s['csv_fd'].close()
            s['csv_fd']  = None
            s['csv_writer'] = None

    def _new_mission(gx: float, gy: float):
        _close_csv()
        ts = datetime.now().strftime('%Y%m%d_%H%M%S')
        run_dir = os.path.join(DATA_ROOT, f'run_{ts}')
        os.makedirs(run_dir, exist_ok=True)
        csv_path = os.path.join(run_dir, 'metrics.csv')

        fd     = open(csv_path, 'w', newline='', encoding='utf-8')
        writer = csv.writer(fd)
        writer.writerow([
            'time_s', 'goal_x', 'goal_y',
            'drone_x', 'drone_y', 'drone_yaw_deg',
            'path_planned_m', 'path_actual_m',
            'replans', 'arming', 'note',
        ])

        s['goal']            = (gx, gy)
        s['last_goal_xy']    = (gx, gy)
        s['prev_xy']         = None
        s['planned_len']     = 0.0
        s['actual_len']      = 0.0
        s['replans']         = 0
        s['first_path_seen'] = False
        s['start_t']         = time.monotonic()
        s['csv_path']        = csv_path
        s['csv_writer']      = writer
        s['csv_fd']          = fd
        s['goal_reached']    = False

        node.get_logger().info(
            f'[telemetry] Миссия начата. '
            f'Goal=({gx:.2f}, {gy:.2f}). '
            f'CSV: {csv_path}'
        )

    def _write_row(note: str = ''):
        if s['csv_writer'] is None or s['start_t'] is None:
            return
        elapsed = time.monotonic() - s['start_t']
        gx, gy  = s['goal']
        dx, dy, dyaw = s['drone']
        s['csv_writer'].writerow([
            f'{elapsed:.2f}',
            f'{gx:.3f}', f'{gy:.3f}',
            f'{dx:.3f}', f'{dy:.3f}', f'{math.degrees(dyaw):.1f}',
            f'{s["planned_len"]:.2f}',
            f'{s["actual_len"]:.2f}',
            s['replans'],
            _ARMING_NAMES.get(s['arming'], str(s['arming'])),
            note,
        ])
        s['csv_fd'].flush()

    # ── Callbacks ─────────────────────────────────────────────────────────────

    def goal_cb(msg: PoseStamped):
        gx = msg.pose.position.x
        gy = msg.pose.position.y
        prev = s['last_goal_xy']
        if prev is None or math.hypot(gx - prev[0], gy - prev[1]) > GOAL_REACH_DIST:
            _new_mission(gx, gy)

    def odom_cb(msg: Odometry):
        p   = msg.pose.pose.position
        yaw = _quat_to_yaw(msg.pose.pose.orientation)
        s['drone'] = (p.x, p.y, yaw)
        if s['start_t'] is not None and not s['goal_reached']:
            prev = s['prev_xy']
            if prev is not None:
                s['actual_len'] += math.hypot(p.x - prev[0], p.y - prev[1])
            s['prev_xy'] = (p.x, p.y)

    def path_cb(msg: Path):
        if not msg.poses:
            return
        s['planned_len'] = _path_length_2d(msg.poses)
        if s['start_t'] is not None and not s['goal_reached']:
            if s['first_path_seen']:
                s['replans'] += 1
            else:
                s['first_path_seen'] = True

    def status_cb(msg: VehicleStatus):
        s['arming'] = msg.arming_state

    # ── Подписки ──────────────────────────────────────────────────────────────
    node.create_subscription(PoseStamped,    '/goal_pose',                    goal_cb,   10)
    node.create_subscription(Odometry,       '/odom',                         odom_cb,   10)
    node.create_subscription(Path,           '/global_path',                  path_cb,   10)
    node.create_subscription(VehicleStatus,  '/fmu/out/vehicle_status_v4',    status_cb, PX4_QOS)

    # ── Таймер 100 мс ─────────────────────────────────────────────────────────
    def tick():
        if s['start_t'] is None or s['goal_reached']:
            return
        _write_row()

        goal = s['goal']
        if goal is None:
            return
        dx, dy, _ = s['drone']
        if math.hypot(dx - goal[0], dy - goal[1]) < GOAL_REACH_DIST:
            elapsed  = time.monotonic() - s['start_t']
            planned  = s['planned_len']
            actual   = s['actual_len']
            dev_pct  = (actual / planned - 1.0) * 100.0 if planned > 0.01 else 0.0

            _write_row(note='GOAL_REACHED')
            s['goal_reached'] = True
            csv_path = s['csv_path']
            _close_csv()

            node.get_logger().info(
                '\n'
                '  =====================\n'
                '  МИССИЯ ЗАВЕРШЕНА\n'
                f'  Время: {elapsed:.1f}с\n'
                f'  Запланированный путь: {planned:.1f}м\n'
                f'  Фактический путь:     {actual:.1f}м  '
                f'(отклонение {dev_pct:+.0f}%)\n'
                f'  Перепланирований: {s["replans"]}\n'
                f'  CSV: {csv_path}\n'
                '  ====================='
            )

    node.create_timer(0.1, tick)

    node.get_logger().info(
        'telemetry_logger запущен. '
        'Жду /goal_pose для начала записи...'
    )

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        _close_csv()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
