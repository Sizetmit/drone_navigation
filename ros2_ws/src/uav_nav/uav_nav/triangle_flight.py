#!/usr/bin/env python3
"""
Полёт дрона по траектории коловрата (4 луча с загибами).
Использует State Machine для управления последовательностью действий.
"""

import math
from enum import Enum, auto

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
from nav_msgs.msg import Path
from geometry_msgs.msg import PoseStamped, Point
from visualization_msgs.msg import Marker
from std_msgs.msg import ColorRGBA



class State(Enum):
    """Состояния дрона."""
    INIT = auto()
    OFFBOARD = auto()
    ARM = auto()
    TAKEOFF = auto()
    MISSION = auto()
    LAND = auto()
    DONE = auto()

"""INIT      — только запустились, шлём пустые setpoint'ы чтобы PX4 "проснулся"
OFFBOARD   — отправляем команду переключения в Offboard режим
ARM        — отправляем команду армирования моторов
TAKEOFF    — летим вверх до целевой высоты
MISSION    — летим по точкам маршрута
LAND       — приземляемся
DONE       — посадка завершена, ничего не делаем"""

# "Z O V" — дрон пишет три буквы с пробелами.
# В RViz2 смотришь сверху (Fixed Frame=map):
#   ось X (восток) = вдоль слова, ось Y (север) = высота букв
#
# NED: x=север=высота буквы (2..10), y=восток=вдоль слова, z=-5
# Буква: высота 8м, ширина 6м. Пробел между буквами ~6м.
#
#   Z        O        V
#  y=0..6   y=12..18  y=24..30
#
# Возврат: после V уходим на x=0 (южнее базиса букв x=2),
# летим на запад вдоль x=0 — ниже всей строки, не перечёркиваем.
#
Z = -5.0
WAYPOINTS = [
    # === Z (y=0..6) ===
    # Верхняя черта → диагональ вниз-влево → нижняя черта
    [10.0,  0.0,  Z],   # верх-лево
    [10.0,  6.0,  Z],   # верх-право
    [ 2.0,  0.0,  Z],   # диагональ: низ-лево
    [ 2.0,  6.0,  Z],   # низ-право

    # === O (y=12..18) — шестиугольный овал ===
    [ 2.0, 15.0,  Z],   # низ-центр
    [ 4.0, 12.0,  Z],   # низ-лево
    [ 8.0, 12.0,  Z],   # верх-лево
    [10.0, 15.0,  Z],   # верх-центр
    [ 8.0, 18.0,  Z],   # верх-право
    [ 4.0, 18.0,  Z],   # низ-право
    [ 2.0, 15.0,  Z],   # замыкание

    # === V (y=24..30) ===
    # Две диагонали сходятся в нижней центральной точке
    [10.0, 24.0,  Z],   # верх-лево
    [ 2.0, 27.0,  Z],   # низ-центр
    [10.0, 30.0,  Z],   # верх-право

    # === Возврат БЕЗ перечёркивания ===
    # Уйти ниже базиса (x=0 < x=2) и за последнюю букву,
    # затем лететь на запад вдоль x=0 — ниже всей строки
    [ 0.0, 33.0,  Z],   # шаг 1: уйти южнее + восточнее
    [ 0.0,  0.0,  Z],   # шаг 2: домой по x=0
]

TAKEOFF_ALTITUDE = -5.0   # NED: -5 = 5 метров
WAYPOINT_THRESHOLD = 0.5  # метров — считаем точку достигнутой




class KolovratFlight(Node):
    """Узел управления полётом дрона по траектории коловрата."""

    def __init__(self):
        super().__init__('kolovrat_flight')

        # QoS профиль для PX4 — обязателен BEST_EFFORT
        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )

        # Публикаторы → PX4
        self.pub_mode = self.create_publisher(
            OffboardControlMode, '/fmu/in/offboard_control_mode', qos)
        self.pub_setpoint = self.create_publisher(
            TrajectorySetpoint, '/fmu/in/trajectory_setpoint', qos)
        self.pub_command = self.create_publisher(
            VehicleCommand, '/fmu/in/vehicle_command', qos)

        # Публикаторы траектории → RViz2
        qos_reliable = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10
        )
        # Фактическая траектория — красная линия (nav_msgs/Path)
        self.pub_actual_path = self.create_publisher(
            Path, '/drone_path', qos_reliable)
        # Плановый маршрут — синяя линия (Marker, цвет задан в коде)
        self.pub_planned_marker = self.create_publisher(
            Marker, '/planned_path_marker', qos_reliable)

        self.actual_path = Path()
        self.actual_path.header.frame_id = 'map'

        # Подписчики ← PX4 (имена топиков с суффиксами для PX4 v1.17!)
        self.create_subscription(
            VehicleLocalPosition,
            '/fmu/out/vehicle_local_position_v1',
            self.position_callback, qos)
        self.create_subscription(
            VehicleStatus,
            '/fmu/out/vehicle_status_v4',
            self.status_callback, qos)

        # Состояние узла
        self.state = State.INIT  # текущее состояние машины
        self.position = [0.0, 0.0, 0.0]  # текущая позиция дрона (NED)
        self.arming_state = 0  # из VehicleStatus: 1=disarmed, 2=armed
        self.wp_index = 0  # индекс текущей точки маршрута
        self.tick_counter = 0  # счётчик тиков таймера

        # Таймер 10 Гц (PX4 требует setpoint минимум каждые 500 мс)
        self.timer = self.create_timer(0.1, self.tick)

        self.get_logger().info('Kolovrat Flight запущен. Старт через 1 сек.')

    def position_callback(self, msg: VehicleLocalPosition):
        """Сохранить текущую позицию дрона."""
        self.position = [msg.x, msg.y, msg.z]
        if self.state not in (State.INIT, State.OFFBOARD, State.ARM):
            self._append_to_path(msg.x, msg.y, msg.z)

    def status_callback(self, msg: VehicleStatus):
        """Сохранить статус армирования."""
        self.arming_state = msg.arming_state

    def distance_to(self, target):
        """Вычислить расстояние от дрона до целевой точки."""
        dx = self.position[0] - target[0]
        dy = self.position[1] - target[1]
        dz = self.position[2] - target[2]
        return math.sqrt(dx * dx + dy * dy + dz * dz)

    def is_at_altitude(self, target_z, threshold=0.3):
        """Проверить достигнута ли целевая высота (только Z)."""
        return abs(self.position[2] - target_z) < threshold

    def publish_offboard_mode(self):
        """Сообщить PX4 что управляем позицией. Шлём всегда!"""
        msg = OffboardControlMode()
        msg.position = True
        msg.velocity = False
        msg.acceleration = False
        msg.attitude = False
        msg.body_rate = False
        msg.timestamp = int(Clock().now().nanoseconds / 1000)
        self.pub_mode.publish(msg)

    def publish_setpoint(self, x, y, z, yaw=0.0):
        """Отправить целевую точку в PX4."""
        msg = TrajectorySetpoint()
        msg.position = [float(x), float(y), float(z)]
        msg.yaw = float(yaw)
        msg.timestamp = int(Clock().now().nanoseconds / 1000)
        self.pub_setpoint.publish(msg)

    def send_command(self, command, param1=0.0, param2=0.0, param7=0.0):
        """Отправить дискретную команду в PX4."""
        msg = VehicleCommand()
        msg.command = command
        msg.param1 = float(param1)
        msg.param2 = float(param2)
        msg.param7 = float(param7)
        msg.target_system = 1
        msg.target_component = 1
        msg.source_system = 1
        msg.source_component = 1
        msg.from_external = True
        msg.timestamp = int(Clock().now().nanoseconds / 1000)
        self.pub_command.publish(msg)

    def _ned_to_enu(self, x_ned, y_ned, z_ned):
        """NED → ENU: RViz2 работает в ENU, PX4 даёт NED."""
        return float(y_ned), float(x_ned), float(-z_ned)

    def _append_to_path(self, x, y, z):
        """Добавить текущую позицию в накопленную траекторию и опубликовать."""
        pose = PoseStamped()
        pose.header.stamp = self.get_clock().now().to_msg()
        pose.header.frame_id = 'map'
        ex, ey, ez = self._ned_to_enu(x, y, z)
        pose.pose.position.x = ex
        pose.pose.position.y = ey
        pose.pose.position.z = ez
        pose.pose.orientation.w = 1.0

        self.actual_path.header.stamp = self.get_clock().now().to_msg()
        self.actual_path.poses.append(pose)
        self.pub_actual_path.publish(self.actual_path)

    def _publish_planned_marker(self):
        """Публиковать плановый маршрут как синюю линию (Marker)."""
        marker = Marker()
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.header.frame_id = 'map'
        marker.ns = 'planned'
        marker.id = 0
        marker.type = Marker.LINE_STRIP
        marker.action = Marker.ADD
        marker.scale.x = 0.15          # толщина линии в метрах
        marker.color = ColorRGBA(r=0.0, g=0.4, b=1.0, a=1.0)  # синий

        for wp in [[0.0, 0.0, TAKEOFF_ALTITUDE]] + WAYPOINTS:
            ex, ey, ez = self._ned_to_enu(wp[0], wp[1], wp[2])
            p = Point()
            p.x, p.y, p.z = ex, ey, ez
            marker.points.append(p)

        self.pub_planned_marker.publish(marker)

    def tick(self):
        """Главный цикл. Вызывается 10 раз в секунду."""

        # ШАГ 1: ВСЕГДА публикуем offboard mode
        # Без этого PX4 решит что мы перестали управлять
        self.publish_offboard_mode()

        # ШАГ 2: Логика по состояниям
        if self.state == State.INIT:
            self.handle_init()
        elif self.state == State.OFFBOARD:
            self.handle_offboard()
        elif self.state == State.ARM:
            self.handle_arm()
        elif self.state == State.TAKEOFF:
            self.handle_takeoff()
        elif self.state == State.MISSION:
            self.handle_mission()
        elif self.state == State.LAND:
            self.handle_land()
        elif self.state == State.DONE:
            pass  # ничего не делаем

        # Плановый маршрут переопубликовывается каждую секунду —
        # иначе RViz2 не получит его если подключился позже
        if self.tick_counter % 10 == 0:
            self._publish_planned_marker()

        self.tick_counter += 1

    def handle_init(self):
        """Шлём setpoint чтобы PX4 был готов принять Offboard режим."""
        self.publish_setpoint(0.0, 0.0, TAKEOFF_ALTITUDE)

        if self.tick_counter >= 10:  # 10 тиков * 100мс = 1 секунда
            self.get_logger().info('INIT → OFFBOARD: переключаем режим')
            self.state = State.OFFBOARD

    def handle_offboard(self):
        """Отправить команду переключения в Offboard режим."""
        self.publish_setpoint(0.0, 0.0, TAKEOFF_ALTITUDE)

        # VEHICLE_CMD_DO_SET_MODE: param1=1.0, param2=6.0 = Offboard
        self.send_command(
            VehicleCommand.VEHICLE_CMD_DO_SET_MODE,
            param1=1.0, param2=6.0
        )
        self.get_logger().info('OFFBOARD → ARM: режим переключён')
        self.state = State.ARM

    def handle_arm(self):
        """Армировать моторы."""
        self.publish_setpoint(0.0, 0.0, TAKEOFF_ALTITUDE)

        # Команда арма: param1=1.0
        self.send_command(
            VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM,
            param1=1.0
        )

        # Проверяем что заармились
        if self.arming_state == 2:
            self.get_logger().info('ARM → TAKEOFF: моторы запущены')
            self.state = State.TAKEOFF

    def handle_takeoff(self):
        """Лететь вверх до целевой высоты."""
        self.publish_setpoint(0.0, 0.0, TAKEOFF_ALTITUDE)

        # Проверка достижения высоты
        if self.is_at_altitude(TAKEOFF_ALTITUDE, threshold=0.3):
            altitude_m = -self.position[2]  # NED → метры
            self.get_logger().info(
                f'TAKEOFF → MISSION: достигнута высота {altitude_m:.2f}м'
            )
            self.state = State.MISSION

    def handle_mission(self):
        """Лететь к текущей точке маршрута."""
        if self.wp_index >= len(WAYPOINTS):
            self.get_logger().info('MISSION → LAND: слово написано')
            self.state = State.LAND
            return

        target = WAYPOINTS[self.wp_index]
        self.publish_setpoint(target[0], target[1], target[2])

        if self.distance_to(target) < WAYPOINT_THRESHOLD:
            self.get_logger().info(
                f'  [{self.wp_index + 1}/{len(WAYPOINTS)}] → {target}'
            )
            self.wp_index += 1

    def handle_land(self):
        """Команда посадки через PX4."""
        self.send_command(VehicleCommand.VEHICLE_CMD_NAV_LAND)
        self.get_logger().info('LAND → DONE: команда посадки отправлена')
        self.state = State.DONE



def main(args=None):
    rclpy.init(args=args)
    node = KolovratFlight()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info('Прервано пользователем')
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()