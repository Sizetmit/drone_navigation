#!/usr/bin/env python3
"""
Миссионный полёт: выполняет путь от A* глобального планировщика.

Подписывается на /global_path (nav_msgs/Path, фрейм ENU/map) и летит по
waypoints, конвертируя их в NED для PX4.

При перепланировании — продолжает с ближайшей точки нового пути.

State Machine:
  INIT → OFFBOARD → ARM → TAKEOFF → MISSION ⇄ ALIGN → HOVER → LAND → DONE
  Переходы:
    MISSION → ALIGN  — если отклонение курса > 17° до waypoint
    ALIGN   → MISSION — когда нос выровнен (ошибка < 6°)
    MISSION → HOVER   — waypoints исчерпаны, ждём перепланирования
    HOVER   → MISSION — пришёл новый путь
    HOVER   → LAND    — hover_land_timeout с (default 120) без нового пути
"""

import math
from enum import Enum, auto

import rclpy
from rclpy.node import Node
from rclpy.clock import Clock
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy

from px4_msgs.msg import (
    OffboardControlMode,
    TrajectorySetpoint,
    VehicleCommand,
    VehicleLocalPosition,
    VehicleStatus,
)
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Path
from std_msgs.msg import Bool, String


class State(Enum):
    INIT     = auto()
    OFFBOARD = auto()
    ARM      = auto()
    TAKEOFF  = auto()
    ALIGN    = auto()   # поворот носом к следующему waypoint (стоя на месте)
    MISSION  = auto()
    HOVER    = auto()   # ждём новый путь (карта расширяется)
    LAND     = auto()
    DONE     = auto()


_YAW_START_ALIGN = 0.3   # рад (~17°) — отклонение курса для входа в ALIGN
_YAW_DONE_ALIGN  = 0.1   # рад (~6°)  — точность выравнивания для выхода из ALIGN


class MissionFlight(Node):
    """Узел выполнения миссии по пути от A* планировщика."""

    def __init__(self):
        super().__init__('mission_flight')

        # ── Параметры ─────────────────────────────────────────────────────────
        self.declare_parameter('flight_altitude',     1.5)
        self.declare_parameter('waypoint_threshold',  0.7)
        self.declare_parameter('default_square_size', 5.0)
        self.declare_parameter('hover_land_timeout',  120)  # секунд до авто-посадки после завершения маршрута

        alt = self.get_parameter('flight_altitude').value
        self._takeoff_z = -float(alt)   # NED: вверх отрицательный

        # ── QoS PX4 (BEST_EFFORT + TRANSIENT_LOCAL) ───────────────────────────
        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        # ── Публикаторы → PX4 ─────────────────────────────────────────────────
        self.pub_mode = self.create_publisher(
            OffboardControlMode, '/fmu/in/offboard_control_mode', qos)
        self.pub_setpoint = self.create_publisher(
            TrajectorySetpoint, '/fmu/in/trajectory_setpoint', qos)
        self.pub_command = self.create_publisher(
            VehicleCommand, '/fmu/in/vehicle_command', qos)

        # ── /mission_state (state-based arbitration с local_planner) ──────────
        # Latched (TRANSIENT_LOCAL): late-subscriber получает текущее состояние.
        # local_planner публикует velocity setpoints ТОЛЬКО когда state=='MISSION';
        # в остальное время мы единственный паблишер /fmu/in/trajectory_setpoint.
        state_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        self.pub_state = self.create_publisher(String, '/mission_state', state_qos)

        # ── Подписчики ← PX4 ──────────────────────────────────────────────────
        self.create_subscription(
            VehicleLocalPosition,
            '/fmu/out/vehicle_local_position_v1',
            self._position_cb, qos)
        self.create_subscription(
            VehicleStatus,
            '/fmu/out/vehicle_status_v4',
            self._status_cb, qos)

        # ── Подписка на глобальный путь ───────────────────────────────────────
        self.create_subscription(Path, '/global_path', self._path_cb, 10)

        # ── Взаимодействие с local_planner ────────────────────────────────────
        self.pub_target = self.create_publisher(PoseStamped, '/current_target', 10)
        self.create_subscription(Bool, '/target_reached', self._target_reached_cb, 10)

        # ── Watchdog SLAM-крэшей: при тревоге → HOVER ─────────────────────────
        self.create_subscription(Bool, '/slam_crash_alert', self._slam_crash_cb, 10)
        self._suspended_waypoints: list | None = None
        self._suspended_idx:       int         = 0

        # ── Состояние ─────────────────────────────────────────────────────────
        self.state        = State.INIT
        self.position     = [0.0, 0.0, 0.0]   # NED (x=North, y=East, z=Down)
        self.heading      = 0.0                # текущий yaw NED (рад) из VehicleLocalPosition
        self.arming_state = 0
        self.nav_state    = 0
        self.tick_counter = 0

        self.waypoints: list[list[float]] = []
        self.wp_index      = 0
        self.path_received = False

        self._hover_start: int | None = None
        self._hover_wp:    list | None = None
        self._hover_yaw:   float       = 0.0   # NED yaw, зафиксированный при входе в HOVER
        self._hover_ticks: int        = 0
        self._was_armed:   bool       = False

        self._last_yaw:      float      = 0.0   # последний yaw (для HOVER)
        self._align_pos:     list | None = None
        self._align_yaw:     float      = 0.0
        self._last_goal:     list | None = None
        self._target_reached: bool      = False  # сигнал от local_planner

        self.timer = self.create_timer(0.1, self.tick)
        self._publish_state()   # начальное состояние (INIT) — latched
        self.get_logger().info(
            f'MissionFlight запущен. '
            f'Высота: {alt} м, threshold: '
            f'{self.get_parameter("waypoint_threshold").value} м. '
            f'Взлетаю → буду ждать цель через "2D Goal Pose" в RViz.'
        )

    # ── State-arbitration helpers ─────────────────────────────────────────────

    def _publish_state(self) -> None:
        """Опубликовать текущее состояние в /mission_state (latched)."""
        msg = String()
        msg.data = self.state.name
        self.pub_state.publish(msg)

    def _set_state(self, new_state: 'State') -> None:
        """Сменить состояние и опубликовать его. Используется вместо self.state=X."""
        if self.state != new_state:
            self.state = new_state
            self._publish_state()

    def _enter_hover(self, reason: str) -> None:
        """Зафиксировать текущую позу PX4 EKF (NED) и переключиться в HOVER.

        Запоминаем position+heading ОДИН раз — в _handle_hover публикуем именно
        эти значения каждый тик, чтобы дрон не дрейфовал из-за пересчёта.
        """
        self._hover_wp  = list(self.position)
        self._hover_yaw = self.heading
        if self._hover_ticks == 0:
            self._hover_ticks = self.tick_counter
        self.get_logger().info(
            f'{reason}: HOVER фиксирую позицию '
            f'NED({self._hover_wp[0]:.2f}, {self._hover_wp[1]:.2f}, {self._hover_wp[2]:.2f}) '
            f'yaw={math.degrees(self._hover_yaw):.0f}°'
        )
        self._set_state(State.HOVER)

    # ── Callbacks ─────────────────────────────────────────────────────────────

    def _position_cb(self, msg: VehicleLocalPosition):
        self.position = [msg.x, msg.y, msg.z]
        self.heading  = msg.heading   # NED yaw в радианах

    def _status_cb(self, msg: VehicleStatus):
        prev = self.arming_state
        self.arming_state = msg.arming_state
        self.nav_state    = msg.nav_state
        if self.arming_state == 2:
            self._was_armed = True
        if self._was_armed and prev == 2 and self.arming_state != 2:
            if self.state in (State.MISSION, State.ALIGN, State.HOVER):
                self.get_logger().info(
                    f'Дрон disarmed (состояние: {self.state.name}) — миссия завершена'
                )
                self._set_state(State.DONE)

    def _goal_changed(self, new_goal: list) -> bool:
        """True если новая цель отличается от предыдущей более чем на 1 м."""
        if self._last_goal is None:
            return True
        dx = new_goal[0] - self._last_goal[0]
        dy = new_goal[1] - self._last_goal[1]
        return dx * dx + dy * dy > 1.0

    def _path_cb(self, msg: Path):
        self.get_logger().warn(
            f'[PATH_CB] poses={len(msg.poses)} '
            f'state={self.state.name} arming={self.arming_state} nav={self.nav_state} '
            f'path_received={self.path_received} '
            f'wp={self.wp_index}/{len(self.waypoints)} '
            f'last_goal={self._last_goal}'
        )
        if not msg.poses:
            self.get_logger().warn('/global_path пустой — игнорирую')
            return

        # ENU (map frame) → NED для PX4:
        #   ned_x = enu_y  (North ← ENU-Y)
        #   ned_y = enu_x  (East  ← ENU-X)
        #   ned_z = -enu_z (Down  ← -Up)
        new_wps = []
        for pose in msg.poses:
            p = pose.pose.position
            new_wps.append([p.y, p.x, -p.z])

        # Страховка: выбрасываем первую точку если она ≈ позиция дрона.
        # global_planner уже фильтрует start, но если он не отфильтровал —
        # дрон застрянет на dist_2d≈0 (см. фикс баг "wp_index застрял на 0").
        if new_wps and self._dist_to(new_wps[0]) < 0.5:
            new_wps = new_wps[1:]
        if not new_wps:
            self.get_logger().warn('/global_path после фильтра пуст — игнорирую')
            return

        new_goal     = new_wps[-1]
        new_goal_str = f'NED({new_goal[0]:.1f},{new_goal[1]:.1f},{new_goal[2]:.1f})'
        is_new_goal  = not self.path_received or self._goal_changed(new_goal)

        # ── Обновляем waypoints ───────────────────────────────────────────────
        self.path_received = True
        self._last_goal    = new_goal   # всегда актуализируем

        nearest = self._nearest_wp_index(new_wps)
        if is_new_goal:
            # Новая цель: начинаем с ближайшей точки пути
            self.waypoints    = new_wps
            self.wp_index     = nearest
            self._hover_ticks = 0   # сбрасываем таймер посадки — новая миссия
            self.get_logger().info(
                f'Новый goal {new_goal_str}: {len(new_wps)} точек, '
                f'старт с точки {nearest + 1}'
            )
        else:
            # Та же цель (перепланирование): не откатываемся назад,
            # чтобы не было зигзагов когда дрон между двумя waypoints.
            self.waypoints  = new_wps
            forward_idx     = max(nearest, self.wp_index)
            self.wp_index   = min(forward_idx, len(new_wps) - 1)
            self.get_logger().info(
                f'Перепланирование к {new_goal_str}: {len(new_wps)} точек, '
                f'продолжаю с точки {self.wp_index + 1}'
            )

        # ── Переход состояний ─────────────────────────────────────────────────
        # DONE: нужен re-arm (дрон на земле) — для любого пути (новый или same).
        # Баг был: DONE + same goal → ветка "перепланирование" не делала re-arm.
        if self.state == State.DONE:
            self._hover_start = None
            self._hover_ticks = 0   # re-arm → свежая миссия, таймер посадки сбрасывается
            kind = 'новый goal' if is_new_goal else 'перепланирование'
            self.get_logger().info(f'DONE → OFFBOARD: {kind}, re-arm')
            self._set_state(State.OFFBOARD)

        # MISSION: продолжаем лететь, состояние не трогаем (waypoints обновлены выше).
        elif self.state == State.MISSION:
            pass

        # HOVER: выходим в MISSION только если есть waypoints, до которых ещё не
        # долетели. Раньше HOVER → MISSION на любой /global_path → при повторных
        # перепланированиях той же цели local_planner мгновенно публиковал
        # /target_reached (2D близко) → MISSION → HOVER → ... осцилляция 5-10 Гц,
        # OffboardControlMode дёргалось position↔velocity → PX4 failsafe RTL,
        # дрон уходил на 28м вверх (2026-05-10).
        elif self.state == State.HOVER:
            wt = self.get_parameter('waypoint_threshold').value
            last_wp = new_wps[-1]
            dist_to_last = math.sqrt(
                (self.position[0] - last_wp[0]) ** 2 +
                (self.position[1] - last_wp[1]) ** 2 +
                (self.position[2] - last_wp[2]) ** 2
            )
            if is_new_goal or dist_to_last > wt * 2.0:
                reason = 'новый goal' if is_new_goal else f'до цели {dist_to_last:.1f}м'
                self.get_logger().info(f'HOVER → MISSION ({reason})')
                self._set_state(State.MISSION)
            # иначе: остаёмся в HOVER, ждём НОВОГО goal от пользователя

        # ALIGN: прерываем только при новой цели; перепланирование не трогаем
        # (дрон завершит поворот и сам перейдёт в MISSION).
        elif self.state == State.ALIGN:
            if is_new_goal:
                self.get_logger().info('ALIGN → MISSION: новый goal')
                self._set_state(State.MISSION)

        # TAKEOFF: path_received=True уже установлен → следующий тик сделает переход.
        elif self.state == State.TAKEOFF:
            pass

        # OFFBOARD/ARM: re-arm в процессе, waypoints обновлены, переход не нужен.
        elif self.state in (State.OFFBOARD, State.ARM):
            pass

        else:
            self.get_logger().warn(
                f'Путь получен в state {self.state.name} — переход не определён'
            )

    def _target_reached_cb(self, msg: Bool) -> None:
        if msg.data and self.state == State.MISSION:
            self._target_reached = True

    def _slam_crash_cb(self, msg: Bool) -> None:
        if not msg.data:
            return
        if self.state in (State.MISSION, State.ALIGN):
            self.get_logger().error(
                f'SLAM crash alert — приостанавливаю миссию '
                f'(была в {self.state.name}, wp {self.wp_index}/{len(self.waypoints)})'
            )
            # Сохраняем для возможного возобновления через тот же _path_cb
            self._suspended_waypoints = list(self.waypoints)
            self._suspended_idx       = self.wp_index
            self._hover_ticks         = 0   # сброс HOVER-таймера
            self._enter_hover('SLAM crash alert')

    def _publish_current_target(self, ned_wp: list) -> None:
        """NED waypoint [ned_x, ned_y, ned_z] → ENU PoseStamped на /current_target."""
        msg = PoseStamped()
        msg.header.frame_id    = 'map'
        msg.header.stamp       = self.get_clock().now().to_msg()
        msg.pose.position.x    = float(ned_wp[1])   # ned_y → enu_x (East)
        msg.pose.position.y    = float(ned_wp[0])   # ned_x → enu_y (North)
        msg.pose.position.z    = float(-ned_wp[2])  # ned_z → enu_z (Up)
        msg.pose.orientation.w = 1.0
        self.pub_target.publish(msg)

    # ── Утилиты ───────────────────────────────────────────────────────────────

    def _angle_diff(self, a: float, b: float) -> float:
        """Знаковая разница углов a − b, нормализованная в [-π, π]."""
        return (a - b + math.pi) % (2 * math.pi) - math.pi

    def _nearest_wp_index(self, wps: list) -> int:
        best, best_d = 0, float('inf')
        for i, wp in enumerate(wps):
            d = math.sqrt(
                (self.position[0] - wp[0]) ** 2 +
                (self.position[1] - wp[1]) ** 2 +
                (self.position[2] - wp[2]) ** 2
            )
            if d < best_d:
                best, best_d = i, d
        return best

    def _dist_to(self, target: list) -> float:
        return math.sqrt(
            (self.position[0] - target[0]) ** 2 +
            (self.position[1] - target[1]) ** 2 +
            (self.position[2] - target[2]) ** 2
        )

    def _is_at_altitude(self, target_z: float, thr: float = 0.3) -> bool:
        return abs(self.position[2] - target_z) < thr

    # ── PX4 helpers ───────────────────────────────────────────────────────────

    def publish_offboard_mode(self):
        msg = OffboardControlMode()
        msg.position     = True
        msg.velocity     = False
        msg.acceleration = False
        msg.attitude     = False
        msg.body_rate    = False
        msg.timestamp    = int(Clock().now().nanoseconds / 1000)
        self.pub_mode.publish(msg)

    def publish_setpoint(self, x: float, y: float, z: float, yaw: float = 0.0):
        msg = TrajectorySetpoint()
        msg.position  = [float(x), float(y), float(z)]
        msg.yaw       = float(yaw)
        msg.yawspeed  = float('nan')  # NaN = не управлять угловой скоростью по каналу rate
        msg.timestamp = int(Clock().now().nanoseconds / 1000)
        self.pub_setpoint.publish(msg)

    def send_command(self, command: int, param1: float = 0.0,
                     param2: float = 0.0, param7: float = 0.0):
        msg = VehicleCommand()
        msg.command          = command
        msg.param1           = float(param1)
        msg.param2           = float(param2)
        msg.param7           = float(param7)
        msg.target_system    = 1
        msg.target_component = 1
        msg.source_system    = 1
        msg.source_component = 1
        msg.from_external    = True
        msg.timestamp        = int(Clock().now().nanoseconds / 1000)
        self.pub_command.publish(msg)

    # ── Главный цикл ──────────────────────────────────────────────────────────

    def tick(self):
        if self.tick_counter % 20 == 0:
            self.get_logger().info(
                f'[TICK] state={self.state.name} arming={self.arming_state} '
                f'nav={self.nav_state} path_received={self.path_received} '
                f'wp={self.wp_index}/{len(self.waypoints)} '
                f'pos=({self.position[0]:.2f},{self.position[1]:.2f},{self.position[2]:.2f})'
            )

        if self.state == State.DONE and self.arming_state != 2:
            self.tick_counter += 1
            return

        # В MISSION-состоянии offboard_control_mode публикует local_planner (velocity-mode).
        # Во всех остальных состояниях mission_flight управляет PX4 напрямую (position-mode).
        if self.state != State.MISSION:
            self.publish_offboard_mode()

        if self.state == State.INIT:
            self._handle_init()
        elif self.state == State.OFFBOARD:
            self._handle_offboard()
        elif self.state == State.ARM:
            self._handle_arm()
        elif self.state == State.TAKEOFF:
            self._handle_takeoff()
        elif self.state == State.ALIGN:
            self._handle_align()
        elif self.state == State.MISSION:
            self._handle_mission()
        elif self.state == State.HOVER:
            self._handle_hover()
        elif self.state == State.LAND:
            self._handle_land()

        self.tick_counter += 1

    # ── Обработчики состояний ─────────────────────────────────────────────────

    def _handle_init(self):
        self.publish_setpoint(0.0, 0.0, self._takeoff_z)
        if self.tick_counter >= 10:
            self.get_logger().info('INIT → OFFBOARD')
            self._set_state(State.OFFBOARD)

    def _handle_offboard(self):
        # nav_state == 14 → NAVIGATION_STATE_OFFBOARD (PX4 подтвердил режим)
        # Удерживаем текущую горизонтальную позицию — не гоним дрон в начало координат.
        self.publish_setpoint(self.position[0], self.position[1], self._takeoff_z)
        self.send_command(
            VehicleCommand.VEHICLE_CMD_DO_SET_MODE, param1=1.0, param2=6.0)
        if self.tick_counter % 20 == 0:
            self.get_logger().info(f'Жду OFFBOARD от PX4... nav_state={self.nav_state}')
        if self.nav_state == 14:
            self.get_logger().info('OFFBOARD → ARM')
            self._set_state(State.ARM)

    def _handle_arm(self):
        self.publish_setpoint(self.position[0], self.position[1], self._takeoff_z)
        self.send_command(
            VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, param1=1.0)
        if self.arming_state == 2:
            self.get_logger().info('ARM → TAKEOFF')
            self._set_state(State.TAKEOFF)

    def _handle_takeoff(self):
        self.publish_setpoint(self.position[0], self.position[1], self._takeoff_z)

        if not self._is_at_altitude(self._takeoff_z):
            return

        if self._hover_start is None:
            self._hover_start = self.tick_counter
            # Сбрасываем только _last_goal чтобы первый пришедший путь (даже
            # запланированный до взлёта) всегда трактовался как «новая цель».
            # path_received НЕ сбрасываем: если план уже пришёл — летим сразу.
            self._last_goal = None
            if self.path_received:
                self.get_logger().info(
                    f'Высота {-self.position[2]:.2f} м достигнута. '
                    'Путь уже получен — стартую миссию.'
                )
            else:
                self.get_logger().info(
                    f'Высота {-self.position[2]:.2f} м достигнута. '
                    'Жду цель: нажми "2D Goal Pose" в RViz или запусти waypoint_publisher.'
                )

        if self.path_received:
            self.get_logger().info('TAKEOFF → MISSION: путь получен')
            self._set_state(State.MISSION)
        else:
            waited = self.tick_counter - self._hover_start
            if waited > 0 and waited % 100 == 0:
                self.get_logger().info(f'Жду цель... ({waited // 10} с)')

    def _handle_align(self):
        """Удерживаем позицию и поворачиваем нос к цели."""
        pos = self._align_pos
        self.publish_setpoint(pos[0], pos[1], pos[2], self._align_yaw)
        err = abs(self._angle_diff(self.heading, self._align_yaw))
        if err < _YAW_DONE_ALIGN:
            self._last_yaw = self._align_yaw
            self.get_logger().info(
                f'ALIGN → MISSION: heading={math.degrees(self.heading):.0f}° '
                f'(target={math.degrees(self._align_yaw):.0f}°)'
            )
            self._set_state(State.MISSION)

    def _handle_mission(self):
        # Сигнал от local_planner: текущая точка достигнута
        if self._target_reached and self.wp_index < len(self.waypoints):
            self._target_reached = False
            target = self.waypoints[self.wp_index]
            self.get_logger().info(
                f'  Точка {self.wp_index + 1}/{len(self.waypoints)} '
                f'NED({target[0]:.1f},{target[1]:.1f},{target[2]:.1f}) — достигнута'
            )
            self.wp_index += 1

        if self.wp_index >= len(self.waypoints):
            self._enter_hover(
                'MISSION → HOVER: все точки пройдены, '
                'жду перепланирования (карта расширяется)'
            )
            return

        # Публикуем текущую точку для local_planner (каждый тик, чтобы не устарело)
        self._publish_current_target(self.waypoints[self.wp_index])

    def _handle_hover(self):
        if self._hover_wp is not None:
            # Зафиксированная позиция и yaw — НЕ пересчитываем каждый тик,
            # иначе мелкие шумы EKF ведут к дрейфу по горизонтали.
            self.publish_setpoint(*self._hover_wp, self._hover_yaw)
        else:
            self.publish_setpoint(self.position[0], self.position[1], self._takeoff_z, self.heading)

        timeout_ticks = self.get_parameter('hover_land_timeout').value * 10
        elapsed = self.tick_counter - self._hover_ticks
        if elapsed > 0 and elapsed % 100 == 0:
            self.get_logger().info(
                f'HOVER: жду новую цель... {elapsed // 10}/{timeout_ticks // 10} с'
            )
        if elapsed > timeout_ticks:
            self.get_logger().info(
                f'HOVER → LAND: {timeout_ticks // 10} с без нового пути, посадка'
            )
            self._set_state(State.LAND)

    def _handle_land(self):
        self.send_command(VehicleCommand.VEHICLE_CMD_NAV_LAND)
        self.get_logger().info('LAND → DONE: команда посадки отправлена')
        self._set_state(State.DONE)


def main(args=None):
    rclpy.init(args=args)
    node = MissionFlight()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info('Прервано пользователем')
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
