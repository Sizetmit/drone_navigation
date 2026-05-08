"""
Локальный планировщик БПЛА на основе VFH.

Два источника препятствий:
  1. /camera/depth/image_raw — геометрия (стены, коробки)
  2. /obstacles_map (от obstacle_localizer+YOLO) — семантика

Взаимодействие с mission_flight:
  Вход:  /current_target  (geometry_msgs/PoseStamped, ENU map-frame) — текущий waypoint
  Выход: /target_reached  (std_msgs/Bool) — однократно когда dist < goal_radius

Пока /current_target актуален (не устарел >0.4с) — local_planner управляет
velocity setpoints в PX4. В остальное время молчит (позволяет mission_flight
работать в position-mode для TAKEOFF/HOVER/LAND).

Запуск:
    ros2 run uav_nav local_planner
"""

import math
import time
from collections import deque

import numpy as np
import rclpy
from geometry_msgs.msg import PoseArray, PoseStamped
from px4_msgs.msg import OffboardControlMode, TrajectorySetpoint, VehicleLocalPosition
from rclpy.clock import Clock
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Bool

from uav_nav.algorithms.vfh import VFHConfig, vfh_2d

SAFE_DIST       = 1.5   # м — минимальная безопасная дистанция до геометрического препятствия
CRUISE_SPEED    = 3.0   # м/с — нормальная скорость на открытых участках
AVOID_SPEED     = 1.0   # м/с — скорость при манёвре уклонения
PERSON_INFLATION = 2.0  # м — дополнительный отступ от YOLO-препятствий
NEAR_OBS_FACTOR  = 1.2  # переключение в AVOID при min(depth) < safe_dist * factor
YAW_SMOOTH_N     = 3    # окно сглаживания yaw_cmd (тиков 10-Hz цикла)

_PX4_QOS = QoSProfile(
    reliability=ReliabilityPolicy.BEST_EFFORT,
    durability=DurabilityPolicy.TRANSIENT_LOCAL,
    history=HistoryPolicy.KEEP_LAST,
    depth=1,
)
_CAM_QOS = QoSProfile(
    reliability=ReliabilityPolicy.RELIABLE,
    durability=DurabilityPolicy.VOLATILE,
    history=HistoryPolicy.KEEP_LAST,
    depth=1,
)


class LocalPlanner(Node):

    def __init__(self):
        super().__init__('local_planner')

        self.declare_parameter('cruise_speed',      CRUISE_SPEED)
        self.declare_parameter('avoid_speed',       AVOID_SPEED)
        self.declare_parameter('goal_radius',       0.7)
        self.declare_parameter('safe_dist',         SAFE_DIST)
        self.declare_parameter('person_inflation',  PERSON_INFLATION)
        self.declare_parameter('hfov',              1.047)   # рад, 60° — горизонтальный FOV камеры
        self.declare_parameter('target_timeout',    0.4)     # с — время жизни /current_target

        # ── Состояние ─────────────────────────────────────────────────────────
        self._current_target:    PoseStamped | None = None
        self._last_target_time:  float              = 0.0
        self._target_acked:      bool               = False   # True после публикации /target_reached

        # Поза дрона из PX4 EKF (NED). Используется напрямую вместо TF map→base_link,
        # т.к. RTAB-Map отвергает loop closures → визуальная одометрия дрейфит на ~1м,
        # из-за чего local_planner считал goal достигнутым, а PX4 — нет.
        self._px4_ned_x:  float | None = None
        self._px4_ned_y:  float | None = None
        self._px4_ned_z:  float | None = None
        self._px4_yaw:    float | None = None   # NED heading

        self._obstacles:         list               = []      # (x,y,z) ENU от YOLO
        self._depth_profile:     np.ndarray | None = None    # min глубина по столбцам
        self._cam_fx:            float | None      = None
        self._cam_cx:            float | None      = None
        self._diag_counter:      int               = 0       # тротлинг диагностических логов
        self._yaw_history:       deque             = deque(maxlen=YAW_SMOOTH_N)

        # ── PX4 publishers ────────────────────────────────────────────────────
        self._pub_mode     = self.create_publisher(OffboardControlMode, '/fmu/in/offboard_control_mode', _PX4_QOS)
        self._pub_setpoint = self.create_publisher(TrajectorySetpoint,  '/fmu/in/trajectory_setpoint',   _PX4_QOS)

        # ── Обратная связь с mission_flight ───────────────────────────────────
        self._pub_reached = self.create_publisher(Bool, '/target_reached', 10)

        # ── Подписки ──────────────────────────────────────────────────────────
        self.create_subscription(PoseStamped, '/current_target',            self._target_cb,   10)
        self.create_subscription(PoseArray,   '/obstacles_map',             self._obstacles_cb, 10)
        self.create_subscription(Image,       '/camera/depth/image_raw',    self._depth_cb,    _CAM_QOS)
        self.create_subscription(CameraInfo,  '/camera/camera_info',        self._caminfo_cb,  _CAM_QOS)
        self.create_subscription(VehicleLocalPosition,
                                 '/fmu/out/vehicle_local_position_v1',
                                 self._px4_pos_cb, _PX4_QOS)

        self.create_timer(0.1, self._control_loop)
        self.get_logger().info(
            'LocalPlanner (VFH) запущен. '
            '/current_target → velocity → /fmu/in/trajectory_setpoint'
        )

    # ── Callbacks ─────────────────────────────────────────────────────────────

    def _target_cb(self, msg: PoseStamped) -> None:
        # Сбрасываем _target_acked при любом смещении цели > 5 см.
        # Раньше порог был 0.5 м, и при дрифте waypoints[0] (start от
        # global_planner) на доли метра /target_reached публиковался один
        # раз и навсегда оставался "квитированным" — mission_flight не получал
        # повторных уведомлений и wp_index не двигался.
        old = self._current_target
        if old is not None:
            p0 = old.pose.position
            p1 = msg.pose.position
            if math.sqrt((p1.x - p0.x) ** 2 + (p1.y - p0.y) ** 2) > 0.05:
                self._target_acked = False
        else:
            self._target_acked = False
        self._current_target   = msg
        self._last_target_time = time.monotonic()

    def _obstacles_cb(self, msg: PoseArray) -> None:
        self._obstacles = [(p.position.x, p.position.y, p.position.z) for p in msg.poses]

    def _depth_cb(self, msg: Image) -> None:
        arr = np.frombuffer(msg.data, dtype=np.float32).reshape(msg.height, msg.width).copy()
        h = msg.height
        w = msg.width
        # ROI вертикальный: верхняя половина кадра (выше горизонта при любом tilt).
        central = arr[h // 6 : h // 2, :]

        # Gazebo depth-камера выдаёт ±inf для точек за range или для пустого неба.
        # np.nanmin фильтрует ТОЛЬКО NaN, а -inf проходит и становится "минимумом".
        # Это ломало VFH: nanmin(profile)=-inf < safe*1.2 → near_obstacle=True всегда
        # → дрон постоянно в AVOID на 78% времени даже в открытом пространстве.
        # Заменяем все нефинитные значения на NaN перед nanmin.
        finite = np.where(np.isfinite(central), central, np.nan)
        depth_profile = np.nanmin(finite, axis=0)
        # Если в столбце все точки нефинитные — nanmin даёт NaN. Трактуем как
        # "ничего нет" → 100м (больше influence_r=5м, VFH игнорирует).
        depth_profile = np.where(np.isfinite(depth_profile), depth_profile, 100.0)

        # Узкое горизонтальное поле обработки: центральные ~90° из физических 130°.
        # Камера остаётся широкой для obstacle_localizer/YOLO, но VFH игнорирует
        # боковые столбцы — иначе при пролёте между машинами стены сбоку загоняют
        # дрона в режим AVOID на всём пути. edge=15% столбцов с каждой стороны.
        edge = int(w * 0.15)
        if edge > 0:
            depth_profile[:edge] = 100.0    # большое значение → VFH игнорирует (> influence_r=5м)
            depth_profile[-edge:] = 100.0
        self._depth_profile = depth_profile

    def _caminfo_cb(self, msg: CameraInfo) -> None:
        self._cam_fx = float(msg.k[0])
        self._cam_cx = float(msg.k[2])

    def _px4_pos_cb(self, msg: VehicleLocalPosition) -> None:
        self._px4_ned_x = float(msg.x)
        self._px4_ned_y = float(msg.y)
        self._px4_ned_z = float(msg.z)
        self._px4_yaw   = float(msg.heading)   # NED yaw (рад, от North CW)

    # ── Утилиты ───────────────────────────────────────────────────────────────

    def _get_pose(self) -> 'tuple[float,float,float,float] | None':
        """(x_enu, y_enu, z_enu, yaw_enu) из PX4 EKF /fmu/out/vehicle_local_position_v1.
        Использует прямые данные PX4 вместо TF map→base_link, чтобы избежать дрейфа
        визуальной одометрии RTAB-Map (loop closures rejected → расхождение до 1.5м)."""
        if self._px4_ned_x is None:
            return None
        # NED → ENU: enu_x = ned_y (East), enu_y = ned_x (North), enu_z = -ned_z (Up)
        enu_x = self._px4_ned_y
        enu_y = self._px4_ned_x
        enu_z = -self._px4_ned_z
        # NED yaw (от North, CW) → ENU yaw (от East, CCW): yaw_enu = π/2 − yaw_ned
        yaw_enu = math.pi / 2.0 - self._px4_yaw
        return enu_x, enu_y, enu_z, yaw_enu

    def _depth_angles(self, width: int, yaw: float) -> np.ndarray:
        """Мировые азимуты (ENU) каждого столбца depth-изображения."""
        cols = np.arange(width, dtype=np.float64)
        if self._cam_fx is not None and self._cam_cx is not None:
            cam_angles = np.arctan2(cols - self._cam_cx, self._cam_fx)
        else:
            hfov = float(self.get_parameter('hfov').value)
            cam_angles = np.linspace(-hfov / 2.0, hfov / 2.0, width)
        # Камера смотрит вперёд. "Вправо" в камере → по часовой в ENU → вычитаем
        return yaw - cam_angles

    def _pub_velocity(self, v_north: float, v_east: float, v_down: float, yaw_enu: float) -> None:
        mode = OffboardControlMode()
        mode.position     = False
        mode.velocity     = True
        mode.acceleration = False
        mode.attitude     = False
        mode.body_rate    = False
        mode.timestamp    = int(Clock().now().nanoseconds / 1000)
        self._pub_mode.publish(mode)

        sp = TrajectorySetpoint()
        sp.position  = [float('nan'), float('nan'), float('nan')]
        sp.velocity  = [float(v_north), float(v_east), float(v_down)]
        # ENU yaw (atan2 от East, CCW) → NED yaw (от North, CW): yaw_ned = π/2 − yaw_enu
        sp.yaw       = float(math.pi / 2.0 - yaw_enu)
        sp.timestamp = int(Clock().now().nanoseconds / 1000)
        self._pub_setpoint.publish(sp)

    # ── Главный цикл ──────────────────────────────────────────────────────────

    def _control_loop(self) -> None:
        timeout = float(self.get_parameter('target_timeout').value)
        if (self._current_target is None
                or time.monotonic() - self._last_target_time > timeout):
            # Нет актуальной цели — mission_flight управляет PX4 напрямую
            return

        pose = self._get_pose()
        if pose is None:
            return

        px, py, pz, yaw = pose
        tgt = self._current_target.pose.position
        tx, ty, tz = tgt.x, tgt.y, tgt.z

        dist_2d = math.sqrt((px - tx) ** 2 + (py - ty) ** 2)

        # ── Цель достигнута ───────────────────────────────────────────────────
        goal_radius = float(self.get_parameter('goal_radius').value)
        if dist_2d < goal_radius:
            if not self._target_acked:
                self._target_acked = True
                self._pub_reached.publish(Bool(data=True))
                self.get_logger().info(f'Цель достигнута (dist2d={dist_2d:.2f}м)')
            self._pub_velocity(0.0, 0.0, 0.0, yaw)
            return

        # ── Подготовка depth-профиля ──────────────────────────────────────────
        depth_profile = self._depth_profile
        depth_angles_arr = None
        if depth_profile is not None:
            depth_angles_arr = self._depth_angles(len(depth_profile), yaw)

        # ── VFH ───────────────────────────────────────────────────────────────
        cfg = VFHConfig(influence_r=5.0, threshold=1.0)
        yaw_cmd, blocked = vfh_2d(
            (px, py, pz),
            (tx, ty, tz),
            [],                                                      # геом. точки не используем — только depth
            cfg,
            depth_profile      = depth_profile,
            depth_angles       = depth_angles_arr,
            safe_dist          = float(self.get_parameter('safe_dist').value),
            semantic_obstacles = self._obstacles if self._obstacles else None,
            semantic_inflation = float(self.get_parameter('person_inflation').value),
        )

        if blocked:
            self.get_logger().warn('VFH: все секторы заняты — зависаю')
            self._pub_velocity(0.0, 0.0, 0.0, yaw)
            self._yaw_history.clear()   # сброс истории при висении
            return

        # ── Сглаживание yaw_cmd ───────────────────────────────────────────────
        # VFH каждый тик может выбирать соседний 5°-сектор → дрожь yaw.
        # Среднее последних N значений через atan2(Σsin, Σcos) — корректно
        # работает с обёрткой [-π,π]. Задержка реакции ≈ N×0.1с.
        self._yaw_history.append(yaw_cmd)
        sin_sum = sum(math.sin(y) for y in self._yaw_history)
        cos_sum = sum(math.cos(y) for y in self._yaw_history)
        yaw_smoothed = math.atan2(sin_sum, cos_sum)

        # ── Скорость ──────────────────────────────────────────────────────────
        safe = float(self.get_parameter('safe_dist').value)
        near_obstacle = (
            depth_profile is not None
            and np.nanmin(depth_profile) < safe * NEAR_OBS_FACTOR
        )
        speed = (float(self.get_parameter('avoid_speed').value) if near_obstacle
                 else float(self.get_parameter('cruise_speed').value))

        # ENU → NED: v_north = speed*sin(yaw_enu), v_east = speed*cos(yaw_enu)
        v_east  = speed * math.cos(yaw_smoothed)
        v_north = speed * math.sin(yaw_smoothed)
        dz      = tz - pz
        v_up    = max(-1.0, min(1.0, dz * 1.0))

        # ── DIAG (временно, для тюнинга VFH) ─────────────────────────────────
        # Логируем 2 Hz (каждый 5-й тик 10-Hz цикла). Удалить когда параметры
        # safe_dist/avoid_speed выставлены под сцену.
        self._diag_counter += 1
        if self._diag_counter % 5 == 0:
            if depth_profile is not None and depth_angles_arr is not None and len(depth_profile) > 0:
                min_obs = float(np.nanmin(depth_profile))
                goal_angle = math.atan2(ty - py, tx - px)
                # Угловая разница до каждого столбца с обёрткой [-π,π]
                ang_diff = (depth_angles_arr - goal_angle + math.pi) % (2.0 * math.pi) - math.pi
                target_col = int(np.argmin(np.abs(ang_diff)))
                target_obs = float(depth_profile[target_col])
            else:
                min_obs = float('nan')
                target_obs = float('nan')
            mode_str = 'AVOID' if near_obstacle else 'CRUISE'
            self.get_logger().info(
                f'[VFH] mode={mode_str}, speed={speed:.2f}, '
                f'min_obstacle={min_obs:.2f}m, target_dir_obstacle={target_obs:.2f}m, '
                f'safe_dist={safe:.2f}m, dist_to_goal={dist_2d:.2f}m, blocked={blocked}'
            )

        self._pub_velocity(v_north, v_east, -v_up, yaw_smoothed)


def main(args=None):
    rclpy.init(args=args)
    node = LocalPlanner()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info('Прервано пользователем.')
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
