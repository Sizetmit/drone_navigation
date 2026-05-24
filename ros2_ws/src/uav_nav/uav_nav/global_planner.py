"""
Глобальный планировщик пути для БПЛА на фиксированной высоте (2.5D).

Подписывается на:
  /rtabmap/map                          (nav_msgs/OccupancyGrid)   — метаданные карты
  /rtabmap/cloud_obstacles              (sensor_msgs/PointCloud2)  — 3D препятствия
  /goal_pose                            (geometry_msgs/PoseStamped)— цель из RViz
  /fmu/out/vehicle_local_position_v1    (px4_msgs/VehicleLocalPosition) — позиция дрона
  /slam_crash_alert                     (std_msgs/Bool) — тревога от odometry_watchdog

Текущая позиция дрона берётся напрямую из PX4 EKF (NED → ENU), а НЕ из TF
map→base_link. SLAM подвержен дрейфу и скачкам после loop closure — путь
"висит в воздухе" не там где дрон. PX4 EKF стабилен и согласован с тем же
источником, который использует local_planner и mission_flight (Вариант A).

Карта /rtabmap/grid_map остаётся в map-фрейме как источник препятствий —
для координат препятствий и goal_pose из RViz фрейм map совпадает с ENU
PX4 (mission стартует с (0,0)), поэтому никакой TF не нужен.

Публикует:
  /global_path  (nav_msgs/Path) — путь A* на высоте flight_altitude

Примечание: 2D occupancy grid от RTAB-Map (/rtabmap/map) имеет баг с 2D-проекцией
из 3D вокселей в некоторых версиях rtabmap_ros. Вместо неё используем
/rtabmap/cloud_obstacles — накопленное 3D облако препятствий, которое работает
корректно. Проецируем его в 2D самостоятельно.

Параметры (ros2 param):
  flight_altitude   — высота всех waypoints пути, default 1.5 м
  inflation_radius  — радиус раздувания препятствий, default 0.2 м
  replan_on_new_map — пересчитывать путь при обновлении карты, default true

Запуск:
    ros2 run uav_nav global_planner
"""

import math
import time
from collections import deque

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import OccupancyGrid, Path
from px4_msgs.msg import VehicleLocalPosition
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import Bool
from vision_msgs.msg import Detection3DArray

from uav_nav.algorithms.astar import astar_2d

_PX4_QOS = QoSProfile(
    reliability=ReliabilityPolicy.BEST_EFFORT,
    durability=DurabilityPolicy.TRANSIENT_LOCAL,
    history=HistoryPolicy.KEEP_LAST,
    depth=1,
)

# QoS карты от RTAB-Map: Reliable + Transient Local (latched)
_MAP_QOS = QoSProfile(
    reliability=ReliabilityPolicy.RELIABLE,
    durability=DurabilityPolicy.TRANSIENT_LOCAL,
    history=HistoryPolicy.KEEP_LAST,
    depth=1,
)

_CLOUD_QOS = QoSProfile(
    reliability=ReliabilityPolicy.RELIABLE,
    durability=DurabilityPolicy.TRANSIENT_LOCAL,
    history=HistoryPolicy.KEEP_LAST,
    depth=1,
)

# Fix H' (z-based, без YOLO): для A* в obstacles попадают только точки cloud
# с z ≥ _ASTAR_Z_MIN. Низкие препятствия drone перелетит через geom climb
# в local_planner, A* их игнорирует и строит прямой путь. Высокие остаются —
# A* их обходит. 2.2м = _GEOM_ABORT_BORDERLINE_FACTOR (0.73) × max_climb_height
# (3.0м) — совпадает с порогом EMERGENCY abort wall в local_planner: если A*
# пропустил препятствие, geom climb попробует, а если высота окажется ≥2.2 →
# abort. Раньше было 1.8м (=trigger gate), но это давало false-positive A*-обход
# на pickup-кабинах (real ~1.8-2.0м) и car-top с SLAM noise z=1.8-1.9.
_ASTAR_Z_MIN            = 2.2
# Fix I (z-aware extra inflation): точки cloud с z >= _HIGH_OBSTACLE_Z — явно
# стены/потолок, выше любой машины. Они получают ДОПОЛНИТЕЛЬНЫЙ inflate поверх
# обычного, чтобы A* строил путь подальше — иначе depth-камера ловит верх
# стены в близкой зоне и local_planner делает ложный climb-trigger.
_HIGH_OBSTACLE_Z        = 2.5    # м — порог «явно стена»
_HIGH_OBSTACLE_EXTRA_M  = 0.5    # м — дополнительный отступ (итого ≈0.7м)
# Person inflation для A*: persons (z<2.2, не попадают в cloud-based obstacles)
# инжектируются как круги radius=3м в obstacle bitmap → A* обходит. Без этого
# A* строил path через коридор с person'ом, drone в local_planner подлетал
# впритык до person и активировал retreat (но между стен retreat плохо
# работает — vector «от person» может вести в wall).
_PERSON_A_STAR_INFLATION_M = 2.0  # ⬇ v31.2: 3.0→2.0 (drone больше места между walls и persons,
                                  # raньше A* строил slim corridor и drone уходил в стену)
_PERSON_TTL_S              = 5.0  # ⬆ v31.1: 2→5 (longer persistence для stable A*)
_PERSON_MERGE_RADIUS       = 2.5  # v31.1: detections в этом радиусе = same person


def _inflate_grid(obstacles: np.ndarray, radius_cells: int) -> np.ndarray:
    """
    Бинарная дилатация: раздуть каждое препятствие на radius_cells ячеек.

    Реализовано через сдвиги numpy без сторонних зависимостей.
    Стоимость: O(radius²) операций над всей картой — для radius≤10 быстро.
    """
    if radius_cells <= 0:
        return obstacles.astype(np.uint8)

    rows, cols = obstacles.shape
    result = obstacles.astype(np.uint8).copy()

    for dr in range(-radius_cells, radius_cells + 1):
        for dc in range(-radius_cells, radius_cells + 1):
            if dr * dr + dc * dc > radius_cells * radius_cells:
                continue
            if dr == 0 and dc == 0:
                continue
            # result[r,c] |= obstacles[r+dr, c+dc]
            r_dst_lo = max(0, -dr);  r_dst_hi = min(rows, rows - dr)
            r_src_lo = max(0,  dr);  r_src_hi = min(rows, rows + dr)
            c_dst_lo = max(0, -dc);  c_dst_hi = min(cols, cols - dc)
            c_src_lo = max(0,  dc);  c_src_hi = min(cols, cols + dc)
            result[r_dst_lo:r_dst_hi, c_dst_lo:c_dst_hi] = np.maximum(
                result[r_dst_lo:r_dst_hi, c_dst_lo:c_dst_hi],
                obstacles[r_src_lo:r_src_hi, c_src_lo:c_src_hi],
            )

    return result


def _occupancy_to_binary(msg: OccupancyGrid) -> np.ndarray:
    """OccupancyGrid → бинарная матрица препятствий (>=50 → 1)."""
    data = np.frombuffer(msg.data, dtype=np.int8).reshape(
        msg.info.height, msg.info.width
    )
    return (data >= 50).astype(np.uint8)


def _cloud_to_binary(cloud: PointCloud2, info, z_min: float = 0.0) -> np.ndarray:
    """
    PointCloud2 (map frame) → бинарная матрица препятствий.

    Используется вместо OccupancyGrid потому что RTAB-Map корректно накапливает
    3D облако препятствий (cloud_obstacles), но 2D проекция в OccupancyGrid
    может давать пустую карту из-за бага в rtabmap_ros.

    cloud: /rtabmap/cloud_obstacles — уже сегментированное облако (без земли)
    info:  OccupancyGrid.info — метаданные карты (resolution, origin, size)
    z_min: минимальная высота (м) препятствий, которые блокируют дрон.
           Точки ниже z_min дрон перелетает и они НЕ проецируются в 2D карту.
           Обычно = flight_altitude - vertical_margin (например 1.5 - 0.35 = 1.15 м).
    """
    rows, cols = info.height, info.width
    grid = np.zeros((rows, cols), dtype=np.uint8)

    if cloud.width == 0:
        return grid

    # Смещения полей XYZ в структуре PointCloud2
    field_offsets: dict[str, int] = {f.name: f.offset for f in cloud.fields}
    if 'x' not in field_offsets:
        return grid

    ox = field_offsets['x']
    oy = field_offsets.get('y', ox + 4)
    oz = field_offsets.get('z', ox + 8)
    step = cloud.point_step
    n = cloud.width * cloud.height

    # Разбор XYZ: reshape байт-массива как (n_points, point_step), затем view.
    # В 100-1000x быстрее чем Python-цикл struct.unpack_from.
    data = np.frombuffer(cloud.data, dtype=np.uint8).reshape(n, step)
    xs = data[:, ox:ox + 4].copy().view(np.float32).reshape(-1)
    ys = data[:, oy:oy + 4].copy().view(np.float32).reshape(-1)
    zs = data[:, oz:oz + 4].copy().view(np.float32).reshape(-1)

    # Фильтр: NaN и высота ниже z_min (такие объекты дрон перелетает, не огибает)
    valid = np.isfinite(xs) & np.isfinite(ys) & np.isfinite(zs) & (zs >= z_min)
    xs, ys = xs[valid], ys[valid]

    # Мировые координаты → индексы ячеек
    cols_idx = np.floor((xs - info.origin.position.x) / info.resolution).astype(int)
    rows_idx = np.floor((ys - info.origin.position.y) / info.resolution).astype(int)

    # Только ячейки в пределах карты
    mask = (rows_idx >= 0) & (rows_idx < rows) & (cols_idx >= 0) & (cols_idx < cols)
    grid[rows_idx[mask], cols_idx[mask]] = 1

    return grid


def _world_to_grid(wx: float, wy: float, info) -> tuple[int, int]:
    """Мировые координаты (м) → индекс ячейки (row, col)."""
    col = int(math.floor((wx - info.origin.position.x) / info.resolution))
    row = int(math.floor((wy - info.origin.position.y) / info.resolution))
    return row, col


def _nearest_free_cell(grid: np.ndarray, start: tuple[int, int], max_radius: int = 30) -> tuple[int, int] | None:
    """
    BFS от start до ближайшей свободной ячейки (grid[r,c] == 0).

    Нужно когда стартовая позиция дрона попадает в раздутое препятствие
    (дрон близко к стене). Возвращает ближайшую свободную ячейку или None.
    """
    rows, cols = grid.shape
    if grid[start[0], start[1]] == 0:
        return start

    visited = set()
    queue = deque()
    queue.append(start)
    visited.add(start)

    while queue:
        r, c = queue.popleft()
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                nr, nc = r + dr, c + dc
                if not (0 <= nr < rows and 0 <= nc < cols):
                    continue
                if (nr, nc) in visited:
                    continue
                # Ограничение поиска радиусом
                if abs(nr - start[0]) > max_radius or abs(nc - start[1]) > max_radius:
                    continue
                visited.add((nr, nc))
                if grid[nr, nc] == 0:
                    return (nr, nc)
                queue.append((nr, nc))

    return None


def _clip_goal_to_border(
    start: tuple[int, int],
    goal: tuple[int, int],
    rows: int,
    cols: int,
) -> tuple[int, int]:
    """
    Точка на границе карты вдоль луча start→goal.

    Когда goal за пределами карты — дрон летит к этой точке.
    Когда карта расширится (drone продвигается вперёд → RTAB-Map добавляет
    новые кадры) — следующий вызов try_plan() перепланирует к оригинальному goal.
    """
    r0, c0 = float(start[0]), float(start[1])
    dr = float(goal[0]) - r0
    dc = float(goal[1]) - c0

    t_border = float('inf')

    def _check(t: float) -> None:
        nonlocal t_border
        if t <= 1e-9:
            return
        r = r0 + t * dr
        c = c0 + t * dc
        if 0 <= r <= rows - 1 and 0 <= c <= cols - 1:
            t_border = min(t_border, t)

    if dr != 0:
        _check((0.0 - r0) / dr)
        _check((rows - 1.0 - r0) / dr)
    if dc != 0:
        _check((0.0 - c0) / dc)
        _check((cols - 1.0 - c0) / dc)

    if t_border == float('inf'):
        return (max(0, min(rows - 1, goal[0])), max(0, min(cols - 1, goal[1])))

    # Отступить на 2 ячейки внутрь чтобы граничная ячейка была достижима
    norm = max(abs(dr), abs(dc), 1e-6)
    t_inner = max(0.0, t_border - 2.0 / norm)
    r_b = max(0, min(rows - 1, int(round(r0 + t_inner * dr))))
    c_b = max(0, min(cols - 1, int(round(c0 + t_inner * dc))))
    return (r_b, c_b)


def _grid_to_world(row: int, col: int, info) -> tuple[float, float]:
    """Индекс ячейки → центр ячейки в мировых координатах (м)."""
    wx = info.origin.position.x + (col + 0.5) * info.resolution
    wy = info.origin.position.y + (row + 0.5) * info.resolution
    return wx, wy


def _line_of_sight(p1: tuple[int, int], p2: tuple[int, int], grid: np.ndarray) -> bool:
    """Bresenham: True если прямая p1→p2 не пересекает занятые ячейки."""
    r1, c1 = p1
    r2, c2 = p2
    dr = abs(r2 - r1)
    dc = abs(c2 - c1)
    sr = 1 if r1 < r2 else -1
    sc = 1 if c1 < c2 else -1
    err = dr - dc
    r, c = r1, c1
    while (r, c) != (r2, c2):
        if grid[r, c] != 0:
            return False
        e2 = 2 * err
        if e2 > -dc:
            err -= dc
            r += sr
        if e2 < dr:
            err += dr
            c += sc
    return True


def _simplify_path(
    path: list[tuple[int, int]],
    grid: np.ndarray,
) -> list[tuple[int, int]]:
    """
    LOS-упрощение пути: удаляет промежуточные точки если есть прямая видимость.

    Устраняет зигзаги A* на сетке — дрон летит по прямым отрезкам
    вместо ступенчатого пути по ячейкам.
    """
    if len(path) < 3:
        return path
    result = [path[0]]
    i = 0
    while i < len(path) - 1:
        j = len(path) - 1
        while j > i + 1:
            if _line_of_sight(path[i], path[j], grid):
                break
            j -= 1
        result.append(path[j])
        i = j
    return result


def main(args=None):
    rclpy.init(args=args)
    node = rclpy.create_node('global_planner')

    # ── Параметры ────────────────────────────────────────────────────────────
    node.declare_parameter('flight_altitude',  1.5)  # 1.5м: между землёй и крышами машин — реальный тест obstacle avoidance.
    # Высоты препятствий: конусы 1.09м (можно перелететь), машины 1.86м (нужен обход),
    # человек 1.7м (нужен обход), стены 2.8м (запас 1.3м снизу).
    node.declare_parameter('inflation_radius', 0.2)
    node.declare_parameter('replan_on_new_map', True)

    # ── Состояние ────────────────────────────────────────────────────────────
    # SLAM-пауза: пока time.monotonic() < slam_alert_until — путь не публикуем.
    # После того как дрон стабилизируется (≈3с), следующий cloud_callback или
    # retry_callback (2с) автоматически перепланирует с актуальной позицией.
    state: dict = {
        'map':              None,   # OccupancyGrid — метаданные (origin, resolution, size)
        'cloud':            None,   # PointCloud2 — облако препятствий cloud_obstacles
        'goal':             None,   # PoseStamped
        'px4_pos':          None,   # (x_enu, y_enu) — позиция из PX4 EKF (NED→ENU)
        'last_replan':      0.0,    # throttle для cloud_callback
        'slam_alert_until': 0.0,    # time.monotonic() — конец паузы после крэша SLAM
        'persons':          [],     # list[(x, y, last_seen_t)] — для A* person inflation
    }

    # ── Паблишер пути ─────────────────────────────────────────────────────────
    path_pub = node.create_publisher(Path, '/global_path', 10)

    # ── Планирование ─────────────────────────────────────────────────────────
    def try_plan() -> None:
        # Пауза после тревоги SLAM: дать одометрии стабилизироваться,
        # чтобы не публиковать путь от прыгнувшей позиции.
        remaining = state['slam_alert_until'] - time.monotonic()
        if remaining > 0:
            node.get_logger().debug(
                f'SLAM-пауза активна, до перепланирования {remaining:.1f}с'
            )
            return

        if state['map'] is None:
            node.get_logger().warn('Метаданные карты не получены — жду /rtabmap/map')
            return
        if state['cloud'] is None:
            node.get_logger().warn('Облако препятствий не получено — жду /rtabmap/cloud_obstacles')
            return
        if state['goal'] is None:
            return
        if state['px4_pos'] is None:
            node.get_logger().warn(
                'Позиция от PX4 EKF ещё не получена — '
                'жду /fmu/out/vehicle_local_position_v1'
            )
            return

        flight_altitude = abs(node.get_parameter('flight_altitude').value)
        inflation_radius = node.get_parameter('inflation_radius').value

        # Стартовая позиция дрона: PX4 EKF (NED→ENU). Не TF map→base_link —
        # SLAM дрейфует и скачет после loop closure, путь "висит в воздухе".
        start_wx, start_wy = state['px4_pos']
        goal_wx  = state['goal'].pose.position.x
        goal_wy  = state['goal'].pose.position.y

        info = state['map'].info
        rows, cols = info.height, info.width
        resolution = info.resolution

        # Fix H' (z-based, БЕЗ YOLO): для A* в obstacles попадают только точки
        # cloud с z ≥ _ASTAR_Z_MIN (1.8м = порог перелёта в local_planner).
        # Низкие объекты (машины ≤1.8м, тележки, бордюры) НЕ блокируют A* —
        # drone их перелетит через geom climb. Стены/высокое (z≥1.8) остаются
        # в grid — A* их обходит. Используем SLAM-cloud напрямую, без YOLO.
        obstacles = _cloud_to_binary(state['cloud'], info, z_min=_ASTAR_Z_MIN)

        # Person inflation: persons (z<2.2, не в cloud-grid) добавляются как круги
        # radius=_PERSON_A_STAR_INFLATION_M в obstacles. A* видит persons как
        # большие препятствия → строит обход. Без этого drone подлетал к person'у
        # впритык и retreat плохо работал между walls (вектор от person вёл в стену).
        now_t = time.monotonic()
        cutoff_t = now_t - _PERSON_TTL_S
        state['persons'] = [(x, y, t) for (x, y, t) in state['persons'] if t > cutoff_t]
        if state['persons']:
            r_cells_person = max(1, int(math.ceil(_PERSON_A_STAR_INFLATION_M / resolution)))
            r2 = r_cells_person * r_cells_person
            added_total = 0
            for (px_p, py_p, _t) in state['persons']:
                col_c = int(math.floor((px_p - info.origin.position.x) / resolution))
                row_c = int(math.floor((py_p - info.origin.position.y) / resolution))
                # Draw filled circle.
                for dr in range(-r_cells_person, r_cells_person + 1):
                    for dc in range(-r_cells_person, r_cells_person + 1):
                        if dr * dr + dc * dc > r2:
                            continue
                        rr, cc = row_c + dr, col_c + dc
                        if 0 <= rr < info.height and 0 <= cc < info.width:
                            if obstacles[rr, cc] == 0:
                                obstacles[rr, cc] = 1
                                added_total += 1
            if added_total > 0:
                node.get_logger().info(
                    f'Person-inflation: {len(state["persons"])} person'
                    f'(radius={_PERSON_A_STAR_INFLATION_M:.1f}м), +{added_total} ячеек'
                )

        # Раздуть препятствия на радиус дрона
        radius_cells = max(0, int(math.ceil(inflation_radius / resolution)))
        inflated = _inflate_grid(obstacles, radius_cells)

        # Fix I (z-aware extra inflation): «явно стены/потолок» (z ≥ 2.5м)
        # получают больший inflate — drone подальше от них, иначе depth-камера
        # ловит верх стены и local_planner делает ложный climb-trigger.
        high_obstacles = _cloud_to_binary(state['cloud'], info,
                                          z_min=_HIGH_OBSTACLE_Z)
        if int(high_obstacles.sum()) > 0:
            high_radius_m = inflation_radius + _HIGH_OBSTACLE_EXTRA_M
            high_radius_cells = max(1, int(math.ceil(high_radius_m / resolution)))
            inflated_high = _inflate_grid(high_obstacles, high_radius_cells)
            before = int((inflated > 0).sum())
            inflated = np.maximum(inflated, inflated_high)
            after = int((inflated > 0).sum())
            node.get_logger().info(
                f'Fix I: high-obs z≥{_HIGH_OBSTACLE_Z:.1f}м, '
                f'extra inflate +{_HIGH_OBSTACLE_EXTRA_M:.1f}м, '
                f'+{after - before} занятых ячеек'
            )

        # Конвертировать мировые координаты → индексы ячеек
        start_rc = _world_to_grid(start_wx, start_wy, info)
        goal_rc  = _world_to_grid(goal_wx,  goal_wy,  info)

        # clear_radius = 0.5м — только сама проекция дрона.
        # Раньше было 1.5м для решения проблемы "стартую внутри ангара",
        # но в открытой зоне 1.5м стирает реальные препятствия впереди
        # (car_main ≈1.5м от дрона → стирался из карты → A* шёл прямо в машину).
        # 0.5м достаточно: дрон ≈0.3м диаметром + запас 0.1м с каждой стороны.
        clear_radius = max(1, int(math.ceil(0.5 / resolution)))
        cr0 = max(0, start_rc[0] - clear_radius)
        cr1 = min(rows, start_rc[0] + clear_radius + 1)
        cc0 = max(0, start_rc[1] - clear_radius)
        cc1 = min(cols, start_rc[1] + clear_radius + 1)
        cleared = int(np.sum(inflated[cr0:cr1, cc0:cc1]))
        inflated[cr0:cr1, cc0:cc1] = 0
        if cleared > 0:
            node.get_logger().info(
                f'Очищено {cleared} клеток вокруг дрона '
                f'(±{clear_radius} ячеек = ±{clear_radius * resolution:.1f} м)'
            )

        # Валидация старта — если вне карты, позиция дрона неизвестна
        if not (0 <= start_rc[0] < rows and 0 <= start_rc[1] < cols):
            node.get_logger().warn(
                f'Старт ({start_rc[0]},{start_rc[1]}) за пределами карты '
                f'[{rows}×{cols}]'
            )
            return

        # Если цель за пределами карты — летим к ближайшей точке на границе
        # в направлении цели. Когда дрон туда доберётся — карта расширится
        # и следующий вызов try_plan() перепланирует к исходному goal.
        if not (0 <= goal_rc[0] < rows and 0 <= goal_rc[1] < cols):
            clipped = _clip_goal_to_border(start_rc, goal_rc, rows, cols)
            border_wx, border_wy = _grid_to_world(clipped[0], clipped[1], info)
            node.get_logger().info(
                f'Goal ({goal_wx:.1f}, {goal_wy:.1f}) вне карты, '
                f'лечу к границе ({border_wx:.1f}, {border_wy:.1f}). '
                f'Карта расширится — перепланирую автоматически.'
            )
            goal_rc = clipped

        if inflated[start_rc[0], start_rc[1]] != 0:
            node.get_logger().warn(
                f'Стартовая ячейка {start_rc} в зоне раздутого препятствия. '
                'Ищу ближайшую свободную ячейку...'
            )
            snapped = _nearest_free_cell(inflated, start_rc)
            if snapped is None:
                node.get_logger().warn(
                    'Не найдена свободная ячейка рядом со стартом. '
                    'Уменьши inflation_radius или сдвинь дрона дальше от стены.'
                )
                return
            node.get_logger().info(
                f'Старт снэпнут: {start_rc} → {snapped} '
                f'(смещение {abs(snapped[0]-start_rc[0])} r, {abs(snapped[1]-start_rc[1])} c)'
            )
            start_rc = snapped

        if inflated[goal_rc[0], goal_rc[1]] != 0:
            node.get_logger().warn(
                f'Целевая ячейка {goal_rc} в зоне раздутого препятствия. '
                'Ищу ближайшую свободную ячейку...'
            )
            snapped_goal = _nearest_free_cell(inflated, goal_rc)
            if snapped_goal is None:
                node.get_logger().warn(
                    'Не найдена свободная ячейка рядом с целью. '
                    'Выбери точку дальше от стен.'
                )
                return
            node.get_logger().info(
                f'Цель снэпнута: {goal_rc} → {snapped_goal} '
                f'(смещение {abs(snapped_goal[0]-goal_rc[0])} r, {abs(snapped_goal[1]-goal_rc[1])} c)'
            )
            goal_rc = snapped_goal

        # A*
        occupied_count = int((inflated > 0).sum())
        free_count     = int((inflated == 0).sum())
        node.get_logger().info(
            f'Планирую A*: старт={start_rc} ({start_wx:.2f},{start_wy:.2f}м) '
            f'→ цель={goal_rc} ({goal_wx:.2f},{goal_wy:.2f}м), '
            f'карта {rows}×{cols}, inflation={radius_cells} ячеек, '
            f'z_min={_ASTAR_Z_MIN:.2f}м, occupied={occupied_count} free={free_count}'
        )
        path_cells = astar_2d(start_rc, goal_rc, inflated)

        if path_cells is None:
            node.get_logger().warn(
                f'A* не нашёл путь {start_rc}→{goal_rc}. '
                'Препятствия блокируют маршрут. '
                'Попробуй другую цель или уменьши inflation_radius.'
            )
            return

        # LOS-упрощение: удаляет точки с прямой видимостью (Bresenham).
        # Устраняет зигзаги A* — дрон летит по прямым без лишних waypoints.
        raw_count  = len(path_cells)
        path_cells = _simplify_path(path_cells, inflated)
        node.get_logger().info(
            f'LOS-упрощение: {raw_count} → {len(path_cells)} точек'
        )

        # Собрать nav_msgs/Path.
        # Первая поза — ТОЧНАЯ позиция дрона (а не центр стартовой ячейки),
        # затем все точки simplified-пути кроме start_rc (он ≈ дрон).
        # Раньше отфильтровывали path_cells[0] полностью — но при LOS-прямой
        # simplify даёт [start, goal], и фильтр оставлял только [goal] → Path
        # из 1 точки, RViz не рисует линию.
        if len(path_cells) < 2:
            node.get_logger().info(
                'Путь содержит < 2 точек (дрон уже у цели?) — не публикую.'
            )
            return

        now = node.get_clock().now().to_msg()
        path_msg = Path()
        path_msg.header.stamp    = now
        path_msg.header.frame_id = 'map'

        first_pose = PoseStamped()
        first_pose.header           = path_msg.header
        first_pose.pose.position.x  = start_wx
        first_pose.pose.position.y  = start_wy
        first_pose.pose.position.z  = flight_altitude
        first_pose.pose.orientation.w = 1.0
        path_msg.poses.append(first_pose)

        for row, col in path_cells[1:]:
            wx, wy = _grid_to_world(row, col, info)
            pose = PoseStamped()
            pose.header           = path_msg.header
            pose.pose.position.x  = wx
            pose.pose.position.y  = wy
            pose.pose.position.z  = flight_altitude
            pose.pose.orientation.w = 1.0
            path_msg.poses.append(pose)

        path_pub.publish(path_msg)
        poses = path_msg.poses
        path_len = sum(
            math.hypot(
                poses[i+1].pose.position.x - poses[i].pose.position.x,
                poses[i+1].pose.position.y - poses[i].pose.position.y,
            )
            for i in range(len(poses) - 1)
        )
        node.get_logger().info(
            f'Путь опубликован: {len(poses)} точек, '
            f'длина ≈ {path_len:.1f} м'
        )

    # ── Callbacks ─────────────────────────────────────────────────────────────
    def map_callback(msg: OccupancyGrid) -> None:
        first = state['map'] is None
        state['map'] = msg
        if first:
            node.get_logger().info(
                f'Метаданные карты получены: {msg.info.width}×{msg.info.height} ячеек, '
                f'разрешение {msg.info.resolution:.3f} м/ячейку'
            )
        if msg.info.width == 0 or msg.info.height == 0:
            node.get_logger().warn('Карта пустая (width=0 или height=0) — планирование невозможно')

    def cloud_callback(msg: PointCloud2) -> None:
        first = state['cloud'] is None
        state['cloud'] = msg
        if first:
            node.get_logger().info(
                f'Облако препятствий получено: {msg.width} точек'
            )
        if node.get_parameter('replan_on_new_map').value and state['goal'] is not None:
            if time.monotonic() - state['last_replan'] >= 2.0:
                state['last_replan'] = time.monotonic()
                try_plan()

    def semantic_callback(msg: Detection3DArray) -> None:
        """Stable person tracking для A*-injection. Persons из одного кадра
        с position jitter ±0.5-1.5м → merge с existing (low-pass position).
        Без этого state['persons'] count колебался 1↔2↔3 каждый кадр → A*
        replan давал разные circles → drone «терялся» между разными path.
        TTL 5с (раньше 2с): persons держатся дольше при временной потере YOLO."""
        now = time.monotonic()
        # Сначала expired cleanup.
        ttl = _PERSON_TTL_S
        state['persons'] = [(x, y, t) for (x, y, t) in state['persons']
                            if now - t < ttl]
        # Для каждого нового detection: ищем existing в радиусе MERGE_RADIUS.
        # Если есть — low-pass position update + refresh timestamp.
        # Если нет — добавляем как новый entry.
        merge_radius = _PERSON_MERGE_RADIUS
        alpha = 0.3   # low-pass: new_pos = (1-α)*old + α*detect (плавно стабилизируется)
        for det in msg.detections:
            cls = det.results[0].hypothesis.class_id if det.results else ''
            if cls != 'person':
                continue
            nx = float(det.bbox.center.position.x)
            ny = float(det.bbox.center.position.y)
            best_i = -1
            best_d = merge_radius
            for i, (ox, oy, _ot) in enumerate(state['persons']):
                d = math.hypot(ox - nx, oy - ny)
                if d < best_d:
                    best_d = d
                    best_i = i
            if best_i >= 0:
                ox, oy, _ = state['persons'][best_i]
                state['persons'][best_i] = (
                    (1.0 - alpha) * ox + alpha * nx,
                    (1.0 - alpha) * oy + alpha * ny,
                    now,
                )
            else:
                state['persons'].append((nx, ny, now))

    def goal_callback(msg: PoseStamped) -> None:
        if state['map'] is None or state['cloud'] is None:
            node.get_logger().warn(
                f'Цель получена (x={msg.pose.position.x:.2f}, y={msg.pose.position.y:.2f}), '
                'но карта ещё не готова. Жду /rtabmap/map и /rtabmap/cloud_obstacles...'
            )
        else:
            node.get_logger().info(
                f'Новая цель: x={msg.pose.position.x:.2f}, '
                f'y={msg.pose.position.y:.2f}'
            )
        state['goal'] = msg
        try_plan()

    def px4_pos_callback(msg: VehicleLocalPosition) -> None:
        # NED → ENU (как в local_planner._get_pose):
        #   enu_x = ned_y, enu_y = ned_x, enu_z = -ned_z
        # Высота не используется для планирования (берём flight_altitude),
        # но сохраняем для согласованности с другими модулями.
        state['px4_pos'] = (float(msg.y), float(msg.x))

    def slam_crash_callback(msg: Bool) -> None:
        if not msg.data:
            return
        state['slam_alert_until'] = time.monotonic() + 3.0
        node.get_logger().warn(
            'SLAM crash alert получен, путь приостановлен на 3 сек'
        )

    # ── Подписки ──────────────────────────────────────────────────────────────
    node.create_subscription(OccupancyGrid,        '/rtabmap/map',                       map_callback,        _MAP_QOS)
    node.create_subscription(PointCloud2,          '/rtabmap/cloud_obstacles',           cloud_callback,      _CLOUD_QOS)
    node.create_subscription(PoseStamped,          '/goal_pose',                         goal_callback,       10)
    node.create_subscription(VehicleLocalPosition, '/fmu/out/vehicle_local_position_v1', px4_pos_callback,    _PX4_QOS)
    node.create_subscription(Bool,                 '/slam_crash_alert',                  slam_crash_callback, 10)
    node.create_subscription(Detection3DArray,     '/semantic_obstacles',                semantic_callback,   10)

    # ── Периодический ретрай ──────────────────────────────────────────────────
    # Нужен если: цель задана, но TF был недоступен в момент goal_callback,
    # а карта не обновляется (дрон висит → rtabmap не создаёт новые кадры).
    def retry_callback() -> None:
        if state['goal'] is not None:
            try_plan()

    node.create_timer(2.0, retry_callback)

    node.get_logger().info('Глобальный планировщик запущен.')
    node.get_logger().info(
        f'  Высота полёта:       {node.get_parameter("flight_altitude").value} м'
    )
    node.get_logger().info(
        f'  Радиус inflation:    {node.get_parameter("inflation_radius").value} м'
    )
    node.get_logger().info(
        f'  Перепланировка:      '
        f'{"да" if node.get_parameter("replan_on_new_map").value else "нет"}'
    )

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info('Остановлен пользователем.')
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
