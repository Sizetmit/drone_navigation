"""
Vector Field Histogram (VFH) для реактивного уклонения от препятствий БПЛА.

Алгоритм:
  1. По 3D-позициям препятствий строим полярную гистограмму плотности
     (72 сектора по горизонтали = 5° на сектор).
  2. Сглаживаем гистограмму скользящим средним.
  3. Находим свободные секторы (ниже порога).
  4. Из свободных секторов выбираем ближайший к направлению на цель.
  5. Выдаём рекомендованный курс (yaw в радианах) и признак "путь заблокирован".

Не зависит от ROS — тестируется отдельно:

    from uav_nav.algorithms.vfh import vfh_2d
    import math

    # Препятствие прямо по курсу на 2 м
    obs = [(2.0, 0.0, 0.0)]
    goal = (10.0, 0.0, 0.0)
    cur  = (0.0, 0.0, 0.0)
    yaw, blocked = vfh_2d(cur, goal, obs)
    print(math.degrees(yaw))  # должен уйти в сторону от 0°
"""

import math
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

# Константы по умолчанию — вынесены в dataclass чтобы можно было менять в тестах.
NUM_SECTORS  = 72     # делений по кругу (360° / NUM_SECTORS = 5° на сектор)
THRESHOLD    = 1.0    # порог гистограммы выше которого сектор считается занятым
SMOOTH_W     = 5      # ширина окна сглаживания (нечётное число)
ROBOT_RADIUS = 0.5    # м — "ширина" дрона (увеличивает видимую плотность)


@dataclass
class VFHConfig:
    num_sectors:  int   = NUM_SECTORS
    threshold:    float = THRESHOLD
    smooth_w:     int   = SMOOTH_W
    robot_radius: float = ROBOT_RADIUS
    influence_r:  float = 5.0   # м — максимальная дальность учёта препятствий


def _sector_index(angle_rad: float, num_sectors: int) -> int:
    """Угол [-π, π] → индекс сектора [0, num_sectors)."""
    idx = int(math.floor((angle_rad + math.pi) / (2.0 * math.pi) * num_sectors))
    return idx % num_sectors


def _smooth(hist: np.ndarray, w: int) -> np.ndarray:
    """Круговое сглаживание скользящим средним с окном w."""
    kernel = np.ones(w) / w
    # np.convolve не поддерживает wrap — тайлируем вручную
    n = len(hist)
    extended = np.concatenate([hist[-(w//2):], hist, hist[:w//2]])
    smoothed  = np.convolve(extended, kernel, mode='valid')
    return smoothed[:n]


def _nearest_free_sector(free_mask: np.ndarray, target_idx: int) -> int | None:
    """
    Из свободных секторов выбрать ближайший к target_idx.

    Ищем по кругу (sector distance с wrap), чтобы дрон поворачивал минимально.
    """
    n = len(free_mask)
    for delta in range(n // 2 + 1):
        for sign in (0, 1) if delta == 0 else (1, -1):
            idx = (target_idx + sign * delta) % n
            if free_mask[idx]:
                return int(idx)
    return None


def vfh_2d(
    current_pos:        tuple[float, float, float],
    goal_pos:           tuple[float, float, float],
    obstacles:          Sequence[tuple[float, float, float]],
    cfg:                VFHConfig | None = None,
    depth_profile:      'np.ndarray | None' = None,
    depth_angles:       'np.ndarray | None' = None,
    safe_dist:          float = 1.5,
    semantic_obstacles:  'Sequence[tuple[float, float, float]] | None' = None,
    semantic_inflation:  float = 2.0,
    semantic_inflations: 'Sequence[float] | None' = None,
) -> tuple[float, bool]:
    """
    VFH уклонение в горизонтальной плоскости (2D — XY).

    Параметры
    ---------
    current_pos        : (x, y, z) текущая позиция дрона в ENU (метры)
    goal_pos           : (x, y, z) целевая позиция в ENU (метры)
    obstacles          : геометрические препятствия (x, y, z) ENU, метры
    cfg                : параметры VFH (по умолчанию VFHConfig())
    depth_profile      : ndarray [W] — минимальная глубина по столбцам depth-камеры (м)
    depth_angles       : ndarray [W] — мировые азимуты (ENU рад) для каждого столбца
    safe_dist          : препятствие ближе этой дистанции блокирует направление (м)
    semantic_obstacles  : YOLO-препятствия (x, y, z) ENU — применяется инфляция
    semantic_inflation  : скалярный радиус раздувания семантических препятствий (м),
                          используется если semantic_inflations не задан
    semantic_inflations : параллельный semantic_obstacles список радиусов (м) — позволяет
                          задавать индивидуальный inflation на класс (person=2.0, car=1.5,…)

    Возвращает
    ----------
    (yaw, blocked)
      yaw     — рекомендованный курс в радианах [-π, π]
      blocked — True если путь к цели полностью заблокирован
    """
    if cfg is None:
        cfg = VFHConfig()

    n = cfg.num_sectors
    hist = np.zeros(n, dtype=np.float64)

    cx, cy, _ = current_pos

    # ── Геометрические препятствия (3D точки) ─────────────────────────────────
    for ox, oy, _ in obstacles:
        dx = ox - cx
        dy = oy - cy
        dist = math.sqrt(dx * dx + dy * dy)
        if dist < 1e-3 or dist > cfg.influence_r:
            continue
        angle = math.atan2(dy, dx)
        density = (cfg.robot_radius + 1.0) / dist
        half_angle = math.atan2(cfg.robot_radius, max(dist, cfg.robot_radius))
        spread_sectors = max(1, int(math.ceil(half_angle / (2.0 * math.pi / n))))
        center_idx = _sector_index(angle, n)
        for delta in range(-spread_sectors, spread_sectors + 1):
            hist[(center_idx + delta) % n] += density

    # ── Depth-камера (прямой профиль глубины) ─────────────────────────────────
    if depth_profile is not None and depth_angles is not None:
        for angle, d in zip(depth_angles, depth_profile):
            if not np.isfinite(d) or d <= 0.0 or d > cfg.influence_r:
                continue
            if d < safe_dist:
                density = (cfg.robot_radius + 1.0) / max(d, 0.05)
                center_idx = _sector_index(float(angle), n)
                spread_sectors = max(1, int(math.ceil(
                    cfg.robot_radius / max(d, 0.05) * n / (2.0 * math.pi)
                )))
                for delta in range(-spread_sectors, spread_sectors + 1):
                    hist[(center_idx + delta) % n] += density

    # ── Семантические препятствия (YOLO, увеличенный отступ) ──────────────────
    if semantic_obstacles:
        for i, (ox, oy, _) in enumerate(semantic_obstacles):
            dx = ox - cx
            dy = oy - cy
            dist = math.sqrt(dx * dx + dy * dy)
            if dist < 1e-3 or dist > cfg.influence_r:
                continue
            # Per-obstacle inflation (если задан) — иначе общий скаляр.
            if semantic_inflations is not None and i < len(semantic_inflations):
                infl = float(semantic_inflations[i])
            else:
                infl = semantic_inflation
            angle = math.atan2(dy, dx)
            density = (infl + 1.0) / dist
            half_angle = math.atan2(infl, max(dist, infl))
            spread_sectors = max(1, int(math.ceil(half_angle / (2.0 * math.pi / n))))
            center_idx = _sector_index(angle, n)
            for delta in range(-spread_sectors, spread_sectors + 1):
                hist[(center_idx + delta) % n] += density

    # Сглаживание
    hist = _smooth(hist, cfg.smooth_w)

    # Свободные секторы
    free_mask = hist < cfg.threshold

    # Направление на цель
    gx, gy, _ = goal_pos
    goal_angle = math.atan2(gy - cy, gx - cx)
    goal_idx = _sector_index(goal_angle, n)

    # Найти ближайший свободный сектор
    best_idx = _nearest_free_sector(free_mask, goal_idx)

    if best_idx is None:
        return goal_angle, True

    best_angle = (best_idx + 0.5) / n * 2.0 * math.pi - math.pi
    return best_angle, False
