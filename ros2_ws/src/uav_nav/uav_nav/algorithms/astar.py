"""
Чистая реализация алгоритма A* для 2D-сетки.

Не зависит от ROS — можно тестировать отдельно:
    python -c "
    import numpy as np
    from uav_nav.algorithms.astar import astar_2d
    g = np.zeros((10,10), dtype=np.uint8)
    g[3, 1:8] = 1  # стена
    path = astar_2d((0,0), (9,9), g)
    print(path)
    "
"""

import heapq
import math
from typing import Optional

import numpy as np

_SQRT2 = math.sqrt(2)

# 8 направлений: (delta_row, delta_col, стоимость_шага)
_NEIGHBORS = (
    (-1,  0, 1.0),   # север
    ( 1,  0, 1.0),   # юг
    ( 0, -1, 1.0),   # запад
    ( 0,  1, 1.0),   # восток
    (-1, -1, 1.4142135623730951),  # СЗ
    (-1,  1, 1.4142135623730951),  # СВ
    ( 1, -1, 1.4142135623730951),  # ЮЗ
    ( 1,  1, 1.4142135623730951),  # ЮВ
)


def astar_2d(
    start: tuple[int, int],
    goal: tuple[int, int],
    grid: np.ndarray,
) -> Optional[list[tuple[int, int]]]:
    """
    Поиск кратчайшего пути по 2D-сетке алгоритмом A*.

    Параметры
    ---------
    start : (row, col) — стартовая ячейка
    goal  : (row, col) — целевая ячейка
    grid  : 2D numpy array uint8, 0 = свободно, 1 = занято

    Возвращает
    ----------
    Список (row, col) от start до goal включительно,
    или None если путь не найден / start/goal в препятствии.

    Алгоритм
    --------
    Эвристика — октильное расстояние (точный нижний предел для 8-связного грида).
    Формула: h = (dx+dy) + (√2−2)*min(dx,dy), где dx=|r1−r0|, dy=|c1−c0|.
    Тighter чем евклид → меньше раскрытых узлов.
    8-связность со стоимостью диагонали √2 (честнее, чем 1).
    Открытое множество — min-heap по f = g + h.
    """
    rows, cols = grid.shape

    if start == goal:
        return [start]

    # Проверить что start и goal в границах и не в препятствии
    for name, cell in (('Старт', start), ('Цель', goal)):
        r, c = cell
        if not (0 <= r < rows and 0 <= c < cols):
            return None
        if grid[r, c] != 0:
            return None

    # Структуры A*
    # heap: (f_score, tie_counter, (row, col))
    # tie_counter нужен чтобы heapq не сравнивал кортежи (row,col) при равных f
    counter = 0
    open_heap: list = []
    heapq.heappush(open_heap, (0.0, counter, start))

    came_from: dict[tuple, tuple] = {}
    g_score: dict[tuple, float] = {start: 0.0}

    while open_heap:
        _, _, current = heapq.heappop(open_heap)

        if current == goal:
            return _reconstruct_path(came_from, current)

        cr, cc = current
        for dr, dc, step_cost in _NEIGHBORS:
            nr, nc = cr + dr, cc + dc

            # Проверка границ
            if not (0 <= nr < rows and 0 <= nc < cols):
                continue
            # Проверка препятствия
            if grid[nr, nc] != 0:
                continue
            # Отсечение "срезания углов" — диагональный шаг блокируется,
            # если оба ортогональных соседа заняты
            if dr != 0 and dc != 0:
                if grid[cr + dr, cc] != 0 and grid[cr, cc + dc] != 0:
                    continue

            neighbor = (nr, nc)
            tentative_g = g_score[current] + step_cost

            if tentative_g < g_score.get(neighbor, math.inf):
                came_from[neighbor] = current
                g_score[neighbor] = tentative_g
                dx = abs(nr - goal[0])
                dy = abs(nc - goal[1])
                h = (dx + dy) + (_SQRT2 - 2) * min(dx, dy)
                counter += 1
                heapq.heappush(open_heap, (tentative_g + h, counter, neighbor))

    return None  # путь не найден


def _reconstruct_path(
    came_from: dict[tuple, tuple],
    current: tuple[int, int],
) -> list[tuple[int, int]]:
    """Восстановить путь по словарю предшественников."""
    path = []
    while current in came_from:
        path.append(current)
        current = came_from[current]
    path.append(current)
    path.reverse()
    return path
