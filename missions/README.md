# Миссии для тестирования — ~/Navigation/missions/

Все файлы: YAML с последовательностью goals для `waypoint_publisher`.
Каждый goal публикуется в `/goal_pose` → `global_planner` строит A* → `mission_flight` летит.
`telemetry_logger` (автозапуск в `nav.launch.py`) пишет CSV в `~/Navigation/test_data/`.

## Карта мира (`uav_diploma.world`)

```
  Ангар A          Открытая зона          Коридор       Ангар B
  ←—6—→  0        ←——————14—————→  ←——14——→  ←——6——→
  [WALLS]  [DRONE]  [car_main]  [cars]  [WALLS/box]  [PAD]
                     (10,0)  (14,±3)  (30,0.5)   (43,0)
  y=±4:  -6..6                                          45
  x:    -6  0   5   10  14  18  20  23  30  37  39  43  45
```

| Объект | x | y | Примечание |
|--------|---|---|------------|
| Дрон (старт) | 0 | 0 | — |
| Стены ангара A | −3..3 | ±4 | Задняя стена −6 |
| car_main (sedan) | 10 | 0 | Повёрнут 90°, занимает y≈±1, x≈8–12 |
| car_blue | 14 | −3 | Хэтчбек |
| truck_1 | 14 | 3 | Пикап, повёрнут |
| person_1 | 18 | 0 | YOLO-цель |
| cone_1/2 | 20 | ±1.5 | Конусы |
| Стены коридора | 27,33 | ±2 | Ширина 4 м, длина ≈14 м |
| box в коридоре | 30 | 0.5 | Кардборд-бокс |
| Посадочная площадка B | 43 | 0 | Зелёный круг |

---

## Тесты

### T1 — Базовый тест (test1_basic.yaml)

**Назначение:** Прямая без препятствий. Верификация взлёта и A*.  
**Ожидание:** replans=0, путь ≈ 7 м, время ≈ 10 с.

```bash
ros2 run uav_nav waypoint_publisher --file ~/Navigation/missions/test1_basic.yaml
```

---

### T2 — Навигация через машины (test2_obstacles.yaml)

**Назначение:** A* строит путь в обход car_main, car_blue, truck_1.  
**Ожидание:** A* делает 1–2 replans по мере построения карты. Путь огибает машины.

```bash
ros2 run uav_nav waypoint_publisher --file ~/Navigation/missions/test2_obstacles.yaml
```

---

### T3 — Коридор (test3_corridor.yaml)

**Назначение:** Пролёт в ограниченном пространстве (ширина 4 м). Box внутри (30, 0.5).  
**Ожидание:** Дрон держится центра коридора, box обходится. Yaw вдоль оси X.

```bash
ros2 run uav_nav waypoint_publisher --file ~/Navigation/missions/test3_corridor.yaml
```

---

### T4 — Полный маршрут A→B (test4_full_route.yaml)

**Назначение:** Все три зоны подряд с одного запуска.  
**Ожидание:** Суммарный путь ≈ 43 м, 1–3 replans суммарно.

```bash
ros2 run uav_nav waypoint_publisher --file ~/Navigation/missions/test4_full_route.yaml --timeout 180
```

---

### T5 — Стресс-тест yaw (test5_stress_zigzag.yaml)

**Назначение:** Частые развороты — проверка ALIGN state в `mission_flight`.  
**Ожидание:** При каждом резком повороте в логах `mission_flight` → `MISSION → ALIGN → MISSION`.

```bash
ros2 run uav_nav waypoint_publisher --file ~/Navigation/missions/test5_stress_zigzag.yaml --pause 2.0
```

---

### T6 — Воспроизводимость (test6_repeatability.yaml)

**Назначение:** 5 проходов через зону машин. StdDev времён < 15%.  
**Ожидание:** CSV `telemetry_logger` даёт 9 строк GOAL_REACHED с близкими временами.

```bash
ros2 run uav_nav waypoint_publisher --file ~/Navigation/missions/test6_repeatability.yaml --timeout 120 --wait-tolerance 1.5
```

---

## Полный сценарий для главы "Эксперименты"

```bash
# Терминал 1: запустить стек
./start_sim.sh
# Подождать ~25 с пока дрон взлетит

# Терминал 2: запустить тест
ros2 run uav_nav waypoint_publisher --file ~/Navigation/missions/test4_full_route.yaml --timeout 180

# После завершения — CSV в ~/Navigation/test_data/run_{timestamp}/metrics.csv
```

## Краткие команды (пресеты из кода)

```bash
ros2 run uav_nav waypoint_publisher --preset test1_straight
ros2 run uav_nav waypoint_publisher --preset test2_around_car
ros2 run uav_nav waypoint_publisher --preset test3_full_route
ros2 run uav_nav waypoint_publisher --preset test4_zigzag
```
