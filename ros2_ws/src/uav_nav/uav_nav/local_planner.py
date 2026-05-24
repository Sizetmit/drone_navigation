"""
Локальный планировщик БПЛА на основе VFH.

Два источника препятствий:
  1. /camera/depth/image_raw   — геометрия (стены, коробки)
  2. /semantic_obstacles       — vision_msgs/Detection3DArray от obstacle_localizer+YOLO,
                                 несёт class_id (person/car/…). Per-class правила
                                 (inflation, speed_factor, trigger_distance) загружаются
                                 из config/semantic_rules.yaml.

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
import os
import time
from collections import deque
from enum import Enum, auto


class ClimbPhase(Enum):
    """Фазы 3D-обхода.
    NONE       — cruise/idle, полный контроль VFH.
    CLIMBING   — активный подъём над препятствием (frozen yaw, velocity по pub_yaw).
    DESCENDING — снижение к cruise_z после выхода из CLIMBING. yaw=anchor, velocity
                 forward по anchor с descend_horizontal_speed, vz=descend_vz.
                 VFH горизонтально НЕ работает (depth-кадр на высоте 2.7м даёт
                 ложные направления), но emergency override активен (depth<0.5м
                 → стоп, forbidden class впереди → стоп).
    """
    NONE = auto()
    CLIMBING = auto()
    DESCENDING = auto()

import numpy as np
import rclpy
import yaml
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import Point, PoseStamped
from nav_msgs.msg import OccupancyGrid, Path
from px4_msgs.msg import (
    OffboardControlMode,
    TrajectorySetpoint,
    VehicleAttitude,
    VehicleLocalPosition,
)
from rclpy.clock import Clock
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, Image, PointCloud2
from std_msgs.msg import Bool, ColorRGBA, String
from vision_msgs.msg import Detection3DArray
from visualization_msgs.msg import Marker, MarkerArray

from uav_nav.algorithms.vfh import VFHConfig, vfh_2d

# Цвета RViz-маркеров по классам COCO. Незнакомый класс → синий.
_CLASS_COLORS: dict[str, tuple[float, float, float]] = {
    'person':     (1.0, 0.0, 0.0),     # красный
    'bicycle':    (1.0, 0.5, 0.0),     # оранжевый
    'motorcycle': (1.0, 0.5, 0.0),
    'car':        (1.0, 1.0, 0.0),     # жёлтый
    'truck':      (1.0, 0.4, 0.2),     # тёмно-оранжевый
    'bus':        (1.0, 0.6, 0.0),
}
_DEFAULT_COLOR = (0.0, 0.5, 1.0)        # синий

# Дефолтные правила, если YAML не найден — чтобы стек не упал.
_FALLBACK_RULES: dict = {
    'person':  {'inflation_radius': 2.0, 'speed_factor': 0.5, 'trigger_distance': 5.0,
                'allow_vertical_avoidance': False, 'max_object_height': 2.0},
    'car':     {'inflation_radius': 1.5, 'speed_factor': 1.0, 'trigger_distance': 3.0,
                'allow_vertical_avoidance': True,  'max_object_height': 1.8},
    'default': {'inflation_radius': 1.0, 'speed_factor': 1.0, 'trigger_distance': 2.0,
                'allow_vertical_avoidance': False, 'max_object_height': 5.0},
}

# safety margin (м) над max_object_height — финальная Z цель = max_height + margin.
# 1.0м даёт запас от шумов высоты, обтекания и неточности 3D детекций.
_VERT_SAFETY_MARGIN     = 1.0
# конус впереди (рад), для person_ahead / forbidden_class_ahead. 30° = ±π/6.
_VERT_CONE_HALF         = math.pi / 6.0
# fallback-таймаут деактивации climb-режима. Основное условие выхода — release
# (along-проекция за obj_at_trigger). Этот таймер срабатывает только если depth
# перестал видеть препятствие, а release так и не зафиксировался:
# 50 тиков при 10Hz = 5с — достаточно чтобы пересечь pickup на cruise=2 м/с,
# но не настолько, чтобы залипнуть навсегда.
_VERT_HOLD_TICKS        = 50
# Допуск (м) для проверки «дрон достиг climb-высоты». Пока pz < climb_z - tol,
# проверка пересечения XY игнорируется — иначе YOLO-jitter позиции объекта
# каждый кадр сдвигает obj_x вперёд, dot-product мгновенно становится >0,
# и climb обрывается до физического подъёма.
_VERT_HEIGHT_TOLERANCE  = 0.4

# Геометрический 3D AVOID (на основе depth, без YOLO). После выбора VFH-сектора
# смотрим в полный depth-кадр в этом направлении и оцениваем максимальную
# мировую высоту препятствия. Если оно низкое и близкое — поднимаемся над ним,
# дальше летим прямо к цели. Это ловит объекты, которые VFH ROI (верхняя
# половина кадра) не видит — например, низкие коробки/бордюры под камерой.
_GEOM_SECTOR_HALF       = math.radians(15.0)  # ±15° вокруг yaw_smoothed
_GEOM_MAX_CLIMB_HEIGHT  = 3.0                  # м — выше этого не перелетаем
_GEOM_CLIMB_TRIGGER_D   = 4.0                  # м — ближе этого триггерим climb
_GEOM_CLEAR_FACTOR      = 3.0                  # > этого * safe_dist → препятствий нет
# Игнор пикселей с world_z < этой высоты как «земля» — иначе пол кадра всегда
# даёт height_world=0 и геометрия никогда не сработает.
_GEOM_GROUND_THRESHOLD  = 0.3
# Полоса (м) глубины «лица препятствия»: пиксели с d ≤ d_min + это считаются
# одним объектом. Помогает захватить наклонные/тонкие препятствия целиком.
_GEOM_FACE_DEPTH_BAND   = 1.0
# Дистанция look-ahead вдоль A*-пути (м): при geometric climb yaw считается на
# точку в этой точке впереди, а не на ближайший waypoint. Так дрон СРЕЗАЕТ
# обходные точки A* поверх низкого препятствия, а не следует ему горизонтально.
# 12м (а не 6м) выводит точку ЗА обходной «горб» A* вокруг машины — дрон летит
# прямо во время climb, а не по дуге вбок к обходной точке.
_LOOKAHEAD_DIST         = 12.0
# Запас (м) вдоль goal-направления при выходе из geometric climb. Дрон считается
# «перелетел» только когда его проекция за obj > этого. Без запаса дрон опускался
# над хвостом препятствия (длинная машина/пикап) и петлял.
_GEOM_TAIL_CLEARANCE    = 1.0
# Полуширина коридора (м) вдоль линии drone→current_target. Препятствие считается
# «на пути миссии» только если его поперечное смещение ≤ этого. Отсекает стены
# вдоль курса и боковые объекты — geom climb триггерится только когда реально надо
# перелететь. При жалобах: слишком строго → 2.0, слишком мягко → 1.0.
_GEOM_PATH_CORRIDOR     = 1.5
# Доля от geom_max_climb_height: препятствия с h ≥ этого * max считаются
# «пограничными» — climb не запускается, переключаемся на горизонтальный VFH.
# Иначе дрон зависает на лимите подъёма у стен/высоких машин и петляет вверх↔вниз.
# 0.6 (а не 0.8): с max=3.0 порог становится 1.8м. Стены 2.8м систематически
# недооцениваются depth (на 3-4м от стены h≈1.5-2.0м), и при пороге 2.4м
# trigger проходил → drone подходил ближе → реальная высота → abort → петля.
# С 1.8м: только низкие машины (h<1.8 = car, bicycle) дают trigger, грузовики
# и стены — горизонтальный VFH-обход (+ Fix I increased inflation для стен).
_GEOM_BORDERLINE_FACTOR = 0.6
# Per-tick abort порог в активном climb. Раньше совпадал с trigger gate (0.6 = 1.8м)
# → depth-шум в зоне 1.6-2.0м на типичной машине h=1.8м давал спам activate↔abort
# (v22 лог: 6 циклов за 9с на одной зоне). v29: 0.73→0.9 (2.2→2.7м). Pickup-кабина
# (Gazebo real h≈1.8-2.0м) в depth с pitch-comp всё ещё показывается 2.1-2.3м
# (perspective + SLAM noise + back-side pickup кабины) → ложный abort на 2.2м
# в active climb → drone плюхался на pickup-крышу (лог 2026-05-23 22:56 t=992.10:
# abort h=2.21, climb_z=3.12). 2.7м gate отсекает только реальные стены ангара
# (≥3м), pickup-кабину пропускает.
_GEOM_ABORT_BORDERLINE_FACTOR = 0.9    # ≈ 2.7м при max_climb_height=3.0
# Радиус (м) поиска semantic obs рядом с геом-точкой для class-veto. Если в этом
# радиусе есть объект класса с allow_vertical_avoidance=false (person, default) —
# climb запрещён. Прикрывает случай когда person не попал в конус person_veto
# (боковой) или depth видит препятствие, которое YOLO классифицирует как «нельзя
# сверху». 3.0м = inflation_radius для person в semantic_rules.yaml — точное
# совпадение. Раньше было 2.0 → climb триггерился на 0.3м от person (зафиксировано
# в логе v20: obj=(17.9, 0.2) при person в (17.6, 0.0)).
_GEOM_CLASS_VETO_RADIUS = 3.0
# TTL (с) для person detections — YOLO выдаёт person с пропусками отдельных
# фреймов, без persistence person класса в _semantic_obs появлялись «дыры» 100-500мс
# в которые class_veto/_person_ahead не срабатывали → triggered climb рядом с person.
# Кэшируем person 2с после последнего detection.
_PERSON_DETECTION_TTL   = 2.0
# Min-hits фильтр для активации person в семантике. YOLO даёт false-positive
# person на 1-2 кадрах (часть пикапа / столб / тень) → 1-кадровый фантом
# попадал в _person_tracks → class_veto блокировал climb 2с (TTL) → drone не
# успевал поднять нос над car, врезался. Person попадает в _semantic_obs
# только если виден ≥_PERSON_MIN_HITS кадров за окно ≤_PERSON_HIT_WINDOW.
# При 30Hz YOLO 2/15 кадров = реальный person ловится, шум-jitter в 1 кадре
# отсекается. Подтверждённые person пишутся в _person_tracks для TTL-удержания.
_PERSON_MIN_HITS        = 2
_PERSON_HIT_WINDOW      = 0.5
# Радиус (м) spatial-match для трекинга pending person'ов между кадрами.
# Person движется ~1м/с, при 30Hz YOLO смещение между кадрами <0.05м.
# 1.0м запас для YOLO-jitter позиции.
_PERSON_PENDING_RADIUS  = 1.0
# Макс. скорость снижения (м/с) — clamp v_up снизу. Плавный спуск после release,
# дрон не «ныряет» резко при возврате к flight_altitude или при опускании climb_z.
# Подъём не ограничиваем — безопаснее всегда уходить вверх максимально быстро.
# 0.3 м/с (а не 0.5) — пользователь жаловался на резкий спуск с края пикапа.
_MAX_DESCEND_RATE       = 0.3
# Минимальный delta climb_z над текущей высотой (м). Если obs.h + margin даёт
# climb всего на 0.1-0.2м выше pz — это бессмысленный «дёргающий» climb на
# низкие объекты (борта, мелкая сцена 0.5-0.7м). Триггерим только если climb
# даст хотя бы _GEOM_MIN_CLIMB_DELTA подъём.
_GEOM_MIN_CLIMB_DELTA   = 0.3
# Cooldown (с) после EMERGENCY climb abort. В течение этого окна climb не
# триггерится — drone должен опуститься, прежде чем лезть на следующее
# препятствие. Лог 2026-05-22 23:08 (t=361.88-361.98): abort h=2.30 → retrigger
# через 0.1с climb_z=2.30→2.80м (drone лез ещё выше после аварии). 1.5с хватает
# чтобы descent_hold вывел drone на flight_alt.
_ABORT_CLIMB_COOLDOWN   = 1.5
# Макс. изменение climb_pub_yaw при handoff (рад). Если новое препятствие
# требует разворота >этого угла — handoff не делается, climb release. Лог
# 2026-05-22 23:08: handoff меняла climb_pub с -127° на 177° (304° разворот) —
# drone «сворачивается» вбок. ±45° = плавная цепочка машин на одной линии.
_GEOM_HANDOFF_YAW_GATE  = math.radians(45)
# Тики «впереди свободно» нужные для release climb. _climb_should_release по
# along-проекции срабатывает когда drone проехал obj_at_trigger на 1м — но для
# длинной машины это значит drone ВСЁ ЕЩЁ над её серединой. Спускать рано →
# capot/крыша. Дополнительно ждём чтобы depth N тиков подряд не давал
# препятствия на climb-высоте (no_candidate_ticks >= этого).
# v25: 5→15 (~1.5с). Пикап с перепадом «кабина-кузов-капот» давал «провалы»
# в depth на 0.3-0.5с → release срабатывал между частями → 3 climb подряд
# на одной машине за 10с (лог 2026-05-22 23:26 t=525-535: release/retrigger
# gap 0.2-0.4с). 1.5с покрывает провалы — climb продолжается handoff'ом.
_GEOM_RELEASE_CLEAR_TICKS = 15
# Margin (м) для LOS-проверки в climb. _VERT_SAFETY_MARGIN=1.0 даёт зазор для
# climb_z (drone летит на h+1.0), но для LOS-выбора direction он слишком строг:
# drone уже наверху, ему достаточно 0.3м зазора над препятствием. Иначе LOS
# принимает каждую стену рядом за блок и крутит drone по боковым waypoint.
_LOS_MARGIN_IN_CLIMB    = 0.3
# Минимум тиков descent-hold после release/abort climb. Драйв: pub_yaw держится
# на goal_angle пока (timer > 0 OR pz > tz+tol). Без таймера emergency abort на
# малой высоте (pz≈1.6, tz=1.5 → pz < tz+0.4) сразу выходит в else-ветку, и
# yaw_smoothed от VFH разворачивает drone в сторону. 30 тиков = 3с — drone
# успевает чуть отлететь от облёта и стабилизироваться, потом VFH возвращается.
_DESCENT_HOLD_MIN_TICKS = 30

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
# Latched: late-subscriber получает текущее /mission_state от mission_flight.
_STATE_QOS = QoSProfile(
    reliability=ReliabilityPolicy.RELIABLE,
    durability=DurabilityPolicy.TRANSIENT_LOCAL,
    history=HistoryPolicy.KEEP_LAST,
    depth=1,
)
# QoS для /rtabmap/map и /rtabmap/cloud_obstacles (latched, накапливаемые карты).
_MAP_QOS = QoSProfile(
    reliability=ReliabilityPolicy.RELIABLE,
    durability=DurabilityPolicy.TRANSIENT_LOCAL,
    history=HistoryPolicy.KEEP_LAST,
    depth=1,
)


class LocalPlanner(Node):

    def __init__(self):
        super().__init__('local_planner')

        self.declare_parameter('cruise_speed',       CRUISE_SPEED)
        self.declare_parameter('avoid_speed',        AVOID_SPEED)
        self.declare_parameter('goal_radius',        0.7)
        self.declare_parameter('safe_dist',          SAFE_DIST)
        self.declare_parameter('person_inflation',   PERSON_INFLATION)  # fallback при отсутствии YAML
        self.declare_parameter('hfov',               1.047)             # рад, 60°
        self.declare_parameter('target_timeout',     0.4)                # с — TTL /current_target
        self.declare_parameter('semantic_rules_path', '')                # пусто = искать в share/uav_nav/config
        # Геометрический 3D AVOID — тюнинг без пересборки.
        self.declare_parameter('geom_max_climb_height',  _GEOM_MAX_CLIMB_HEIGHT)
        self.declare_parameter('geom_climb_trigger_d',   _GEOM_CLIMB_TRIGGER_D)
        self.declare_parameter('geom_safety_margin',     _VERT_SAFETY_MARGIN)
        # DESCENDING фаза (v26). Управляемое снижение к cruise_z, НЕ VFH горизонтально.
        # Полный VFH возвращается только после достижения cruise_z+descend_done_eps.
        # 1.4→0.5 (v29): drone в DESCENDING летел forward с 1.4м/с + vz=0.6 →
        # 1.4м horizontal за 1с, опускался на car-top пройденного объекта (лог
        # 2026-05-23 23:05: ticks=5..10 pz 2.25→1.93, depth_h=None — drone не
        # видит car сверху, depth FOV не покрывает 30°+ ниже horizontal). С 0.5
        # drone опускается почти на месте, успевает достичь cruise_z до того
        # как пересечь next car-top.
        self.declare_parameter('descend_horizontal_speed', 0.5)   # м/с forward по anchor
        # CLIMBING horizontal speed cap. Quad для cruise 2м/с pitch'ит -10..-15°
        # → thrust vector tilts → vertical thrust падает → drone проваливается
        # во время climb на 0.3-0.5м, потом снова лезет. Видимые колебания pz
        # (лог 2026-05-23 23:23 t=714-720: pz 1.63→2.09→1.68→2.08→1.94 — drone
        # «дёргается»). 1.0м/с горизонтального оставляет тягу на vertical 1.0м/с.
        self.declare_parameter('climb_horizontal_speed_max', 1.0)
        # Yaw rate slew limit (°/с) — ограничение скорости изменения pub_yaw
        # между тиками. Без неё drone после waypoint switch разворачивается
        # 150-200°/с, PX4 quad motor speed differential снижает общий thrust
        # на 5-8% → drone проваливается на 0.2-0.4м во время climb. 60°/с
        # = поворот 180° за 3с с малым thrust impact (~1-2%).
        self.declare_parameter('yaw_rate_max_deg', 60.0)
        # Person hard safety stop в cruise/NONE фазе. inflation=3м (semantic_rules)
        # — soft VFH-veto, не блокирует когда drone УЖЕ в zone. 1.5м — жёсткий
        # floor: drone freeze (pub_v=0) пока person ближе. CLIMBING/DESCENDING
        # уже имеют свой override через _forbidden_class_ahead.
        self.declare_parameter('person_hard_stop_dist', 1.5)
        # Скорость active retreat от person при срабатывании safety. 0.5м/с
        # — медленно, drone не дёргается резко, person успевает отойти. 1.0м/с
        # компенсирует PX4 inertia (drone тормозит → отступает → дрейф).
        self.declare_parameter('person_retreat_speed', 1.0)
        self.declare_parameter('descend_vz',               0.6)   # м/с вниз (положительный)
        self.declare_parameter('descend_done_eps',         0.3)   # м — переход в NONE при pz≤tz+eps
        self.declare_parameter('descend_max_ticks',         60)   # safety fallback (6с при 10Hz)
        self.declare_parameter('descend_emergency_dist',   0.5)   # depth-стоп прямо по pub_yaw

        self._semantic_rules: dict = self._load_semantic_rules()

        # ── Состояние ─────────────────────────────────────────────────────────
        self._current_target:    PoseStamped | None = None
        self._last_target_time:  float              = 0.0
        self._target_acked:      bool               = False   # True после публикации /target_reached

        # State-based arbitration: публикуем velocity setpoints только когда
        # mission_flight в состоянии MISSION. В других состояниях (TAKEOFF, HOVER,
        # LAND) PX4 управляется position-режимом из mission_flight — два паблишера
        # на /fmu/in/trajectory_setpoint вызывали race condition.
        self._mission_state: str = 'INIT'

        # Поза дрона из PX4 EKF (NED). Используется напрямую вместо TF map→base_link,
        # т.к. RTAB-Map отвергает loop closures → визуальная одометрия дрейфит на ~1м,
        # из-за чего local_planner считал goal достигнутым, а PX4 — нет.
        self._px4_ned_x:  float | None = None
        self._px4_ned_y:  float | None = None
        self._px4_ned_z:  float | None = None
        self._px4_yaw:    float | None = None   # NED heading
        self._px4_pitch:  float | None = None   # NED pitch (рад). Для diag-лога:
        # проверить гипотезу что _estimate_sector_obstacle завышает world_z
        # при forward flight (drone tilt -5..-10° → camera-frame Y_cam смещён).
        # Diag поворотов: храним предыдущие pub_yaw / real yaw для tick-to-tick delta.
        self._prev_pub_yaw_diag:  float | None = None
        self._prev_real_yaw_diag: float | None = None

        # Семантические препятствия от /semantic_obstacles. Каждый элемент:
        #   {'x','y','z','class_id','inflation','speed_factor','trigger_distance'}
        self._semantic_obs:      list[dict]        = []
        # Person tracks с TTL=_PERSON_DETECTION_TTL: list of (timestamp, obs_dict).
        # Используется в _semantic_cb для persistence person класса (YOLO пропускает
        # отдельные фреймы → без TTL появлялись «дыры», в которые triggered climb
        # на 0.3м от person). Persisted persons обратно вкладываются в _semantic_obs
        # если в текущем фрейме их нет.
        self._person_tracks:     list              = []
        # Pending person detections до подтверждения min-hits фильтром.
        # Список dict'ов {'x','y','first_t','last_t','hits','obs'}. Spatial-track
        # между кадрами в радиусе _PERSON_PENDING_RADIUS. Person попадает в
        # _person_tracks/_semantic_obs только когда hits ≥ _PERSON_MIN_HITS.
        self._person_pending:    list              = []
        # Класс ближайшего "медленного" препятствия в прошлый тик — для логирования
        # только при изменениях ("был person → нет person").
        self._last_slow_class:   str | None        = None
        # 3D обход: climb-режим. Когда впереди в конусе trigger_distance стоит
        # объект с allow_vertical_avoidance=true, дрон поднимается выше его max_height+margin.
        # _climb_obj_x/y — XY запомненного объекта при первой детекции. Выход из climb
        # по геометрии: дрон считается «пересёк объект», когда проекция вектора
        # (drone-obj) на (target-obj) положительна (drone уже за obj относительно цели).
        # Фаза 3D-обхода. NONE → CLIMBING (triggered) → DESCENDING (release/abort)
        # → NONE. См. ClimbPhase. До v26 было 2 булева _in_climb + _in_descent_hold.
        self._climb_phase:       ClimbPhase        = ClimbPhase.NONE
        self._climb_z:           float | None      = None
        self._climb_class:       str | None        = None
        self._climb_obj_x:       float | None      = None
        self._climb_obj_y:       float | None      = None
        self._no_candidate_ticks: int              = 0
        self._depth_profile:     np.ndarray | None = None    # min глубина по столбцам
        # Полный depth-кадр (NaN вместо ±inf) — нужен для оценки высоты препятствия
        # в выбранном VFH-секторе (включая нижнюю половину кадра, которую VFH ROI
        # игнорирует). Пересоздаётся каждый кадр в _depth_cb.
        self._depth_image:       np.ndarray | None = None
        self._cam_fx:            float | None      = None
        self._cam_fy:            float | None      = None
        self._cam_cx:            float | None      = None
        self._cam_cy:            float | None      = None
        # Источник climb — всегда 'geometric' (semantic ветка удалена в v22,
        # YOLO больше не триггерит climb, только person veto/slow). Поле
        # оставлено для diagnostics в логе.
        self._climb_source:      str | None        = None
        # Yaw_smoothed в момент активации geometric climb. Замораживается —
        # release-check считает along-проекцию (drone - obj_at_trigger)·yaw_at_trigger.
        # Без заморозки yaw меняется тик-к-тику от VFH, проекция врёт.
        self._climb_yaw_at_trigger: float | None = None
        # Pub yaw (рад) в момент активации/handoff geom climb. Замораживается
        # КАК НАПРАВЛЕНИЕ (не точка): atan2(la - drone) в момент trigger. Точка
        # давала «360 поворот» когда дрон приближался к ней или проходил мимо
        # (atan2 от маленького вектора крутится скачками). Фиксированный угол
        # → стабильный курс весь climb. Пересчитывается на handoff.
        self._climb_pub_yaw: float | None = None
        # Cooldown timestamp: до этого монотонного времени climb не триггерится.
        # Устанавливается при EMERGENCY abort на _ABORT_CLIMB_COOLDOWN секунд
        # вперёд. Защита от retrigger через 0.1с после abort, когда drone ещё
        # на climb-высоте и новое препятствие сразу даёт climb выше прежнего
        # (лог 2026-05-22 23:08: abort h=2.30 → retrigger 0.1с climb_z=2.30→2.80).
        self._abort_cooldown_until: float = 0.0
        # Z-cap: высота climb на момент EMERGENCY abort. Пока активен cooldown
        # retrigger climb не может превысить эту высоту (страховка если
        # cooldown обойдён каким-то edge case).
        self._aborted_climb_z: float | None = None
        # Счётчик тиков в DESCENDING фазе. Используется для fallback-таймаута
        # (descend_max_ticks) — если drone не опустился до cruise_z за N тиков,
        # принудительный выход в NONE. Защита от залипания (например, persistent
        # forbidden_class впереди блокирует горизонтальное движение, drone висит).
        self._descending_ticks:          int       = 0
        # Reason входа в DESCENDING — для логирования при выходе в NONE.
        self._descend_reason:            str       = ''
        # Grid-gate для release climb: persistent 2D bitmap из /rtabmap/cloud_obstacles.
        # /rtabmap/map имеет bug 2D-проекции (см. global_planner.py:23) — используем
        # 3D облако + сами проецируем (z>=0.5м, выше земли). Metadata (origin,
        # resolution, size) — из /rtabmap/map.info.
        self._map_info                              = None    # nav_msgs.msg.MapMetaData
        self._obstacles_bitmap: 'np.ndarray | None' = None    # 2D uint8, z>=0.5м
        # Bitmap только для высоких препятствий (z>=2.5м = walls/потолок).
        # Используется как trigger-gate: если obj_xy лежит в этом bitmap,
        # geom climb НЕ триггерится — это стена (real wall), не car, drone
        # не должен пытаться её перелетать (depth с partial view даёт h=1.5-1.7).
        self._high_obstacles_bitmap: 'np.ndarray | None' = None
        # Anchor yaw для descent-hold. Устанавливается ОДИН РАЗ при активации
        # climb (= _climb_pub_yaw, LOS-direction) и держится frozen через весь
        # climb+descent. Не обновляется per-tick — иначе drone разворачивается
        # при смене current_target. Очищается при выходе из descent-hold.
        self._descent_anchor_yaw: float | None = None
        # Кеш waypoints A*-пути в ENU (map-frame) для look-ahead при geom climb.
        # Заполняется в _global_path_cb. Список (x, y, z); сбрасывается на новый Path.
        self._waypoints:         list              = []
        self._diag_counter:      int               = 0       # тротлинг диагностических логов
        self._sem_rx_counter:    int               = 0       # тротлинг SEMANTIC_RX логов
        self._yaw_history:       deque             = deque(maxlen=YAW_SMOOTH_N)
        # Fallback при VFH-блокировке: пытаемся выйти из локального минимума
        # подъёмом. _blocked_prev — для логирования только на изменении.
        self._blocked_prev:      bool              = False

        # ── PX4 publishers ────────────────────────────────────────────────────
        self._pub_mode     = self.create_publisher(OffboardControlMode, '/fmu/in/offboard_control_mode', _PX4_QOS)
        self._pub_setpoint = self.create_publisher(TrajectorySetpoint,  '/fmu/in/trajectory_setpoint',   _PX4_QOS)

        # ── Обратная связь с mission_flight ───────────────────────────────────
        self._pub_reached = self.create_publisher(Bool, '/target_reached', 10)

        # ── Визуализация семантики в RViz ─────────────────────────────────────
        self._pub_markers = self.create_publisher(MarkerArray, '/semantic_visualization', 10)

        # ── Подписки ──────────────────────────────────────────────────────────
        self.create_subscription(PoseStamped,      '/current_target',            self._target_cb,        10)
        self.create_subscription(Path,             '/global_path',               self._global_path_cb,   10)
        self.create_subscription(Detection3DArray, '/semantic_obstacles',        self._semantic_cb,      10)
        self.create_subscription(Image,            '/camera/depth/image_raw',    self._depth_cb,         _CAM_QOS)
        self.create_subscription(CameraInfo,       '/camera/camera_info',        self._caminfo_cb,       _CAM_QOS)
        self.create_subscription(VehicleLocalPosition,
                                 '/fmu/out/vehicle_local_position_v1',
                                 self._px4_pos_cb, _PX4_QOS)
        # VehicleAttitude — quaternion для извлечения pitch (диагностика depth).
        self.create_subscription(VehicleAttitude,
                                 '/fmu/out/vehicle_attitude',
                                 self._px4_att_cb, _PX4_QOS)
        self.create_subscription(String, '/mission_state',
                                 self._mission_state_cb, _STATE_QOS)
        # Grid-gate для release climb (см. _grid_occupied_ahead). QoS такой же
        # как у global_planner для cloud_obstacles (TRANSIENT_LOCAL, latched).
        self.create_subscription(OccupancyGrid,    '/rtabmap/map',
                                 self._map_cb, _MAP_QOS)
        self.create_subscription(PointCloud2,      '/rtabmap/cloud_obstacles',
                                 self._cloud_cb, _MAP_QOS)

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

    def _global_path_cb(self, msg: Path) -> None:
        """Кеш waypoints A*-пути в ENU. Используется в _lookahead_target для
        получения «направления миссии» во время geometric climb — чтобы дрон
        срезал поверх обходных точек A*, а не следовал им горизонтально."""
        self._waypoints = [
            (float(p.pose.position.x),
             float(p.pose.position.y),
             float(p.pose.position.z))
            for p in msg.poses
        ]

    def _semantic_cb(self, msg: Detection3DArray) -> None:
        """Detection3DArray → список dict-ов с per-class правилами + публикация маркеров."""
        rules = self._semantic_rules
        default_rule = rules.get('default', _FALLBACK_RULES['default'])

        new_obs: list[dict] = []
        for det in msg.detections:
            cls = det.results[0].hypothesis.class_id if det.results else ''
            rule = rules.get(cls, default_rule)
            new_obs.append({
                'x':                float(det.bbox.center.position.x),
                'y':                float(det.bbox.center.position.y),
                'z':                float(det.bbox.center.position.z),
                'class_id':         cls,
                'inflation':        float(rule.get('inflation_radius', default_rule['inflation_radius'])),
                'speed_factor':     float(rule.get('speed_factor',     default_rule['speed_factor'])),
                'trigger_distance': float(rule.get('trigger_distance', default_rule['trigger_distance'])),
                'allow_vertical':   bool(rule.get('allow_vertical_avoidance',
                                                  default_rule.get('allow_vertical_avoidance', False))),
                'max_height':       float(rule.get('max_object_height',
                                                   default_rule.get('max_object_height', 5.0))),
            })

        # Person filter (двухступенчатый):
        # 1. Min-hits: 1-кадровые YOLO false-positive (часть пикапа/столб/тень
        #    классифицированные как person) попадали в _person_tracks → class_veto
        #    блокировал climb 2с (TTL) → drone врезался (лог 2026-05-22 21:43:
        #    person@2.7→2.1→1.9м, исчез когда drone был в 0.2м от пикапа).
        #    Person в _semantic_obs только если виден ≥_PERSON_MIN_HITS кадров.
        # 2. TTL: YOLO пропускает отдельные кадры → подтверждённый person держится
        #    _PERSON_DETECTION_TTL после последнего detection.
        now = time.monotonic()
        # Stage 1: pending → confirmed.
        non_person_obs = [o for o in new_obs if o.get('class_id') != 'person']
        confirmed_persons: list = []
        for o in new_obs:
            if o.get('class_id') != 'person':
                continue
            # Spatial-match с существующим pending в радиусе _PERSON_PENDING_RADIUS.
            matched = None
            for p in self._person_pending:
                if math.hypot(o['x'] - p['x'], o['y'] - p['y']) <= _PERSON_PENDING_RADIUS:
                    matched = p
                    break
            if matched is None:
                self._person_pending.append({
                    'x': o['x'], 'y': o['y'],
                    'first_t': now, 'last_t': now, 'hits': 1, 'obs': o,
                })
            else:
                if now - matched['last_t'] > _PERSON_HIT_WINDOW:
                    # Stale pending — reset как новый детект.
                    matched['first_t'] = now
                    matched['hits'] = 1
                else:
                    matched['hits'] += 1
                matched['last_t'] = now
                matched['x'] = o['x']
                matched['y'] = o['y']
                matched['obs'] = o
                if matched['hits'] >= _PERSON_MIN_HITS:
                    confirmed_persons.append(o)
        # Очистка pending старше HIT_WINDOW (не подтвердились вовремя).
        self._person_pending = [
            p for p in self._person_pending
            if now - p['last_t'] <= _PERSON_HIT_WINDOW
        ]

        new_obs = non_person_obs + confirmed_persons

        # Stage 2: TTL для подтверждённых.
        for o in confirmed_persons:
            self._person_tracks.append((now, o))
        self._person_tracks = [
            (t, o) for (t, o) in self._person_tracks
            if now - t < _PERSON_DETECTION_TTL
        ]
        # Вкладываем кэшированный person если не в new_obs (по позиции близко).
        for (t, p) in self._person_tracks:
            if not any(
                o.get('class_id') == 'person'
                and math.hypot(o['x'] - p['x'], o['y'] - p['y']) < 1.0
                for o in new_obs
            ):
                new_obs.append(p)

        self._semantic_obs = new_obs
        self._publish_markers(msg.header.frame_id or 'map', msg.header.stamp)

        # DIAG (временно): подтверждаем что _semantic_cb вызывается и что class+rule
        # правильно резолвятся. Throttle 1Hz через _diag_counter.
        if new_obs:
            self._sem_rx_counter += 1
            if self._sem_rx_counter % 10 == 0:
                summary = ', '.join(
                    f"{o['class_id']}[infl={o['inflation']:.1f},sf={o['speed_factor']:.2f}]"
                    for o in new_obs[:4]
                )
                self.get_logger().info(
                    f'SEMANTIC_RX: {len(new_obs)} obs → {summary}'
                )
        else:
            self._sem_rx_counter = 0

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
        # Полный кадр с NaN вместо ±inf — _estimate_sector_obstacle сканирует
        # его в выбранном VFH-секторе и считает мировую высоту препятствия.
        self._depth_image = np.where(np.isfinite(arr), arr, np.nan)

    def _caminfo_cb(self, msg: CameraInfo) -> None:
        self._cam_fx = float(msg.k[0])
        self._cam_fy = float(msg.k[4])
        self._cam_cx = float(msg.k[2])
        self._cam_cy = float(msg.k[5])

    def _px4_pos_cb(self, msg: VehicleLocalPosition) -> None:
        self._px4_ned_x = float(msg.x)
        self._px4_ned_y = float(msg.y)
        self._px4_ned_z = float(msg.z)
        self._px4_yaw   = float(msg.heading)   # NED yaw (рад, от North CW)

    def _px4_att_cb(self, msg: VehicleAttitude) -> None:
        # PX4 quaternion: q=[w, x, y, z] в NED. pitch = asin(2*(w*y - z*x)).
        # Положительный pitch = нос вверх (NED). При forward flight quadcopter
        # имеет pitch<0 (нос вниз для горизонтального ускорения).
        w, x, y, z = float(msg.q[0]), float(msg.q[1]), float(msg.q[2]), float(msg.q[3])
        sinp = 2.0 * (w * y - z * x)
        sinp = max(-1.0, min(1.0, sinp))
        self._px4_pitch = math.asin(sinp)

    def _map_cb(self, msg: OccupancyGrid) -> None:
        """Сохраняем metadata карты (origin/resolution/size) для grid-gate.
        Сами data игнорируем — есть bug 2D-проекции в RTAB-Map, используем
        cloud_obstacles+проекция (см. _cloud_cb)."""
        self._map_info = msg.info

    def _cloud_cb(self, msg: PointCloud2) -> None:
        """Парсим cloud_obstacles, проецируем в 2D bitmap. Cells со z>=0.5м
        (исключаем землю) идут в bitmap=1. Без metadata карты — пропускаем.
        Логика — точная копия global_planner._cloud_to_binary."""
        if self._map_info is None or msg.width == 0:
            return
        info = self._map_info
        if info.resolution <= 0 or info.width == 0 or info.height == 0:
            return
        field_offsets = {f.name: f.offset for f in msg.fields}
        if 'x' not in field_offsets:
            return
        ox = field_offsets['x']
        oy = field_offsets.get('y', ox + 4)
        oz = field_offsets.get('z', ox + 8)
        step = msg.point_step
        n = msg.width * msg.height
        bitmap = np.zeros((info.height, info.width), dtype=np.uint8)
        high_bitmap = np.zeros((info.height, info.width), dtype=np.uint8)
        data = np.frombuffer(msg.data, dtype=np.uint8).reshape(n, step)
        xs = data[:, ox:ox + 4].copy().view(np.float32).reshape(-1)
        ys = data[:, oy:oy + 4].copy().view(np.float32).reshape(-1)
        zs = data[:, oz:oz + 4].copy().view(np.float32).reshape(-1)
        finite = np.isfinite(xs) & np.isfinite(ys) & np.isfinite(zs)
        valid_low = finite & (zs >= 0.3)    # v31.5: 0.5→0.3 (захватываем pickup-body
                                             # если cabin-top не отсканирован сбоку)
        valid_high = finite & (zs >= 2.5)   # walls/потолок, не cars
        # Стандартный bitmap (z>=0.5): для release grid-gate.
        xs_l, ys_l = xs[valid_low], ys[valid_low]
        cl = np.floor((xs_l - info.origin.position.x) / info.resolution).astype(int)
        rl = np.floor((ys_l - info.origin.position.y) / info.resolution).astype(int)
        ml = ((rl >= 0) & (rl < info.height) & (cl >= 0) & (cl < info.width))
        bitmap[rl[ml], cl[ml]] = 1
        # High bitmap (z>=2.5): для trigger-gate (не trigger climb на walls).
        xs_h, ys_h = xs[valid_high], ys[valid_high]
        ch = np.floor((xs_h - info.origin.position.x) / info.resolution).astype(int)
        rh = np.floor((ys_h - info.origin.position.y) / info.resolution).astype(int)
        mh = ((rh >= 0) & (rh < info.height) & (ch >= 0) & (ch < info.width))
        high_bitmap[rh[mh], ch[mh]] = 1
        self._obstacles_bitmap = bitmap
        self._high_obstacles_bitmap = high_bitmap

    def _mission_state_cb(self, msg: String) -> None:
        new_state = msg.data
        if new_state != self._mission_state:
            self.get_logger().info(
                f'mission_state: {self._mission_state} → {new_state}'
            )
            # При выходе из MISSION очищаем yaw-историю и climb-state — иначе
            # при следующем входе сглаживание стартует с устаревших значений,
            # а climb-режим может остаться "залипшим" с прошлой миссии и
            # выдать ложный "3D AVOID: clear" в начале новой.
            if new_state != 'MISSION':
                self._yaw_history.clear()
                self._target_acked          = False
                self._climb_phase           = ClimbPhase.NONE
                self._climb_z               = None
                self._climb_class           = None
                self._climb_obj_x           = None
                self._climb_obj_y           = None
                self._climb_source          = None
                self._climb_yaw_at_trigger  = None
                self._climb_pub_yaw         = None
                self._descending_ticks      = 0
                self._descend_reason        = ''
                self._descent_anchor_yaw    = None
                self._no_candidate_ticks    = 0
                self._last_slow_class       = None
        self._mission_state = new_state

    # ── 3D обход (вертикальный пролёт над низкими объектами) ──────────────────

    def _transition_to_descending(self, reason: str) -> None:
        """Переход CLIMBING → DESCENDING. Замена _reset_climb когда drone был
        в активном climb. Anchor НЕ трогаем — он используется в DESCENDING
        как frozen heading. Финальный сброс в NONE — _finalize_descend()."""
        prev = self._climb_phase
        anchor_str = (f'{math.degrees(self._descent_anchor_yaw):.0f}°'
                      if self._descent_anchor_yaw is not None else 'None')
        self.get_logger().info(
            f'{prev.name}→DESCENDING ({reason}): anchor={anchor_str}'
        )
        self._climb_phase           = ClimbPhase.DESCENDING
        self._descending_ticks      = 0
        self._descend_reason        = reason
        self._climb_z               = None
        self._climb_class           = None
        self._climb_obj_x           = None
        self._climb_obj_y           = None
        self._no_candidate_ticks    = 0
        self._climb_source          = None
        self._climb_yaw_at_trigger  = None
        self._climb_pub_yaw         = None

    def _finalize_descend(self, reason: str) -> None:
        """Переход DESCENDING → NONE. Финальный сброс anchor + z-cap.
        После этого блок else в control_loop = полный VFH-cruise."""
        anchor_str = (f'{math.degrees(self._descent_anchor_yaw):.0f}°'
                      if self._descent_anchor_yaw is not None else 'None')
        self.get_logger().info(
            f'DESCENDING→NONE ({reason}): ticks={self._descending_ticks}, '
            f'climb_reason={self._descend_reason}, anchor_was={anchor_str}'
        )
        self._climb_phase           = ClimbPhase.NONE
        self._descent_anchor_yaw    = None
        self._aborted_climb_z       = None
        self._descending_ticks      = 0
        self._descend_reason        = ''

    def _estimate_sector_obstacle(
        self,
        yaw_world: float,
        pz: float,
        depth_angles: np.ndarray,
    ) -> 'tuple[float, float] | None':
        """Оценка препятствия в секторе yaw_world ± _GEOM_SECTOR_HALF.

        Использует полный depth-кадр (включая нижнюю половину, которую VFH ROI
        отсекает) и интринсики камеры для перевода пикселей в мировую систему.
        Высота — максимальный мировой Z пикселей, чья глубина близка к минимуму
        в столбце (± _GEOM_FACE_DEPTH_BAND). Точки с world_z < _GEOM_GROUND_THRESHOLD
        отфильтровываются как земля.

        Предполагается tilt камеры = 0 (смотрит горизонтально вперёд) — это
        текущая монтировка (см. memory project_obstacle_localizer_z_resolved).
        При наклонной камере нужен полный TF camera_optical→map.

        Возвращает (obstacle_distance, obstacle_height_world) либо None если
        в секторе нет валидных точек.
        """
        img = self._depth_image
        fy  = self._cam_fy
        cy_ = self._cam_cy
        if img is None or fy is None or cy_ is None:
            return None
        if depth_angles is None or len(depth_angles) != img.shape[1]:
            return None
        diff = (depth_angles - yaw_world + math.pi) % (2.0 * math.pi) - math.pi
        col_mask = np.abs(diff) <= _GEOM_SECTOR_HALF
        if not col_mask.any():
            return None
        sub = img[:, col_mask]                                  # H × M
        if not np.isfinite(sub).any():
            return None
        obs_dist = float(np.nanmin(sub))
        if not np.isfinite(obs_dist) or obs_dist <= 0.05:
            return None
        # Пиксели «лица препятствия» — те, что находятся в полосе глубины
        # [obs_dist, obs_dist + _GEOM_FACE_DEPTH_BAND]. Так захватываем не
        # только ближайшую точку, но и наклонные грани целиком.
        face_mask = np.isfinite(sub) & (sub <= obs_dist + _GEOM_FACE_DEPTH_BAND)
        if not face_mask.any():
            return None
        rows = np.arange(sub.shape[0], dtype=np.float64)[:, None]
        # camera_optical: X=right, Y=down, Z=forward. Камера зафиксирована на body.
        # При drone pitch≠0 формула pz - Y_cam даёт ошибку d × sin(|pitch|).
        # При forward flight quadcopter pitch=-5..-10° (nose down для горизонтального
        # ускорения), depth завышал world_z → false climb-trigger на низких car
        # (h=1.5м показывался как 1.7-1.9) и false EMERGENCY abort при подходе
        # к next car (h=1.5 при pitch=-10°, dist=5 показывался как 2.3 ≥ 2.19).
        # Лог 2026-05-23 21:43 GEOM HEIGHT t=591.34: h=2.29 abort, реально car_blue
        # на dist≈5м с pitch≈-10° = 1.5 + 5*sin(10°) = 1.5 + 0.87 = 2.37 (false).
        # Формула: world_z = pz + d*sin(pitch) - Y_cam * cos(pitch).
        # При pitch=0 сводится к старой pz - Y_cam.
        # Fallback на pitch=0 если VehicleAttitude ещё не пришла (TAKEOFF/init).
        pitch = self._px4_pitch if self._px4_pitch is not None else 0.0
        cos_p = math.cos(pitch)
        sin_p = math.sin(pitch)
        d_face   = np.where(face_mask, sub, np.nan)
        world_z  = pz + d_face * sin_p - (rows - cy_) * d_face / fy * cos_p
        world_z  = np.where(world_z > _GEOM_GROUND_THRESHOLD, world_z, np.nan)
        if not np.isfinite(world_z).any():
            return None
        h_world = float(np.nanmax(world_z))
        return obs_dist, h_world

    def _path_blocked_above(self, yaw: float, target_dist: float, pz: float,
                            depth_angles: np.ndarray, margin: float) -> bool:
        """True если в depth-секторе ±_GEOM_SECTOR_HALF от yaw есть пиксели
        с world_z ≥ pz − margin на расстоянии ≤ target_dist. То есть «по
        прямой к точке на target_dist что-то торчит выше нашей высоты».
        Используется для runtime LOS-проверки поверх низких препятствий.
        КОНСЕРВАТИВНО: если данных нет (камера не покрывает направление,
        нет depth-кадра, FOV не покрывает yaw) — возвращаем True (blocked).
        Без этого LOS возвращал «свободно» для направлений назад дрона и
        выбирал назад как валидную цель."""
        img = self._depth_image
        fy  = self._cam_fy
        cy_ = self._cam_cy
        if img is None or fy is None or cy_ is None:
            return True
        if depth_angles is None or len(depth_angles) != img.shape[1]:
            return True
        diff = (depth_angles - yaw + math.pi) % (2.0 * math.pi) - math.pi
        col_mask = np.abs(diff) <= _GEOM_SECTOR_HALF
        if not col_mask.any():
            return True
        sub = img[:, col_mask]                              # H × M
        finite = np.isfinite(sub)
        if not finite.any():
            # Все пиксели NaN — depth-камера ничего не видит в направлении
            # (за пределами sensor range или вне FOV). Считаем blocked.
            return True
        within = finite & (sub <= target_dist)
        if not within.any():
            # Есть финитные пиксели, но все за target_dist — на пути до цели
            # ничего нет, путь свободен.
            return False
        rows = np.arange(sub.shape[0], dtype=np.float64)[:, None]
        d_face  = np.where(within, sub, np.nan)
        # Pitch-компенсация (см. _estimate_sector_obstacle). Та же формула,
        # та же причина: LOS-проверка в active climb сравнивает world_z с pz-margin,
        # без компенсации pitch завышает world_z → ложный «блок» поверх низких car.
        pitch = self._px4_pitch if self._px4_pitch is not None else 0.0
        cos_p = math.cos(pitch)
        sin_p = math.sin(pitch)
        world_z = pz + d_face * sin_p - (rows - cy_) * d_face / fy * cos_p
        world_z = np.where(world_z > _GEOM_GROUND_THRESHOLD, world_z, np.nan)
        if not np.isfinite(world_z).any():
            return False
        h_max = float(np.nanmax(world_z))
        return h_max >= (pz - margin)

    def _los_climb_target(self, px: float, py: float, pz: float,
                          depth_angles: np.ndarray,
                          margin: float) -> 'tuple[float, float] | None':
        """Runtime LOS-выбор цели для climb. Пробегает waypoints от самой
        дальней до ближайшей-к-drone, возвращает (yaw, dist) первой точки,
        до которой по прямой нет препятствий выше pz − margin.
        ВПЕРЁД ПО ПУТИ: итерируем только от end до closest_index (а не до 0)
        — иначе при перестроении path с возвратом или старой стартовой
        точкой last waypoint оказывается позади дрона, LOS даёт направление
        назад, дрон летит в обратную сторону. Возвращает None если ничего
        не проходит."""
        wps = self._waypoints
        if not wps:
            return None
        # Ближайший к drone waypoint — стартовая граница «вперёд».
        best_i = 0
        best_d2 = float('inf')
        for i, (wx, wy, _) in enumerate(wps):
            d2 = (wx - px) ** 2 + (wy - py) ** 2
            if d2 < best_d2:
                best_d2 = d2
                best_i = i
        # От конца к best_i — самую дальнюю «вперёд» проверяем первой.
        for i in range(len(wps) - 1, best_i - 1, -1):
            wx, wy, _ = wps[i]
            dx = wx - px
            dy = wy - py
            dist = math.hypot(dx, dy)
            if dist < 1.0:
                continue
            yaw_to = math.atan2(dy, dx)
            if not self._path_blocked_above(yaw_to, dist, pz,
                                             depth_angles, margin):
                return yaw_to, dist
        return None

    def _lookahead_target(self, px: float, py: float) -> 'tuple[float, float] | None':
        """Точка на A*-пути в _LOOKAHEAD_DIST впереди дрона (XY).

        Стратегия: находим ближайший waypoint к дрону, идём вперёд по пути и
        накапливаем дистанцию. Возвращаем первую точку, где cumulative ≥ предела;
        если путь короче — последнюю (это конечная цель миссии).

        Используется для geometric climb: yaw считается на эту «дальнюю» точку,
        чтобы дрон СРЕЗАЛ поверх низкого препятствия по прямой, а не следовал
        обходным waypoints A*. Возвращает None если /global_path ещё не пришёл.
        """
        wps = self._waypoints
        if not wps:
            return None
        best_i = 0
        best_d = float('inf')
        for i, (wx, wy, _) in enumerate(wps):
            d = (wx - px) ** 2 + (wy - py) ** 2
            if d < best_d:
                best_d = d
                best_i = i
        cumulative = 0.0
        prev_x, prev_y = px, py
        for wx, wy, _ in wps[best_i:]:
            cumulative += math.hypot(wx - prev_x, wy - prev_y)
            if cumulative >= _LOOKAHEAD_DIST:
                return wx, wy
            prev_x, prev_y = wx, wy
        last = wps[-1]
        return last[0], last[1]

    def _obstacle_on_path(self, px: float, py: float,
                          obs_x: float, obs_y: float) -> bool:
        """True если препятствие пересекает линию drone→current_target в коридоре
        ±_GEOM_PATH_CORRIDOR (м). Гейт для geom climb — отсекает стены вдоль
        курса и боковые объекты, не мешающие миссии. Используем current_target
        (а не lookahead): он указывает на следующую точку A*, в т.ч. на обходную,
        и сама обходная точка обычно ближе к препятствию, чем дальняя цель."""
        if self._current_target is None:
            return False
        tp = self._current_target.pose.position
        dx_path  = tp.x - px
        dy_path  = tp.y - py
        path_len2 = dx_path * dx_path + dy_path * dy_path
        if path_len2 < 0.25:        # < 0.5м до цели — climb тут бессмысленен
            return False
        dx_obs = obs_x - px
        dy_obs = obs_y - py
        t = (dx_obs * dx_path + dy_obs * dy_path) / path_len2
        # t<0 — за дроном, t>1.2 — далеко за waypoint (запас на shortfall A*)
        if t < 0.0 or t > 1.2:
            return False
        proj_x = px + t * dx_path
        proj_y = py + t * dy_path
        lateral = math.hypot(obs_x - proj_x, obs_y - proj_y)
        return lateral <= _GEOM_PATH_CORRIDOR

    def _grid_occupied_ahead(self, px: float, py: float, pub_yaw: float,
                              forward_m: float = 3.0
                              ) -> 'tuple[bool, str]':
        """Grid-gate для release climb: проверяет ячейки occupancy под drone'ом
        и вперёд по pub_yaw до forward_m. Возвращает (occupied, status_str).
        Persistent — bitmap накапливается из cloud_obstacles, не зависит от
        YOLO frame stability или depth FOV. Source: /rtabmap/cloud_obstacles
        + /rtabmap/map metadata. Координаты ENU (px,py из _get_pose).
        Fallback: bitmap/info None → return (False, 'no-map') — depth-only release."""
        if self._obstacles_bitmap is None or self._map_info is None:
            return False, 'no-map'
        info = self._map_info
        res = info.resolution
        if res <= 0:
            return False, 'no-map'
        ox = info.origin.position.x
        oy = info.origin.position.y
        H, W = self._obstacles_bitmap.shape

        def _cell(wx: float, wy: float) -> 'tuple[int,int] | None':
            c = int(math.floor((wx - ox) / res))
            r = int(math.floor((wy - oy) / res))
            if 0 <= r < H and 0 <= c < W:
                return r, c
            return None

        # Sample точек: под drone + вперёд по pub_yaw с шагом 0.25м до forward_m.
        # Длина iris ~0.5м, +1м safety = 1.5м forward. Stride 0.25м (2.5×resolution=0.1м).
        cell_under = _cell(px, py)
        cell_under_str = 'oob'
        if cell_under is not None:
            cell_under_str = 'occupied' if self._obstacles_bitmap[cell_under] else 'free'

        steps = max(1, int(math.ceil(forward_m / 0.25)))
        any_occ = False
        for i in range(steps + 1):
            d = i * 0.25
            wx = px + d * math.cos(pub_yaw)
            wy = py + d * math.sin(pub_yaw)
            cell = _cell(wx, wy)
            if cell is None:
                continue
            if self._obstacles_bitmap[cell]:
                any_occ = True
                break
        return any_occ, cell_under_str

    def _climb_should_release(self, px: float, py: float) -> bool:
        """True если geometric climb пройден: дрон проекционно за obj_at_trigger
        на _GEOM_TAIL_CLEARANCE вдоль зафиксированного yaw_at_trigger. Объект
        и yaw замораживаются в момент активации — нельзя считать «пересекли»
        по текущему сенсорному положению (depth jitter + drone movement)."""
        if (self._climb_obj_x is None or self._climb_obj_y is None
                or self._climb_yaw_at_trigger is None):
            return True
        dx = px - self._climb_obj_x
        dy = py - self._climb_obj_y
        yaw_t = self._climb_yaw_at_trigger
        along = dx * math.cos(yaw_t) + dy * math.sin(yaw_t)
        return along > _GEOM_TAIL_CLEARANCE

    @staticmethod
    def _vertical_clearance_ok(o: dict, pz: float) -> bool:
        """True если drone (pz) **выше** sphere разufdfния obstacle на
        VERTICAL_CLEARANCE_M. Person max_height=2.0м из semantic_rules,
        drone в active climb на 2.5-2.7м → clearance 0.5-0.7м. Veto skip,
        drone может пролетать СВЕРХУ. Без этого drone abort'ил climb при
        person'е под собой в active climb."""
        oz = float(o.get('z', 0.0))
        max_h = float(o.get('max_height', 2.0))
        top = oz + max_h
        return (pz - top) > 0.5   # 0.5м safety clearance

    def _person_ahead(self, px: float, py: float, goal_angle: float,
                       pz: 'float | None' = None) -> bool:
        """True если в семантике есть person в его inflation_radius (сфера
        отчуждения) и в конусе ±_VERT_CONE_HALF от направления на цель.
        Используется как жёсткий запрет вертикального обхода: над людьми мы
        не пролетаем. Раньше использовался trigger_distance=6м — слишком
        широко, climb запрещался когда person ещё далеко. inflation=3м это
        реальная зона запрета (см. semantic_rules.yaml)."""
        for o in self._semantic_obs:
            if o.get('class_id') != 'person':
                continue
            # 3D-sphere: drone выше person max_height на clearance — skip veto.
            if pz is not None and self._vertical_clearance_ok(o, pz):
                continue
            dx = o['x'] - px
            dy = o['y'] - py
            dist = math.hypot(dx, dy)
            radius = o.get('inflation', o['trigger_distance'])
            if dist < 1e-3 or dist > radius:
                continue
            ang = math.atan2(dy, dx)
            diff = (ang - goal_angle + math.pi) % (2.0 * math.pi) - math.pi
            if abs(diff) <= _VERT_CONE_HALF:
                return True
        return False

    def _forbidden_class_ahead(self, px: float, py: float,
                                goal_angle: float,
                                pz: 'float | None' = None) -> 'str | None':
        """Возвращает class_id первого semantic obs с allow_vertical_avoidance=
        false в inflation_radius (сфера отчуждения) и конусе ±_VERT_CONE_HALF
        от goal_angle. Использует inflation, а не trigger_distance — иначе
        emergency abort срабатывал когда person в 6м, прерывая climb когда
        ещё рано спускаться. 3м (inflation для person) — реальная зона.
        v31.3: pz передаётся → 3D-sphere veto (drone выше → skip)."""
        for o in self._semantic_obs:
            if o.get('allow_vertical', False):
                continue
            # 3D-sphere: drone выше obstacle max_height — skip veto, drone
            # может пролетать СВЕРХУ. Применяется только в active climb
            # (когда pz передан) — для trigger climb сохраняем 2D-only (drone
            # на cruise_z, не должен trigger climb рядом с person'ом).
            if pz is not None and self._vertical_clearance_ok(o, pz):
                continue
            dx = o['x'] - px
            dy = o['y'] - py
            dist = math.hypot(dx, dy)
            radius = o.get('inflation', o['trigger_distance'])
            if dist < 1e-3 or dist > radius:
                continue
            ang = math.atan2(dy, dx)
            diff = (ang - goal_angle + math.pi) % (2.0 * math.pi) - math.pi
            if abs(diff) <= _VERT_CONE_HALF:
                return o.get('class_id', '?')
        return None

    def _is_high_obstacle_at(self, wx: float, wy: float) -> bool:
        """True если world point (wx, wy) попадает в cell high-obstacle bitmap
        (cloud z>=2.5м, реальные стены/потолок). Используется как trigger-gate
        для climb: depth с partial view может видеть wall как h=1.5-1.7 (внизу
        стены) → false climb-trigger. Persistent grid от RTAB-Map знает что
        там wall (z>=2.5 точки на потолке/наверху стены)."""
        if self._high_obstacles_bitmap is None or self._map_info is None:
            return False
        info = self._map_info
        if info.resolution <= 0:
            return False
        col = int(math.floor((wx - info.origin.position.x) / info.resolution))
        row = int(math.floor((wy - info.origin.position.y) / info.resolution))
        H, W = self._high_obstacles_bitmap.shape
        if 0 <= row < H and 0 <= col < W:
            return bool(self._high_obstacles_bitmap[row, col])
        return False

    def _nearest_person(self, px: float, py: float
                         ) -> 'tuple[float, float, float] | None':
        """Возвращает (x, y, distance) ближайшего person в _semantic_obs.
        None если person нет. Используется для hard safety retreat в cruise
        (NONE phase) — drone активно отступает от person'a если distance
        < person_hard_stop_dist (компенсирует inertia drone'а)."""
        nearest = None
        nearest_d = float('inf')
        for o in self._semantic_obs:
            if o.get('class_id') != 'person':
                continue
            d = math.hypot(o['x'] - px, o['y'] - py)
            if d < nearest_d:
                nearest_d = d
                nearest = (o['x'], o['y'], d)
        return nearest

    # ── Семантические правила и визуализация ──────────────────────────────────

    def _load_semantic_rules(self) -> dict:
        """Прочитать config/semantic_rules.yaml. Если путь явно задан — берём его,
        иначе ищем в share/uav_nav/config. Падать не имеем права — отдаём fallback."""
        path = str(self.get_parameter('semantic_rules_path').value or '').strip()
        if not path:
            try:
                pkg = get_package_share_directory('uav_nav')
                path = os.path.join(pkg, 'config', 'semantic_rules.yaml')
            except Exception:
                self.get_logger().warn(
                    'semantic_rules: пакет uav_nav share-dir не найден, использую дефолты'
                )
                return dict(_FALLBACK_RULES)
        if not os.path.isfile(path):
            self.get_logger().warn(
                f'semantic_rules: {path} не найден — использую дефолты'
            )
            return dict(_FALLBACK_RULES)
        try:
            with open(path, 'r', encoding='utf-8') as f:
                data = yaml.safe_load(f) or {}
            rules = data.get('semantic_rules', {})
            if not isinstance(rules, dict) or not rules:
                raise ValueError('semantic_rules пустой или не словарь')
            self.get_logger().info(
                f'semantic_rules: загружено {len(rules)} правил из {path}'
            )
            return rules
        except Exception as e:
            self.get_logger().error(
                f'semantic_rules: ошибка чтения {path} ({e}) — использую дефолты'
            )
            return dict(_FALLBACK_RULES)

    def _publish_markers(self, frame_id: str, stamp) -> None:
        """MarkerArray для RViz: сферы с прозрачностью 0.3, цвет по классу."""
        ma = MarkerArray()
        # Очищающий маркер — RViz удалит все предыдущие в нашем namespace, чтобы
        # маркеры не "залипали" когда детекции пропали из кадра.
        clear = Marker()
        clear.header.frame_id = frame_id
        clear.header.stamp    = stamp
        clear.ns              = 'semantic'
        clear.action          = Marker.DELETEALL
        ma.markers.append(clear)

        for i, o in enumerate(self._semantic_obs):
            m = Marker()
            m.header.frame_id = frame_id
            m.header.stamp    = stamp
            m.ns              = 'semantic'
            m.id              = i
            m.type            = Marker.SPHERE
            m.action          = Marker.ADD
            m.pose.position.x = o['x']
            m.pose.position.y = o['y']
            m.pose.position.z = o['z']
            m.pose.orientation.w = 1.0
            # Диаметр = 2 * inflation_radius
            d = 2.0 * o['inflation']
            m.scale.x = d
            m.scale.y = d
            m.scale.z = d
            r, g, b = _CLASS_COLORS.get(o['class_id'], _DEFAULT_COLOR)
            m.color = ColorRGBA(r=float(r), g=float(g), b=float(b), a=0.3)
            # 0.5с — детекции идут ~10Hz; если поток прервётся, маркеры исчезнут.
            m.lifetime.sec     = 0
            m.lifetime.nanosec = 500_000_000
            ma.markers.append(m)

            # Зелёная стрелка вверх над сферой — индикатор "можно пролететь сверху".
            # ID со смещением 1000, чтобы не пересекаться со сферами.
            if o.get('allow_vertical', False):
                arrow_top = float(o['max_height']) + _VERT_SAFETY_MARGIN
                a = Marker()
                a.header.frame_id = frame_id
                a.header.stamp    = stamp
                a.ns              = 'semantic'
                a.id              = i + 1000
                a.type            = Marker.ARROW
                a.action          = Marker.ADD
                # Points-based ARROW: start = объект, end = на высоте target.
                # Z объекта (o['z']) — это высота детекции (центр bbox); используем
                # как нижнюю точку, верхняя на arrow_top в map-frame.
                a.points = [
                    Point(x=o['x'], y=o['y'], z=o['z']),
                    Point(x=o['x'], y=o['y'], z=arrow_top),
                ]
                a.scale.x = 0.1   # диаметр стержня
                a.scale.y = 0.25  # диаметр головки
                a.scale.z = 0.3   # длина головки
                a.color   = ColorRGBA(r=0.0, g=1.0, b=0.0, a=0.6)
                a.lifetime.sec     = 0
                a.lifetime.nanosec = 500_000_000
                ma.markers.append(a)

        self._pub_markers.publish(ma)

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
        sp.position     = [float('nan'), float('nan'), float('nan')]
        sp.velocity     = [float(v_north), float(v_east), float(v_down)]
        # acceleration и yawspeed: NaN явно, иначе ROS2 msg defaults = 0.0,
        # PX4 интерпретирует как "держи zero accel/yawrate" → игнорирует
        # velocity и yaw setpoints. Лог 2026-05-23 22:30 [ROTATE-DIAG]: drone
        # летал «крабом» (pub_yaw=-150°, real_yaw=-21°, Δ=129°), nose drift'ил
        # независимо от наших команд. Это и есть «дрон крутится во время climb».
        sp.acceleration = [float('nan'), float('nan'), float('nan')]
        sp.yawspeed     = float('nan')
        # ENU yaw (atan2 от East, CCW) → NED yaw (от North, CW): yaw_ned = π/2 − yaw_enu
        sp.yaw          = float(math.pi / 2.0 - yaw_enu)
        sp.timestamp    = int(Clock().now().nanoseconds / 1000)
        self._pub_setpoint.publish(sp)

    # ── Главный цикл ──────────────────────────────────────────────────────────

    def _control_loop(self) -> None:
        # Gate: публикуем setpoints на /fmu/in/trajectory_setpoint ТОЛЬКО когда
        # mission_flight в состоянии MISSION. В других состояниях он сам
        # управляет PX4 (position-mode), и наш velocity-setpoint вызывал race.
        if self._mission_state != 'MISSION':
            return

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
        dz_to_goal = tz - pz   # ENU: положительный = надо лезть вверх

        # ── Зоны вокруг цели ──────────────────────────────────────────────────
        # goal_radius   — снаружи: cruise speed + VFH (избегание препятствий)
        # precise_radius — внутри: точное наведение без VFH (мы уже у цели,
        #                  препятствий быть не должно — global_planner довёл сюда)
        # внутри precise_radius И |dz| < z_tolerance — target_reached, full stop.
        #
        # Зачем 2 уровня: при goal_radius=1.2 и waypoint_publisher.wait_tolerance=1.0,
        # старт-в-радиусе (drone at 6.09, goal at 5.0 → 1.09м) приводил к
        # моментальному target_reached, дрон стоял в 1.09м от цели,
        # waypoint_publisher не считал достигнутым → таймаут (2026-05-10).
        # Теперь дрон в этом случае плавно доезжает до precise_radius (~0.5м).
        goal_radius    = float(self.get_parameter('goal_radius').value)
        precise_radius = max(0.3, goal_radius * 0.4)
        z_tolerance    = max(0.3, goal_radius / 2.0)

        # CLIMBING/DESCENDING bypass: precise-goal и goal_radius ветки ниже
        # **return**'ят setpoint к waypoint.z=cruise=1.5 → drone в active climb
        # на 2.5м получал v_up=-1.0м/с (вниз) → проваливался прямо на car
        # (лог 2026-05-23 23:42 t=879.43→881.64: pz=2.28→1.64 при v=(0,0) и
        # phase=CLIMBING). Climb-логика управляет drone полностью, waypoint
        # passes продолжают только если drone в NONE.
        if (self._climb_phase != ClimbPhase.NONE
                and dist_2d < goal_radius):
            # пропускаем precise_radius/goal_radius блоки, идём в полный
            # control_loop с CLIMBING/DESCENDING управлением.
            pass
        elif dist_2d < precise_radius and abs(dz_to_goal) < z_tolerance:
            # Полностью достигли цели (XY и Z) — full stop
            if not self._target_acked:
                self._target_acked = True
                self._pub_reached.publish(Bool(data=True))
                self.get_logger().info(
                    f'Цель достигнута (dist2d={dist_2d:.2f}м, dz={dz_to_goal:.2f}м)'
                )
            self._pub_velocity(0.0, 0.0, 0.0, yaw)
            return

        if dist_2d < goal_radius and self._climb_phase == ClimbPhase.NONE:
            # Точное наведение в финальную точку: летим прямо к цели, скорость
            # пропорциональна оставшейся дистанции (плавная остановка).
            # VFH здесь не используем — близко к waypoint препятствий быть не
            # должно, иначе global_planner провёл бы путь иначе.
            # Bypass в CLIMBING/DESCENDING (см. фикс выше): climb-логика должна
            # завершить climb-цикл прежде чем спускаться к waypoint.z=cruise.
            avoid_speed = float(self.get_parameter('avoid_speed').value)
            target_speed = max(0.2, min(avoid_speed, dist_2d * 1.5))
            if dist_2d > 1e-3:
                v_east  = target_speed * (tx - px) / dist_2d
                v_north = target_speed * (ty - py) / dist_2d
            else:
                v_east  = 0.0
                v_north = 0.0
            v_up        = max(-1.0, min(1.0, dz_to_goal))
            yaw_to_goal = math.atan2(ty - py, tx - px)
            self._pub_velocity(v_north, v_east, -v_up, yaw_to_goal)
            self._yaw_history.clear()   # выходим из VFH-режима — сброс сглаживания
            return

        # ── Подготовка depth-профиля ──────────────────────────────────────────
        depth_profile = self._depth_profile
        depth_angles_arr = None
        if depth_profile is not None:
            depth_angles_arr = self._depth_angles(len(depth_profile), yaw)

        # ── VFH с семантическим per-class inflation ──────────────────────────
        sem_xyz  = [(o['x'], o['y'], o['z']) for o in self._semantic_obs]
        sem_infl = [o['inflation']            for o in self._semantic_obs]

        # DIAG: показываем что реально передаётся в VFH (5Hz, только если есть семантика)
        if sem_xyz and self._diag_counter % 5 == 0:
            dists = [math.hypot(o['x'] - px, o['y'] - py) for o in self._semantic_obs]
            descr = ', '.join(
                f"{o['class_id']}@{d:.1f}m(infl={i:.1f})"
                for o, d, i in zip(self._semantic_obs, dists, sem_infl)
            )
            self.get_logger().info(f'VFH_IN: drone=({px:.1f},{py:.1f}) sem=[{descr}]')

        cfg = VFHConfig(influence_r=5.0, threshold=1.0)
        yaw_cmd, blocked = vfh_2d(
            (px, py, pz),
            (tx, ty, tz),
            [],                                                      # геом. точки не используем — только depth
            cfg,
            depth_profile       = depth_profile,
            depth_angles        = depth_angles_arr,
            safe_dist           = float(self.get_parameter('safe_dist').value),
            semantic_obstacles  = sem_xyz if sem_xyz else None,
            semantic_inflation  = float(self.get_parameter('person_inflation').value),
            semantic_inflations = sem_infl if sem_infl else None,
        )

        if blocked:
            # Вместо hover в локальном минимуме — пытаемся выйти подъёмом.
            # depth-камера через 1-2с на новой высоте увидит свободные секторы
            # (низкие объекты уйдут из ROI, небо даст inf). 0.6 м/с — мягкий
            # темп, ~1м за 1.6с, не пугает PX4 EKF.
            if not self._blocked_prev:
                self.get_logger().warn(
                    f'VFH: все секторы заняты → escape вверх (+0.6 м/с)'
                )
                self._blocked_prev = True
            self._pub_velocity(0.0, 0.0, -0.6, yaw)   # NED v_d = -v_up
            self._yaw_history.clear()
            return
        if self._blocked_prev:
            self.get_logger().info('VFH: секторы свободны → продолжаю миссию')
            self._blocked_prev = False

        # ── Сглаживание yaw_cmd ───────────────────────────────────────────────
        # VFH каждый тик может выбирать соседний 5°-сектор → дрожь yaw.
        # Среднее последних N значений через atan2(Σsin, Σcos) — корректно
        # работает с обёрткой [-π,π]. Задержка реакции ≈ N×0.1с.
        # Gate: в CLIMBING/DESCENDING raw VFH-pick НЕ пушим, иначе он разбавляет
        # синхронизацию pub_yaw (которая делается в CLIMBING/DESCENDING-блоках
        # ниже). С gate history накапливает только pub_yaw → через 3 тика
        # yaw_smoothed == pub_yaw точно, при выходе в NONE размаз 1/3, 2/3, full.
        # yaw_cmd оставляем для debug-лога (видно что VFH "хочет").
        if self._climb_phase == ClimbPhase.NONE:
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
        base_speed = (float(self.get_parameter('avoid_speed').value) if near_obstacle
                      else float(self.get_parameter('cruise_speed').value))

        # Семантическое замедление: ищем ближайшее препятствие со speed_factor < 1.0
        # внутри его собственного trigger_distance. Линейная интерполяция от
        # speed_factor (вплотную) до 1.0 (на trigger_distance) — без рывков.
        slow_mult         = 1.0
        slow_class:  str | None  = None
        slow_dist:   float       = float('inf')
        for o in self._semantic_obs:
            sf = o['speed_factor']
            if sf >= 1.0:
                continue
            trig = o['trigger_distance']
            if trig <= 1e-3:
                continue
            d = math.hypot(o['x'] - px, o['y'] - py)
            if d > trig:
                continue
            t  = max(0.0, min(1.0, d / trig))
            mult = sf + (1.0 - sf) * t
            if d < slow_dist:
                slow_dist  = d
                slow_class = o['class_id']
                slow_mult  = mult
        speed = base_speed * slow_mult

        if slow_class != self._last_slow_class:
            if slow_class is None:
                self.get_logger().info(
                    f'SEMANTIC: ушли от {self._last_slow_class} → cruise restored'
                )
            else:
                self.get_logger().info(
                    f'SEMANTIC: ближайший {slow_class} на {slow_dist:.1f}м → '
                    f'speed_mult={slow_mult:.2f} (base→{speed:.2f}м/с)'
                )
            self._last_slow_class = slow_class

        # DIAG: при наличии семантики каждые 0.5с (5 тиков) показываем что выбрано.
        # Особенно важно если slow_class=None при наличии obs — значит вне trigger_distance.
        if self._semantic_obs and self._diag_counter % 5 == 0:
            min_d = min(math.hypot(o['x'] - px, o['y'] - py) for o in self._semantic_obs)
            self.get_logger().info(
                f'SLOW: nearest_d={min_d:.1f}m, slow_class={slow_class}, '
                f'mult={slow_mult:.2f}, base={base_speed:.2f}, final_speed={speed:.2f}'
            )

        # ENU → NED: v_north = speed*sin(yaw_enu), v_east = speed*cos(yaw_enu)
        v_east  = speed * math.cos(yaw_smoothed)
        v_north = speed * math.sin(yaw_smoothed)

        # ── Семантический слой (только person): запрет vertical и slow ──────
        # YOLO больше НЕ используется для climb-триггера: vertical обход
        # полностью отдан геометрии (depth по SLAM). YOLO остаётся только
        # для person — _person_ahead/_forbidden_class_ahead/speed_factor.
        goal_angle  = math.atan2(ty - py, tx - px)
        person_veto = self._person_ahead(px, py, goal_angle)

        # ── Геометрический слой: оценка препятствия в depth-секторе ─────────
        # VFH выбрал направление yaw_smoothed; в полосе ±15° сканируем полный
        # depth-кадр (включая нижнюю половину, которую VFH ROI не видит) и
        # оцениваем obstacle_distance / obstacle_height_world. Триггерим climb
        # ТОЛЬКО если объект лежит на маршруте миссии (_obstacle_on_path) —
        # фильтр отсекает стены вдоль курса и боковые объекты, не мешающие
        # цели. person_veto отключает геометрию полностью.
        geom_climb_z:    float | None = None
        geom_obs_dist:   float | None = None
        geom_obs_height: float | None = None
        geom_obs_x:      float | None = None
        geom_obs_y:      float | None = None
        on_path:         bool         = False
        if not person_veto and depth_angles_arr is not None:
            # В активном geom climb depth-сектор берётся по ФИКСИРОВАННОМУ
            # pub_yaw (направление полёта), не по VFH yaw_smoothed. Иначе при
            # близкой машине VFH дёргает yaw_smoothed на ±70°, depth ищет
            # препятствие вбок и не видит следующую машину впереди → handoff
            # не срабатывает → drone опускается между машинами.
            # v31.4: в NONE phase используем goal_angle (куда drone ХОЧЕТ лететь),
            # а не yaw_smoothed (где VFH сейчас рулит). При близком obstacle VFH
            # дёргает yaw_smoothed ±300° → depth-сектор не aligned с pickup →
            # drone «затупил» 2.5с до случайного aligning (лог 2026-05-25 00:14
            # t=170-172: 25 ticks of VFH-dithering before climb-trigger).
            if self._climb_phase == ClimbPhase.CLIMBING and self._climb_pub_yaw is not None:
                lookup_yaw = self._climb_pub_yaw
            else:
                lookup_yaw = goal_angle
            est = self._estimate_sector_obstacle(lookup_yaw, pz, depth_angles_arr)
            if est is not None:
                geom_obs_dist, geom_obs_height = est
                geom_obs_x = px + geom_obs_dist * math.cos(lookup_yaw)
                geom_obs_y = py + geom_obs_dist * math.sin(lookup_yaw)
                on_path = self._obstacle_on_path(px, py, geom_obs_x, geom_obs_y)
                # Class-veto: проверяем 2 условия (любое срабатывает — skip climb):
                #   1. Forbidden class впереди в конусе ±30° от goal_angle в пределах
                #      inflation_radius (для person 3м). Использует то же правило
                #      что per-tick emergency abort — drone не должен лететь над
                #      person даже на climb-высоте (пользователь: «зона отчуждения»).
                #   2. Forbidden class рядом с геом-точкой (XY) в радиусе
                #      _GEOM_CLASS_VETO_RADIUS=3.0м. Прикрывает боковых person
                #      вне конуса (drone сместился вбок при обходе).
                forbidden_ahead_cls = self._forbidden_class_ahead(px, py, goal_angle)
                class_veto = forbidden_ahead_cls is not None
                veto_class = forbidden_ahead_cls or ''
                if not class_veto:
                    for o in self._semantic_obs:
                        if o.get('allow_vertical', False):
                            continue
                        if math.hypot(o['x'] - geom_obs_x,
                                      o['y'] - geom_obs_y) <= _GEOM_CLASS_VETO_RADIUS:
                            class_veto = True
                            veto_class = o.get('class_id', '?')
                            break
                if class_veto and self._diag_counter % 40 == 0:
                    self.get_logger().info(
                        f'GEOM class-veto: {veto_class} впереди/рядом с геом-точкой '
                        f'({geom_obs_x:.1f},{geom_obs_y:.1f}) '
                        f'— skip climb, горизонтальный VFH'
                    )
                max_h   = float(self.get_parameter('geom_max_climb_height').value)
                trig_d  = float(self.get_parameter('geom_climb_trigger_d').value)
                margin  = float(self.get_parameter('geom_safety_margin').value)
                far_d   = _GEOM_CLEAR_FACTOR * safe
                # required_z — высота для чистого прохода над верхом.
                # Триггерим только если obs на пути, близко (< trig_d), не далеко
                # (≤ 3*safe), и pz ещё не покрывает required_z.
                # Высотный гейт: только h < BORDERLINE_FACTOR*max_h (низкое,
                # climb уверенно перелетит). Пограничные (BORDERLINE..max) и
                # высокие (≥ max) НЕ триггерим — горизонтальный VFH-обход.
                required_z = geom_obs_height + margin
                borderline_z = _GEOM_BORDERLINE_FACTOR * max_h
                # Low-obstacle gate: если top препятствия ниже cruise altitude
                # (tz waypoint), drone уже физически выше → climb не нужен.
                # Без этого триггерились фантомные climb на старте, на хвостах
                # машин (h=1.0-1.3м при flight_alt=1.5м), которые drone и так
                # перелетает. Цена: для миссий с tz=0.5 (низкий полёт) climb
                # будет триггериться больше — но это редкий сценарий.
                low_obstacle = geom_obs_height < tz
                if low_obstacle and self._diag_counter % 20 == 0 and on_path:
                    self.get_logger().info(
                        f'GEOM low-obs: h={geom_obs_height:.2f}м < tz={tz:.2f}м '
                        f'— skip climb (drone уже выше)'
                    )
                # Cooldown после EMERGENCY abort: блокируем активацию climb
                # 1.5с чтобы drone успел спуститься (см. _ABORT_CLIMB_COOLDOWN).
                # Handoff (когда phase=CLIMBING) не затрагивается — этот
                # бранч с phase != CLIMBING, т.е. свежий trigger.
                in_abort_cooldown = (self._climb_phase != ClimbPhase.CLIMBING
                                     and time.monotonic() < self._abort_cooldown_until)
                if in_abort_cooldown and self._diag_counter % 20 == 0 and on_path:
                    remaining = self._abort_cooldown_until - time.monotonic()
                    self.get_logger().info(
                        f'GEOM abort-cooldown: {remaining:.1f}с до next climb'
                    )
                # Wall-gate: persistent high-obstacle bitmap (cloud z>=2.5м)
                # знает где реально стены/потолок. Если obj_xy попадает туда —
                # depth видит partial wall (h=1.5-1.7 нижняя часть), trigger
                # был бы false: drone не должен пытаться перелетать стену.
                # Также проверяем точку 0.5м вперёд по pub_yaw/yaw_smoothed
                # чтобы поймать edge wall (drone близко к front face).
                is_wall = False
                if geom_obs_x is not None and geom_obs_y is not None:
                    if self._is_high_obstacle_at(geom_obs_x, geom_obs_y):
                        is_wall = True
                if is_wall and self._diag_counter % 20 == 0:
                    self.get_logger().info(
                        f'GEOM wall-gate: obj=({geom_obs_x:.1f},{geom_obs_y:.1f}) '
                        f'в high-bitmap (z>=2.5м) — skip climb (реальная стена)'
                    )
                if (not class_veto
                        and not low_obstacle
                        and not in_abort_cooldown
                        and not is_wall
                        and on_path
                        and geom_obs_dist < trig_d
                        and geom_obs_dist <= far_d
                        and required_z > pz + _GEOM_MIN_CLIMB_DELTA):
                    if geom_obs_height < borderline_z:
                        geom_climb_z = required_z
                        # Z-cap: если предыдущий climb был EMERGENCY-aborted,
                        # не лезем выше aborted_climb_z. Страховка если cooldown
                        # обойдён или окно истекло раньше чем drone опустился.
                        if self._aborted_climb_z is not None:
                            geom_climb_z = min(geom_climb_z, self._aborted_climb_z)
                    elif geom_obs_height < max_h and self._diag_counter % 20 == 0:
                        # Пограничная высота — climb упрётся в лимит и начнёт
                        # петлять. Логируем причину один раз в ~2с.
                        self.get_logger().info(
                            f'GEOM borderline: h={geom_obs_height:.2f}м ≥ '
                            f'{_GEOM_BORDERLINE_FACTOR:.1f}*max ({borderline_z:.2f}м) '
                            f'— skip climb, горизонтальный VFH'
                        )

        if (geom_obs_dist is not None) and (self._diag_counter % 5 == 0):
            # h_corrected — расчёт ЕСЛИ применить pitch-компенсацию:
            #   h_real ≈ geom_obs_height - dist × sin(pitch)
            # При pitch<0 (нос вниз, forward flight): уменьшает завышенную h.
            # При pitch=0: h_corrected = geom_obs_height (без изменений).
            # Это диагностика — реально в _estimate_sector_obstacle pitch=0
            # предполагается (см. L661). Корреляция h vs pitch покажет
            # систематическую ошибку.
            pitch_str = (f'{math.degrees(self._px4_pitch):.1f}'
                         if self._px4_pitch is not None else 'N/A')
            if self._px4_pitch is not None:
                h_corrected = geom_obs_height - geom_obs_dist * math.sin(self._px4_pitch)
                hc_str = f'{h_corrected:.2f}'
            else:
                hc_str = 'N/A'
            self.get_logger().info(
                f'GEOM HEIGHT: sector={math.degrees(yaw_smoothed):.0f}°, '
                f'obstacle_height={geom_obs_height:.2f}m, dist={geom_obs_dist:.2f}m, '
                f'on_path={on_path}, person_veto={person_veto}, climb_z={geom_climb_z}, '
                f'pitch={pitch_str}°, h_corrected={hc_str}m'
            )

        if self._climb_phase == ClimbPhase.CLIMBING:
            # PER-TICK SAFETY (a): класс с allow_vertical=false появился в кадре
            # впереди (person сбоку, default-класс, неклассифицированный объект)
            # → немедленный abort climb. Без этой проверки fallback-таймаут
            # держит дрон на высоте 5с, и он пролетает над человеком.
            # Конус относительно pub_yaw (направление реального движения), а
            # НЕ goal_angle. Иначе после waypoint switch goal_angle уходит в
            # сторону (лог 2026-05-23 20:52: goal=-171°, pub_yaw=2°, person
            # прямо по курсу в pub_cone но НЕ в goal_cone → abort не срабатывал).
            check_yaw = (self._climb_pub_yaw
                         if self._climb_pub_yaw is not None else goal_angle)
            forbidden = self._forbidden_class_ahead(px, py, check_yaw, pz=pz)
            # PER-TICK SAFETY (b): depth видит препятствие выше borderline на
            # пути полёта (стена/высокий объект). При triggering это отсекалось
            # borderline-gate, но в активном climb depth с приближением к стене
            # начинает давать ИСТИННУЮ высоту (h>>borderline). Если в этом тике
            # h>=0.8*max_climb_height — abort climb срочно, не пытаемся
            # перелететь стену. Без проверки drone врезался бы в неё.
            max_climb_h = float(self.get_parameter('geom_max_climb_height').value)
            # Гистерезис: trigger gate=1.8 (см. _GEOM_BORDERLINE_FACTOR), abort=2.2.
            # Шумовая зона depth 1.8-2.2м на машинах h=1.8м больше не дёргает state.
            wall_borderline = _GEOM_ABORT_BORDERLINE_FACTOR * max_climb_h
            wall_ahead = (geom_obs_height is not None
                          and geom_obs_height >= wall_borderline)
            # При EMERGENCY abort anchor сбрасываем на goal_angle: stale climb anchor
            # (= LOS поверх препятствия в момент trigger) разворачивал дрон «через
            # машину» при descent, выглядело как поворот в обратную сторону движения.
            if forbidden is not None:
                self.get_logger().warn(
                    f'EMERGENCY climb abort: {forbidden} впереди — '
                    f'прекращаю climb, спуск к {tz:.1f}м'
                )
                self._aborted_climb_z = self._climb_z
                self._transition_to_descending(f'emergency_abort_{forbidden}')
                self._descent_anchor_yaw = goal_angle
                self._abort_cooldown_until = time.monotonic() + _ABORT_CLIMB_COOLDOWN
            elif wall_ahead:
                self.get_logger().warn(
                    f'EMERGENCY climb abort: впереди h={geom_obs_height:.2f}м '
                    f'≥ {wall_borderline:.2f}м (стена/высокое) — спуск к {tz:.1f}м '
                    f'[ctx: pz={pz:.2f} climb_z={self._climb_z} '
                    f'dist={geom_obs_dist:.2f} obj=({geom_obs_x:.1f},{geom_obs_y:.1f}) '
                    f'pitch={(math.degrees(self._px4_pitch) if self._px4_pitch is not None else 0.0):.1f}°]'
                )
                self._aborted_climb_z = self._climb_z
                self._transition_to_descending('emergency_abort_wall')
                self._descent_anchor_yaw = goal_angle
                self._abort_cooldown_until = time.monotonic() + _ABORT_CLIMB_COOLDOWN
            # Активный geometric climb — позиция препятствия и yaw ЗАМОРОЖЕНЫ.
            # Новые геом-триггеры только подтверждают, что climb ещё актуален
            # (no_candidate_ticks=0); НЕ обновляют obj_xy/yaw — иначе at момент
            # «дрон над капотом» точка препятствия скользит вперёд, release не
            # срабатывает, climb уходит в петлю спуск↔подъём.
            elif geom_climb_z is not None:
                self._no_candidate_ticks = 0
            else:
                self._no_candidate_ticks += 1

            if self._climb_phase == ClimbPhase.CLIMBING and self._climb_should_release(px, py):
                # Перед спуском проверяем, нет ли следующего низкого препятствия
                # на пути. Если есть — handoff: переключаем активный obj_xy/yaw
                # на новое, climb не прерываем. Иначе плотная цепочка машин даёт
                # пилу подъём↔спуск↔подъём. Плавность снижения после release
                # обеспечивается отдельно через _MAX_DESCEND_RATE clamp v_up.
                if geom_climb_z is not None:
                    # Pre-compute новый pub_yaw для yaw-gate проверки.
                    new_target_pz = max(geom_climb_z, self._climb_z or 0.0, pz)
                    los = self._los_climb_target(px, py, new_target_pz,
                                                 depth_angles_arr, _LOS_MARGIN_IN_CLIMB)
                    new_yaw: float | None = None
                    if los is not None:
                        new_yaw = los[0]
                    else:
                        la_freeze = self._lookahead_target(px, py)
                        if la_freeze is not None:
                            new_yaw = math.atan2(la_freeze[1] - py, la_freeze[0] - px)
                    # Backward-gate: если LOS дал yaw противоположный
                    # goal_angle > ±90° (mission_flight switched waypoint назад) —
                    # используем goal_angle вместо разворота.
                    if new_yaw is not None:
                        diff_goal = abs(((new_yaw - goal_angle + math.pi)
                                         % (2.0 * math.pi)) - math.pi)
                        if diff_goal > math.pi / 2:
                            self.get_logger().info(
                                f'3D AVOID (geom): handoff LOS backward '
                                f'(yaw={math.degrees(new_yaw):.0f}°, goal='
                                f'{math.degrees(goal_angle):.0f}°) — fallback на goal_angle'
                            )
                            new_yaw = goal_angle
                    # Yaw-gate: handoff меняет climb_pub резко (>±45°) →
                    # drone «сворачивается вбок» (лог 2026-05-22 23:08: handoff
                    # -127°→177° = 304° разворот). Лучше release этого climb,
                    # пусть descent_hold выведет drone к flight_alt, и при
                    # необходимости новый climb стартует с правильным yaw.
                    yaw_diff = None
                    if new_yaw is not None and self._climb_pub_yaw is not None:
                        yaw_diff = abs(((new_yaw - self._climb_pub_yaw + math.pi)
                                        % (2.0 * math.pi)) - math.pi)
                    if yaw_diff is not None and yaw_diff > _GEOM_HANDOFF_YAW_GATE:
                        self.get_logger().info(
                            f'3D AVOID (geom): handoff пропущен '
                            f'(yaw Δ={math.degrees(yaw_diff):.0f}° > '
                            f'{math.degrees(_GEOM_HANDOFF_YAW_GATE):.0f}°) '
                            f'— release climb, новое препятствие обработает '
                            f'следующая активация'
                        )
                        self._transition_to_descending('handoff_yaw_gate')
                    else:
                        self.get_logger().info(
                            f'3D AVOID (geom): handoff на новое препятствие '
                            f'h={geom_obs_height:.2f}м dist={geom_obs_dist:.2f}м '
                            f'obj=({geom_obs_x:.1f},{geom_obs_y:.1f}) — climb продолжается'
                        )
                        self._climb_obj_x          = geom_obs_x
                        self._climb_obj_y          = geom_obs_y
                        if geom_climb_z > (self._climb_z or 0.0):
                            self._climb_z = geom_climb_z
                        if new_yaw is not None:
                            self._climb_pub_yaw = new_yaw
                        # release-check yaw синхронизируется с pub_yaw —
                        # along-проекция считается вдоль курса полёта.
                        self._climb_yaw_at_trigger = (self._climb_pub_yaw
                                                      if self._climb_pub_yaw is not None
                                                      else yaw_smoothed)
                elif self._no_candidate_ticks >= _GEOM_RELEASE_CLEAR_TICKS:
                    # Grid-gate: release только если 2D occupancy bitmap (persistent
                    # от /rtabmap/cloud_obstacles) показывает свободно вперёд на 1.5м.
                    # depth FOV на 2.5м altitude не покрывает car-top → ложный
                    # depth-clear → release mid-pickup → drone «плюхается на капот».
                    # Bitmap независим от YOLO и текущего depth-кадра, накопительный.
                    use_yaw = (self._climb_pub_yaw
                               if self._climb_pub_yaw is not None else yaw_smoothed)
                    grid_occ, cell_under = self._grid_occupied_ahead(px, py, use_yaw)
                    if not grid_occ:
                        self.get_logger().info(
                            f'3D AVOID (geom): обогнал препятствие на '
                            f'{_GEOM_TAIL_CLEARANCE:.1f}м + {_GEOM_RELEASE_CLEAR_TICKS}т '
                            f'свободно → возврат к высоте {tz:.1f}м '
                            f'[grid: under={cell_under} ahead=free]'
                        )
                        self._transition_to_descending('release_normal')
                    elif self._diag_counter % 10 == 0:
                        self.get_logger().info(
                            f'3D AVOID (geom): release pending — grid-gate '
                            f'(occupancy впереди на 1.5м: under={cell_under} '
                            f'ahead=occupied) держит climb'
                        )
                # else: along-проекция ≥ tail_clearance, но depth ещё видит
                # препятствие на пути (длинная машина, drone над её серединой).
                # Держим climb, ждём пока depth очистится.
            elif self._no_candidate_ticks >= _VERT_HOLD_TICKS:
                self.get_logger().info(
                    f'3D AVOID (geom): fallback-timeout {_VERT_HOLD_TICKS}т без '
                    f'подтверждения и без release, отпускаю climb'
                )
                self._transition_to_descending('fallback_timeout')

        elif geom_climb_z is not None:
            # Свежая активация geometric climb.
            self.get_logger().info(
                f'3D AVOID (geom): h={geom_obs_height:.2f}м dist={geom_obs_dist:.2f}м '
                f'obj=({geom_obs_x:.1f},{geom_obs_y:.1f}) → '
                f'подъём с {pz:.1f}м до {geom_climb_z:.2f}м'
            )
            self._climb_phase           = ClimbPhase.CLIMBING
            self._climb_source          = 'geometric'
            self._climb_class           = 'geom'
            self._climb_obj_x           = geom_obs_x
            self._climb_obj_y           = geom_obs_y
            self._climb_z               = geom_climb_z
            # Runtime LOS: пробуем найти самую дальнюю waypoint-точку,
            # к которой нет препятствий выше нашей climb-высоты. Если LOS
            # ничего не даёт (нет depth, нет waypoints, всё блокировано) —
            # fallback на lookahead 12м, затем goal_angle.
            target_pz = max(geom_climb_z, pz)
            los = self._los_climb_target(px, py, target_pz,
                                         depth_angles_arr, _LOS_MARGIN_IN_CLIMB)
            los_yaw_candidate: float | None = None
            los_dist_for_log = 0.0
            if los is not None:
                los_yaw_candidate, los_dist_for_log = los
            else:
                la_freeze = self._lookahead_target(px, py)
                if la_freeze is not None:
                    los_yaw_candidate = math.atan2(
                        la_freeze[1] - py, la_freeze[0] - px
                    )
            # Backward-gate: LOS/lookahead не должны давать yaw противоположный
            # текущему движению. mission_flight в момент переключения waypoint
            # может выдавать current_target позади drone (dist_to_goal=1.5м,
            # yaw=-177°), LOS подхватит этот yaw → drone разворачивается, видит
            # уже пройденное препятствие, делает EMERGENCY abort (лог 2026-05-22
            # 23:20: release t=161.77 → retrigger 0.2с yaw=-177° → 180° разворот
            # → abort t=162.27). Если LOS yaw отличается от goal_angle/yaw_smoothed
            # > ±90°, используем goal_angle (направление к next waypoint).
            ref_yaw = yaw_smoothed if yaw_smoothed is not None else goal_angle
            if los_yaw_candidate is not None:
                diff_ref = abs(((los_yaw_candidate - ref_yaw + math.pi)
                                % (2.0 * math.pi)) - math.pi)
                if diff_ref > math.pi / 2:
                    self.get_logger().info(
                        f'  LOS backward-gate: yaw={math.degrees(los_yaw_candidate):.0f}° '
                        f'отличается от движения {math.degrees(ref_yaw):.0f}° на '
                        f'{math.degrees(diff_ref):.0f}° — fallback на goal_angle'
                    )
                    los_yaw_candidate = goal_angle
            if los_yaw_candidate is not None:
                self._climb_pub_yaw = los_yaw_candidate
                if los is not None:
                    self.get_logger().info(
                        f'  LOS: waypoint в {los_dist_for_log:.1f}м, yaw='
                        f'{math.degrees(self._climb_pub_yaw):.0f}°'
                    )
            else:
                self._climb_pub_yaw = goal_angle
            # release-check yaw синхронизирован с pub_yaw — along-проекция
            # считается вдоль курса полёта, не VFH yaw_smoothed.
            self._climb_yaw_at_trigger  = self._climb_pub_yaw
            # Зафиксировать anchor для facing direction в последующем descent.
            # Берём _climb_pub_yaw (LOS-направление полёта в момент trigger).
            self._descent_anchor_yaw    = self._climb_pub_yaw
            self._no_candidate_ticks    = 0

        # Целевая Z по фазам:
        # CLIMBING — держим climb_z, не опускаемся ниже даже если drone уже выше.
        # DESCENDING — управляемый спуск к tz со скоростью descend_vz (быстрее
        #   чем _MAX_DESCEND_RATE=0.3, чтобы быстро вернуться на cruise_z и
        #   восстановить полный VFH-контроль).
        # NONE (cruise) — обычная z-tracking к tz с плавным clamp.
        if self._climb_phase == ClimbPhase.CLIMBING and self._climb_z is not None:
            target_alt = max(self._climb_z, pz)
            dz = target_alt - pz                   # ≥ 0, никогда не убывает
            v_up    = max(-_MAX_DESCEND_RATE, min(1.0, dz * 1.0))
        elif self._climb_phase == ClimbPhase.DESCENDING:
            descend_vz = float(self.get_parameter('descend_vz').value)
            if pz > tz + 0.05:
                v_up = -descend_vz                  # спуск с заданной скоростью
            else:
                v_up = 0.0
        else:
            dz = tz - pz
            # Снижение ограничено _MAX_DESCEND_RATE — плавный возврат вместо рывка вниз.
            v_up = max(-_MAX_DESCEND_RATE, min(1.0, dz * 1.0))

        # ── DIAG (временно, для тюнинга VFH) ─────────────────────────────────
        # Логируем 2 Hz (каждый 5-й тик 10-Hz цикла). Удалить когда параметры
        # safe_dist/avoid_speed выставлены под сцену.
        self._diag_counter += 1
        if self._diag_counter % 5 == 0:
            if depth_profile is not None and depth_angles_arr is not None and len(depth_profile) > 0:
                min_obs = float(np.nanmin(depth_profile))
                # Угловая разница до каждого столбца с обёрткой [-π,π]
                ang_diff = (depth_angles_arr - goal_angle + math.pi) % (2.0 * math.pi) - math.pi
                target_col = int(np.argmin(np.abs(ang_diff)))
                target_obs = float(depth_profile[target_col])
            else:
                min_obs = float('nan')
                target_obs = float('nan')
            mode_str = 'AVOID' if near_obstacle else 'CRUISE'
            climb_pub_str = (f'{math.degrees(self._climb_pub_yaw):.0f}'
                             if self._climb_pub_yaw is not None else 'None')
            anchor_str = (f'{math.degrees(self._descent_anchor_yaw):.0f}'
                          if self._descent_anchor_yaw is not None else 'None')
            self.get_logger().info(
                f'[VFH] mode={mode_str}, speed={speed:.2f}, '
                f'min_obstacle={min_obs:.2f}m, target_dir_obstacle={target_obs:.2f}m, '
                f'safe_dist={safe:.2f}m, dist_to_goal={dist_2d:.2f}m, blocked={blocked}, '
                f'yaw_sm={math.degrees(yaw_smoothed):.0f}°, climb_pub={climb_pub_str}°, '
                f'anchor={anchor_str}°, phase={self._climb_phase.name}'
            )

        # DESCENDING управление: re-trigger CLIMBING ИЛИ переход в NONE.
        # v28: re-trigger из DESCENDING — если depth снова видит obstacle, drone
        # вместо завершения спуска ВОЗВРАЩАЕТСЯ в CLIMBING с тем же anchor.
        # Решает "недооценку длины" / chain-of-climbs.
        #
        # ВАЖНО: re-trigger gates МЯГЧЕ свежего trigger (geom_climb_z):
        # - НЕ требуем required_z > pz + MIN_DELTA (drone уже высоко, нет смысла
        #   проверять "нужен ли подъём" — нужно НЕ спускаться).
        # - НЕ требуем h > tz (low_obstacle gate отключён): car h=1.4-1.5 при
        #   pz=2.5 → стандартный gate skip → drone опускается → удар. В re-trigger
        #   достаточно h ≥ 1.0м чтобы избежать спуска на car-top.
        # - class_veto проверяем через _forbidden_class_ahead напрямую.
        # - cooldown после EMERGENCY abort всё ещё блокирует.
        #
        # Условия выхода в NONE (если re-trigger не сработал):
        #   1. pz <= tz + descend_done_eps (drone опустился на cruise_z).
        #   2. _descending_ticks >= descend_max_ticks (safety fallback ~6с).
        if self._climb_phase == ClimbPhase.DESCENDING:
            self._descending_ticks += 1
            re_trig_h_min = 1.0
            re_trig_d = float(self.get_parameter('geom_climb_trigger_d').value)
            re_trig_margin = float(self.get_parameter('geom_safety_margin').value)
            # NB: pub_yaw в DESCENDING-фазе устанавливается ниже на anchor,
            # поэтому здесь напрямую проверяем по anchor (pub_yaw ещё не определён).
            forbid_re = (self._forbidden_class_ahead(px, py, self._descent_anchor_yaw, pz=pz)
                         if self._descent_anchor_yaw is not None else 'no-anchor')
            re_trigger_ready = (
                geom_obs_height is not None
                and geom_obs_dist is not None
                and on_path
                and geom_obs_height >= re_trig_h_min
                and geom_obs_dist < re_trig_d
                and forbid_re is None
                and time.monotonic() >= self._abort_cooldown_until
                and self._descent_anchor_yaw is not None
            )
            if re_trigger_ready:
                new_climb_z = max(geom_obs_height + re_trig_margin,
                                  self._climb_z if self._climb_z is not None else pz,
                                  pz)
                if self._aborted_climb_z is not None:
                    new_climb_z = min(new_climb_z, self._aborted_climb_z)
                self.get_logger().info(
                    f'DESCENDING→CLIMBING re-trigger: h={geom_obs_height:.2f}м '
                    f'dist={geom_obs_dist:.2f}м obj=({geom_obs_x:.1f},{geom_obs_y:.1f}) '
                    f'pz={pz:.2f} → climb_z={new_climb_z:.2f}, anchor сохранён'
                )
                self._climb_phase           = ClimbPhase.CLIMBING
                self._climb_z               = new_climb_z
                self._climb_obj_x           = geom_obs_x
                self._climb_obj_y           = geom_obs_y
                self._climb_pub_yaw         = self._descent_anchor_yaw
                self._climb_yaw_at_trigger  = self._climb_pub_yaw
                self._climb_source          = 'geometric'
                self._climb_class           = 'geom'
                self._no_candidate_ticks    = 0
                self._descending_ticks      = 0
                self._descend_reason        = ''
            else:
                descend_done_eps = float(self.get_parameter('descend_done_eps').value)
                max_ticks = int(self.get_parameter('descend_max_ticks').value)
                # DESCENDING-TRACE каждые 5 тиков: pz, depth, есть ли впереди obstacle.
                if self._descending_ticks % 5 == 0:
                    gh = (f'{geom_obs_height:.2f}' if geom_obs_height is not None else 'None')
                    gd = (f'{geom_obs_dist:.2f}' if geom_obs_dist is not None else 'None')
                    self.get_logger().info(
                        f'[DESCEND-TRACE] ticks={self._descending_ticks} pz={pz:.2f} '
                        f'tz={tz:.2f} reason={self._descend_reason} '
                        f'depth_h={gh} depth_d={gd} re_trig_ready={re_trigger_ready}'
                    )
                if pz <= tz + descend_done_eps:
                    self._finalize_descend('height_reached')
                elif self._descending_ticks >= max_ticks:
                    self._finalize_descend('timeout')

        if self._climb_phase == ClimbPhase.CLIMBING:
            # Геометрический climb: летим горизонтально по ЗАМОРОЖЕННОМУ yaw —
            # направлению на look-ahead (12м) в момент trigger/handoff. Угол —
            # константа весь climb: дрон НЕ крутится при подходе к look-ahead.
            if self._climb_pub_yaw is not None:
                pub_yaw = self._climb_pub_yaw
            else:
                pub_yaw = goal_angle
            # Ограничение горизонтальной скорости (см. climb_horizontal_speed_max):
            # quad наклоняется для forward thrust → vertical thrust падает →
            # drone проваливается во время climb. Cap=1.0м/с оставляет тягу
            # на vertical climb 1.0м/с без оверrun PX4 attitude controller.
            climb_h_max = float(self.get_parameter('climb_horizontal_speed_max').value)
            # Yaw-align gate: если drone ещё не повернулся к pub_yaw (waypoint
            # switch дал 180° разворот), aggressive yaw rotation 150-200°/с
            # тормозит общий thrust на 5-8% → drone проваливается (лог 23:29
            # pz=2.23→1.89 за 1.3с во время 19°/тик rotation). Уменьшаем
            # horizontal velocity пропорционально yaw error: при err>=45° → 0
            # (drone крутится на месте + лезет vertical), при err=0 → max.
            if self._px4_yaw is not None:
                real_yaw_enu = math.pi / 2.0 - self._px4_yaw
                yaw_err = abs(((pub_yaw - real_yaw_enu + math.pi)
                                % (2.0 * math.pi)) - math.pi)
                yaw_align = max(0.0, 1.0 - yaw_err / (math.pi / 4.0))
            else:
                yaw_align = 1.0
            climb_speed = min(speed, climb_h_max) * yaw_align
            pub_v_east  = climb_speed * math.cos(pub_yaw)
            pub_v_north = climb_speed * math.sin(pub_yaw)
            # Синхронизация VFH-фильтра с pub_yaw: без неё _yaw_history накапливает
            # raw VFH sector-picks (расхождение 15-25° от climb_pub видно в логах) →
            # при выходе DESCENDING→NONE первый pub_yaw=yaw_smoothed скачет на это
            # отклонение → видимая петля. deque(maxlen=3) сам выталкивает старое.
            self._yaw_history.append(pub_yaw)
            # CLIMB-TRACE: каждые 5 тиков (2Hz) — показать что drone видит впереди.
            # Помогает понять момент abort wall / drone «плюхается» — corтext данных.
            if self._diag_counter % 5 == 0:
                go_str = (f'({self._climb_obj_x:.1f},{self._climb_obj_y:.1f})'
                          if self._climb_obj_x is not None else 'None')
                gh_str = (f'{geom_obs_height:.2f}' if geom_obs_height is not None else 'None')
                gd_str = (f'{geom_obs_dist:.2f}' if geom_obs_dist is not None else 'None')
                self.get_logger().info(
                    f'[CLIMB-TRACE] pz={pz:.2f} climb_z={self._climb_z:.2f} '
                    f'pub_yaw={math.degrees(pub_yaw):.0f}° v=({pub_v_east:.2f},{pub_v_north:.2f}) '
                    f'obj_trig={go_str} depth_h={gh_str} depth_d={gd_str}'
                )
        elif self._climb_phase == ClimbPhase.DESCENDING:
            # v26: управляемое снижение к cruise_z с frozen yaw=anchor.
            # VFH горизонтально НЕ работает — depth-кадр на высоте 2.7м
            # часто показывает землю/перелетённое препятствие/пустоту, VFH
            # выбирает резкий ±70° сектор → разворот при снижении.
            # Вместо этого drone летит forward по anchor (направление LOS из
            # момента trigger climb) с descend_horizontal_speed.
            # Emergency override активен:
            #   - depth < descend_emergency_dist по pub_yaw → горизонтальный стоп.
            #   - forbidden class впереди (person в conuse) → горизонтальный стоп.
            # Полный VFH восстанавливается только после _finalize_descend
            # (когда drone опустился на cruise_z+eps).
            pub_yaw = (self._descent_anchor_yaw
                       if self._descent_anchor_yaw is not None
                       else goal_angle)
            descend_speed = float(self.get_parameter('descend_horizontal_speed').value)
            pub_v_east  = descend_speed * math.cos(pub_yaw)
            pub_v_north = descend_speed * math.sin(pub_yaw)
            # См. CLIMBING-блок: синхронизация VFH-фильтра с pub_yaw.
            self._yaw_history.append(pub_yaw)
            # Emergency: depth прямо по pub_yaw.
            if depth_profile is not None and depth_angles_arr is not None \
                    and len(depth_profile) > 0:
                ang_diff_dd = (depth_angles_arr - pub_yaw + math.pi) \
                              % (2.0 * math.pi) - math.pi
                tgt_col = int(np.argmin(np.abs(ang_diff_dd)))
                fwd_dist = float(depth_profile[tgt_col])
                emerg_d = float(self.get_parameter('descend_emergency_dist').value)
                if not math.isnan(fwd_dist) and fwd_dist < emerg_d:
                    pub_v_east = 0.0
                    pub_v_north = 0.0
                    if self._diag_counter % 5 == 0:
                        self.get_logger().warn(
                            f'DESCENDING emergency stop: depth={fwd_dist:.2f}м '
                            f'< {emerg_d:.2f}м прямо по pub_yaw'
                        )
            # Emergency: forbidden class в конусе впереди.
            forbid_d = self._forbidden_class_ahead(px, py, pub_yaw, pz=pz)
            if forbid_d is not None:
                pub_v_east = 0.0
                pub_v_north = 0.0
                if self._diag_counter % 5 == 0:
                    self.get_logger().warn(
                        f'DESCENDING emergency stop: {forbid_d} впереди'
                    )
        else:
            # Cruise (drone на flight_altitude, нет climb, нет descent-hold) —
            # обычный VFH с yaw=velocity direction.
            pub_yaw     = yaw_smoothed
            pub_v_east  = v_east
            pub_v_north = v_north

        # ── [PERSON-DIAG] — ТОЛЬКО ЛОГ, без изменения логики ─────────────────
        # Логируем каждый тик, когда любой person есть в радиусе 5м от дрона.
        # Цель: разрешить развилку причины удара в человека.
        # См. инструкцию пользователя 2026-05-23: проверить дыры 1 (конус
        # goal_angle vs pub_yaw) и 4 (YOLO детект отсутствовал).
        persons_nearby = [
            o for o in self._semantic_obs
            if o.get('class_id') == 'person'
            and math.hypot(o['x'] - px, o['y'] - py) <= 5.0
        ]
        if persons_nearby:
            # YOLO статус: persons в _semantic_obs прошли min-hits фильтр.
            # _person_pending: hits<MIN — не считаются "видимыми" пока что.
            pending_nearby = [
                p for p in self._person_pending
                if math.hypot(p['x'] - px, p['y'] - py) <= 5.0
            ]
            # Berry ближайшего person для углов.
            nearest = min(
                persons_nearby,
                key=lambda o: math.hypot(o['x'] - px, o['y'] - py),
            )
            ndx = nearest['x'] - px
            ndy = nearest['y'] - py
            ndist = math.hypot(ndx, ndy)
            nang = math.atan2(ndy, ndx)
            ang_vs_goal = (nang - goal_angle + math.pi) % (2.0 * math.pi) - math.pi
            ang_vs_pub  = (nang - pub_yaw    + math.pi) % (2.0 * math.pi) - math.pi
            in_goal_cone = abs(ang_vs_goal) < _VERT_CONE_HALF
            in_pub_cone  = abs(ang_vs_pub)  < _VERT_CONE_HALF

            # Veto статусы (reчитаем — НЕ меняем основные ветки).
            veto_goal = self._person_ahead(px, py, goal_angle)
            forbid_goal = self._forbidden_class_ahead(px, py, goal_angle)
            forbid_pub  = self._forbidden_class_ahead(px, py, pub_yaw)

            # Emergency override активен сейчас (DESCENDING: depth<eps или forbid).
            emergency_active = False
            if self._climb_phase == ClimbPhase.DESCENDING:
                if forbid_pub is not None:
                    emergency_active = True
                if depth_profile is not None and depth_angles_arr is not None \
                        and len(depth_profile) > 0:
                    ang_d_dd = (depth_angles_arr - pub_yaw + math.pi) \
                               % (2.0 * math.pi) - math.pi
                    tc = int(np.argmin(np.abs(ang_d_dd)))
                    fd = float(depth_profile[tc])
                    edd = float(self.get_parameter('descend_emergency_dist').value)
                    if not math.isnan(fd) and fd < edd:
                        emergency_active = True

            # VFH-сектор к человеку: блокирован ли (только в NONE — в CLIMBING/
            # DESCENDING VFH не управляет, n/a).
            if self._climb_phase == ClimbPhase.NONE:
                vfh_sector_str = f'blocked={blocked}'
            else:
                vfh_sector_str = 'n/a (VFH not steering)'

            # Speed published в текущем тике.
            pub_speed = math.hypot(pub_v_east, pub_v_north)

            persons_list = ', '.join(
                f"({o['x']:.1f},{o['y']:.1f})d={math.hypot(o['x']-px,o['y']-py):.1f}m"
                for o in persons_nearby
            )

            self.get_logger().warn(
                f'[PERSON-DIAG] phase={self._climb_phase.name} '
                f'yolo_person=in_semobs:{len(persons_nearby)},pending:{len(pending_nearby)} '
                f'persons=[{persons_list}] '
                f'drone=({px:.2f},{py:.2f},{pz:.2f}) '
                f'goal_angle={math.degrees(goal_angle):.0f}° '
                f'pub_yaw={math.degrees(pub_yaw):.0f}° '
                f'nearest_d={ndist:.2f}m '
                f'ang_vs_goal={math.degrees(ang_vs_goal):.0f}° '
                f'ang_vs_pub={math.degrees(ang_vs_pub):.0f}° '
                f'in_goal_cone={in_goal_cone} '
                f'in_pub_cone={in_pub_cone} '
                f'person_veto(goal)={veto_goal} '
                f'forbid(goal)={forbid_goal} '
                f'forbid(pub)={forbid_pub} '
                f'pub_speed={pub_speed:.2f} '
                f'vfh_sector={vfh_sector_str} '
                f'emergency_active={emergency_active}'
            )

        # ── [ROTATE-DIAG] — лог резких поворотов pub_yaw / real yaw ─────────
        # WARN когда |Δpub_yaw| > _ROTATE_LOG_THRESHOLD за один тик (10Hz).
        # Это значит за 100мс команда поворота изменилась на >15° = 150°/с rate.
        # Источники: переход между фазами, handoff, waypoint switch, VFH-pick.
        # Real yaw (от PX4) — для сравнения: drone физически догоняет команду.
        _ROTATE_LOG_THRESHOLD = math.radians(15)
        real_yaw = self._px4_yaw if self._px4_yaw is not None else 0.0
        # ENU yaw из PX4 NED heading: yaw_enu = π/2 − yaw_ned.
        real_yaw_enu = math.pi / 2.0 - real_yaw
        d_pub = None
        d_real = None
        if self._prev_pub_yaw_diag is not None:
            d_pub = ((pub_yaw - self._prev_pub_yaw_diag + math.pi)
                     % (2.0 * math.pi)) - math.pi
        if self._prev_real_yaw_diag is not None:
            d_real = ((real_yaw_enu - self._prev_real_yaw_diag + math.pi)
                      % (2.0 * math.pi)) - math.pi
        if ((d_pub is not None and abs(d_pub) > _ROTATE_LOG_THRESHOLD)
                or (d_real is not None and abs(d_real) > _ROTATE_LOG_THRESHOLD)):
            climb_pub_s = (f'{math.degrees(self._climb_pub_yaw):.0f}'
                           if self._climb_pub_yaw is not None else 'None')
            anch_s      = (f'{math.degrees(self._descent_anchor_yaw):.0f}'
                           if self._descent_anchor_yaw is not None else 'None')
            self.get_logger().warn(
                f'[ROTATE-DIAG] phase={self._climb_phase.name} '
                f'pub_yaw={math.degrees(pub_yaw):.0f}° '
                f'Δpub={math.degrees(d_pub):.0f}° '
                f'real_yaw={math.degrees(real_yaw_enu):.0f}° '
                f'Δreal={math.degrees(d_real):.0f}° '
                f'goal_angle={math.degrees(goal_angle):.0f}° '
                f'climb_pub={climb_pub_s}° anchor={anch_s}° '
                f'yaw_sm={math.degrees(yaw_smoothed):.0f}° '
                f'pub_v=({pub_v_north:.2f},{pub_v_east:.2f}) '
                f'mode={"AVOID" if near_obstacle else "CRUISE"}'
            )
        self._prev_pub_yaw_diag  = pub_yaw
        self._prev_real_yaw_diag = real_yaw_enu

        # Yaw rate slew limit: ограничиваем |Δpub_yaw| между тиками к
        # yaw_rate_max_deg/10Hz. drone не делает aggressive rotation 200°/с →
        # PX4 thrust не падает → drone не проваливается во время CLIMBING
        # (лог 2026-05-23 23:38: drone провалился pz 2.20→1.97 при v=(0,0)
        # из-за rotation вокруг своей оси, не horizontal motion).
        yaw_rate_max = math.radians(float(self.get_parameter('yaw_rate_max_deg').value))
        dt = 0.1  # 10Hz control loop
        max_step = yaw_rate_max * dt
        if self._prev_pub_yaw_diag is not None:
            yaw_diff_step = ((pub_yaw - self._prev_pub_yaw_diag + math.pi)
                             % (2.0 * math.pi)) - math.pi
            if abs(yaw_diff_step) > max_step:
                pub_yaw = (self._prev_pub_yaw_diag
                           + math.copysign(max_step, yaw_diff_step))

        # Person hard safety FREEZE (NONE phase only — CLIMBING/DESCENDING
        # имеют свои override через _forbidden_class_ahead). Если ближайший
        # person ближе person_hard_stop_dist, drone тормозит (pub_v=0).
        # v31.2: убран active retreat — был слепой (vector «от person» мог
        # вести в pickup/wall, drone сходил с A*-path и врезался). Сейчас
        # положимся на A* person inflation (2м circles) — drone не должен
        # подходить близко в обычном случае. Если drone оказался близко
        # (drift, новый person detected late) — freeze, ждём пока A*
        # перестроит или person отойдёт.
        if self._climb_phase == ClimbPhase.NONE:
            nearest = self._nearest_person(px, py)
            hard_stop = float(self.get_parameter('person_hard_stop_dist').value)
            if nearest is not None and nearest[2] < hard_stop:
                pub_v_east  = 0.0
                pub_v_north = 0.0
                if self._diag_counter % 5 == 0:
                    self.get_logger().warn(
                        f'[PERSON-SAFETY] freeze: person в {nearest[2]:.2f}м '
                        f'< {hard_stop:.1f}м, drone остановлен'
                    )

        self._pub_velocity(pub_v_north, pub_v_east, -v_up, pub_yaw)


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
