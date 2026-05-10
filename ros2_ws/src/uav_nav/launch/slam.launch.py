"""
SLAM-стек для автономной навигации БПЛА.

Запускает:
  1. odom_bridge   — конвертер одометрии PX4 NED/FRD → ROS ENU/FLU
  2. static TF     — base_link → camera_link (камера смещена на 0.1м вперёд)
  3. static TF     — camera_link → camera_optical_frame (стандартный оптический фрейм ROS)
  4. rtabmap_slam  — RGB-D SLAM с внешней одометрией

Использование:
    ros2 launch uav_nav slam.launch.py

ВАЖНО: odom_bridge входит в этот launch — не запускай его отдельно!
Двойной запуск odom_bridge создаёт конфликт TF (TF_OLD_DATA) и ломает SLAM.
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():

    use_sim_time_arg = DeclareLaunchArgument(
        'use_sim_time',
        default_value='true',
        description='Использовать время симуляции Gazebo',
    )
    use_sim_time = LaunchConfiguration('use_sim_time')

    # ── 1. Мост одометрии PX4 → ROS ──────────────────────────────────────────
    odom_bridge = Node(
        package='uav_nav',
        executable='odom_bridge',
        name='odom_bridge',
        output='screen',
        parameters=[{'use_sim_time': use_sim_time}],
    )

    # ── 2. Статическая TF: base_link → camera_link ───────────────────────────
    # Камера смещена на 0.1 м вперёд, без наклона (pitch=0).
    # pitch ДОЛЖЕН совпадать с <pose> в iris_depth_camera.sdf — иначе RTAB-Map
    # будет видеть препятствия со сдвигом на угол tilt-а.
    static_tf_base_to_cam = Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        name='base_link_to_camera_link',
        arguments=[
            '--x', '0.1', '--y', '0.0', '--z', '0.0',
            '--roll', '0.0', '--pitch', '0.0', '--yaw', '0.0',
            '--frame-id', 'base_link',
            '--child-frame-id', 'camera_link',
        ],
    )

    # ── 3. Статическая TF: camera_link → camera_optical_frame ────────────────
    # Оптический фрейм ROS: Z вперёд, X вправо, Y вниз.
    # Поворот из camera_link (X вперёд, Y влево, Z вверх):
    #   RPY = (-π/2, 0, -π/2)  →  кватернион (w=0.5, x=-0.5, y=0.5, z=-0.5)
    static_tf_cam_to_optical = Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        name='camera_link_to_optical',
        arguments=[
            '--x', '0.0', '--y', '0.0', '--z', '0.0',
            '--roll', '-1.5707963', '--pitch', '0.0', '--yaw', '-1.5707963',
            '--frame-id', 'camera_link',
            '--child-frame-id', 'camera_optical_frame',
        ],
    )

    # ── 4. RTAB-Map SLAM ──────────────────────────────────────────────────────
    rtabmap = Node(
        package='rtabmap_slam',
        executable='rtabmap',
        name='rtabmap',
        namespace='rtabmap',
        output='screen',
        parameters=[{
            'use_sim_time': use_sim_time,
            'frame_id': 'base_link',
            'subscribe_depth': True,
            'subscribe_rgb': True,
            'approx_sync': True,
            'approx_sync_max_interval': 0.1,   # 0.1 с — допускаем рассинхрон RGB/Depth до 100 мс
            'queue_size': 20,                  # увеличенная очередь для сглаживания пиков частоты

            # ── QoS ───────────────────────────────────────────────────────────
            # Gazebo libgazebo_ros_camera публикует с SensorDataQoS = BEST_EFFORT.
            # Дефолтный RTAB-Map QoS = RELIABLE → нет совместимости → 0 кадров.
            # qos=1 (BEST_EFFORT) — совпадает с Gazebo.
            'qos': 1,

            # ── FIX 1: КРИТИЧНО для БПЛА ──────────────────────────────────────
            # rtabmap_ros 0.22 по умолчанию ставит ForceOdom3DoF=true (для наземных
            # роботов). Это проецирует все позы на плоскость Z=0 → SLAM дрона ломается.
            'RGBD/ForceOdom3DoF': 'false',

            # ── FIX 2: дальность глубины ──────────────────────────────────────
            # 8 м: отсекает дальние стены ангара (>8 м), но сохраняет машины
            # и препятствия в коридоре. 10 м было избыточно — боковые стены
            # ангара (~6-8 м) попадали в карту и блокировали A*.
            'Grid/RangeMax': '8.0',            # м — глубина для сетки и облака
            'Grid/RangeMin': '0.2',            # игнорировать шум вблизи
            'Kp/MaxDepth':   '8.0',            # макс. глубина для ключевых точек
            'Vis/MaxDepth':  '8.0',            # с наклоном -15° дальние объекты менее важны

            # ── Регистрация ────────────────────────────────────────────────────
            'Reg/Strategy':    '0',            # только визуальная (без ICP)
            'Vis/MaxFeatures': '1000',
            # MinInliers повышен 15→20 после инцидента "склейка двух ангаров"
            # (2026-05-10): мир имеет два визуально одинаковых ангара из grey_wall;
            # 15 inliers было достаточно чтобы RTAB-Map ошибочно слил их в одно
            # место. 20 — компромисс: ложные совпадения отбрасываются, истинные
            # внутри одного ангара (с ~30+ inliers) проходят.
            'Vis/MinInliers':  '20',

            # ── Ключевые кадры ─────────────────────────────────────────────────
            # 0.1м/рад — новый кадр только при движении дрона.
            # Это предотвращает шумовые replans: дрон висит → мелкие вибрации PID
            # не триггерят обновление карты → A* не запускается без причины.
            # Риск: если дрон завис (ожидает цель), карта не обновляется до первого движения.
            # На практике несущественно: RTAB-Map имеет базовый таймер обновления.
            'RGBD/LinearUpdate':  '0.1',
            'RGBD/AngularUpdate': '0.1',

            # ── Карта ──────────────────────────────────────────────────────────
            'Grid/CellSize':          '0.1',
            'Grid/3D':                'true',
            'Grid/FromDepth':         'true',
            'Grid/RayTracing':          'true',    # трассировка лучей → free space
            'Grid/MapFrameProjection': 'true',   # проекция в фрейме map (не robot)
            # Grid/MapFrameProjection=true → высоты в фрейме map (ENU, не robot).
            # MaxObstacleHeight=2.5: с высоты 2м видим объекты до 2.5м (стены ангара).
            'Grid/MaxObstacleHeight': '2.5',

            # NormalsSegmentation: земля определяется по нормалям к поверхности.
            # Устраняет «красную землю» при наклонной камере (проекция по высоте
            # ошибочно видит наклонный пол как препятствие).
            # MaxGroundAngle=45: нормаль до 45° от вертикали = земля.
            # 30° было мало — камера наклонена на 15°, плюс крен дрона до ~10°.
            'Grid/NormalsSegmentation': 'true',
            'Grid/MaxGroundAngle':      '45',
            'Grid/NormalK':             '20',    # соседей для расчёта нормали

            # MinGroundHeight=0.0, MaxGroundHeight=0.3: жёсткая высотная маска.
            # Точки в [0, 30 см] в фрейме map = земля.
            # Точки выше 30 см = гарантированно препятствия.
            # Работает вместе с NormalsSegmentation как дополнительный фильтр.
            'Grid/MinGroundHeight':     '0.0',
            'Grid/MaxGroundHeight':     '0.3',

            'Grid/FlatObstacleDetected': 'true',  # плоские вертикальные объекты → препятствия
            'Grid/ClusterRadius':        '0.1',   # объединять точки в радиусе 10 см

            # MinClusterSize=15: отбросить кластеры меньше 15 точек (шум,
            # артефакты глубинной камеры, одиночные отражения от стен).
            'Grid/MinClusterSize':    '15',

            # Proj/MaxGroundAngle — для projection-based режима (fallback).
            'Proj/MaxGroundAngle':    '10',

            # ── Loop closure / Graph optimization ──────────────────────────────
            # OptimizeMaxError: понижено 0.5→0.3 (2026-05-10). Ещё строже отвергает
            # оптимизации с большой невязкой — после инцидента склейки двух ангаров
            # graph optimization предлагал коррекции с большой ошибкой (несовместимые
            # геометрии), и 0.5 было недостаточно жёстко.
            'RGBD/OptimizeMaxError': '0.3',
            # Локальные loop closures: ограничиваем поиск пространственно и
            # темпорально, чтобы не сравнивать кадры из дальних/старых ангаров.
            # LocalLoopDetectionSpace=8м — кандидаты только в радиусе 8м от
            # текущей позы (расстояние между ангарами в мире uav_diploma >> 8м,
            # поэтому второй ангар автоматически не рассматривается).
            # LocalLoopDetectionTime=60 — только из последних 60 нодов графа
            # (≈последняя минута полёта).
            'RGBD/LocalLoopDetectionSpace': '8.0',
            'RGBD/LocalLoopDetectionTime':  '60',
            # LoopThr: 0.13 (default 0.11) — выше confidence порог для loop
            # closures. Меньше ложных совпадений в коридоре.
            'Rtabmap/LoopThr':       '0.13',
            'Rtabmap/LoopRatio':     '0.0',
            # Memory threshold: лимит размера WM (working memory). 300 нодов
            # достаточно для ~50м маршрута; старые ноды переходят в LTM.
            'Rtabmap/MemoryThr':     '300',
            'Mem/STMSize':           '20',

            # ── Производительность ─────────────────────────────────────────────
            'Rtabmap/TimeThr':         '0',    # без ограничения по времени
            'Mem/NotLinkedNodesKept':  'false',

            # ── Начальный размер карты ─────────────────────────────────────────
            # Без этого параметра начальная карта = только видимое поле камеры
            # (~3×3 м). Цели в RViz за её пределами отклонялись.
            # MinSize=60 → начальная карта 60×60 м покрывает весь мир (старт→ангар B ~50 м).
            # Без этого RViz показывает только 20×20 м и Goal Pose нельзя задать далеко.
            'GridGlobal/MinSize':      '60.0',

            # ── Фильтрация cloud_map ─────────────────────────────────────────
            # ОТКАЧЕНО (2026-05-09): rtabmap_slam в этой версии падает с SIGFPE
            # через 90-140с при любых сочетаниях cloud_voxel_size/noise/subtract
            # filtering. Лог перед крашом без warn/error — баг в C++ pipeline,
            # не в параметрах. Без фильтров cloud_map шумнее визуально, но
            # /rtabmap/cloud_obstacles (используется для планирования) не страдает.
        }],
        remappings=[
            ('rgb/image',       '/camera/image_raw'),
            ('rgb/camera_info', '/camera/camera_info'),
            ('depth/image',     '/camera/depth/image_raw'),
            ('odom',            '/odom'),
        ],
        arguments=['--delete_db_on_start'],
    )

    return LaunchDescription([
        use_sim_time_arg,
        odom_bridge,
        static_tf_base_to_cam,
        static_tf_cam_to_optical,
        rtabmap,
    ])
