"""
Конвертер 2D детекций YOLO + карта глубины → 3D позиции препятствий.

Подписывается на:
  /yolo/detections         — vision_msgs/Detection2DArray (bbox в пикселях)
  /camera/depth/image_raw  — sensor_msgs/Image (32FC1, метры)
  /camera/camera_info      — sensor_msgs/CameraInfo (fx, fy, cx, cy)

Публикует:
  /obstacles_3d            — geometry_msgs/PoseArray (позиции в фрейме camera_optical_frame)
  /obstacles_map           — geometry_msgs/PoseArray (позиции в фрейме map)
  /semantic_obstacles      — vision_msgs/Detection3DArray (позиции + class_id в map)

Параметры:
  depth_timeout   — максимальное устаревание depth-кадра, с (default 0.5)
  min_depth       — минимальная надёжная глубина, м (default 0.3)
  max_depth       — максимальная надёжная глубина, м (default 8.0)
  camera_frame    — фрейм камеры для TF lookup (default 'camera_optical_frame')
  map_frame       — целевой фрейм (default 'map')

Алгоритм:
  Для каждого bbox из YOLO берём центральный патч 7×7 пикселей в depth-карте,
  вычисляем медианную глубину (надёжнее одного пикселя), затем применяем
  обратную проекцию камеры:
      X_cam = (u - cx) * depth / fx
      Y_cam = (v - cy) * depth / fy
      Z_cam = depth
  Результат в camera_optical_frame преобразуем в map через TF.

Запуск:
    ros2 run uav_nav obstacle_localizer
"""

import math
import time

import numpy as np
import rclpy
import rclpy.duration
import rclpy.time
from geometry_msgs.msg import Pose, PoseArray, Point, TransformStamped
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import Buffer, TransformListener
from vision_msgs.msg import (
    BoundingBox3D,
    Detection2DArray,
    Detection3D,
    Detection3DArray,
    ObjectHypothesisWithPose,
)

from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy

CAMERA_QOS = QoSProfile(
    reliability=ReliabilityPolicy.RELIABLE,
    durability=DurabilityPolicy.VOLATILE,
    history=HistoryPolicy.KEEP_LAST,
    depth=1,
)


def _imgmsg_to_depth(msg: Image) -> np.ndarray | None:
    """
    Декодировать depth-изображение в float32 numpy (H, W), метры.

    Поддерживаемые кодировки:
      32FC1  — float32, уже в метрах
      16UC1  — uint16 в миллиметрах → делим на 1000
    """
    enc = msg.encoding.lower()
    if enc == '32fc1':
        arr = np.frombuffer(msg.data, dtype=np.float32).reshape(msg.height, msg.width)
        return arr.copy()
    if enc == '16uc1':
        arr = np.frombuffer(msg.data, dtype=np.uint16).reshape(msg.height, msg.width)
        return arr.astype(np.float32) / 1000.0
    return None


def _median_depth(depth: np.ndarray, cx_px: float, cy_px: float,
                  patch: int, min_d: float, max_d: float) -> float | None:
    """
    Медианная глубина в патче patch×patch вокруг (cx_px, cy_px).

    Игнорирует NaN и значения вне [min_d, max_d].
    Возвращает None если надёжных пикселей нет.
    """
    h, w = depth.shape
    r = patch // 2
    r0 = max(0, int(cy_px) - r)
    r1 = min(h, int(cy_px) + r + 1)
    c0 = max(0, int(cx_px) - r)
    c1 = min(w, int(cx_px) + r + 1)

    patch_arr = depth[r0:r1, c0:c1].ravel()
    valid = patch_arr[(~np.isnan(patch_arr)) & (patch_arr >= min_d) & (patch_arr <= max_d)]

    if len(valid) == 0:
        return None
    return float(np.median(valid))


def _backproject(u: float, v: float, depth: float, fx: float, fy: float,
                 cx: float, cy: float) -> tuple[float, float, float]:
    """
    Обратная проекция пикселя в 3D-точку в camera_optical_frame.

    camera_optical_frame: Z вперёд, X вправо, Y вниз.
    """
    x = (u - cx) * depth / fx
    y = (v - cy) * depth / fy
    z = depth
    return x, y, z


def _apply_tf(tf: TransformStamped, x: float, y: float, z: float) -> tuple[float, float, float]:
    """
    Применить трансформацию TF к точке (только трансляция + поворот кватернионом).
    """
    # Кватернион из TF (x, y, z, w)
    qx = tf.transform.rotation.x
    qy = tf.transform.rotation.y
    qz = tf.transform.rotation.z
    qw = tf.transform.rotation.w

    # Поворот точки кватернионом: p' = q * p * q^-1
    # Используем формулу Hamilton product
    tx = tf.transform.translation.x
    ty = tf.transform.translation.y
    tz = tf.transform.translation.z

    # q * (0,x,y,z) * q^-1
    ix =  qw*x + qy*z - qz*y
    iy =  qw*y + qz*x - qx*z
    iz =  qw*z + qx*y - qy*x
    iw = -qx*x - qy*y - qz*z

    rx = iw*(-qx) + ix*qw + iy*(-qz) - iz*(-qy)
    ry = iw*(-qy) - ix*(-qz) + iy*qw + iz*(-qx)
    rz = iw*(-qz) + ix*(-qy) - iy*(-qx) + iz*qw

    return tx + rx, ty + ry, tz + rz


def main(args=None):
    rclpy.init(args=args)
    node = rclpy.create_node('obstacle_localizer')

    node.declare_parameter('depth_timeout',  0.5)
    node.declare_parameter('min_depth',      0.3)
    node.declare_parameter('max_depth',      8.0)
    node.declare_parameter('patch_size',     7)
    node.declare_parameter('camera_frame',   'camera_optical_frame')
    node.declare_parameter('map_frame',      'map')

    tf_buffer = Buffer()
    TransformListener(tf_buffer, node)

    state: dict = {
        'depth':      None,
        'depth_time': 0.0,
        'cam_info':   None,
    }

    pub_cam  = node.create_publisher(PoseArray,        '/obstacles_3d',      10)
    pub_map  = node.create_publisher(PoseArray,        '/obstacles_map',     10)
    pub_sem  = node.create_publisher(Detection3DArray, '/semantic_obstacles', 10)

    def depth_callback(msg: Image) -> None:
        arr = _imgmsg_to_depth(msg)
        if arr is not None:
            state['depth'] = arr
            state['depth_time'] = time.time()

    def info_callback(msg: CameraInfo) -> None:
        state['cam_info'] = msg

    def detections_callback(msg: Detection2DArray) -> None:
        cam_info = state['cam_info']
        depth    = state['depth']

        if cam_info is None or depth is None:
            return

        depth_timeout = float(node.get_parameter('depth_timeout').value)
        if time.time() - state['depth_time'] > depth_timeout:
            return

        min_d = float(node.get_parameter('min_depth').value)
        max_d = float(node.get_parameter('max_depth').value)
        patch = int(node.get_parameter('patch_size').value)
        cam_frame = node.get_parameter('camera_frame').value
        map_frame = node.get_parameter('map_frame').value

        fx = cam_info.k[0]
        fy = cam_info.k[4]
        cx = cam_info.k[2]
        cy = cam_info.k[5]

        cam_poses: list[Pose]        = []
        map_poses: list[Pose]        = []
        sem_dets:  list[Detection3D] = []

        # TF camera_optical_frame → map (один раз на весь кадр)
        try:
            tf_to_map = tf_buffer.lookup_transform(
                map_frame, cam_frame,
                rclpy.time.Time(),
                timeout=rclpy.duration.Duration(seconds=0.1),
            )
        except Exception:
            tf_to_map = None

        for det in msg.detections:
            u = det.bbox.center.position.x
            v = det.bbox.center.position.y

            d = _median_depth(depth, u, v, patch, min_d, max_d)
            if d is None:
                continue

            xc, yc, zc = _backproject(u, v, d, fx, fy, cx, cy)

            # class_id и score из исходной 2D-детекции (yolo_detector кладёт в results[0])
            class_id = ''
            score    = 0.0
            if det.results:
                class_id = det.results[0].hypothesis.class_id
                score    = float(det.results[0].hypothesis.score)

            p_cam = Pose()
            p_cam.position.x = xc
            p_cam.position.y = yc
            p_cam.position.z = zc
            p_cam.orientation.w = 1.0
            cam_poses.append(p_cam)

            if tf_to_map is not None:
                xm, ym, zm = _apply_tf(tf_to_map, xc, yc, zc)
                p_map = Pose()
                p_map.position.x = xm
                p_map.position.y = ym
                p_map.position.z = zm
                p_map.orientation.w = 1.0
                map_poses.append(p_map)

                # Detection3D с классом — целевой канал для семантического планирования
                d3 = Detection3D()
                d3.header.stamp    = msg.header.stamp
                d3.header.frame_id = map_frame
                bb = BoundingBox3D()
                bb.center.position.x = xm
                bb.center.position.y = ym
                bb.center.position.z = zm
                bb.center.orientation.w = 1.0
                # Размер bbox неизвестен (детектор отдаёт 2D) — задаём небольшой плейсхолдер
                bb.size.x = 0.5
                bb.size.y = 0.5
                bb.size.z = 0.5
                d3.bbox = bb
                hyp = ObjectHypothesisWithPose()
                hyp.hypothesis.class_id = class_id
                hyp.hypothesis.score    = score
                d3.results.append(hyp)
                sem_dets.append(d3)

        stamp = msg.header.stamp

        arr_cam = PoseArray()
        arr_cam.header.stamp    = stamp
        arr_cam.header.frame_id = cam_frame
        arr_cam.poses           = cam_poses
        pub_cam.publish(arr_cam)

        if map_poses:
            arr_map = PoseArray()
            arr_map.header.stamp    = stamp
            arr_map.header.frame_id = map_frame
            arr_map.poses           = map_poses
            pub_map.publish(arr_map)

        # /semantic_obstacles публикуем всегда (даже пустой) — local_planner
        # использует пустое сообщение как сигнал "семантика снята".
        sem_arr = Detection3DArray()
        sem_arr.header.stamp    = stamp
        sem_arr.header.frame_id = map_frame
        sem_arr.detections      = sem_dets
        pub_sem.publish(sem_arr)

    node.create_subscription(Image,            '/camera/depth/image_raw', depth_callback,      CAMERA_QOS)
    node.create_subscription(CameraInfo,       '/camera/camera_info',     info_callback,       CAMERA_QOS)
    node.create_subscription(Detection2DArray, '/yolo/detections',        detections_callback, 10)

    node.get_logger().info('Obstacle Localizer запущен.')
    node.get_logger().info(
        '  /camera/depth/image_raw + /yolo/detections → '
        '/obstacles_3d, /obstacles_map, /semantic_obstacles'
    )

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info('Прервано пользователем.')
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
