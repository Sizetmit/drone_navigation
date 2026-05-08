"""
Визуализация RGB-D камеры дрона в реальном времени.

Подписывается на два топика Gazebo/ROS2:
  /camera/image_raw        — RGB кадры (sensor_msgs/Image, encoding rgb8)
  /camera/depth/image_raw  — карта глубины (sensor_msgs/Image, encoding 32FC1, метры)

Показывает каждый поток в отдельном окне OpenCV с подписью FPS.
Глубина нормализуется в 0-255 и окрашивается цветовой картой JET.

Декодирование ROS Image → numpy делается вручную, без cv_bridge,
чтобы не зависеть от совместимости NumPy ABI.

Запуск:
    ros2 run uav_nav camera_viewer
"""

import time

import cv2
import numpy as np
import rclpy
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image

CAMERA_QOS = QoSProfile(
    reliability=ReliabilityPolicy.RELIABLE,
    durability=DurabilityPolicy.VOLATILE,
    history=HistoryPolicy.KEEP_LAST,
    depth=1
)

FPS_ALPHA = 0.9  # коэффициент сглаживания: ближе к 1 = плавнее


def make_fps_counter():
    """Замыкание: вызывай при каждом кадре, возвращает сглаженный FPS."""
    state = {'prev': time.time(), 'fps': 0.0}

    def update():
        now = time.time()
        dt = now - state['prev']
        state['prev'] = now
        if dt > 0:
            state['fps'] = FPS_ALPHA * state['fps'] + (1.0 - FPS_ALPHA) / dt
        return state['fps']

    return update


def imgmsg_to_numpy(msg):
    """
    Декодировать sensor_msgs/Image в numpy array без cv_bridge.

    Поддерживаемые кодировки:
      rgb8   → (H, W, 3) uint8,  каналы RGB
      bgr8   → (H, W, 3) uint8,  каналы BGR
      32FC1  → (H, W)    float32, значения в метрах
      16UC1  → (H, W)    uint16,  значения в мм (некоторые камеры)
    """
    enc = msg.encoding.lower()
    if enc in ('rgb8', 'bgr8'):
        arr = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, 3)
        return arr.copy()  # copy() снимает флаг read-only с буфера ROS
    if enc == '32fc1':
        arr = np.frombuffer(msg.data, dtype=np.float32).reshape(msg.height, msg.width)
        return arr.copy()
    if enc == '16uc1':
        arr = np.frombuffer(msg.data, dtype=np.uint16).reshape(msg.height, msg.width)
        return arr.astype(np.float32) / 1000.0  # мм → метры
    raise ValueError(f'Неизвестная кодировка: {msg.encoding}')


def draw_fps(frame, fps, label='FPS'):
    """FPS поверх кадра — тёмная обводка для читаемости на любом фоне."""
    text = f'{label}: {fps:.1f}'
    cv2.putText(frame, text, (10, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 4)
    cv2.putText(frame, text, (10, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)


def depth_to_colormap(depth):
    """
    float32 карта глубины (метры) → BGR uint8 с цветовой картой JET.
    Пиксели без данных (0, nan, inf) — чёрные.
    Ближнее = красный, дальнее = синий.
    """
    clean = np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0)
    valid = clean > 0.0
    display = np.zeros(clean.shape, dtype=np.uint8)
    if valid.any():
        d_min = float(clean[valid].min())
        d_max = float(clean[valid].max())
        if d_max > d_min:
            norm = (clean - d_min) / (d_max - d_min)
            display = ((1.0 - norm) * 255).clip(0, 255).astype(np.uint8)
            display[~valid] = 0
    return cv2.applyColorMap(display, cv2.COLORMAP_JET)


def main(args=None):
    rclpy.init(args=args)
    node = rclpy.create_node('camera_viewer')

    rgb_fps = make_fps_counter()
    depth_fps = make_fps_counter()

    def rgb_callback(msg):
        fps = rgb_fps()
        arr = imgmsg_to_numpy(msg)
        # Gazebo публикует RGB, OpenCV ожидает BGR — меняем каналы.
        # np.ascontiguousarray обязателен: срез [::-1] даёт view с отрицательным
        # шагом, который cv2 не принимает (Layout incompatible with cv::Mat).
        if msg.encoding.lower() == 'rgb8':
            arr = np.ascontiguousarray(arr[:, :, ::-1])
        draw_fps(arr, fps, 'RGB FPS')
        cv2.imshow('RGB Camera', arr)
        cv2.waitKey(1)

    def depth_callback(msg):
        fps = depth_fps()
        depth = imgmsg_to_numpy(msg)
        colored = depth_to_colormap(depth)
        draw_fps(colored, fps, 'Depth FPS')

        valid = depth[np.isfinite(depth) & (depth > 0)]
        if valid.size > 0:
            info = f'range: {valid.min():.2f}m – {valid.max():.2f}m'
            cv2.putText(colored, info, (10, colored.shape[0] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        cv2.imshow('Depth Camera', colored)
        cv2.waitKey(1)

    node.create_subscription(Image, '/camera/image_raw', rgb_callback, CAMERA_QOS)
    node.create_subscription(Image, '/camera/depth/image_raw', depth_callback, CAMERA_QOS)

    node.get_logger().info('Camera Viewer запущен. Ожидаю топики:')
    node.get_logger().info('  /camera/image_raw')
    node.get_logger().info('  /camera/depth/image_raw')
    node.get_logger().info('Нажмите Ctrl+C для выхода.')

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info('Прервано пользователем.')
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
