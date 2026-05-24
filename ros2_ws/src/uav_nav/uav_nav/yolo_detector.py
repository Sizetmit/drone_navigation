"""
YOLO-детектор препятствий для дрона.

Подписывается на /camera/image_raw (sensor_msgs/Image, rgb8),
прогоняет каждый кадр через YOLOv8n и публикует:
  /yolo/detections  — vision_msgs/Detection2DArray (bbox + класс + уверенность)
  /yolo/annotated   — sensor_msgs/Image (кадр с нарисованными bbox, bgr8)

Параметры (можно задать при запуске через --ros-args -p name:=value):
  model_path            — путь к .pt файлу (по умолчанию 'yolov8n.pt')
  confidence_threshold  — минимальная уверенность детекции (по умолчанию 0.4)

Декодирование ROS Image → numpy выполняется вручную через np.frombuffer,
без cv_bridge (так же, как в camera_viewer.py).

Запуск:
    ros2 run uav_nav yolo_detector
    ros2 run uav_nav yolo_detector --ros-args -p confidence_threshold:=0.5
"""

import time

import numpy as np
import torch
import rclpy
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose
from ultralytics import YOLO

# Совпадает с QoS паблишера camera_controller в Gazebo
CAMERA_QOS = QoSProfile(
    reliability=ReliabilityPolicy.RELIABLE,
    durability=DurabilityPolicy.VOLATILE,
    history=HistoryPolicy.KEEP_LAST,
    depth=1
)

FPS_ALPHA = 0.9


def make_fps_counter():
    """Замыкание для сглаженного FPS — идентично camera_viewer."""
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
    Декодировать sensor_msgs/Image → numpy без cv_bridge.

    rgb8 / bgr8 → (H, W, 3) uint8
    32FC1       → (H, W)    float32, метры
    16UC1       → (H, W)    float32, метры (конвертируется из мм)
    """
    enc = msg.encoding.lower()
    if enc in ('rgb8', 'bgr8'):
        arr = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, 3)
        return arr.copy()
    if enc == '32fc1':
        arr = np.frombuffer(msg.data, dtype=np.float32).reshape(msg.height, msg.width)
        return arr.copy()
    if enc == '16uc1':
        arr = np.frombuffer(msg.data, dtype=np.uint16).reshape(msg.height, msg.width)
        return arr.astype(np.float32) / 1000.0
    raise ValueError(f'Неизвестная кодировка: {msg.encoding}')


def numpy_to_imgmsg(arr, encoding, stamp=None, frame_id=''):
    """
    Сериализовать numpy (H, W, 3) uint8 → sensor_msgs/Image без cv_bridge.

    step = width * 3  (только для трёхканальных 8-bit кодировок)
    """
    msg = Image()
    msg.header.frame_id = frame_id
    if stamp is not None:
        msg.header.stamp = stamp
    msg.height = arr.shape[0]
    msg.width = arr.shape[1]
    msg.encoding = encoding
    msg.is_bigendian = 0
    msg.step = arr.shape[1] * 3
    msg.data = arr.tobytes()
    return msg


def main(args=None):
    rclpy.init(args=args)
    node = rclpy.create_node('yolo_detector')

    node.declare_parameter('model_path', 'yolov8n.pt')
    node.declare_parameter('confidence_threshold', 0.4)
    # Раздельный порог для person: yolov8n на низком разрешении классифицирует
    # вертикальные элементы машин (стекло/дверь/зеркало) как person с conf ~0.4-0.5
    # → false-positive person в radius vеtо первой машины блокировал climb до
    # удара (лог 2026-05-22 21:43: car_main at (10,0), real person_1 at (18,0),
    # но YOLO выдал person@2.1м когда drone был at (8.0, 0.4) — это false).
    # 0.55 отсечёт большинство false-positive, оставив реальных людей.
    node.declare_parameter('person_confidence_threshold', 0.55)

    model_path = node.get_parameter('model_path').value
    node.get_logger().info(f'Загружаю YOLO модель: {model_path}')
    model = YOLO(model_path)

    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    node.get_logger().info(f'Устройство: {device}')

    pub_detections = node.create_publisher(Detection2DArray, '/yolo/detections', 10)
    pub_annotated = node.create_publisher(Image, '/yolo/annotated', 10)

    fps_counter = make_fps_counter()
    last_log_time = [time.time()]

    def image_callback(msg):
        conf_thresh = float(node.get_parameter('confidence_threshold').value)
        person_conf_thresh = float(node.get_parameter('person_confidence_threshold').value)

        # --- Декодирование и конвертация каналов ---
        arr = imgmsg_to_numpy(msg)
        # Gazebo публикует rgb8, Ultralytics ожидает BGR (как OpenCV).
        # np.ascontiguousarray обязателен после [::-1] — cv2/torch не принимают
        # array с отрицательным шагом.
        if msg.encoding.lower() == 'rgb8':
            bgr = np.ascontiguousarray(arr[:, :, ::-1])
        else:
            bgr = arr

        # --- Инференс ---
        # v30: classes сокращены до [0=person, 29=frisbee]. Cars/trucks (2,7)
        # обрабатываются через /rtabmap/cloud_obstacles + grid-gate в local_planner
        # (persistent 2D bitmap, не зависит от YOLO frame stability). YOLO для
        # cars давал нестабильные детекты frame-by-frame → нет persistence как
        # для person → release climb мог сработать на False-тике mid-pickup.
        # Grid-gate решает эту проблему универсально. Person оставлен для
        # safety-veto в climb-trigger и emergency abort.
        results = model(bgr, verbose=False, conf=conf_thresh, classes=[0, 29])
        boxes = results[0].boxes

        # --- Detection2DArray ---
        det_array = Detection2DArray()
        det_array.header.stamp = msg.header.stamp
        det_array.header.frame_id = msg.header.frame_id

        n_det = 0
        if boxes is not None and len(boxes) > 0:
            xyxy_all = boxes.xyxy.cpu().numpy()   # (N, 4)
            conf_all = boxes.conf.cpu().numpy()   # (N,)
            cls_all  = boxes.cls.cpu().numpy().astype(int)  # (N,)

            for i in range(len(boxes)):
                # Per-class confidence фильтр. yolov8n путает car/truck части
                # с person на низких conf → отдельный порог для class_id=0 (person).
                if int(cls_all[i]) == 0 and float(conf_all[i]) < person_conf_thresh:
                    continue
                x1, y1, x2, y2 = float(xyxy_all[i, 0]), float(xyxy_all[i, 1]), \
                                  float(xyxy_all[i, 2]), float(xyxy_all[i, 3])

                det = Detection2D()
                det.header.stamp = msg.header.stamp
                det.header.frame_id = msg.header.frame_id

                det.bbox.center.position.x = (x1 + x2) / 2.0
                det.bbox.center.position.y = (y1 + y2) / 2.0
                det.bbox.size_x = x2 - x1
                det.bbox.size_y = y2 - y1

                hyp = ObjectHypothesisWithPose()
                hyp.hypothesis.class_id = model.names[cls_all[i]]
                hyp.hypothesis.score = float(conf_all[i])
                det.results.append(hyp)

                det_array.detections.append(det)
                n_det += 1

        pub_detections.publish(det_array)

        # --- Аннотированное изображение ---
        # results[0].plot() возвращает BGR numpy (H, W, 3) uint8
        annotated = results[0].plot()
        ann_msg = numpy_to_imgmsg(
            annotated, 'bgr8',
            stamp=msg.header.stamp,
            frame_id=msg.header.frame_id,
        )
        pub_annotated.publish(ann_msg)

        # --- Логирование FPS раз в секунду ---
        fps = fps_counter()
        now = time.time()
        if now - last_log_time[0] >= 1.0:
            node.get_logger().info(f'FPS: {fps:.1f} | детекций в кадре: {n_det}')
            last_log_time[0] = now

    node.create_subscription(Image, '/camera/image_raw', image_callback, CAMERA_QOS)

    conf_default = node.get_parameter('confidence_threshold').value
    node.get_logger().info('YOLO Detector запущен.')
    node.get_logger().info(f'  модель:  {model_path}')
    node.get_logger().info(f'  порог:   {conf_default}')
    node.get_logger().info(f'  топики → /yolo/detections, /yolo/annotated')

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info('Прервано пользователем.')
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
