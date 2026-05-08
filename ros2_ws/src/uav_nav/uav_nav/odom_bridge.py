"""
Конвертер одометрии PX4 NED+FRD → ROS ENU+FLU.

Подписывается на /fmu/out/vehicle_odometry (px4_msgs/VehicleOdometry, система NED/FRD),
конвертирует систему координат и публикует:
  - nav_msgs/Odometry  →  /odom            (frame_id=odom, child_frame_id=base_link)
  - TF трансформацию   →  odom → base_link (через TransformBroadcaster)

Преобразования:
  Позиция  NED → ENU:   x_enu = y_ned,  y_enu = x_ned,  z_enu = -z_ned
  Кватернион: q_enu = Q_NED_ENU ⊗ q_ned ⊗ Q_FRD_FLU
    Q_NED_ENU  = (w=0,    x=√2/2, y=√2/2, z=0   )  — поворот фрейма NED→ENU
    Q_FRD_FLU  = (w=0,    x=1,    y=0,    z=0   )  — Rx(180°), FRD→FLU кузов
  Скорость NED → ENU:   vx_enu = vy_ned, vy_enu = vx_ned, vz_enu = -vz_ned
  Угловая скорость FRD → FLU: ωx = ωx_frd, ωy = -ωy_frd, ωz = -ωz_frd

Запуск:
    ros2 run uav_nav odom_bridge
"""

import math

import rclpy
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from px4_msgs.msg import VehicleOdometry
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from tf2_ros import TransformBroadcaster

PX4_QOS = QoSProfile(
    reliability=ReliabilityPolicy.BEST_EFFORT,
    durability=DurabilityPolicy.TRANSIENT_LOCAL,
    history=HistoryPolicy.KEEP_LAST,
    depth=1
)

# Кватернион поворота фрейма NED → ENU (w,x,y,z)
# R_NED_ENU = [[0,1,0],[1,0,0],[0,0,-1]]  →  q = (0, √2/2, √2/2, 0)
_S2 = math.sqrt(2.0) / 2.0
_Q_NED_ENU = (0.0, _S2, _S2, 0.0)

# Кватернион поворота кузова FRD → FLU: Rx(180°) = (w=0, x=1, y=0, z=0)
_Q_FRD_FLU = (0.0, 1.0, 0.0, 0.0)


def _quat_mul(q1, q2):
    """Произведение Гамильтона двух кватернионов (w, x, y, z)."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return (
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    )


def _ned_pos_to_enu(x, y, z):
    """Позиция NED → ENU: x↔y, инвертировать z."""
    return float(y), float(x), float(-z)


def _ned_vel_to_enu(vx, vy, vz):
    """Скорость NED → ENU: vx↔vy, инвертировать vz."""
    return float(vy), float(vx), float(-vz)


def _frd_avel_to_flu(wx, wy, wz):
    """Угловая скорость FRD → FLU: ωx без изменений, ωy и ωz инвертируются."""
    return float(wx), float(-wy), float(-wz)


def _ned_frd_quat_to_enu_flu(q_wxyz):
    """Кватернион ориентации NED+FRD → ENU+FLU: Q_NED_ENU ⊗ q ⊗ Q_FRD_FLU."""
    return _quat_mul(_quat_mul(_Q_NED_ENU, q_wxyz), _Q_FRD_FLU)


def main(args=None):
    rclpy.init(args=args)
    node = rclpy.create_node('odom_bridge')

    odom_pub = node.create_publisher(Odometry, '/odom', 10)
    tf_br = TransformBroadcaster(node)

    def odom_callback(msg: VehicleOdometry):
        px, py, pz = msg.position
        # NaN в позиции означает «неизвестно» — пропускаем
        if math.isnan(px) or math.isnan(py) or math.isnan(pz):
            return
        # NaN в первом элементе кватерниона означает «неизвестно»
        if math.isnan(msg.q[0]):
            return

        stamp = node.get_clock().now().to_msg()

        # Позиция NED → ENU
        ex, ey, ez = _ned_pos_to_enu(px, py, pz)

        # Кватернион ориентации NED/FRD → ENU/FLU
        q_ned = (float(msg.q[0]), float(msg.q[1]), float(msg.q[2]), float(msg.q[3]))
        qw, qx, qy, qz = _ned_frd_quat_to_enu_flu(q_ned)

        # Линейная скорость NED → ENU (если не NaN)
        vx, vy, vz = msg.velocity
        if math.isnan(vx) or math.isnan(vy) or math.isnan(vz):
            evx, evy, evz = 0.0, 0.0, 0.0
        else:
            evx, evy, evz = _ned_vel_to_enu(vx, vy, vz)

        # Угловая скорость FRD → FLU (если не NaN)
        awx, awy, awz = msg.angular_velocity
        if math.isnan(awx) or math.isnan(awy) or math.isnan(awz):
            eawx, eawy, eawz = 0.0, 0.0, 0.0
        else:
            eawx, eawy, eawz = _frd_avel_to_flu(awx, awy, awz)

        # Публикуем nav_msgs/Odometry
        odom = Odometry()
        odom.header.stamp = stamp
        odom.header.frame_id = 'odom'
        odom.child_frame_id = 'base_link'
        odom.pose.pose.position.x = ex
        odom.pose.pose.position.y = ey
        odom.pose.pose.position.z = ez
        odom.pose.pose.orientation.x = qx
        odom.pose.pose.orientation.y = qy
        odom.pose.pose.orientation.z = qz
        odom.pose.pose.orientation.w = qw
        odom.twist.twist.linear.x = evx
        odom.twist.twist.linear.y = evy
        odom.twist.twist.linear.z = evz
        odom.twist.twist.angular.x = eawx
        odom.twist.twist.angular.y = eawy
        odom.twist.twist.angular.z = eawz
        odom_pub.publish(odom)

        # Публикуем TF: odom → base_link
        tf = TransformStamped()
        tf.header.stamp = stamp
        tf.header.frame_id = 'odom'
        tf.child_frame_id = 'base_link'
        tf.transform.translation.x = ex
        tf.transform.translation.y = ey
        tf.transform.translation.z = ez
        tf.transform.rotation.x = qx
        tf.transform.rotation.y = qy
        tf.transform.rotation.z = qz
        tf.transform.rotation.w = qw
        tf_br.sendTransform(tf)

    node.create_subscription(
        VehicleOdometry,
        '/fmu/out/vehicle_odometry',
        odom_callback,
        PX4_QOS,
    )

    node.get_logger().info('Odom Bridge запущен.')
    node.get_logger().info('  Подписка:  /fmu/out/vehicle_odometry  (NED/FRD)')
    node.get_logger().info('  Публикация: /odom  +  TF odom→base_link  (ENU/FLU)')

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info('Прервано пользователем.')
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
