import rclpy
from rclpy.node import Node
from std_msgs.msg import Int32






class Node_sqr(Node):
    def __init__(self):
        super().__init__('sqr')

        self.pub = self.create_publisher(Int32, '/counter_squared', 10)
        self.create_subscription(Int32, '/counter', self.message_callback_sqr, 10)
        self.get_logger().info('sqr started')


    def message_callback_sqr(self,msg):
        data_sqr = Int32()
        data_sqr.data = msg.data * msg.data
        self.pub.publish(data_sqr)







def main():
    rclpy.init()
    node = Node_sqr()
    rclpy.spin(node)
    rclpy.shutdown()

if __name__ == '__main__':
    main()