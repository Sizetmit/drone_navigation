import rclpy
from rclpy.node import Node
from std_msgs.msg import Int32




class PublisherNode(Node):
    def __init__(self):
        super().__init__('publisher')

        self.pub = self.create_publisher(Int32, '/counter', 10)

        self.timer = self.create_timer(0.5, self.publish_message)
        self.count = 0


    def publish_message(self):
        msg = Int32()
        msg.data= self.count
        self.pub.publish(msg)
        self.count +=1





def main():
    rclpy.init()
    node = PublisherNode()
    rclpy.spin(node)
    rclpy.shutdown()

if __name__ == '__main__':
    main()