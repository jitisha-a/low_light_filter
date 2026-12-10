#!/usr/bin/env python3
"""ROS 2 node for the adaptive pipeline. All the image processing lives in lowlight_aruco/.

Subscribes:  /image_raw/compressed (sensor_msgs/CompressedImage), or /image_raw with use_raw:=true
Publishes:   ~/enhanced  (sensor_msgs/Image, mono8)  the image the detector ran on
             ~/ids       (std_msgs/Int32MultiArray)  detected marker IDs
             ~/path      (std_msgs/String)           'light', 'heavy' or 'fallback'

QoS is BEST_EFFORT with depth 1, so only the newest frame is processed (a RELIABLE / depth 10
queue caused a frame backlog on the robot).

    python3 ros2/adaptive_filter_node.py --ros-args -p config:=/path/to/config.yaml -p device:=cuda
"""
import os
import sys

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CompressedImage, Image
from std_msgs.msg import Int32MultiArray, String

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from lowlight_aruco import AdaptivePipeline  # noqa: E402


class AdaptiveFilterNode(Node):
    def __init__(self):
        super().__init__('lowlight_aruco_adaptive')
        config = self.declare_parameter('config', '').value or None
        device = self.declare_parameter('device', '').value or None
        use_raw = self.declare_parameter('use_raw', False).value

        self.get_logger().info('Loading pipeline (Zero-DCE++)...')
        self.pipe = AdaptivePipeline(config, device=device)
        self.get_logger().info('Pipeline ready, model on %s, target id %d'
                               % (self.pipe.zerodce.device, self.pipe.target_id))

        qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=1)
        if use_raw:
            self.create_subscription(Image, '/image_raw', self.raw_cb, qos)
        else:
            self.create_subscription(CompressedImage, '/image_raw/compressed', self.compressed_cb, qos)
        self.pub_img = self.create_publisher(Image, '~/enhanced', 1)
        self.pub_ids = self.create_publisher(Int32MultiArray, '~/ids', 10)
        self.pub_path = self.create_publisher(String, '~/path', 10)

    def compressed_cb(self, msg):
        bgr = cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_COLOR)
        if bgr is not None:
            self.process(bgr, msg.header)

    def raw_cb(self, msg):
        data = np.frombuffer(msg.data, np.uint8)
        if msg.encoding == 'mono8':
            bgr = cv2.cvtColor(data.reshape(msg.height, msg.width), cv2.COLOR_GRAY2BGR)
        elif msg.encoding in ('rgb8', 'bgr8'):
            bgr = data.reshape(msg.height, msg.width, 3)
            if msg.encoding == 'rgb8':
                bgr = cv2.cvtColor(bgr, cv2.COLOR_RGB2BGR)
        else:
            self.get_logger().warn('Unsupported encoding %s' % msg.encoding, throttle_duration_sec=5.0)
            return
        self.process(bgr, msg.header)

    def process(self, bgr, header):
        r = self.pipe.process(bgr)
        out = Image(header=header, height=r.enhanced.shape[0], width=r.enhanced.shape[1],
                    encoding='mono8', is_bigendian=0, step=r.enhanced.shape[1], data=r.enhanced.tobytes())
        self.pub_img.publish(out)
        self.pub_ids.publish(Int32MultiArray(data=r.ids))
        self.pub_path.publish(String(data=r.path))
        if self.pipe.target_id in r.ids:
            self.get_logger().info('Target id %d detected (%s path)' % (self.pipe.target_id, r.path),
                                   throttle_duration_sec=1.0)


def main():
    rclpy.init()
    node = AdaptiveFilterNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
