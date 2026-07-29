#!/usr/bin/env python3
import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy

from geometry_msgs.msg import PoseStamped, TransformStamped
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster


def quaternion_from_matrix(matrix):
    """Convert a rotation matrix to a quaternion in x, y, z, w order."""
    rotation = np.asarray(matrix, dtype=float)[:3, :3]
    quat = np.empty(4, dtype=float)
    trace = np.trace(rotation)

    if trace > 0.0:
        scale = 0.5 / np.sqrt(trace + 1.0)
        quat[3] = 0.25 / scale
        quat[0] = (rotation[2, 1] - rotation[1, 2]) * scale
        quat[1] = (rotation[0, 2] - rotation[2, 0]) * scale
        quat[2] = (rotation[1, 0] - rotation[0, 1]) * scale
    else:
        i = int(np.argmax(np.diag(rotation)))
        j, k = (i + 1) % 3, (i + 2) % 3
        scale = 2.0 * np.sqrt(1.0 + rotation[i, i] - rotation[j, j] - rotation[k, k])
        quat[i] = 0.25 * scale
        quat[3] = (rotation[k, j] - rotation[j, k]) / scale
        quat[j] = (rotation[j, i] + rotation[i, j]) / scale
        quat[k] = (rotation[k, i] + rotation[i, k]) / scale

    return quat


class OptitrackFrameNode(Node):
    """
    Relay OptiTrack/VRPN PoseStamped data into the existing mocap topic contract.

    The PX4 bridge already subscribes to /vicon/<drone>/<drone>, so this node
    preserves that topic and leaves the old Vicon receiver untouched.
    """

    def __init__(self):
        super().__init__("optitrack_frame_node")

        self.declare_parameter("drone_name", "ngd")
        self.declare_parameter("vrpn_pose_topic", "/vrpn_mocap/ngd/pose")
        self.declare_parameter("output_frame_id", "world")
        self.declare_parameter("drone_frame_id", "drone")
        self.declare_parameter("camera_frame_id", "camera")
        self.declare_parameter(
            "camera_rotation",
            [
                0.0, 0.0, 1.0,
                -1.0, 0.0, 0.0,
                0.0, -1.0, 0.0,
            ],
        )
        self.declare_parameter("camera_translation", [0.0, 0.0, 0.0])

        self.drone_name = self.get_parameter("drone_name").value
        self.output_frame_id = self.get_parameter("output_frame_id").value
        self.drone_frame_id = self.get_parameter("drone_frame_id").value
        self.camera_frame_id = self.get_parameter("camera_frame_id").value
        vrpn_pose_topic = self.get_parameter("vrpn_pose_topic").value
        output_topic = f"/vicon/{self.drone_name}/{self.drone_name}"

        self.pose_pub = self.create_publisher(PoseStamped, output_topic, 10)
        self.tf_broadcaster = TransformBroadcaster(self)
        self.static_tf_broadcaster = StaticTransformBroadcaster(self)
        vrpn_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )
        self.pose_sub = self.create_subscription(
            PoseStamped,
            vrpn_pose_topic,
            self.pose_callback,
            vrpn_qos,
        )

        self._broadcast_static_camera_tf()
        self.get_logger().info(
            f"Relaying OptiTrack pose {vrpn_pose_topic} -> {output_topic}"
        )

    def _broadcast_static_camera_tf(self):
        rotation = np.array(self.get_parameter("camera_rotation").value).reshape(3, 3)
        translation = self.get_parameter("camera_translation").value

        transform_matrix = np.eye(4)
        transform_matrix[:3, :3] = rotation
        transform_matrix[:3, 3] = translation
        quat = quaternion_from_matrix(transform_matrix)

        msg = TransformStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.drone_frame_id
        msg.child_frame_id = self.camera_frame_id
        msg.transform.translation.x = float(translation[0])
        msg.transform.translation.y = float(translation[1])
        msg.transform.translation.z = float(translation[2])
        msg.transform.rotation.x = float(quat[0])
        msg.transform.rotation.y = float(quat[1])
        msg.transform.rotation.z = float(quat[2])
        msg.transform.rotation.w = float(quat[3])
        self.static_tf_broadcaster.sendTransform(msg)

    def pose_callback(self, msg):
        now = self.get_clock().now().to_msg()

        pose_msg = PoseStamped()
        pose_msg.header.stamp = now
        pose_msg.header.frame_id = self.output_frame_id
        pose_msg.pose = msg.pose
        self.pose_pub.publish(pose_msg)

        tf_msg = TransformStamped()
        tf_msg.header.stamp = now
        tf_msg.header.frame_id = self.output_frame_id
        tf_msg.child_frame_id = self.drone_frame_id
        tf_msg.transform.translation.x = msg.pose.position.x
        tf_msg.transform.translation.y = msg.pose.position.y
        tf_msg.transform.translation.z = msg.pose.position.z
        tf_msg.transform.rotation = msg.pose.orientation
        self.tf_broadcaster.sendTransform(tf_msg)


def main(args=None):
    rclpy.init(args=args)
    node = OptitrackFrameNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
