#!/usr/bin/env python3
# frame_up/frame_up/frame_node.py
import rclpy
from rclpy.node import Node

from geometry_msgs.msg import PoseStamped, TransformStamped
from builtin_interfaces.msg import Time
from tf2_ros import TransformBroadcaster, StaticTransformBroadcaster

import motioncapture
import numpy as np
# from tf_transformations import quaternion_from_matrix
import numpy as np
def quaternion_from_matrix(M):
    """
    Convert a rotation matrix to a quaternion (x, y, z, w).
    M can be 3×3 or 4×4.  NumPy-only, no external deps.
    """
    R = np.asarray(M, dtype=float)[:3, :3]
    q = np.empty(4, dtype=float)
    trace = np.trace(R)
    if trace > 0.0:
        s = 0.5 / np.sqrt(trace + 1.0)
        q[3] = 0.25 / s
        q[0] = (R[2, 1] - R[1, 2]) * s
        q[1] = (R[0, 2] - R[2, 0]) * s
        q[2] = (R[1, 0] - R[0, 1]) * s
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2.0 * np.sqrt(1.0 + R[i, i] - R[j, j] - R[k, k])
        q[i] = 0.25 * s
        q[3] = (R[k, j] - R[j, k]) / s
        q[j] = (R[j, i] + R[i, j]) / s
        q[k] = (R[k, i] + R[i, k]) / s
    return q  # (x, y, z, w)

class FrameNode(Node):
    """
    Connects to a Vicon server via `motioncapture`, publishes the drone pose,
    and maintains the TF tree:  world --> drone --> camera
    """

    def __init__(self):
        super().__init__("frame_node")

        # ---- Parameters -----------------------------------------------------
        self.declare_parameter("hostname", "192.17.163.14")
        self.declare_parameter("drone_name", "drone")        # rigid-body name in Vicon
        # Fixed camera transform wrt drone (rotation as 3×3 row-major + translation)
        self.declare_parameter("camera_rotation",
                               [0.0, 0.0, 1.0,
                                -1.0, 0.0, 0.0,
                                0.0, -1.0, 0.0 ])
        self.declare_parameter("camera_translation", [0.0, 0.0, 0.0])

        hostname        = self.get_parameter("hostname").get_parameter_value().string_value
        self.drone_name = self.get_parameter("drone_name").get_parameter_value().string_value

        # ---- Vicon connection ----------------------------------------------
        self.get_logger().info(f"Connecting to Vicon server at {hostname} …")
        try:
            self.mc = motioncapture.connect("vicon", {"hostname": hostname})
        except Exception as e:
            self.get_logger().error(f"Failed to connect: {e}")
            raise SystemExit(1)
        self.get_logger().info("Connected to Vicon.")

        # ---- Publishers / TF Broadcasters -----------------------------------
        self.pose_pub  = self.create_publisher(PoseStamped, f"/vicon/{self.drone_name}/{self.drone_name}", 10)
        self.tf_broad  = TransformBroadcaster(self)
        self.static_tf = StaticTransformBroadcaster(self)

        # Broadcast static drone->camera once
        self._broadcast_static_camera_tf()

        # ---- Timer loop (matches Vicon ≈100–200 Hz) -------------------------
        self.timer = self.create_timer(0.01, self._spin_once)  # 100 Hz max

    # --------------------------------------------------------------------- #
    def _broadcast_static_camera_tf(self):
        rot = np.array(self.get_parameter("camera_rotation").value).reshape(3, 3)
        trans = self.get_parameter("camera_translation").value
        # Build 4×4 homogenous matrix
        T = np.eye(4)
        T[:3, :3] = rot
        T[:3, 3]  = trans
        q = quaternion_from_matrix(T)

        msg = TransformStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "drone"
        msg.child_frame_id  = "camera"
        msg.transform.translation.x, msg.transform.translation.y, msg.transform.translation.z = trans
        msg.transform.rotation.x, msg.transform.rotation.y, msg.transform.rotation.z, msg.transform.rotation.w = q
        self.static_tf.sendTransform(msg)
        self.get_logger().info("Published static drone→camera transform.")

    # --------------------------------------------------------------------- #
    def _spin_once(self):
        """
        Read the latest Vicon frame and broadcast world→drone TF + pose topic.
        """
        try:
            self.mc.waitForNextFrame()
            rb = self.mc.rigidBodies.get(self.drone_name)
            if rb is None:
                self.get_logger().warn(f"Rigid-body '{self.drone_name}' not found.")
                return
        except Exception as e:
            self.get_logger().error(f"Vicon read failed: {e}")
            return

        # PoseStamped message
        pose_msg = PoseStamped()
        now = self.get_clock().now().to_msg()
        pose_msg.header.stamp    = now
        pose_msg.header.frame_id = "world"
        pose_msg.pose.position.x = float(rb.position[0])
        pose_msg.pose.position.y = float(rb.position[1])
        pose_msg.pose.position.z = float(rb.position[2])
        pose_msg.pose.orientation.x = float(rb.rotation.x)
        pose_msg.pose.orientation.y = float(rb.rotation.y)
        pose_msg.pose.orientation.z = float(rb.rotation.z)
        pose_msg.pose.orientation.w = float(rb.rotation.w)
        self.pose_pub.publish(pose_msg)

        # TF message (world→drone)
        tf_msg = TransformStamped()
        tf_msg.header.stamp = now
        tf_msg.header.frame_id = "world"
        tf_msg.child_frame_id  = "drone"
        tf_msg.transform.translation.x = float(rb.position[0])
        tf_msg.transform.translation.y = float(rb.position[1])
        tf_msg.transform.translation.z = float(rb.position[2])
        tf_msg.transform.rotation.x = float(rb.rotation.x)
        tf_msg.transform.rotation.y = float(rb.rotation.y)
        tf_msg.transform.rotation.z = float(rb.rotation.z)
        tf_msg.transform.rotation.w = float(rb.rotation.w)
        self.tf_broad.sendTransform(tf_msg)


def main():
    rclpy.init()
    node = FrameNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == "__main__":
    main()
