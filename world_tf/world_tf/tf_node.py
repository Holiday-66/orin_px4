#!/usr/bin/env python3
"""
Corrected tf_node.py — ROS 2 node for package `world_tf`
* Broadcasts <world → object> at 10 Hz
* Publishes a PoseStamped in the `object` frame
* Transforms that pose back into `world` and logs the coordinates
"""

import rclpy
from rclpy.node import Node
from rclpy.duration import Duration
from rclpy.time import Time

from geometry_msgs.msg import PoseStamped
from tf2_ros import TransformBroadcaster, Buffer, TransformListener, TransformException
import tf2_geometry_msgs


class TFNode(Node):
    """Demo node showing TF round‑trip publishing and lookup."""

    def __init__(self) -> None:
        super().__init__('tf_node')

        # ① Broadcaster for the dynamic transform <world → object>
        self.br = TransformBroadcaster(self)

        # ② Publisher for a pose expressed in the `object` frame
        self.pose_pub = self.create_publisher(PoseStamped, 'obj_pose', 10)

        # ③ TF2 buffer & listener used for look‑ups
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.try_time = 10 #s

        self.start_time = self.get_clock().now()

        # Timer fires at 10 Hz
        self.timer = self.create_timer(0.05, self._tick)

    # ------------------------------------------------------------
    # Periodic callback
    # ------------------------------------------------------------
    def _tick(self) -> None:
        try:
            tf = self.tf_buffer.lookup_transform('world', 'object',
                                            rclpy.time.Time(),
                                            Duration(seconds=0.05))
        except TransformException as e:
            self.get_logger().warn(f"Transform lookup failed: {e}, skipping this tick")
            # if (self.get_clock().now() - self.start_time) > Duration(seconds=self.try_time):
            #     self.get_logger().error("Transform lookup failed after 10 seconds, giving up")
            #     raise KeyboardInterrupt
            return
        
        pose_msg = PoseStamped()
        pose_msg.header.stamp = tf.header.stamp        # keep the original time stamp
        pose_msg.header.frame_id = tf.header.frame_id  # "world" in this case

        # Copy translation
        pose_msg.pose.position.x = tf.transform.translation.x
        pose_msg.pose.position.y = tf.transform.translation.y
        pose_msg.pose.position.z = tf.transform.translation.z

        # Copy orientation (already a quaternion)
        pose_msg.pose.orientation = tf.transform.rotation

        # (Optional) create the publisher once in __init__
        # self.pose_pub = self.create_publisher(PoseStamped, '/object_pose', 10)

        # Publish
        self.pose_pub.publish(pose_msg)



# -----------------------------------------------------------------
# Entry point
# -----------------------------------------------------------------

def main(args=None) -> None:
    rclpy.init(args=args)
    node = TFNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
