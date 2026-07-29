# Copyright 2016 Open Source Robotics Foundation, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

__author__ = "Junjie Gao"

import rclpy
from rclpy.node import Node
from px4_msgs.msg import VehicleOdometry
from px4_msgs.msg import VehicleCommand
from geometry_msgs.msg import PoseStamped
# from vicon_receiver.msg import Position


class PX4AndXavier(Node):

    def __init__(self):
        super().__init__('px4_xavier')

        self.odom_pub = self.create_publisher(VehicleOdometry, '/fmu/in/vehicle_visual_odometry', 10)
        self.mocap_sub = self.create_subscription(PoseStamped, '/vicon/ngd/ngd', self.vicon_callback, 10)
        # self.command_pub = self.create_publisher(VehicleCommand, '/fmu/in/vehicle_command', 10)
        # self.mocap_sub = self.create_subscription(Position, '/vicon/ngd/ngd', self.vicon_callback, 10)
    def vicon_callback(self, msg):
        # Msg to publish
        vehicle_odom = VehicleOdometry()

        # vehicle_command = VehicleCommand()

        # vehicle_command.command = 179
        # vehicle_command.param1 = 0.0
        # vehicle_command.param2 = 0.0
        # vehicle_command.param3 = 0.0
        # vehicle_command.param4 = 0.0
        # vehicle_command.param5 = 44.789
        # vehicle_command.param6 = 66.783
        # vehicle_command.param7 = 0.0


        stamp = msg.header.stamp
        timestamp_sample = stamp.sec * 1000000 + stamp.nanosec // 1000
        if timestamp_sample == 0:
            timestamp_sample = self.get_clock().now().nanoseconds // 1000

        vehicle_odom.timestamp = self.get_clock().now().nanoseconds // 1000
        vehicle_odom.timestamp_sample = timestamp_sample

        vehicle_odom.pose_frame = VehicleOdometry.POSE_FRAME_NED

        # Position [x, y, z] in meters
        px = msg.pose.position.x
        py = msg.pose.position.y
        pz = msg.pose.position.z

        # px = msg.x_trans
        # py = msg.y_trans
        # pz = msg.z_trans
        # vehicle_odom.position = [-py, px, pz] # NWU to ENU
        vehicle_odom.position = [px, -py, -pz] # NWU to NED

        # Orinetation [w, x, y, z]
        ox = msg.pose.orientation.x
        oy = msg.pose.orientation.y
        oz = msg.pose.orientation.z
        ow = msg.pose.orientation.w

        # ox = msg.x_rot
        # oy = msg.y_rot
        # oz = msg.z_rot
        # ow = msg.w
        # vehicle_odom.q = [ow, -oy, ox, oz] # NWU to ENU
        vehicle_odom.q = [ow, ox, -oy, -oz] # NWU to NED

        # Other parameters
        vehicle_odom.velocity_frame = VehicleOdometry.VELOCITY_FRAME_NED
        vehicle_odom.velocity = [0.0, 0.0, 0.0] # in m/s
        vehicle_odom.angular_velocity = [0.0, 0.0, 0.0] # in body-fixed frame (rad/s)
        vehicle_odom.position_variance = [0.0, 0.0, 0.0]
        vehicle_odom.orientation_variance = [0.0, 0.0, 0.0]
        vehicle_odom.velocity_variance = [0.0, 0.0, 0.0]
        vehicle_odom.quality = 100

        # Publish
        self.odom_pub.publish(vehicle_odom)
        # self.command_pub.publish(vehicle_command)

def main(args=None):
    rclpy.init(args=args)
    px4andxavier = PX4AndXavier()
    rclpy.spin(px4andxavier)
    px4andxavier.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
