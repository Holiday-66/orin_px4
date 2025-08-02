#!/usr/bin/env python
############################################################################
#
#   Copyright (C) 2022 PX4 Development Team. All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions
# are met:
#
# 1. Redistributions of source code must retain the above copyright
#    notice, this list of conditions and the following disclaimer.
# 2. Redistributions in binary form must reproduce the above copyright
#    notice, this list of conditions and the following disclaimer in
#    the documentation and/or other materials provided with the
#    distribution.
# 3. Neither the name PX4 nor the names of its contributors may be
#    used to endorse or promote products derived from this software
#    without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
# "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
# LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS
# FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE
# COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT,
# INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING,
# BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS
# OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED
# AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
# LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN
# ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
# POSSIBILITY OF SUCH DAMAGE.
#
############################################################################

__author__ = "Jaeyoung Lim"
__contact__ = "jalim@ethz.ch"

import rclpy
import numpy as np
from rclpy.node import Node
from rclpy.clock import Clock
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSHistoryPolicy, QoSDurabilityPolicy

from px4_msgs.msg import OffboardControlMode
from px4_msgs.msg import TrajectorySetpoint
from px4_msgs.msg import VehicleStatus

import pickle


class OffboardControl(Node):

    def __init__(self):
        super().__init__('minimal_publisher')
        qos_profile = QoSProfile(
            reliability=QoSReliabilityPolicy.RMW_QOS_POLICY_RELIABILITY_BEST_EFFORT,
            durability=QoSDurabilityPolicy.RMW_QOS_POLICY_DURABILITY_TRANSIENT_LOCAL,
            history=QoSHistoryPolicy.RMW_QOS_POLICY_HISTORY_KEEP_LAST,
            depth=1
        )

        self.status_sub = self.create_subscription(
            VehicleStatus,
            '/fmu/out/vehicle_status',
            self.vehicle_status_callback,
            qos_profile)
        self.publisher_offboard_mode = self.create_publisher(OffboardControlMode, '/fmu/in/offboard_control_mode', qos_profile)
        self.publisher_trajectory = self.create_publisher(TrajectorySetpoint, '/fmu/in/trajectory_setpoint', qos_profile)
        timer_period = 0.02  # seconds
        self.timer = self.create_timer(timer_period, self.cmdloop_callback)

        self.nav_state = VehicleStatus.NAVIGATION_STATE_MAX
        self.dt = timer_period
        self.currentTime = 0
        # self.theta = 0.0
        # self.radius = 10.0
        # self.omega = 0.5

        # load trajectory file
        fileName = ['/home/xavier_px4_ws/src/px4_xavier_py/px4_xavier_py/traj_pp_curv_0.4-0.6.pkl' ]
        # fileName = ['/home/sheng/ws_sensor_combined/src/px4-offboard/px4_offboard/traj_pp/traj_pp_spd2mps_curv_0.4-0.6.pkl' ]
        # fileName = ['/home/sheng/ws_sensor_combined/src/px4-offboard/px4_offboard/traj_pp/traj_pp_spd3mps_curv_0.4-0.6.pkl' ]
        fileName = ' '.join(fileName)
        
        with open(fileName,'rb') as f:  
            x_poly, y_poly, z_poly = pickle.load(f) 
        
        # save the x,y,z poly into self.
        self.x_poly = x_poly
        self.y_poly = y_poly
        self.z_poly = z_poly
 
    def vehicle_status_callback(self, msg):
        # TODO: handle NED->ENU transformation
        print("NAV_STATUS: ", msg.nav_state)
        print("  - offboard status: ", VehicleStatus.NAVIGATION_STATE_OFFBOARD)
        self.nav_state = msg.nav_state

    def cmdloop_callback(self):
        # if self.currentTime <= 14.0: # only send out command within the time horizon of the trajectory
        if self.currentTime <= 2.0: # only fly for 2 seconds
            # Publish offboard control modes
            offboard_msg = OffboardControlMode()
            offboard_msg.timestamp = int(Clock().now().nanoseconds / 1000)
            offboard_msg.position=True
            offboard_msg.velocity=False
            offboard_msg.acceleration=False
            self.publisher_offboard_mode.publish(offboard_msg)
            if self.nav_state == VehicleStatus.NAVIGATION_STATE_OFFBOARD:

                trajectory_msg = TrajectorySetpoint()
                
                # change to piecewise polynomial trajectory
                trajectory_msg.position[0] = self.x_poly(self.currentTime)
                trajectory_msg.position[1] = self.y_poly(self.currentTime)
                trajectory_msg.position[2] = -0.5

                # supply velocity information as feedforward
                if offboard_msg.velocity == True:
                    trajectory_msg.velocity[0] = self.x_poly(self.currentTime, nu=1)
                    trajectory_msg.velocity[1] = self.y_poly(self.currentTime, nu=1)
                    trajectory_msg.velocity[2] = 0
                
                # trajectory_msg.position[0] = self.radius * np.cos(self.theta)
                # trajectory_msg.position[1] = self.radius * np.sin(self.theta)
                # trajectory_msg.position[2] = -5.0


                self.publisher_trajectory.publish(trajectory_msg)

                self.currentTime = self.currentTime + self.dt


def main(args=None):
    rclpy.init(args=args)

    offboard_control = OffboardControl()

    rclpy.spin(offboard_control)

    offboard_control.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()