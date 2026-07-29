#!/usr/bin/env python3

# --- allow this runner to import the shared modules one level up ---
import os as _os, sys as _sys  # noqa: E402
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from px4_msgs.msg import OffboardControlMode, TrajectorySetpoint, VehicleCommand, VehicleLocalPosition, VehicleStatus, VehicleAttitude, VehicleOdometry, VehicleRatesSetpoint
from scipy.spatial.transform import Rotation

import numpy as np

import time
from parameters.ROSE_params import quad_params
# from parameters.george_params import quad_params

# from quadrotor_mpc import QuadMPC # MPC
from control.quadrotor_geoCtrl import QuadGeoCtrl # geometric control

# from traj.circular_traj  import CircularTraj
# from traj.throw_traj import ThrowTraj
from traj.waypoint_traj import WaypointTraj
# from traj.hover_traj  import HoverTraj
# from traj.polynomial_traj import Polynomial 
# from traj.speed_traj import ConstantSpeed

from geometry_msgs.msg import PoseStamped


import sys

import traceback # for debugging

from rclpy.task import Future            # available in Humble

def wait_for_message(msg_type, node, topic, timeout=None, qos_profile=10):
    """
    Subscribe once to *topic* and block until the first message arrives
    or *timeout* (seconds) expires. Returns the message or None.
    """
    future = Future()

    # ❶ temporary subscription
    sub = node.create_subscription(
        msg_type, topic,
        lambda msg: (not future.done()) and future.set_result(msg),
        qos_profile
    )

    start = node.get_clock().now()
    while rclpy.ok():
        rclpy.spin_once(node, timeout_sec=0.1)
        if future.done():                      # got a message
            node.destroy_subscription(sub)    # clean up
            return future.result()
        if timeout is not None:
            elapsed = (node.get_clock().now() - start).nanoseconds / 1e9
            if elapsed >= timeout:
                node.get_logger().error(f'Timed out waiting for {topic}')
                node.destroy_subscription(sub)
                return None

class OffboardControl(Node):
    """Node for controlling a vehicle in offboard mode."""

    def __init__(self) -> None:
        super().__init__('offboard_control_takeoff_and_land')

        # Configure QoS profile for publishing and subscribing
        qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )

        # Create publishers
        self.offboard_control_mode_publisher = self.create_publisher(
            OffboardControlMode, '/fmu/in/offboard_control_mode', qos_profile)
        self.trajectory_setpoint_publisher = self.create_publisher(
            TrajectorySetpoint, '/fmu/in/trajectory_setpoint', qos_profile)
        self.vehicle_command_publisher = self.create_publisher(
            VehicleCommand, '/fmu/in/vehicle_command', qos_profile)
        self.vehicle_rates_setpoint_publisher = self.create_publisher(
            VehicleRatesSetpoint, '/fmu/in/vehicle_rates_setpoint', qos_profile)

        # Create subscribers
        self.vehicle_local_position_subscriber = self.create_subscription(
            VehicleLocalPosition, '/fmu/out/vehicle_local_position', self.vehicle_local_position_callback, qos_profile)
        self.vehicle_status_subscriber = self.create_subscription(
            VehicleStatus, '/fmu/out/vehicle_status', self.vehicle_status_callback, qos_profile)
        self.vehicle_attitude_subscriber = self.create_subscription(
            VehicleAttitude, '/fmu/out/vehicle_attitude', self.vehicle_attitude_callback, qos_profile)
        self.vehicle_odometry_subscriber = self.create_subscription(
            VehicleOdometry, '/fmu/out/vehicle_odometry', self.vehicle_odometry_callback, qos_profile)
        # self.obj_pose_sub = self.create_subscription(
        #     PoseStamped, 'obj_pose', self.obj_pose_callback, 10)

        # Initialize variables
        self.offboard_setpoint_counter = 0
        self.vehicle_local_position = VehicleLocalPosition()
        self.vehicle_status = VehicleStatus()
        self.mission_accomplished = False # turn to True after the trajectory finishes tracking 
        # self.hover_triggered = False  # 悬停触发
        self.landing_altitude = 0.35    # 着陆高度阈值

        # Defining the OPC problem and the ref. trajecctory
        self.get_logger().info("Initializing geoemtric controller...")

        # control rate
        # Pos: 20 hz vel: 50 hz rates: 250 hz
        self.control_frequency = quad_params['dt'] # geometric control, with body_rates interface

        # set the throw relevant parameters
        self.h0=1.5 # height, with controller handling ball offset
        # self.h0=1.65 # height with offset
        self.vy0=1
        self.vx0=1
        self.T0 = (self.vy0 + np.sqrt(self.vy0**2 + 2 * 9.8 * self.h0))/9.8

        self.target_offset = 1
    
        # throw maneuver configuration
        # self.trajectory = ThrowTraj(h0 = self.h0, vy0=self.vy0, vx0=self.vx0, target_x=self.target_offset)
        
        # circular trajectory configuration
        # self.trajectory = CircularTraj(radius=1,freq=0.2)
        # self.trajectory = WaypointTraj(
        #     waypoints=[
        #     [0, 0, 0.2],    # 起飞点
        #     [1.0, 1.0, 1.0],    # 目标位置
        #     [1.0, 1.0, 2.0]     # 悬停点
        # ],
        #     max_speed=1.0,
        #     hover_duration=5.0
        # )

        # self.trajectory = WaypointTraj(h0 = self.h0, vy0=self.vy0, vx0=self.vx0,
        #                                target_x=self.target_offset, target_y=self.target_offset)
        

        msg = wait_for_message(PoseStamped, self, '/obj_pose', 5.0)
        if msg is None:
            self.get_logger().error("Failed to receive object pose message.")
            sys.exit(1)
        obj_pose = msg.pose.position

        print(f"initial position (ENU) is= {obj_pose}")
        self.trajectory = WaypointTraj(h0 = 1.5, vy0=self.vy0, vx0=self.vx0,
                                       target_x=obj_pose.x, target_y=obj_pose.y)

        # initialize the geometric controller
        self.controller = QuadGeoCtrl(quad_params, logging=True, L1thrust=True, offset=[0,0,0])
        initState = self.trajectory.update(0)
        self.initialReferencePosition = initState['x']
        self.t_0 = self.get_clock().now().nanoseconds / 10**9
        self.initial_waypoint = self.get_initiliazation_pos()
        print(f"initial position (ENU) is= {self.initial_waypoint}")
        self.get_logger().info("geometric controller initialized.")


        self.state = [0, 0, 0] + [0, 0, 0] + [1, 0, 0, 0] + [0, 0, 0]
        self.reached_initial_waypoint = False

        print("\nPress ENTER to start control timer...")
        input()  # Wait for user to press Enter

        # configure the sampling time
        self.timer = self.create_timer(self.control_frequency, self.timer_callback)

    # def obj_pose_callback(self, pose_msg):
    #     """Callback function for the object pose subscriber."""
    #     # Convert the PoseStamped message to a numpy array
    #     self.obj_pos = np.array([
    #         pose_msg.pose.position.x,
    #         pose_msg.pose.position.y,
    #         pose_msg.pose.position.z
    #     ])
    #     self.obj_ori = np.array([
    #         pose_msg.pose.orientation.x,
    #         pose_msg.pose.orientation.y,
    #         pose_msg.pose.orientation.z,
    #         pose_msg.pose.orientation.w
    #     ])

    def vehicle_local_position_callback(self, vehicle_local_position):
        """Callback function for vehicle_local_position topic subscriber."""
        self.vehicle_local_position = vehicle_local_position

    def vehicle_attitude_callback(self, vehicle_attitude):
        """Callback function for vehicle_attitude topic subscriber."""
        self.vehicle_attitude = vehicle_attitude

    def vehicle_odometry_callback(self, vehicle_odometry):
        """Callback function for vehicle_odometry topic subscriber."""
        self.vehicle_odometry = vehicle_odometry
        # NED to ENU (not standard conversion, note y-axis)
        self.state[0] = vehicle_odometry.position[0]
        self.state[1] = -vehicle_odometry.position[1]
        self.state[2] = -vehicle_odometry.position[2]
        self.state[3] = vehicle_odometry.velocity[0]
        self.state[4] = -vehicle_odometry.velocity[1]
        self.state[5] = -vehicle_odometry.velocity[2]
        self.state[6] = vehicle_odometry.q[0]
        self.state[7] = vehicle_odometry.q[1]
        self.state[8] = -vehicle_odometry.q[2]
        self.state[9] = -vehicle_odometry.q[3]
        self.state[10] = vehicle_odometry.angular_velocity[0]
        self.state[11] = -vehicle_odometry.angular_velocity[1]
        self.state[12] = -vehicle_odometry.angular_velocity[2]


    def _ENU_to_NED(self, state_enu):
        state_ned = [0] * 13
        # ENU to NED (Non-standard conversion, note y-axis)
        state_ned[0] = state_enu[0]
        state_ned[1] = -state_enu[1]
        state_ned[2] = -state_enu[2]
        state_ned[3] = state_enu[3]
        state_ned[4] = -state_enu[4]
        state_ned[5] = -state_enu[5]
        state_ned[6] = state_enu[6]
        state_ned[7] = state_enu[7]
        state_ned[8] = -state_enu[8]
        state_ned[9] = -state_enu[9]
        state_ned[10] = state_enu[10]
        state_ned[11] = -state_enu[11]
        state_ned[12] = -state_enu[12]
        return state_ned

    def vehicle_status_callback(self, vehicle_status):
        """Callback function for vehicle_status topic subscriber."""
        self.vehicle_status = vehicle_status

    def arm(self):
        """Send an arm command to the vehicle."""
        self.publish_vehicle_command(
            VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, param1=1.0)
        self.get_logger().info('Arm command sent')

    def disarm(self):
        """Send a disarm command to the vehicle."""
        self.publish_vehicle_command(
            VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, param1=0.0)
        self.get_logger().info('Disarm command sent')

    def engage_offboard_mode(self):
        """Switch to offboard mode."""
        self.publish_vehicle_command(
            VehicleCommand.VEHICLE_CMD_DO_SET_MODE, param1=1.0, param2=6.0)
        self.get_logger().info("Switching to offboard mode")

    def land(self):
        """Switch to land mode."""
        self.publish_vehicle_command(VehicleCommand.VEHICLE_CMD_NAV_LAND)
        self.get_logger().info("Switching to land mode")

    def publish_offboard_control_heartbeat_signal(self, pos=False, vel=False,body_rate=False):
        """Publish the offboard control mode."""
        msg = OffboardControlMode()
        msg.position = pos
        msg.velocity = vel
        msg.acceleration = False
        msg.attitude = False
        msg.body_rate = body_rate
        msg.timestamp = int(self.get_clock().now().nanoseconds/1000)
        self.offboard_control_mode_publisher.publish(msg)
    
    def get_initiliazation_pos(self):
        ref = self.initialReferencePosition.reshape(3,)
        print(ref)
        pos_ref = [ref[0], ref[1], ref[2]] # reference is in stardard ENU
        return pos_ref

    def move_to_initial_waypoint(self, sensitivity=0.3):
        """Move the vehicle to the initial position.
        
        Arguments:
            sensitivity {float} -- Sensitivity for the distance to the initial position. Default is 0.3
        """
        # Publish the offboard control msg
        self.publish_offboard_control_heartbeat_signal(pos=True, vel=False, body_rate=False)

        # Get the current position (ENU)
        pos_curr = [self.state[0], self.state[1], self.state[2]]

        # Calculate the distance to the initial position
        dis = np.linalg.norm(np.array(pos_curr) - np.array(self.initial_waypoint))

        if dis >= sensitivity:
            msg = TrajectorySetpoint()
            # NOTE: Publish pos after converting to NED (Sheng, not sure why the term in the middle is flipped too)
            msg.position = [self.initial_waypoint[0], -self.initial_waypoint[1], -self.initial_waypoint[2]]
            msg.yaw = 0.0
            msg.timestamp = int(self.get_clock().now().nanoseconds/1000)
            self.trajectory_setpoint_publisher.publish(msg)
            self.reached_initial_waypoint = False
        else:
            self.get_logger().info("Reached initial position. Starting trajectory tracking...")
            self.reached_initial_waypoint = True
            self.t_0 = self.get_clock().now().nanoseconds / (10**9) # reset the time

    def geometric_tracking_control(self):
        # Note: the above calculation is suitable for actual vehicle, not for SITL
        # 0.3 is the ratio of throttle needed to get ROSE drone (no ROSE, just done) to hover 
        thrust_max = quad_params['thrust_max']
        # thrust_max = 46.648 # hardcoded for ROSE drone

        # Publish the offboard control msg
        self.publish_offboard_control_heartbeat_signal(pos=False, vel=False, body_rate=True)

        # Get the current time and index
        self.t = (self.get_clock().now().nanoseconds / (10**9)) - self.t_0
        # self.index, _ = divmod(self.t, self.discretization)

        if self.t <= self.trajectory.t_final:
            # evaluate trajectory and get flatoutputs
            flat_output = self.trajectory.update(self.t)

            # get vehicle states
            x = self.state # may need to set it to the format acceptable by the geometric controller

            # start_time = time.perf_counter() # timer
            # call geometric controller
            control_input= self.controller.update(self.t, x, flat_output)
            f_cmd = control_input['cmd_thrust'][0]
            w_cmd = control_input['cmd_w'].flatten()

            # end_time = time.perf_counter() # timer
            # print(f"geometric control computation time ={end_time - start_time: .6f} seconds") # around 1 ms on Sheng's laptop

            thrust_ratio = [0.0, 0.0, -f_cmd/thrust_max] # convert to ratio

            # transition command from ENU to "NED"
            # w_cmd[0] = w_cmd[0]
            w_cmd[1] = -w_cmd[1]
            w_cmd[2] = -w_cmd[2]            

            """Publish the trajectory setpoint."""
            msg = VehicleRatesSetpoint()
            msg.roll = w_cmd[0]
            msg.pitch = w_cmd[1]
            msg.yaw = w_cmd[2]
            msg.thrust_body = thrust_ratio
            msg.timestamp = int(self.get_clock().now().nanoseconds/1000)
            self.vehicle_rates_setpoint_publisher.publish(msg)

        else:
            self.get_logger().info("Reached the end of the trajectory. Landing the vehicle...")
            self.mission_accomplished = True
        
        return self.t # export the current time

    def publish_vehicle_command(self, command, **params) -> None:
        """Publish a vehicle command."""
        msg = VehicleCommand()
        msg.command = command
        msg.param1 = params.get("param1", 0.0)
        msg.param2 = params.get("param2", 0.0)
        msg.param3 = params.get("param3", 0.0)
        msg.param4 = params.get("param4", 0.0)
        msg.param5 = params.get("param5", 0.0)
        msg.param6 = params.get("param6", 0.0)
        msg.param7 = params.get("param7", 0.0)
        msg.target_system = 1
        msg.target_component = 1
        msg.source_system = 1
        msg.source_component = 1
        msg.from_external = True
        msg.timestamp = int(self.get_clock().now().nanoseconds/1000)
        self.vehicle_command_publisher.publish(msg)
    
    def move_gripper(self, target_position):  
        # target_position range: -1 to 1
        # ROSE
        # close: 1.0
        # open: -1.0
        self.publish_vehicle_command(
        VehicleCommand.VEHICLE_CMD_DO_SET_ACTUATOR, param1 = target_position)
        self.get_logger().info('Gripper Moving to' + str(target_position))
      

    def timer_callback(self) -> None:
        # Phase 1: 基础准备
        if self.offboard_setpoint_counter < 141:
            self.publish_offboard_control_heartbeat_signal(pos=True, vel=False, body_rate=False)

        # Phase 2: 模式切换
        if 20 <= self.offboard_setpoint_counter <= 30:
            self.engage_offboard_mode()
            self.publish_offboard_control_heartbeat_signal(pos=True, vel=False, body_rate=False)

        # Phase 3: 解锁
        if 30 < self.offboard_setpoint_counter <= 40:
            self.arm()
            self.publish_offboard_control_heartbeat_signal(pos=True, vel=False, body_rate=False)

        # Phase 4: 抓取器控制
        if 40 < self.offboard_setpoint_counter <= 140:
            self.move_gripper(-1.0)  # 关闭抓取器
            self.publish_offboard_control_heartbeat_signal(pos=True, vel=False, body_rate=False)

        # Phase 5: 轨迹跟踪
        if self.offboard_setpoint_counter > 140 and \
           self.vehicle_status.nav_state == VehicleStatus.NAVIGATION_STATE_OFFBOARD:
            
            if self.reached_initial_waypoint:
                t_now = self.geometric_tracking_control()
                self.move_gripper(1.0)
                # 在悬停阶段打开抓取器
                if self.trajectory.t_moving < t_now <= self.trajectory.t_final:
                    self.move_gripper(1.0)
            else:
                self.move_to_initial_waypoint()
                if self.offboard_setpoint_counter == 141:
                    self.get_logger().info("Moving to initial waypoint ...")

        # Phase 6: 着陆处理
        if self.mission_accomplished:
            self.get_logger().info("Reached final waypoint. Landing...")
            self.land()
            # 根据实际高度判断着陆完成
            if self.vehicle_local_position.z < self.landing_altitude:
                self.move_gripper(-1.0)
                print('Gripper Locked')
                print('Disarm manually when safe')
                exit(0)

        self.offboard_setpoint_counter += 1

def main(args=None) -> None:
    print('Starting offboard control node...')
    rclpy.init(args=args)
    offboard_control = OffboardControl()
    rclpy.spin(offboard_control)
    offboard_control.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        print("An error occurred:", e)
        traceback.print_exc()  # This prints the stack trace
