
# --- allow this runner to import the shared modules one level up ---
import os as _os, sys as _sys  # noqa: E402
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "shared"))
_author__ = "Jaeyoung Lim"
__contact__ = "jalim@ethz.ch"

import rclpy
import numpy as np
from rclpy.node import Node
from rclpy.clock import Clock
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSHistoryPolicy, QoSDurabilityPolicy

from px4_msgs.msg import OffboardControlMode, TrajectorySetpoint, VehicleCommand, VehicleLocalPosition, VehicleStatus, VehicleAttitude, VehicleOdometry, VehicleRatesSetpoint
from px4_msgs.msg import Gripper, ActuatorServos
from geometry_msgs.msg import Vector3
import time

class OffboardControl(Node):

    def __init__(self):
        super().__init__('minimal_publisher')
        qos_profile = QoSProfile(
            reliability=QoSReliabilityPolicy.RMW_QOS_POLICY_RELIABILITY_BEST_EFFORT,
            durability=QoSDurabilityPolicy.RMW_QOS_POLICY_DURABILITY_TRANSIENT_LOCAL,
            history=QoSHistoryPolicy.RMW_QOS_POLICY_HISTORY_KEEP_LAST,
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
        # self.gripper = self.create_publisher(
        #     ActuatorServos, '/fmu/in/actuator_servos', qos_profile)

        # Create subscribers
        self.vehicle_local_position_subscriber = self.create_subscription(
            VehicleLocalPosition, '/fmu/out/vehicle_local_position', self.vehicle_local_position_callback, qos_profile)
        self.vehicle_status_subscriber = self.create_subscription(
            VehicleStatus, '/fmu/out/vehicle_status', self.vehicle_status_callback, qos_profile)
        self.vehicle_attitude_subscriber = self.create_subscription(
            VehicleAttitude, '/fmu/out/vehicle_attitude', self.vehicle_attitude_callback, qos_profile)
        self.vehicle_odometry_subscriber = self.create_subscription(
            VehicleOdometry, '/fmu/out/vehicle_odometry', self.vehicle_odometry_callback, qos_profile)
        self.servo_sub = self.create_subscription(
            Vector3, '/center_offset', self.servo_callback, 10) 

        # timer, 0.02s period
        self.timer = self.create_timer(1/50, self.timer_callback)

        # self.initial_point = np.array([0.0, 0.0, -0.7])  # Initialize current point
        self.path = []
        self.path_index = 0

        self.fly_state = "BOOT"
        self.state = [0, 0, 0] + [0, 0, 0] + [1, 0, 0, 0] + [0, 0, 0]
        self.locations = [
            np.array([0.0, 0.0, -0.7]),  # pre-takeoff location
            np.array([0.0, 0.0, -1.5]),  # Take-off location, assume it's "home"
            np.array([0.25, -0.25, -1.5]),  # Pick up location
            np.array([0.5, -0.5, -1.5]),  # Pick up
            np.array([0.75, -0.75, -1.5]),  
            np.array([1.0, -1.0, -1.5]),
            # np.array([1.0, 1.0, -1.5]),  # Drop off location
            # # np.array([1.0, 1.0, -0.8]),  # Drop off
            # # np.array([1.0, 1.0, -1.5]),
            # np.array([0.0, 0.0, -1.5])    # Return to home location
        ]

        
        self.location_index = 0  # Keep track of the current target location
        self.location_switch_interval = 200 # Number of timer callbacks to wait before switching to the next location
        self.location_counter = 0  # Counter to track the timing of switches
    
        # Initialize variables
        self.offboard_setpoint_counter = 0
        self.vehicle_local_position = VehicleLocalPosition()
        self.vehical_cmd_do_gripper = 0
        self.vehicle_status = VehicleStatus()

        #variable for visual servoing
        self.servo_err = np.zeros(3)          # update newest dx,dy,dz
        self.servo_ts  = self.get_clock().now()
        self.servo_active = False             # SERVOING trigger
        self.landing_alt  = -0.15             # landing thrashold (NED,z negative)



    def vehicle_local_position_callback(self, vehicle_local_position):
        """Callback function for vehicle_local_position topic subscriber."""
        self.vehicle_local_position = vehicle_local_position
    
    def servo_callback(self, msg: Vector3):
        # need to transform into ned
        if msg is None:
            self.get_logger().warn("Received None message in servo_callback")
            return
        self.servo_err[:] = [msg.x, msg.y, msg.z]
        self.servo_ts = self.get_clock().now()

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

    def interpolate_trajectory(self, start_point, end_point, steps=10):
        """Linearly interpolate between two points in 3D space."""
        # Generate a linear space from 0 to 1 with the number of steps
        t = np.linspace(0, 1, steps)
        # Interpolate x, y, z independently
        interpolated_points = start_point + np.outer(t, end_point - start_point)
        return interpolated_points
    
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

    def cmdloop_callback(self):
        # Publish offboard control modes
        offboard_msg = OffboardControlMode()
        offboard_msg.timestamp = int(Clock().now().nanoseconds / 1000)
        offboard_msg.position=True
        offboard_msg.velocity=False
        offboard_msg.acceleration=False
        self.publisher_offboard_mode.publish(offboard_msg)
        
        if self.nav_state == VehicleStatus.NAVIGATION_STATE_OFFBOARD and self.location_index < len(self.locations):
            if self.location_counter == 0:
                # Start a new interpolation if we're at the start of a waypoint
                self.path = self.interpolate_trajectory(self.current_point, self.locations[self.location_index], steps=self.location_switch_interval)
                self.path_index = 0

            # Send the current interpolated waypoint as the target position
            trajectory_msg = TrajectorySetpoint()
            current_target = self.path[self.path_index]
            trajectory_msg.position = [current_target[0], current_target[1], current_target[2]]
            self.publisher_trajectory.publish(trajectory_msg)

            # Move to the next point in the path
            self.path_index += 1

            if self.path_index >= len(self.path):
                self.current_point = self.locations[self.location_index]  # Update current point to the final destination
                self.location_index += 1  # Move to the next waypoint
                self.location_counter = 0  # Reset the counter
            else:
                self.location_counter += 1  # Increment the counter within the current interpolation

            if self.location_index >= len(self.locations):
                self.get_logger().info('Completed all waypoints.')
                self.land()
        else:
            # Ensure we're not sending commands if we're not in offboard mode or have completed the waypoints
            self.location_counter = 0
            self.location_index = 0

            # trajectory_msg = TrajectorySetpoint()
            # trajectory_msg.position[0] = self.radius * np.cos(self.theta)
            # trajectory_msg.position[1] = self.radius * np.sin(self.theta)
            # trajectory_msg.position[2] = -self.altitude
            # self.publisher_trajectory.publish(trajectory_msg)

            # self.theta = self.theta + self.omega * self.dt
    
    def move_to_position(self, target_position):
        """Move the vehicle to the target position.
        
        Arguments:
            target_position {float} -- 3D waypoint to arrive at
        """
        # Publish the offboard control msg
        self.publish_offboard_control_heartbeat_signal(pos=True, vel=False, body_rate=False)
        
        msg = TrajectorySetpoint()
        # NOTE: Publish pos in NED
        msg.position = [target_position[0], target_position[1], target_position[2]]
        msg.yaw = 0.0
        msg.timestamp = int(self.get_clock().now().nanoseconds/1000)
        self.trajectory_setpoint_publisher.publish(msg)
        # self.reached_initial_position = False

        # # Get the current position (ENU)
        # pos_curr = [self.state[0], self.state[1], self.state[2]]

        # # Calculate the distance to the initial position
        # dis = np.linalg.norm(np.array(pos_curr) - np.array(self.initial_pos))

        # if dis >= sensitivity:
        #     msg = TrajectorySetpoint()
        #     # NOTE: Publish pos after converting to NED
        #     msg.position = [self.initial_pos[0], -self.initial_pos[1], -self.initial_pos[2]]
        #     msg.yaw = 0.0
        #     msg.timestamp = int(self.get_clock().now().nanoseconds/1000)
        #     self.trajectory_setpoint_publisher.publish(msg)
        #     self.reached_initial_position = False
        # else:
        #     self.get_logger().info("Reached initial position. Starting trajectory tracking...")
        #     self.reached_initial_position = True
        #     self.t_0 = self.get_clock().now().nanoseconds / (10**9) # reset the time

    def move_gripper(self,target_position):  
        self.publish_vehicle_command(
        VehicleCommand.VEHICLE_CMD_DO_SET_ACTUATOR, param1 = target_position)
        self.get_logger().info('Gripper Moving to' + str(target_position))
        
    def servoing_step(self, k_xy=0.8, step_xy=0.15, descent_rate=0.1):
        """based on latest (dx,dy,dz) generate local set-point.
        k_xy        - 位置误差到目标位移的比例 (0~1)
        step_xy     - 单次允许的最大 xy 纠正 [m]
        descent_rate- 满足阈值后每步下沉量 [m] (NED坐标为负)
            """
        err = self.servo_err.copy()   # dx,dy,dz
        # --- XY 纠正 ---
        dx_cmd = np.clip(k_xy * err[0], -step_xy, step_xy)
        dy_cmd = np.clip(k_xy * err[1], -step_xy, step_xy)

        # 当前位置 (NED)
        px = self.vehicle_local_position.x
        py = self.vehicle_local_position.y
        pz = self.vehicle_local_position.z    # 注意 NED 下 z < 0

        # --- 高度逻辑 ---
        if abs(err[0]) < 0.03 and abs(err[1]) < 0.03:
            # 对准以后才允许下降
            dz_cmd = descent_rate            # 负值 → 向下
        else:
            dz_cmd = 0.0                     # 先把 XY 对准再下沉

        target = np.array([px + dx_cmd, py + dy_cmd, pz + dz_cmd])

        # 发送 set-point
        self.publish_offboard_control_heartbeat_signal(pos=True)
        sp = TrajectorySetpoint()
        sp.timestamp = int(self.get_clock().now().nanoseconds/1e3)
        sp.position  = [target[0], target[1], target[2]]
        sp.yaw       = 0.0
        self.trajectory_setpoint_publisher.publish(sp)

        # 若满足降落条件 -> 切 LAND
        if (abs(err[0]) < 0.02 and abs(err[1]) < 0.02
                and pz > self.landing_alt):      # NED z 负值更大
            # 继续下沉直到高度阈值
            pass
        elif pz >= self.landing_alt:
            self.fly_state = "LAND"  
    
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

    def timer_callback(self) -> None:
        """
        50 Hz 主循环：
        - heartbeat 维持 OFFBOARD
        - 状态机：BOOT → MISSION → SERVOING → LAND → DONE
        """
        # --------------------------------------------------
        # 0. 每次循环都要给 PX4 喂心跳，保持 Offboard
        # --------------------------------------------------
        self.publish_offboard_control_heartbeat_signal(pos=True)

        # --------------------------------------
        # 1. 发送 10 个虚拟 set-point 进入 OFFBOARD
        # --------------------------------------
        if self.fly_state == "BOOT":
            if self.offboard_setpoint_counter < 10:
                # 随便发一个当前位置 set-point
                sp = TrajectorySetpoint()
                sp.timestamp = int(self.get_clock().now().nanoseconds / 1e3)
                sp.position = [0.0, 0.0, -0.7]          # 起飞前姿势
                self.trajectory_setpoint_publisher.publish(sp)
                self.offboard_setpoint_counter += 1
                return

            elif self.offboard_setpoint_counter == 10:
                self.engage_offboard_mode()             # 切 OFFBOARD
                self.offboard_setpoint_counter += 1
                return

            elif self.offboard_setpoint_counter == 11:
                self.arm()                              # 解锁电机
                # 状态切到飞航点
                self.fly_state = "MISSION"
                self.offboard_setpoint_counter += 1
                self.get_logger().info(">>> BOOT 完成，进入 MISSION")
                return

        # --------------------------------------
        # 2. 按航点飞行
        # --------------------------------------
        if self.fly_state == "MISSION":
            target_wp = self.locations[self.location_index]
            self.move_to_position(target_wp)

            # 判断是否到达当前航点（0.25 m 内）
            curr = np.array([self.vehicle_local_position.x,
                            self.vehicle_local_position.y,
                            self.vehicle_local_position.z])
            if np.linalg.norm(curr - target_wp) < 0.25:
                self.location_index += 1
                self.get_logger().info(f"到达第 {self.location_index} 个航点")

                # 所有航点飞完，进入视觉伺服
                if self.location_index >= len(self.locations):
                    self.fly_state = "SERVOING"
                    self.get_logger().info(">>> 所有航点完成，进入 SERVOING")

            return   # 使命阶段本轮结束

        # --------------------------------------
        # 3. 视觉伺服：根据 (dx,dy,dz) 微调 + 下沉
        # --------------------------------------
        if self.fly_state == "SERVOING":
            # 若 (dx,dy,dz) 超时 0.2 s，暂不动作
            if (self.get_clock().now() - self.servo_ts).nanoseconds > 2e8:
                self.get_logger().warn("视觉数据超时，悬停等待…")
                return

            self.servoing_step()   # 见前文实现

            # 条件：高度 ≤ self.landing_alt (-0.15 m) → 切 LAND
            if self.vehicle_local_position.z >= self.landing_alt:
                self.fly_state = "LAND"
                self.get_logger().info(">>> SERVOING 完成，进入 LAND")

            return

        # --------------------------------------
        # 4. LAND → DISARM → DONE
        # --------------------------------------
        if self.fly_state == "LAND":
            self.land()               # 发布 PX4 NAV_LAND
            self.fly_state = "DISARM_WAIT"
            self.land_start_ts = self.get_clock().now()
            return

        if self.fly_state == "DISARM_WAIT":
            # 着陆 4 s 后自动解锁并退出
            if (self.get_clock().now() - self.land_start_ts).nanoseconds > 4e9:
                self.disarm()
                self.fly_state = "DONE"
                self.get_logger().info(">>> 着陆并解锁完成，任务结束")
            return



def main(args=None):
    rclpy.init(args=args)

    offboard_control = OffboardControl()

    rclpy.spin(offboard_control)

    offboard_control.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
