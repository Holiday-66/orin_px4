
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

        # self.status_sub = self.create_subscription(
        #     VehicleStatus,
        #     '/fmu/out/vehicle_status',
        #     self.vehicle_status_callback,
        #     qos_profile)
        # self.publisher_offboard_mode = self.create_publisher(OffboardControlMode, '/fmu/in/offboard_control_mode', qos_profile)
        # self.publisher_trajectory = self.create_publisher(TrajectorySetpoint, '/fmu/in/trajectory_setpoint', qos_profile)
        # timer_period = 0.02  # seconds
        # self.timer = self.create_timer(timer_period, self.cmdloop_callback)
        # self.dt = timer_period
        # self.declare_parameter('radius', 10.0)
        # self.declare_parameter('omega', 5.0)
        # self.declare_parameter('altitude', 5.0)
        # self.nav_state = VehicleStatus.NAVIGATION_STATE_MAX
        # self.arming_state = VehicleStatus.ARMING_STATE_DISARMED
        # # Note: no parameter callbacks are used to prevent sudden inflight changes of radii and omega 
        # # which would result in large discontinuities in setpoints
        # self.theta = 0.0
        # self.radius = self.get_parameter('radius').value
        # self.omega = self.get_parameter('omega').value
        # self.altitude = self.get_parameter('altitude').value

        # Create publishers
        self.offboard_control_mode_publisher = self.create_publisher(
            OffboardControlMode, '/fmu/in/offboard_control_mode', qos_profile)
        self.trajectory_setpoint_publisher = self.create_publisher(
            TrajectorySetpoint, '/fmu/in/trajectory_setpoint', qos_profile)
        self.vehicle_command_publisher = self.create_publisher(
            VehicleCommand, '/fmu/in/vehicle_command', qos_profile)
        self.vehicle_rates_setpoint_publisher = self.create_publisher(
            VehicleRatesSetpoint, '/fmu/in/vehicle_rates_setpoint', qos_profile)
        self.gripper = self.create_publisher(
            ActuatorServos, '/fmu/in/actuator_servos', qos_profile)

        # Create subscribers
        self.vehicle_local_position_subscriber = self.create_subscription(
            VehicleLocalPosition, '/fmu/out/vehicle_local_position', self.vehicle_local_position_callback, qos_profile)
        self.vehicle_status_subscriber = self.create_subscription(
            VehicleStatus, '/fmu/out/vehicle_status', self.vehicle_status_callback, qos_profile)
        self.vehicle_attitude_subscriber = self.create_subscription(
            VehicleAttitude, '/fmu/out/vehicle_attitude', self.vehicle_attitude_callback, qos_profile)
        # self.vehicle_odometry_subscriber = self.create_subscription(
        #     VehicleOdometry, '/fmu/out/vehicle_odometry', self.vehicle_odometry_callback, qos_profile)    

        # timer, 0.02s period
        self.timer = self.create_timer(1/50, self.timer_callback)

        # self.initial_point = np.array([0.0, 0.0, -0.7])  # Initialize current point
        self.path = []
        self.path_index = 0

        self.state = "IDLE"
        self.locations = [
            np.array([0.0, 0.0, -0.7]),  # pre-takeoff location
            np.array([0.0, 0.0, -1.6]),  # Take-off location, assume it's "home"
            np.array([0.05, 0.0, -1.59]),  # Take-off location, assume it's "home"
            np.array([0.0, 0.0, -1.58]),  # Take-off location, assume it's "home"
            np.array([0.0, 0.05, -1.57]),  # Take-off location, assume it's "home"
            np.array([0.0, 0.0, -1.56]),  # Take-off location, assume it's "home"
            np.array([0.0, 0.0, -1.55]),  # Take-off location, assume it's "home"
            np.array([0.05, 0.0, -1.54]),  # Take-off location, assume it's "home"
            np.array([0.0, 0.05, -1.53]),  # Take-off location, assume it's "home"
            np.array([0.0, 0.0, -1.53]),  # Take-off location, assume it's "home"
            np.array([0.05, -0.1, -1.53]),  # Pick up location
            np.array([0.05, -0.1, -1.53]),  # Pick up location
            np.array([0.1, -0.1, -1.52]),  # Pick up location
            np.array([0.1, -0.1, -1.52]),  # Pick up location
            np.array([0.1, -0.15, -1.52]),  # Pick up location
            np.array([0.1, -0.1, -1.5]),  # Pick up location
            np.array([0.15, -0.1, -0.75]),  # Pick up
            np.array([0.1, -0.1, -0.75]),  # Pick up
            np.array([0.1, -0.15, -0.75]),  # Pick up
            np.array([0.1, -0.1, -0.75]),  # Pick up
            np.array([0.15, -0.125, -0.75]),  # Pick up
            np.array([0.1, -0.1, -0.75]),  # Pick up
            np.array([0.15, -0.1, -0.75]),  # Pick up
            np.array([0.1, -0.1, -0.75]),  
            np.array([0.1, 0.0, -0.5]),
            np.array([0.1, 0.1, -0.5]),  # Drop off location
            # np.array([0.1, 0.1, -0.8]),  # Drop off
            np.array([0.0, 0.1, -0.5]),
            np.array([0.0, 0.0, -0.5])    # Return to home location
        ]

        
        self.location_index = 0  # Keep track of the current target location
        self.location_switch_interval = 200 # Number of timer callbacks to wait before switching to the next location
        self.location_counter = 0  # Counter to track the timing of switches
    
        # Initialize variables
        self.offboard_setpoint_counter = 0
        self.vehicle_local_position = VehicleLocalPosition()
        self.vehical_cmd_do_gripper = 0
        self.vehicle_status = VehicleStatus()

    def vehicle_local_position_callback(self, vehicle_local_position):
        """Callback function for vehicle_local_position topic subscriber."""
        self.vehicle_local_position = vehicle_local_position
    


    def vehicle_attitude_callback(self, vehicle_attitude):
        """Callback function for vehicle_attitude topic subscriber."""
        self.vehicle_attitude = vehicle_attitude

    # def vehicle_odometry_callback(self, vehicle_odometry):
    #     """Callback function for vehicle_odometry topic subscriber."""
    #     self.vehicle_odometry = vehicle_odometry
    #     # NED to ENU (not standard conversion, note y-axis)
    #     self.state[0] = vehicle_odometry.position[0]
    #     self.state[1] = -vehicle_odometry.position[1]
    #     self.state[2] = -vehicle_odometry.position[2]
    #     self.state[3] = vehicle_odometry.velocity[0]
    #     self.state[4] = -vehicle_odometry.velocity[1]
    #     self.state[5] = -vehicle_odometry.velocity[2]
    #     self.state[6] = vehicle_odometry.q[0]
    #     self.state[7] = vehicle_odometry.q[1]
    #     self.state[8] = -vehicle_odometry.q[2]
    #     self.state[9] = -vehicle_odometry.q[3]
    #     self.state[10] = vehicle_odometry.angular_velocity[0]
    #     self.state[11] = -vehicle_odometry.angular_velocity[1]
    #     self.state[12] = -vehicle_odometry.angular_velocity[2]

    def interpolate_trajectory(self, start_point, end_point, steps=10):
        """Linearly interpolate between two points in 3D space."""
        # Generate a linear space from 0 to 1 with the number of steps
        t = np.linspace(0, 1, steps)
        # Interpolate x, y, z independently
        interpolated_points = start_point + np.outer(t, end_point - start_point)
        return interpolated_points
    
    def vehicle_status_callback(self, vehicle_status):
        # # TODO: handle NED->ENU transformation
        # print("NAV_STATUS: ", msg.nav_state)
        # print("  - offboard status: ", VehicleStatus.NAVIGATION_STATE_OFFBOARD)
        # self.nav_state = msg.nav_state
        # self.arming_state = msg.arming_state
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
        """Callback function for the timer."""
        if self.offboard_setpoint_counter < 10:
            self.publish_offboard_control_heartbeat_signal(pos=True, vel=False, body_rate=False)
            self.offboard_setpoint_counter += 1

        if self.offboard_setpoint_counter >= 10 and self.offboard_setpoint_counter < 13:
            self.engage_offboard_mode()
            self.publish_offboard_control_heartbeat_signal(pos=True, vel=False, body_rate=False)
            self.get_logger().info("Moving to initial pos ...")
            self.offboard_setpoint_counter += 1

        if self.offboard_setpoint_counter >= 13 and self.offboard_setpoint_counter <=15:
            self.arm()
            self.publish_offboard_control_heartbeat_signal(pos=True, vel=False, body_rate=False)
            self.offboard_setpoint_counter += 1

        if self.vehicle_status.nav_state == VehicleStatus.NAVIGATION_STATE_OFFBOARD:
            # todo: CHANGE TO sequential waypoits
            if (self.offboard_setpoint_counter > (15 + 100*(self.location_index+1))) and (self.offboard_setpoint_counter < (15 + 100*(self.location_index+2))):
                if self.location_index < len(self.locations):
                    # send to the first waypoint after 100 steps, 2s
                    self.move_to_position(self.locations[self.location_index]) 
                    #self.move_gripper(0)
                    print (" ")

            if self.offboard_setpoint_counter == (15 + 100*(self.location_index+2)):
                self.location_index += 1
                self.publish_vehicle_command(
                VehicleCommand.VEHICLE_CMD_DO_SET_ACTUATOR, param1 = -1.0) # grasp for ROSE
                print (900.0 + 150*self.location_index)
                self.get_logger().info('Starting ' +str(self.location_index) + 'th waypoints.')
                
            # land and exit
            if self.location_index >= len(self.locations):
                self.get_logger().info('Completed all waypoints.')
                self.publish_vehicle_command(
                VehicleCommand.VEHICLE_CMD_DO_SET_ACTUATOR, param1 = 1.0) # release for ROSE
                self.land()
                #self.move_gripper(1)
                time.sleep(2)
                self.disarm()
                exit(0)

         
            self.offboard_setpoint_counter += 1

            # if self.reached_initial_position:
            #     # self.publish_ref_setpoint(level='vel', mpc=True, ind=10, verbose=True)
            #     self.publish_vehicle_rates_setpoint(ind=1, verbose=True)
            # else:
            #     self.move_to_initial_position()
        self.publish_offboard_control_heartbeat_signal(pos=True, vel=False, body_rate=False) # keep sending hearbeat to maintain offboard mode


def main(args=None):
    rclpy.init(args=args)

    offboard_control = OffboardControl()

    rclpy.spin(offboard_control)

    offboard_control.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
