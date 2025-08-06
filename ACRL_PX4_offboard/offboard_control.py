_author__ = "Jaeyoung Lim"
__contact__ = "jalim@ethz.ch"

import rclpy
import numpy as np
from rclpy.node import Node
from rclpy.clock import Clock
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSHistoryPolicy, QoSDurabilityPolicy

from px4_msgs.msg import OffboardControlMode
from px4_msgs.msg import TrajectorySetpoint
from px4_msgs.msg import VehicleStatus
from px4_msgs.msg import VehicleCommand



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
        self.dt = timer_period
        self.declare_parameter('radius', 10.0)
        self.declare_parameter('omega', 5.0)
        self.declare_parameter('altitude', 5.0)
        self.nav_state = VehicleStatus.NAVIGATION_STATE_MAX
        self.arming_state = VehicleStatus.ARMING_STATE_DISARMED
        # Note: no parameter callbacks are used to prevent sudden inflight changes of radii and omega 
        # which would result in large discontinuities in setpoints
        self.theta = 0.0
        self.radius = self.get_parameter('radius').value
        self.omega = self.get_parameter('omega').value
        self.altitude = self.get_parameter('altitude').value

        self.current_point = np.array([0.0, 0.0, -0.7])  # Initialize current point
        self.path = []
        self.path_index = 0

        self.state = "IDLE"
        self.locations = [
            np.array([0.0, 0.0, -1.5]),  # Take-off location, assume it's "home"
            np.array([1.0, -1.0, -1.5]),  # Pick up location
            np.array([1.0, -1.0, -0.75]),  # Pick up
            np.array([1.0, -1.0, -1.5]),  
            np.array([1.0, 0.0, -1.5]),
            np.array([1.0, 1.0, -1.5]),  # Drop off location
            np.array([1.0, 1.0, -0.8]),  # Drop off
            np.array([1.0, 1.0, -1.5]),
            np.array([0.0, 0.0, -1.5])    # Return to home location
        ]
        
        self.location_index = 0  # Keep track of the current target location
        self.location_switch_interval = 200 # Number of timer callbacks to wait before switching to the next location
        self.location_counter = 0  # Counter to track the timing of switches
        
    def interpolate_trajectory(self, start_point, end_point, steps=10):
        """Linearly interpolate between two points in 3D space."""
        # Generate a linear space from 0 to 1 with the number of steps
        t = np.linspace(0, 1, steps)
        # Interpolate x, y, z independently
        interpolated_points = start_point + np.outer(t, end_point - start_point)
        return interpolated_points
    
    def vehicle_status_callback(self, msg):
        # TODO: handle NED->ENU transformation
        print("NAV_STATUS: ", msg.nav_state)
        print("  - offboard status: ", VehicleStatus.NAVIGATION_STATE_OFFBOARD)
        self.nav_state = msg.nav_state
        self.arming_state = msg.arming_state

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


def main(args=None):
    rclpy.init(args=args)

    offboard_control = OffboardControl()

    rclpy.spin(offboard_control)

    offboard_control.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
