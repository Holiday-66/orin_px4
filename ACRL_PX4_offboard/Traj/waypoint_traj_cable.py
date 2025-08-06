import numpy as np
import minsnap_trajectories as ms

class WaypointTraj(object):
    """
    A constant speed trajectory.
    """
    def __init__(self, h0=20, vy0=0.5, vx0=0.5, target_x = 0, target_y = 0):
        """
        This is the constructor for the Trajectory object. A fresh trajectory
        object will be constructed before each mission.

        Inputs:
            h0, altitude of the vehicle when entering the throw trajectory
            vy0, initial vertical velocity of the vehicle when entering the throw trajectory
            vx0, initial horizontal velocity (in x axis) of the vehicle when entering the throw trajectory
            target_x, x direction offset of the target
        """

        #NOTE: the frame is ENU

          
        h0 = h0 # convert from Up to Down
        vy0 = vy0 # convert from Up to Down

        # Check and assign inputs  
        self.h0 = h0  
        self.vy0 = vy0
        self.vx0 = vx0
        self.target_x = target_x
        self.target_y = target_y
        # self.flighttime = 4 / self.vx0
        # self.flighttime = 6*np.sqrt(self.target_x**2 + self.target_y**2) / np.sqrt(self.vy0**2 + self.vx0**2)
        self.g = 9.8 # gravitation
        
  
        refs = [
            ms.Waypoint(
                time=0.0,
                position=np.array([0.0, 0.0, 2.0]),
            ),
            ms.Waypoint(
                time=20.0,
                position=np.array([0.0, 0.0, h0]),
                velocity=np.array([0.0, 0.0, 0.0]),
                acceleration=np.array([0.0, 0.0, 0.0]),
                jerk=np.array([0.0, 0.0, 0.0]),
            ),
            ms.Waypoint(  # Any higher-order derivatives
                time=45.0,
                position=np.array([-35.0, 0.0, h0]),
		        velocity=np.array([0.0, 0.0, 0.0]),
                acceleration=np.array([0.0, 0.0, 0.0]),
                jerk=np.array([0.0, 0.0, 0.0]),
            ),
            ms.Waypoint(  # Any higher-order derivatives
                time=54.0,
                position=np.array([-16.0, 0.0, h0]),
		        velocity=np.array([6.0, 0.0, 0.0]),
                acceleration=np.array([0.0, 0.0, 0.0]),
                jerk=np.array([0.0, 0.0, 0.0]),
            ),
            ms.Waypoint(
                time=56.313,
                position=np.array([-2.12, 0.0, h0]),
		        velocity=np.array([6.0, 0.0, 0.0]),
                acceleration=np.array([0.0, 0.0, 0.0]),
                jerk=np.array([0.0, 0.0, 0.0]),
            ),
            ms.Waypoint(
                time=57.313,
                position=np.array([3.88, 0.0, h0]),
		        velocity=np.array([6.0, 0.0, 0.0]),
                acceleration=np.array([0.0, 0.0, 0.0]),
                jerk=np.array([0.0, 0.0, 0.0]),
            ),
            ms.Waypoint(
                time=70.0,
                position=np.array([10.0, 0.0, h0]),
		        velocity=np.array([0.0, 0.0, 0.0]),
                acceleration=np.array([0.0, 0.0, 0.0]),
                jerk=np.array([0.0, 0.0, 0.0]),
            ),
            ms.Waypoint(
                time=71.0,
                position=np.array([10.0, 0.0, h0]),
		        velocity=np.array([0.0, 0.0, 0.0]),
                acceleration=np.array([0.0, 0.0, 0.0]),
                jerk=np.array([0.0, 0.0, 0.0]),
            ),
            ms.Waypoint(
                time=78.0,
                position=np.array([0.0, 0.0, h0]),
		        velocity=np.array([0.0, 0.0, 0.0]),
                acceleration=np.array([0.0, 0.0, 0.0]),
                jerk=np.array([0.0, 0.0, 0.0]),
            ),
        ]
        polys = ms.generate_trajectory(
            refs,
            degree=8,  # Polynomial degree
            idx_minimized_orders=(3, 4),  
            num_continuous_orders=4,  # snap continuous 
            algorithm="closed-form",  # Or "constrained"
        )
        self.polys = polys
        # self.t_moving = 3.0 + self.flighttime
        self.t_final = 72.0  # The final time of the trajectory

    def update(self, t):
        """
        Given the present time, return the desired flat output and derivatives.

        Inputs
            t, time, s
        Outputs
            flat_output, a dict describing the present desired flat outputs with keys
                x,        position, m
                x_dot,    velocity, m/s
                x_ddot,   acceleration, m/s**2
                x_dddot,  jerk, m/s**3
                x_ddddot, snap, m/s**4
                yaw,      yaw angle, rad
                yaw_dot,  yaw rate, rad/s
        """
        # extract position, vel, acc, jerk, snap from pvajs
        pvajs = ms.compute_trajectory_derivatives(self.polys, [t], 5)
        x = pvajs[0,:,:].reshape(3,)
        x_dot = pvajs[1,:,:].reshape(3,)
        x_ddot = pvajs[2,:,:].reshape(3,)
        x_dddot = pvajs[3,:,:].reshape(3,)
        x_ddddot = pvajs[4,:,:].reshape(3,)
        # snap is not used in the current geometric controller
        # x_ddddot = pvajs[4,:,:].reshape(3,)
        yaw = 0
        yaw_dot = 0
        yaw_ddot = 0

        flat_output = { 'x':x, 'x_dot':x_dot, 'x_ddot':x_ddot, 'x_dddot':x_dddot, 'x_ddddot':x_ddddot,
                        'yaw':yaw, 'yaw_dot':yaw_dot, 'yaw_ddot':yaw_ddot}
        return flat_output