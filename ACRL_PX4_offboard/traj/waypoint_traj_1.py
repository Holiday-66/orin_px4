import numpy as np
import minsnap_trajectories as ms

class WaypointTraj(object):
    """
    A constant speed trajectory.
    """
    def __init__(self, h0=10, vy0=0.5, vx0=0.5, target_x = 0, target_y = 0):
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
        self.flighttime = 3*np.sqrt(self.target_x**2 + self.target_y**2) / np.sqrt(self.vy0**2 + self.vx0**2)
        
        self.g = 9.8 # gravitation
        
        # determine the arrival time
        # self.T0 =  (vy0 + np.sqrt(vy0**2 + 2 * self.g * h0))/self.g
        
        # determine the beginning horizonal postiion
        # self.p0 = target_x - self.T0 * vx0 # assume the arrival point if offset by target_x
        
        # self.target_x = target_x

        # determine the pre-transition trajectory (from initial waypoint to constant speed trajectory)
        self.t_pretransition = 3.0
        refs_pre = [
            ms.Waypoint(
                time=0.0,
                position=np.array([0.0, 0.0, h0]),
            ),
            ms.Waypoint(  # Any higher-order derivatives
                time=self.t_pretransition,
                position=np.array([-1.0, -1.0, h0]),
		        velocity=np.array([0.0, 0.0, 0.0]),
            ),
            # ms.Waypoint(  # Potentially leave intermediate-order derivatives unspecified
            #     time=self.t_pretransition,
            #     position=np.array([2.0, 0, h0]),
            #     velocity=np.array([0.0, 0.0, vy0]),
            #     # acceleration=np.array([(-1/self.T0) * vx0, 0.0, (-1/self.T0) * vy0]),
            #     # jerk=np.array([(-1/self.T0)**2 * vx0, 0.0, (-1/self.T0)**2 * vy0])
            # ),
        ]
        polys_pre = ms.generate_trajectory(
            refs_pre,
            degree=8,  # Polynomial degree
            idx_minimized_orders=(3, 4),  
            num_continuous_orders=3,  # acc continuous 
            algorithm="closed-form",  # Or "constrained"
        )
        self.polys_pre = polys_pre

        refs_during = [
            ms.Waypoint(
                time=0.0,
                position=np.array([-1.0, -1.0, h0]),
                velocity=np.array([0.0, 0.0, 0.0])
            ),
            ms.Waypoint(  # Any higher-order derivatives
                time=self.flighttime,
                position=np.array([self.target_x, self.target_y, h0]),
                velocity=np.array([0.0, 0.0, 0.0])
            )
        ]
        polys_during = ms.generate_trajectory(
            refs_during,
            degree=8,  # Polynomial degree
            idx_minimized_orders=(3, 4),  
            num_continuous_orders=3,  # jerk continuous 
            algorithm="closed-form",  # Or "constrained"
        )
        self.polys_during = polys_during

        # determine the post-transition trajectory (from throw trajectory to above takeoff location)
        self.t_posttransition = 3.0
        refs_post = [
            ms.Waypoint(
                time=0.0,
                position=np.array([self.target_x, self.target_y, h0]),
                velocity=np.array([0.0, 0.0, 0.0])
            ),
            ms.Waypoint(  # Any higher-order derivatives
                time=self.t_posttransition,
                position=np.array([self.target_x, self.target_y, 0.3]),
                velocity=np.array([0.0, 0.0, 0.0])
            )
        ]
        polys_post = ms.generate_trajectory(
            refs_post,
            degree=8,  # Polynomial degree
            idx_minimized_orders=(3, 4),  
            num_continuous_orders=3,  # jerk continuous 
            algorithm="closed-form",  # Or "constrained"
        )
        self.polys_post = polys_post

        self.t_moving = self.t_pretransition + self.flighttime
        self.t_final = self.t_pretransition + self.flighttime + self.t_posttransition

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
        if t <= self.t_pretransition: # in the pre-transition (between initial waypoint and throw trajectory)
            # extract position, vel, acc, jerk, snap from pvajs
            pvajs = ms.compute_trajectory_derivatives(self.polys_pre, [t], 5)
            x = pvajs[0,:,:].reshape(3,)
            x_dot = pvajs[1,:,:].reshape(3,)
            x_ddot = pvajs[2,:,:].reshape(3,)
            x_dddot = pvajs[3,:,:].reshape(3,)
            # snap is not used in the current geometric controller
            # x_ddddot = pvajs[4,:,:].reshape(3,)

        elif t > self.t_pretransition and t <= self.t_pretransition + self.flighttime: # currrently in the constant speed trajectory,
            t = t-self.t_pretransition # clear the transition induced offset

            # x        = np.array([-1.0 + self.vx0 * t,
            #                      -1.0 + self.vy0 * t,
            #                     self.h0])
            # x_dot    = np.array([self.vx0,
            #                      self.vy0,
            #                     0.0])
            # x_ddot   = np.array([0.0,
            #                     0,
            #                     0.0])
            # x_dddot  = np.array([0.0,
            #                     0.0,
            #                     0.0])
             # extract position, vel, acc, jerk, snap from pvajs
            pvajs = ms.compute_trajectory_derivatives(self.polys_during, [t], 5)
            x = pvajs[0,:,:].reshape(3,)
            x_dot = pvajs[1,:,:].reshape(3,)
            x_ddot = pvajs[2,:,:].reshape(3,)
            x_dddot = pvajs[3,:,:].reshape(3,)
            # snap is not used in the current geometric controller
            # x_ddddot = pvajs[4,:,:].reshape(3,)
            
        elif t > self.t_pretransition + self.flighttime and t <= self.t_final:
            t = t - self.t_pretransition - self.flighttime  # clear the offset
            # extract position, vel, acc, jerk, snap from pvajs
            pvajs = ms.compute_trajectory_derivatives(self.polys_post, [t], 5)
            x = pvajs[0,:,:].reshape(3,)
            x_dot = pvajs[1,:,:].reshape(3,)
            x_ddot = pvajs[2,:,:].reshape(3,)
            x_dddot = pvajs[3,:,:].reshape(3,)
            # snap is not used in the current geometric controller
            # x_ddddot = pvajs[4,:,:].reshape(3,)

        else:
            # corner case, just send the final hovering point
            t = self.t_posttransition # set to the time of the final waypoint of the posttransition trajectory
            # extract position, vel, acc, jerk, snap from pvajs
            pvajs = ms.compute_trajectory_derivatives(self.polys_post, [t], 5)
            x = pvajs[0,:,:].reshape(3,)
            x_dot = pvajs[1,:,:].reshape(3,)
            x_ddot = pvajs[2,:,:].reshape(3,)
            x_dddot = pvajs[3,:,:].reshape(3,)

        yaw = 0
        yaw_dot = 0
        yaw_ddot = 0

        x_ddddot = np.array([0,0,0]) # dummy

        flat_output = { 'x':x, 'x_dot':x_dot, 'x_ddot':x_ddot, 'x_dddot':x_dddot, 'x_ddddot':x_ddddot,
                        'yaw':yaw, 'yaw_dot':yaw_dot, 'yaw_ddot':yaw_ddot}
        return flat_output