import numpy as np
import sys
import minsnap_trajectories as ms

class ThrowTrajOutdoor(object):
    """
    A throw trajectory for outdoor experimentation
    """
    def __init__(self, h0=10, vy0=0, vx0=1, target_x = 0):
        """
        This is the constructor for the Trajectory object. A fresh trajectory
        object will be constructed before each mission.

        Inputs:
            h0, altitude of the vehicle when entering the throw trajectory
            vy0, initial vertical velocity of the vehicle when entering the throw trajectory
            vx0, initial horizontal velocity (in x axis) of the vehicle when entering the throw trajectory
            target_x, x direction offset of the target
        """

        # there might be some new parameters needed for the out door flight.
        # Following basics as before, The current input arguments are still needed: h0, vy0, vx0, target_x
        # The new trajectory will be constructed for three parts
        # - move to starting location: This will be a constant speed trajectory moving the drone to the initial location to prepare the drone for the next phase.
        #                              The starting location will be precomputable given a few key parameters
        # - hover1: This is to kill the momentum built up from the previous phase. 
        #          The duration will be preset.
        # - acceleration to get to vx0: This part of the trajectory will be a constant-acceleration trajectory.
        #                               The acceleration is preset.
        #                               The duration and distance travelled will be pre-computable given a few key parameters.
        # - cruising at vx0: This part of the trajectory will simply kill the transient between the constant acceleration and the throw maneuver next.
        #                    The duration is preset and the travelled distance is precomputable.
        # - throw maneuver: This is the throw maneuver.
        #                   The duration and travelled distance is precomputed
        # - hover2: kill momentum before returning.
        # - return to takeoff point: This is simply returning to the origin when the throw maneuver finishes.

        #NOTE: the frame is ENU

        if abs(vy0 - 0) >= 0.01:
            print("WARNING: This code is only programmed for ZERO vertical speed!!!")

        self.throw_time_multiplier = 3.0 # throw_time_multiplier * T0 = total duration of the throw maneuver

        # Check and assign inputs  
        self.h0 = h0  
        self.vy0 = vy0
        self.vx0 = vx0
        
        self.g = 9.8 # gravitation
        
        # determine the arrival time
        self.T0 =  (vy0 + np.sqrt(vy0**2 + 2 * self.g * h0))/self.g
        
        self.target_x = target_x

        # preset values: will decide which ones to be configurable as input arguments:
        # before throw maneuver
        # cruising at vx0
        self.cruise_duration = 2 # 2 seconds of cruising
        # acceleration to get to vx0
        self.acc_to_vx0 = 1.5 # 1.5 m/s^2 as the acceleration 
        # hover1
        self.hover1_duration = 2 # 2 s to rest
        # move to starting location speed
        self.move_to_start_speed = 1.5 # 1.5 m/s from origin to starting location

        # after throw maneuver
        # hover2
        self.hover2_duration = 1 # 1 s to rest
        # return to origin speed
        self.return_to_origin_speed = 1.5 # 1.5 m/s from exiting position of throw maneuver to origin

        # variables derived from the the above terms
        # throw_starting_location is self.p0
        self.p0 = target_x - self.T0 * vx0 # This point resumes unchanged regardless of the duration of the object fly time.
        print(f"throw starting location {self.p0}")
        # cruising starting location
        self.cruise_starting_location = self.p0 - self.cruise_duration * vx0
        print(f"cruise starting location {self.cruise_starting_location}")
        # acceleration duration
        self.acc_duration = vx0 / self.acc_to_vx0
        # acceleration starting location
        self.acc_starting_location = self.cruise_starting_location - 0.5 * self.acc_to_vx0 * self.acc_duration**2
        # duration for moving to starting location
        self.move_to_start_duration = (0 - self.acc_starting_location) / self.move_to_start_speed
        # duration for returning to origin
        self.return_to_origin_duration = (target_x - self.T0 * np.exp(-self.throw_time_multiplier) * vx0) / self.return_to_origin_speed
        # total time
        self.t_final = (self.move_to_start_duration 
                            + self.hover1_duration
                            + self.acc_duration
                            + self.cruise_duration
                            + self.T0 * self.throw_time_multiplier
                            + self.hover2_duration
                            + self.return_to_origin_duration)
    
        # critical time instances
        self.start_hover1_time = self.move_to_start_duration
        self.start_acc_time = self.start_hover1_time + self.hover1_duration
        self.start_cruise_time = self.start_acc_time + self.acc_duration
        self.start_throw_time = self.start_cruise_time + self.cruise_duration
        self.start_hover2_time = self.start_throw_time + self.T0 * self.throw_time_multiplier
        self.start_return_time = self.start_hover2_time + self.hover2_duration

        # print out to examine the results
        print(f"At height of {h0} m with horizontal speed of {vx0} m/s")
        print(f"To arrive at target at {target_x} m")

        print(f"--- Move to acceleration starting location ---")
        print(f"0 s: The drone move to starting location {self.acc_starting_location} at {self.move_to_start_speed} m/s in {self.move_to_start_duration} s")
        print(f"{self.start_hover1_time} s: Hover for {self.hover1_duration} s")

        print(f"--- Begin acceleration-cruise-throw ---")       
        print(f"{self.start_acc_time} s: The drone accelerates from the starting location {self.acc_starting_location}")
        print(f"The drone accelerates at {self.acc_to_vx0} m/s^2 for {self.cruise_starting_location - self.acc_starting_location} m for duration of {self.acc_duration} s")
        print(f"{self.start_cruise_time} s: The drone reaches cruise speed of {vx0} m/s and travel for {self.p0-self.cruise_starting_location} m in {self.cruise_duration} s")
        print(f"{self.start_throw_time} s: The drone enters throw maneuver at {vx0} m/s and travel for {target_x-self.p0} m in {(self.T0*self.throw_time_multiplier)} s")

        print(f"--- Return to origin ---")
        print(f"{self.start_hover2_time} s: Hover for {self.hover2_duration} s")
        print(f"{self.start_return_time} s: The drone return to origin at {self.return_to_origin_speed} m/s in {self.return_to_origin_duration} s")
        
        print(f"--- Summary ---")
        print(f"Total time {self.t_final} s")
        print(f"Left most location {self.acc_starting_location} m")
        print(f"Right most location {target_x - self.T0 * np.exp(-self.throw_time_multiplier) * vx0} m")

        # determine the cruise trajectory (between acceleration and throw maneuver)
        # use constant cruising in this case


        # refs_cruise = [
        #     ms.Waypoint(
        #         time=0.0, # initial waypoint
        #         position=np.array([self.cruise_starting_location, 0.0, h0]),
        #         velocity=np.array([self.vx0, 0.0, 0.0]),
        #         acceleration=np.array([self.acc_to_vx0, 0.0, 0.0]),
        #         jerk=np.array([0.0, 0.0, 0.0]) ,# smooth transition from acc to cruise
        #     ),
        #     ms.Waypoint(  
        #         time=self.cruise_duration, # terminal waypoint
        #         position=np.array([self.p0, 0, h0]),
        #         velocity=np.array([vx0, 0.0, vy0]),
        #         acceleration=np.array([(-1/self.T0) * vx0, 0.0, (-1/self.T0) * vy0]),
        #         jerk=np.array([(-1/self.T0)**2 * vx0, 0.0, (-1/self.T0)**2 * vy0]),
        #         snap=np.array([(-1/self.T0)**3 * vx0, 0.0, (-1/self.T0)**3 * vy0]) # newly added for snap continuity
        #     ),
        # ]
        # polys_cruise = ms.generate_trajectory(
        #     refs_cruise,
        #     degree=8,  # Polynomial degree
        #     idx_minimized_orders=(3, 4),  
        #     # num_continuous_orders=3,  # jerk continuous 
        #     num_continuous_orders=4, #  snap continuity
        #     algorithm="closed-form",  # Or "constrained"
        # )
        # self.polys_cruise = polys_cruise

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
        # use the following time stamps to check status
        # self.start_hover1_time = self.move_to_start_duration
        # self.start_acc_time = self.start_hover1_time + self.hover1_duration
        # self.start_cruise_time = self.start_acc_time + self.acc_duration
        # self.start_throw_time = self.start_cruise_time + self.cruise_duration
        # self.start_hover2_time = self.start_throw_time + self.T0
        # self.start_return_time = self.start_hover2_time + self.hover2_duration

        if t <= self.start_hover1_time:
            # moving to the acc starting location
            x        = np.array([-self.move_to_start_speed * t, # consider direction of motion
                                0.0,
                                self.h0])
            x_dot    = np.array([-self.move_to_start_speed, # consider direction of motion
                                0,
                                0])
            x_ddot   = np.array([0.0, 0.0, 0.0])
            x_dddot  = np.array([0.0, 0.0, 0.0])
        
        elif t > self.start_hover1_time and t <= self.start_acc_time:
            # hover1
            x        = np.array([self.acc_starting_location, 
                                0,
                                self.h0])
            x_dot    = np.array([0, 0, 0])
            x_ddot   = np.array([0.0, 0.0, 0.0])
            x_dddot  = np.array([0.0, 0.0, 0.0])

        elif t > self.start_acc_time and t <= self.start_cruise_time:
            # accelerating to vx0
            t_relative = t - self.start_acc_time
            x        = np.array([self.acc_starting_location + 0.5 * self.acc_to_vx0 * t_relative**2, 
                                0,
                                self.h0])
            x_dot    = np.array([self.acc_to_vx0 * t_relative, 
                                0,
                                0])
            x_ddot   = np.array([self.acc_to_vx0, 0.0, 0.0])
            x_dddot  = np.array([0.0, 0.0, 0.0])

        elif t > self.start_cruise_time and t <= self.start_throw_time:
            # cruise (using polynomial)
            # t = t - self.start_cruise_time  # clear the offset
            # # extract position, vel, acc, jerk, snap from pvajs
            # pvajs = ms.compute_trajectory_derivatives(self.polys_cruise, [t], 5)
            # x = pvajs[0,:,:].reshape(3,)
            # x_dot = pvajs[1,:,:].reshape(3,)
            # x_ddot = pvajs[2,:,:].reshape(3,)
            # x_dddot = pvajs[3,:,:].reshape(3,)

            # cruise with constant speed
            t_relative = t - self.start_cruise_time
            x        = np.array([self.cruise_starting_location + self.vx0 * t_relative, 
                                0,
                                self.h0])
            x_dot    = np.array([self.vx0, 
                                0,
                                0])
            x_ddot   = np.array([0.0, 0.0, 0.0])
            x_dddot  = np.array([0.0, 0.0, 0.0])


        elif t > self.start_throw_time and t <= self.start_hover2_time:
            # throw maneuver
            t = t-self.start_throw_time # clear the transition induced offset

            # derive the position, vel, and higher level derivatives using the explicit sol'n
            exp_1_T_vx0 = np.exp(-1 / self.T0 * t) * self.vx0
            exp_1_T_vy0 = np.exp(-1 / self.T0 * t) * self.vy0

            x        = np.array([self.target_x - self.T0 * exp_1_T_vx0, 
                                0,
                                self.T0 * self.vy0 + self.h0  - self.T0 * exp_1_T_vy0])
            x_dot    = np.array([exp_1_T_vx0,
                                0,
                                exp_1_T_vy0])
            x_ddot   = np.array([(-1/self.T0) * exp_1_T_vx0,
                                0,
                                (-1/self.T0) * exp_1_T_vy0])
            x_dddot  = np.array([(-1/self.T0)**2 * exp_1_T_vx0,
                                0,
                                (-1/self.T0)**2 * exp_1_T_vy0])
            
        elif t > self.start_hover2_time and t <= self.start_return_time:
            # hover 2
            x        = np.array([self.target_x - self.T0 * np.exp(-self.throw_time_multiplier) * self.vx0, 
                                0,
                                self.h0])
            x_dot    = np.array([0, 
                                0,
                                0])
            x_ddot   = np.array([0.0, 0.0, 0.0])
            x_dddot  = np.array([0.0, 0.0, 0.0])

        elif t > self.start_return_time and t <= self.t_final:
            t = t - self.start_return_time  # clear the offset
            # return to origin
            x        = np.array([self.target_x - self.T0 * np.exp(-self.throw_time_multiplier) * self.vx0 - t * self.return_to_origin_speed, 
                                0,
                                self.h0])
            x_dot    = np.array([-self.return_to_origin_speed, 
                                0,
                                0])
            x_ddot   = np.array([0.0, 0.0, 0.0])
            x_dddot  = np.array([0.0, 0.0, 0.0])
        else:
            # corner case, just send the final hovering point
            x        = np.array([0, 
                                0,
                                self.h0])
            x_dot    = np.array([0.0, 0.0, 0.0])
            x_ddot   = np.array([0.0, 0.0, 0.0])
            x_dddot  = np.array([0.0, 0.0, 0.0])

        yaw = 0
        yaw_dot = 0
        yaw_ddot = 0

        x_ddddot = np.array([0,0,0]) # dummy

        flat_output = { 'x':x, 'x_dot':x_dot, 'x_ddot':x_ddot, 'x_dddot':x_dddot, 'x_ddddot':x_ddddot,
                        'yaw':yaw, 'yaw_dot':yaw_dot, 'yaw_ddot':yaw_ddot}
        return flat_output
