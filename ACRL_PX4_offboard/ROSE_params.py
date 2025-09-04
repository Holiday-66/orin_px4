"""
Physical parameters for a quadrotor. Values parameterize the inertia, motor dynamics, 
rotor aerodynamics, parasitic drag, and rotor placement. 
Additional sources:
    https://bitcraze.io/2015/02/measuring-propeller-rpm-part-3
    https://wiki.bitcraze.io/misc:investigations:thrust
    https://commons.erau.edu/cgi/viewcontent.cgi?article=2057&context=publication
Notes:
    Parameters of quadrotor in SITL are found in: https://discuss.ardupilot.org/t/customizing-sitl-multicopter-simulations-tailoring-realism-to-your-drone/105549
    /ardupilot/libraries/SITL/SIM_Frame.h
    /ardupilot/libraries/SITL/SIM_Motor.cpp
"""
import numpy as np

quad_params = {
    # warning: only mass value has been changed compared to the George parameters
    # Inertial properties
    #'mass': 1.428,          # without gripper kg [+]
    #'mass': 1.97,            # with ROSE gripper and batteries kg [+]
    # 'mass': 2.027,            # with Soft_blue_and_red gripper and batteries kg [+]
    'mass': 2.177,            # with Soft_blue_and_red gripper and batteries kg [+]
    'Ixx':  0.002354405654,     # kg*m^2 [+]
    'Iyy':  0.002629495468,     # kg*m^2 [+]
    'Izz':  0.003186782158,     # kg*m^2
    'Ixy':  0.0,        # kg*m^2
    'Iyz':  0.0,        # kg*m^2 
    'Ixz':  0.0,        # kg*m^2

    # geometric controller parameters
    'kpx': np.array([11.0,11.0,10.0]), # P gains for translational control
    'kdx': np.array([0.6,0.6,3.0]), # D gains for translational control
    'kp_att': np.array([5.0,5.0,4.5]), # P gains for rotational control
    'kd_att': np.array([0.08,0.06,0.5]), # D gains for rotational control

    # sampling time
    'dt': 0.01, # 100 Hz

    # maximum thrust
    'thrust_max': 52.27526, # quad_params['mass']*9.8/ [thrust ratio for the SITL drone to hover, readable from PX4 log]


    # Geometric properties, all vectors are relative to the center of mass.
    'num_rotors': 4,                        # for looping over each actuator
    'rotor_pos': {  
                    'r1': np.array([ 0.175, 0.131, 0]),    # Location of Rotor 1, meters [+]
                    'r2': np.array([-0.175,-0.131, 0]),    # Location of Rotor 2, meters [+]
                    'r3': np.array([-0.175, 0.131, 0]),    # Location of Rotor 3, meters [+]
                    'r4': np.array([ 0.175,-0.131, 0]),    # Location of Rotor 4, meters [+]
                 },

    'rotor_directions': np.array([1,1,-1,-1]),  # This dictates the direction of the torque for each motor. correct one.

    'rI': np.array([0,0,0]), # location of the IMU sensor, meters (NOT CHANGED)

    # Frame aerodynamic properties
    'c_Dx': 0.5e-2,  # parasitic drag in body x axis, N/(m/s)**2 (NOT CHANGED)
    'c_Dy': 0.5e-2,  # parasitic drag in body y axis, N/(m/s)**2 (NOT CHANGED)
    'c_Dz': 1e-2,  # parasitic drag in body z axis, N/(m/s)**2 (NOT CHANGED)

    # Rotor properties
    # See "System Identification of the Crazyflie 2.0 Nano Quadrocopter", Forster 2015.
    # k = k_m/k_eta = 1 / 40.35783336 = 0.024778337109423062 Nm/(rad/s)**2, according to "F60 and SITL: Motor thrust and torque"
    # keta = 0.0000007949116377, according to "F60 and SITL: Motor thrust and torque"
    # https://docs.google.com/spreadsheets/d/1iyoT1PP5nc-4BKYd8rkdHfsSkwKesJTSTqj36eKYE-k/edit#gid=0
    # the official data of T-Motor F60 pro V (KV=2550) gives larger keta
    # keta = 0.000001718368244
    # (kv) keta = 0.000001337986558 (MORE RELIABLE)
    # (average) keta = (0.0000007949116377 + 0.000001337986558) / 2 = 1.06644909785e-06
    'k_eta': 0.0000007949116377,           # thrust coefficient N/(rad/s)**2 (OUR TESTED DATA)
    'k_m':   1.969658853113417e-08,        # yaw moment coefficient Nm/(rad/s)**2 (OUR TESTED DATA)
    # 'k_eta': 1.06644909785e-06,           # thrust coefficient N/(rad/s)**2 (AVERAGE OF OFFICIAL AND OURS, WITH KV)
    # 'k_m':   2.6424835256567402e-08,        # yaw moment coefficient Nm/(rad/s)**2 (AVERAGE OF OFFICIAL AND OURS, WITH KV)
    'k_d':   10.2506e-07,       # rotor drag coefficient N/(rad*m/s**2) = kg/rad (NOT CHANGED)
    'k_z':   7.553e-07,         # induced inflow coefficient N/(rad*m/s**2) = kg/rad (NOT CHANGED)
    'k_flap': 0.0,              # Flapping moment coefficient Nm/(rad*m/s**2) = kg*m/rad (NOT CHANGED)

    # Motor properties
    'tau_m': 0.005,             # motor response time, seconds (NOT CHANGED)
    'rotor_speed_min': 0,       # rad/s (NOT CHANGED)
    'rotor_speed_max': 2500,    # rad/s (NOT CHANGED)
    'motor_noise_std': 100,     # rad/s (NOT CHANGED)

}
