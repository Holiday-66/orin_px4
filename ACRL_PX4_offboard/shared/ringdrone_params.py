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

    # Inertial properties
    'mass': 1.2895,          # kg [+]
    'Ixx':  0.00560841822741061,     # kg*m^2 [+]
    'Iyy':  0.00683368305769077,     # kg*m^2 [+]
    'Izz':  0.00776245835736526,     # kg*m^2
    'Ixy':  0.0,        # kg*m^2
    'Iyz':  0.0,        # kg*m^2 
    'Ixz':  0.0,        # kg*m^2

    # # geometric controller parameters
    # 'kp_pos': np.array([10,10,20]), # P gains for translational control
    # 'kd_pos': np.array([3.0,9.0,4.0]), # D gains for translational control
    # 'kp_att': np.array([8,6,7]), # P gains for rotational control
    # 'kd_att': np.array([0.9,0.3,0.4]), # D gains for rotational control
    # 'ki_att': np.array([28.0, 28.0, 28.0]), # I gains for rotational control (NEW)

    # geometric controller parameters
    'kpx': np.array([8,13,15]), # P gains for translational control
    'kdx': np.array([1.5,1.5,2]), # D gains for translational control
    'kp_att': np.array([5,5,5]), # P gains for rotational control
    'kd_att': np.array([0.3,0.3,0.4]), # D gains for rotational control
    # 'ki_att': np.array([28.0, 28.0, 28.0]), # I gains for rotational control (NEW)

    # p too low or d too high (possible/ after change the alpha to be from mojuco) will cause instability, because the ring will be too aggressive in canceling the reaction, which can amplify any noise in the system and lead to oscillations.

    # Ring Inertial properties
    'J_ring_xx': 0.00247781375,     # kg [+]
    'J_ring_yy': 0.0049556275,      # kg [+]
    'J_ring_zz': 0.00247781375,     # kg [+]

    # sampling time
    'dt': 0.01, # 100 Hz
    # 'dt': 0.0050, # 200 Hz
    # 'dt': 0.0025, # 400 Hz

    # maximum thrust
    'thrust_max': 39, #19.69, # quad_params['mass']*9.8/0.45, where 0.45 is the ratio of throttle needed to get the SITL drone to hover in QGC

    # Geometric properties, all vectors are relative to the center of mass.
    'num_rotors': 4,                        # for looping over each actuator
    'rotor_pos': {  
                    'r1': np.array([ 0.175/2, 0.131/2, 0]),    # Location of Rotor 1, meters [+]
                    'r2': np.array([-0.175/2,-0.131/2, 0]),    # Location of Rotor 2, meters [+]
                    'r3': np.array([-0.175/2, 0.131/2, 0]),    # Location of Rotor 3, meters [+]
                    'r4': np.array([ 0.175/2,-0.131/2, 0]),    # Location of Rotor 4, meters [+]
                 },

    'rotor_directions': np.array([1,1,-1,-1]),  # This dictates the direction of the torque for each motor. correct one.

    'rI': np.array([0,0,0]), # location of the IMU sensor, meters (NOT CHANGED)

    # Frame aerodynamic properties
    'c_Dx': 0.5e-2,  # parasitic drag in body x axis, N/(m/s)**2 (NOT CHANGED)
    'c_Dy': 0.5e-2,  # parasitic drag in body y axis, N/(m/s)**2 (NOT CHANGED)
    'c_Dz': 1e-2,  # parasitic drag in body z axis, N/(m/s)**2 (NOT CHANGED)

    # Rotor properties
    # See "System Identification of the Crazyflie 2.0 Nano Quadrocopter", Forster 2015.
    # (deprecated) k = k_m/k_eta = 1 / 40.35783336 = 0.024778337109423062 Nm/(rad/s)**2, according to "F60 and SITL: Motor thrust and torque"
    # keta = 0.000001305808564, according to "F60 and SITL: Motor thrust and torque"
    # https://docs.google.com/spreadsheets/d/1iyoT1PP5nc-4BKYd8rkdHfsSkwKesJTSTqj36eKYE-k/edit#gid=0
    # the official data of T-Motor F60 pro V (KV=2550) gives larger keta (our new calculation shows similar result to official data)
    # keta = 0.000001718368244
    # (kv) keta = 0.000001337986558 (MORE RELIABLE)
    # (average) keta = (0.0000007949116377 + 0.000001337986558) / 2 = 1.06644909785e-06
    'k_eta': 0.0000007949116377,           # thrust coefficient N/(rad/s)**2 (OUR TESTED DATA)
    'k_m':   1.969658853113417e-08,        # yaw moment coefficient Nm/(rad/s)**2 (OUR TESTED DATA)
    'k':     0.0176956175,                # k = k_m/k_eta = 0.0176956175 Nm/N (OUR TESTED DATA)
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

def indf_to_fM(f_ind):
    """ Convert individual rotor forces to total thrust and moment commands (ENU).
    Args:
        f_ind: Individual rotor forces, Newtons (4,)
    Returns:
        f: Total thrust command, Newtons
        M: Total moment command, N*m (3,)
    """
    l = quad_params['rotor_pos']['r1'][0]  # distance to rotor along x-axis
    d = quad_params['rotor_pos']['r1'][1]  # distance to rotor along y-axis
    k = quad_params['k']                   # torque to thrust ratio

    A = np.array([[1, 1, 1, 1],
                  [d, -d, d, -d],
                  [-l, l, l, -l],
                  [-k, -k, k, k]])
    b = A @ f_ind
    f = b[0]
    M = b[1:4]

    return f, M

def fM_to_indf(f, M):
    """ Convert total thrust and moment commands to individual rotor forces (ENU).
    Args:
        f: Total thrust command, Newtons
        M: Total moment command, N*m (3,)
    Returns:
        f_ind: Individual rotor forces, Newtons (4,)
    """
    l = quad_params['rotor_pos']['r1'][0]  # distance to rotor along x-axis
    d = quad_params['rotor_pos']['r1'][1]  # distance to rotor along y-axis
    k = quad_params['k']                   # torque to thrust ratio

    A = np.array([[1, 1, 1, 1],
                  [d, -d, d, -d],
                  [-l, l, l, -l],
                  [-k, -k, k, k]])
    b = np.array([f, M[0].reshape(-1), M[1].reshape(-1), M[2].reshape(-1)])
    f_ind = np.linalg.inv(A) @ b

    return f_ind.reshape(-1)

