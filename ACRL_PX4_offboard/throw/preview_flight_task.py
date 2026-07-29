
# --- allow this runner to import the shared modules one level up ---
import os as _os, sys as _sys  # noqa: E402
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "shared"))
# this script previews the trajectories's position, velocity, attitude, and angular rates.

from Traj.throw_traj import ThrowTraj
from Traj.throw_traj_outdoor import ThrowTrajOutdoor
from Traj.circular_traj_contAcc import CircularTraj_ContAcc
from Traj.piecewisePolynomial_traj import PiecewisePolynomial
import numpy as np
import matplotlib.pyplot as plt


"""
for throw trajectory
"""
h0=10 # height
vy0=0
vx0=6
T0 = (vy0 + np.sqrt(vy0**2 + 2 * 9.8 * h0))/9.8

print(f'ToA is',T0)

target_offset = 2

# # throw trajectory
# trajectory=ThrowTraj(h0 = h0, vy0=vy0, vx0=vx0, target_x=target_offset)

target_offset = 10
# throw trajectory outdoor
trajectory=ThrowTrajOutdoor(h0 = h0, vy0=vy0, vx0=vx0, target_x=target_offset)

# """
# for continuous acceleration
# """
# trajectory=CircularTraj_ContAcc(radius=1.0, lin_acc = 0.15, v_max = 1.5, yaw_bool=False, direction='CCW',discretization_dt = 0.01)

# """
# for PP trajectories in the trajectory bank
# """

# trajectory=PiecewisePolynomial(spd = 2, curvature = '0-0.2',parent = 1, child = 1, t_final=10)

# Initialize an empty list to collect the outputs
pos_output = []
vel_output = []

# send time into the following script
# initialize the geometric controller
initState = trajectory.update(0)
# {'x': array([-2.74021957e-15,  0.00000000e+00,  1.50000000e+00]), 'x_dot': array([-1.87957571e-14,  0.00000000e+00, -1.38777878e-15]), 'x_ddot': array([-7.16239938e-15,  0.00000000e+00,  3.65448412e-16]), 'x_dddot': array([-4.72460016e+00,  0.00000000e+00,  3.88746034e-14]), 'x_ddddot': array([0, 0, 0]), 'yaw': 0, 'yaw_dot': 0, 'yaw_ddot': 0}

time = np.arange(0, trajectory.t_final, 0.01)

for t in np.arange(0, trajectory.t_final, 0.01):
        # use diff flatness to compute the rotational components
        flat_output = trajectory.update(t)

        # first pull out the positional and velocity terms
        pos_output.append(flat_output['x']) # (3,)  array([-2.74021957e-15,  0.00000000e+00,  1.50000000e+00]), 
        vel_output.append(flat_output['x_dot'])

pos_output = np.column_stack(pos_output) # shape (3,956)
vel_output = np.column_stack(vel_output)
speed = vel_output[0,:] # np.linalg.norm(vel_output[0:2,:], axis=0) 

# plot
# Create a figure with three subplots, vertically aligned
fig, axs = plt.subplots(3, 1, figsize=(10, 7.5))  # You can adjust the figsize as needed

# Titles for each subplot
titles = ['x', 'y', 'z']

# Plot each dimension
for i in range(3):
    axs[i].plot(time, pos_output[i, :], label='position')
    axs[i].plot(time, vel_output[i, :], label='velocity')
    axs[i].set_xlabel('time [s]')
    axs[i].set_ylabel(titles[i])
    axs[i].grid(True)  # Turn on the grid for each subplot
    axs[i].legend()

# Adjust layout to prevent overlap
plt.tight_layout()

# Show the plot
plt.show()

# plot velocity
plt.figure(figsize=(10, 3))
plt.plot(time, speed, label='horizontal speed')
plt.xlabel('time [s]')
plt.ylabel('speed [m/s]')
plt.title('velocity')
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()
