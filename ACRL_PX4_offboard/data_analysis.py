import numpy as np
import csv
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation

import tkinter as tk
from tkinter import filedialog

# Create a root window and hide it
root = tk.Tk()
root.withdraw()

# Open a file dialog to select a file
file_path = filedialog.askopenfilename(title="Select a file", filetypes=(("Text files", "*.csv"), ("All files", "*.*")))

# Print the selected file path
if file_path:
    print(f"Selected file: {file_path}")
else:
    print("No file selected.")

# File to read from
# csv_file = '/home/sheng/ws_px4_NGD/output.csv'
csv_file = file_path

# Initialize lists to store data from each row
time_list = []
x_list = []
x_des_list = []
R_list = []
RPY_list = []
R_des_list = []
RPY_des_list = []
v_list = []
v_hat_list = []
sigma_m_hat_list = []
f_ad_list = []

# Read the CSV file
with open(csv_file, mode='r') as file:
    reader = csv.reader(file)
    next(reader)  # Skip the header row
    
    # Read each row and append the corresponding parts to the lists
    for row in reader:
        # Convert the row to a list of floats
        data = np.array([float(i) for i in row])
        
        # Extract x, x_des, R, and R_des from the flattened row data
        time = data[0]
        x = data[1:4]
        x_des = data[4:7]
        R_flat = data[7:16]
        R_des_flat = data[16:25]
        v = data[25:28]
        v_hat = data[28:31]
        sigma_m_hat = data[31]
        f_ad = data[32]

        
        # Reshape R and R_des back to (3,3) matrices
        R = R_flat.reshape(3, 3)
        R_des = R_des_flat.reshape(3, 3)

        RPY = Rotation.from_matrix(R).as_euler('xyz', degrees=True)
        RPY_des = Rotation.from_matrix(R_des).as_euler('xyz', degrees=True)
        
        # Append the extracted values to the corresponding lists
        time_list.append(time)
        x_list.append(x)
        x_des_list.append(x_des)
        R_list.append(R)
        RPY_list.append(RPY)
        R_des_list.append(R_des)
        RPY_des_list.append(RPY_des)
        v_list.append(v)
        v_hat_list.append(v_hat)
        sigma_m_hat_list.append(sigma_m_hat)
        f_ad_list.append(f_ad)

# Convert lists to numpy arrays
time_array = np.array(time_list)
x_array = np.array(x_list)
x_des_array = np.array(x_des_list)
R_array = np.array(R_list)
RPY_array = np.array(RPY_list)
R_des_array = np.array(R_des_list)
RPY_des_array = np.array(RPY_des_list)
v_array = np.array(v_list)
v_hat_array = np.array(v_hat_list)
sigma_m_hat_array = np.array(sigma_m_hat_list)
f_ad_array = np.array(f_ad_list)

# Plotting the three position elements
fig, axs = plt.subplots(3, 1, figsize=(8, 8))

# Plot x[0] (first position element)
axs[0].plot(time_array, x_array[:, 0], label='x', color='r')
axs[0].plot(time_array, x_des_array[:, 0], label='x_des', color='b')
axs[0].legend()
axs[0].set_ylabel('pos [m]')
axs[0].set_title('Position Elements Over Time')


# Plot x[1] (second position element)
axs[1].plot(time_array, x_array[:, 1], label='y', color='r')
axs[1].plot(time_array, x_des_array[:, 1], label='y_des', color='b')
axs[1].legend()
axs[1].set_ylabel('pos [m]')

# Plot x[2] (third position element)
axs[2].plot(time_array, x_array[:, 2], label='z', color='r')
axs[2].plot(time_array, x_des_array[:, 2], label='z_des', color='b')
axs[2].legend()
axs[2].set_ylabel('pos [m]')
axs[2].set_xlabel('Time [s]')

figname = file_path + '.' + 'png'
fig.savefig(figname, dpi=300)

# Plotting the three angular elements
fig, axs = plt.subplots(3, 1, figsize=(8, 8))

# Plot x[0] (first position element)
axs[0].plot(time_array, RPY_array[:, 0], label='x', color='r')
axs[0].plot(time_array, RPY_des_array[:, 0], label='x_des', color='b')
axs[0].legend()
axs[0].set_ylabel('angle [deg]')
axs[0].set_title('Euler Angles Over Time')


# Plot x[1] (second position element)
axs[1].plot(time_array, RPY_array[:, 1], label='y', color='r')
axs[1].plot(time_array, RPY_des_array[:, 1], label='y_des', color='b')
axs[1].legend()
axs[1].set_ylabel('angle [deg]')

# Plot x[2] (third position element)
axs[2].plot(time_array, RPY_array[:, 2], label='z', color='r')
axs[2].plot(time_array, RPY_des_array[:, 2], label='z_des', color='b')
axs[2].legend()
axs[2].set_ylabel('angle [deg]')
axs[2].set_xlabel('Time [s]')

# Plotting the three position elements
fig, axs = plt.subplots(4, 1, figsize=(8, 8))
# Plot x[0] (first position element)
axs[0].plot(time_array, v_array[:, 0], label='vx', color='r')
axs[0].plot(time_array, v_hat_array[:, 0], label='vx_hat', color='b')
axs[0].legend()
axs[0].set_ylabel('velocity [m/s]')
axs[0].set_title('L1 specifics')

axs[1].plot(time_array, v_array[:, 1], label='vy', color='r')
axs[1].plot(time_array, v_hat_array[:, 1], label='vy_hat', color='b')
axs[1].legend()
axs[1].set_ylabel('velocity [m/s]')

axs[2].plot(time_array, v_array[:, 2], label='vz', color='r')
axs[2].plot(time_array, v_hat_array[:, 2], label='vz_hat', color='b')
axs[2].legend()
axs[2].set_ylabel('velocity [m/s]')

axs[3].plot(time_array, sigma_m_hat_array[:,], label='sigma_hat', color='r')
axs[3].plot(time_array, -f_ad_array[:,], label='-f_ad', color='b')
axs[3].legend()
axs[3].set_ylabel('force [N]')

# Adjust layout so titles and labels don't overlap
plt.tight_layout()

# Show the plot

plt.show()
