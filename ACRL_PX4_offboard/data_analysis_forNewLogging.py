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

if "L1" in file_path:
    print("The file path contains 'L1'.")
    L1_processing = True
else:
    print("The file path does not contain 'L1'.")
    L1_processing = False

if L1_processing == False:
    # Initialize lists to store data from each row
    time_list = []
    x_list = []
    x_des_list = []
    R_list = []
    RPY_list = []
    R_des_list = []
    RPY_des_list = []
    v_list = []
    v_des_list = []
    w_list = []
    w_des_list = []
    cmd_f_list = []
    cmd_w_list = []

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
            v_des = data[28:31]
            w = data[31:34]
            w_des = data[34:37]
            cmd_f = data[37]
            cmd_w = data[38:41]
            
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
            v_des_list.append(v_des)
            w_list.append(w)
            w_des_list.append(w_des)
            cmd_f_list.append(cmd_f)
            cmd_w_list.append(cmd_w)

    # Convert lists to numpy arrays
    time_array = np.array(time_list)
    x_array = np.array(x_list)
    x_des_array = np.array(x_des_list)
    R_array = np.array(R_list)
    RPY_array = np.array(RPY_list)
    R_des_array = np.array(R_des_list)
    RPY_des_array = np.array(RPY_des_list)
    v_array = np.array(v_list)
    v_des_array = np.array(v_des_list)
    w_array = np.array(w_list)
    w_des_array = np.array(w_des_list)
    cmd_f_array = np.array(cmd_f_list)
    cmd_w_array = np.array(cmd_w_list)

    # print tracking error
    error = x_array - x_des_array                     # Element-wise error
    squared_error = np.sum(error**2, axis=1)          # Sum squared error per timestep (along the 3D position)
    mean_squared_error = np.mean(squared_error)       # Mean over all timesteps
    rms_error = np.sqrt(mean_squared_error)           # Root of mean squared error
    print("Full RMS Tracking Error:", rms_error)

    squared_error_x = error[:,0]**2
    print("Full RMS Tracking Error on x:", np.sqrt(np.mean(squared_error_x)))

    squared_error_y = error[:,1]**2
    print("Full RMS Tracking Error on y:", np.sqrt(np.mean(squared_error_y)))

    squared_error_z = error[:,2]**2
    print("Full RMS Tracking Error on z:", np.sqrt(np.mean(squared_error_z)))

    # comment out this line to before "fig, axs" if running into bugs
    squared_error_segmentOnly = np.sum(error[200:1200,:]**2, axis=1)          # Sum squared error per timestep (along the 3D position)
    mean_squared_error_segmentOnly = np.mean(squared_error_segmentOnly)       # Mean over all timesteps
    rms_error_segmentOnly = np.sqrt(mean_squared_error_segmentOnly)           # Root of mean squared error
    print("Segment RMS Tracking Error:", rms_error_segmentOnly)

    squared_error_x = error[200:1200,0]**2
    print("Segment RMS Tracking Error on x:", np.sqrt(np.mean(squared_error_x)))

    squared_error_y = error[200:1200,1]**2
    print("Segment RMS Tracking Error on y:", np.sqrt(np.mean(squared_error_y)))

    squared_error_z = error[200:1200,2]**2
    print("Segment RMS Tracking Error on z:", np.sqrt(np.mean(squared_error_z)))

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

    # fig.savefig(' '.join(figName), dpi=300)  # Adjust filename and dpi as needed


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

    # Plotting the three velocity elements
    fig, axs = plt.subplots(3, 1, figsize=(8, 8))
    # Plot x[0] (first position element)
    axs[0].plot(time_array, v_array[:, 0], label='vx', color='r')
    axs[0].plot(time_array, v_des_array[:, 0], label='vx_des', color='b')
    axs[0].legend()
    axs[0].set_ylabel('velocity [m/s]')
    axs[0].set_title('velocity over time')

    axs[1].plot(time_array, v_array[:, 1], label='vy', color='r')
    axs[1].plot(time_array, v_des_array[:, 1], label='vy_des', color='b')
    axs[1].legend()
    axs[1].set_ylabel('velocity [m/s]')

    axs[2].plot(time_array, v_array[:, 2], label='vz', color='r')
    axs[2].plot(time_array, v_des_array[:, 2], label='vz_des', color='b')
    axs[2].legend()
    axs[2].set_ylabel('velocity [m/s]')

    # Plotting the three angular velocity elements
    fig, axs = plt.subplots(3, 1, figsize=(8, 8))
    # Plot x[0] (first position element)
    axs[0].plot(time_array, w_array[:, 0], label='wx', color='r')
    axs[0].plot(time_array, w_des_array[:, 0], label='wx_des', color='b')
    axs[0].legend()
    axs[0].set_ylabel('angular velocity [rad/s]')
    axs[0].set_title('angular velocity over time')

    axs[1].plot(time_array, w_array[:, 1], label='wy', color='r')
    axs[1].plot(time_array, w_des_array[:, 1], label='wy_des', color='b')
    axs[1].legend()
    axs[1].set_ylabel('angular velocity [rad/s]')

    axs[2].plot(time_array, w_array[:, 2], label='wz', color='r')
    axs[2].plot(time_array, w_des_array[:, 2], label='wz_des', color='b')
    axs[2].legend()
    axs[2].set_ylabel('angular velocity [rad/s]')

    # Plotting the commands
    fig, axs = plt.subplots(2, 1, figsize=(8, 8))
    # Plot x[0] (first position element)
    axs[0].plot(time_array, cmd_f_array, label='cmd_f', color='r')
    axs[0].legend()
    axs[0].set_ylabel('thrust [N]')
    axs[0].set_title('geometric control commands over time')

    axs[1].plot(time_array, cmd_w_array[:, 0], label='cmd_wx', color='r')
    axs[1].plot(time_array, cmd_w_array[:, 1], label='cmd_wy', color='g')
    axs[1].plot(time_array, cmd_w_array[:, 2], label='cmd_wz', color='b')
    axs[1].legend()
    axs[1].set_ylabel('angular velocity [rad/s]')

    # Adjust layout so titles and labels don't overlap
    plt.tight_layout()

    # Show the plot
    plt.show()
else:
    # Initialize lists to store data from each row
    time_list = []
    x_list = []
    x_des_list = []
    R_list = []
    RPY_list = []
    R_des_list = []
    RPY_des_list = []
    v_list = []
    v_des_list = []
    w_list = []
    w_des_list = []
    cmd_f_list = []
    cmd_w_list = []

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
            v_des = data[28:31]
            w = data[31:34]
            w_des = data[34:37]
            cmd_f = data[37]
            cmd_w = data[38:41]

            # for L1 variables
            v = data[41:44]
            v_hat = data[44:47]
            sigma_m_hat = data[47]
            f_ad = data[48]

            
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
            v_des_list.append(v_des)
            w_list.append(w)
            w_des_list.append(w_des)
            cmd_f_list.append(cmd_f)
            cmd_w_list.append(cmd_w)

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
    v_des_array = np.array(v_des_list)
    w_array = np.array(w_list)
    w_des_array = np.array(w_des_list)
    cmd_f_array = np.array(cmd_f_list)
    cmd_w_array = np.array(cmd_w_list)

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

    # fig.savefig(' '.join(figName), dpi=300)  # Adjust filename and dpi as needed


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

        # Plotting the three velocity elements
    fig, axs = plt.subplots(3, 1, figsize=(8, 8))
    # Plot x[0] (first position element)
    axs[0].plot(time_array, v_array[:, 0], label='vx', color='r')
    axs[0].plot(time_array, v_des_array[:, 0], label='vx_des', color='b')
    axs[0].legend()
    axs[0].set_ylabel('velocity [m/s]')
    axs[0].set_title('velocity over time')

    axs[1].plot(time_array, v_array[:, 1], label='vy', color='r')
    axs[1].plot(time_array, v_des_array[:, 1], label='vy_des', color='b')
    axs[1].legend()
    axs[1].set_ylabel('velocity [m/s]')

    axs[2].plot(time_array, v_array[:, 2], label='vz', color='r')
    axs[2].plot(time_array, v_des_array[:, 2], label='vz_des', color='b')
    axs[2].legend()
    axs[2].set_ylabel('velocity [m/s]')

    # Plotting the three angular velocity elements
    fig, axs = plt.subplots(3, 1, figsize=(8, 8))
    # Plot x[0] (first position element)
    axs[0].plot(time_array, w_array[:, 0], label='wx', color='r')
    axs[0].plot(time_array, w_des_array[:, 0], label='wx_des', color='b')
    axs[0].legend()
    axs[0].set_ylabel('angular velocity [rad/s]')
    axs[0].set_title('angular velocity over time')

    axs[1].plot(time_array, w_array[:, 1], label='wy', color='r')
    axs[1].plot(time_array, w_des_array[:, 1], label='wy_des', color='b')
    axs[1].legend()
    axs[1].set_ylabel('angular velocity [rad/s]')

    axs[2].plot(time_array, w_array[:, 2], label='wz', color='r')
    axs[2].plot(time_array, w_des_array[:, 2], label='wz_des', color='b')
    axs[2].legend()
    axs[2].set_ylabel('angular velocity [rad/s]')

    # Plotting the commands
    fig, axs = plt.subplots(2, 1, figsize=(8, 8))
    # Plot x[0] (first position element)
    axs[0].plot(time_array, cmd_f_array, label='cmd_f', color='r')
    axs[0].legend()
    axs[0].set_ylabel('thrust [N]')
    axs[0].set_title('geometric control commands over time')

    axs[1].plot(time_array, cmd_w_array[:, 0], label='cmd_wx', color='r')
    axs[1].plot(time_array, cmd_w_array[:, 1], label='cmd_wy', color='g')
    axs[1].plot(time_array, cmd_w_array[:, 2], label='cmd_wz', color='b')
    axs[1].legend()
    axs[1].set_ylabel('angular velocity [rad/s]')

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