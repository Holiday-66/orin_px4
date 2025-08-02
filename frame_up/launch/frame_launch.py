# launch/frame.launch.py
from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():
    return LaunchDescription([
        Node(
            package="frame_up",
            executable="frame_node",
            name="frame_node",
            parameters=[
                {"hostname": "192.17.163.14"},
                {"drone_name": "ngd"},
                # Example camera extrinsics (translation 0,0,0.05 m; 180° yaw):
                {"camera_translation": [0.0, 0.0, 0.05]},
                {"camera_rotation": [ -1.0, 0.0, 0.0,
                                       0.0, -1.0, 0.0,
                                       0.0,  0.0, 1.0 ]},
            ],
            output="screen",
        )
    ])
