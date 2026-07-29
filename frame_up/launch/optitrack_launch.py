from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    server = LaunchConfiguration("server")
    port = LaunchConfiguration("port")
    drone_name = LaunchConfiguration("drone_name")
    vrpn_pose_topic = LaunchConfiguration("vrpn_pose_topic")

    return LaunchDescription([
        DeclareLaunchArgument("server", default_value="192.168.112.171"),
        DeclareLaunchArgument("port", default_value="3883"),
        DeclareLaunchArgument("drone_name", default_value="ngd"),
        DeclareLaunchArgument("vrpn_pose_topic", default_value="/vrpn_mocap/ngd/pose"),
        ExecuteProcess(
            cmd=[
                "ros2",
                "launch",
                "vrpn_mocap",
                "client.launch.yaml",
                ["server:=", server],
                ["port:=", port],
            ],
            output="screen",
        ),
        Node(
            package="frame_up",
            executable="optitrack_frame_node",
            name="optitrack_frame_node",
            parameters=[
                {"drone_name": drone_name},
                {"vrpn_pose_topic": vrpn_pose_topic},
                {"output_frame_id": "world"},
                {"drone_frame_id": "drone"},
                {"camera_frame_id": "camera"},
                {"camera_translation": [0.0, 0.0, 0.0]},
                {
                    "camera_rotation": [
                        0.0, 0.0, 1.0,
                        -1.0, 0.0, 0.0,
                        0.0, -1.0, 0.0,
                    ]
                },
            ],
            output="screen",
        ),
    ])
