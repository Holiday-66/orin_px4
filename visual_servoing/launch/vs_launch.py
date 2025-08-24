#!/usr/bin/env python3
# launch/two_layer_jetson_launch.py
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

def generate_launch_description():
    # 1) declare your string argument (default = "standard")
    declare_arg = DeclareLaunchArgument(
        'template_path',
        default_value="/home/cv_ws/src/visual_servoing/visual_servoing/circle.png",
        description='Template Path'
    )

    # 2) retrieve it via LaunchConfiguration
    template_cfg = LaunchConfiguration('template_path')

    # 3) pass it into your node as a parameter
    two_layer_node = Node(
        package='visual_servoing',
        executable='VS_node',
        name='VS_node',
        output='screen',
        parameters=[{
            'debug': LaunchConfiguration('debug'),
            'template_path': template_cfg,            # <-- your string param here
        }],
    )

    return LaunchDescription([
        # make sure you also declared debug earlier
        DeclareLaunchArgument('debug', default_value='0'),
        declare_arg,
        two_layer_node,
    ])
