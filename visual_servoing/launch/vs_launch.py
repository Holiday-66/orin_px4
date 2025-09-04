#!/usr/bin/env python3
# launch/two_layer_jetson_launch.py
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
import launch
import math

# Enum → file path map (extend as needed)
TEMPLATES = {
    "circle":        "/home/cv_ws/src/visual_servoing/visual_servoing/circle.png",
    "square":     "/home/cv_ws/src/visual_servoing/visual_servoing/square.png"
}

_logger = launch.logging.get_logger('two_layer_jetson_launch')

def _launch_setup(context, *args, **kwargs):
    # Read args at launch-time
    selected_enum = LaunchConfiguration('template').perform(context).strip()
    override_path = LaunchConfiguration('template_path').perform(context).strip()
    diameter_str  = LaunchConfiguration('diameter').perform(context).strip()

    # Resolve template path (override takes precedence)
    if override_path:
        final_path = override_path
    else:
        if selected_enum in TEMPLATES:
            final_path = TEMPLATES[selected_enum]
        else:
            _logger.warning(
                f"Unknown template '{selected_enum}'. "
                "Defaulting to 'circle'. Valid options: "
                f"{list(TEMPLATES.keys())}"
            )
            final_path = TEMPLATES['circle']

    # Parse/validate diameter as float
    try:
        diameter = float(diameter_str)
    except ValueError:
        raise ValueError(f"diameter must be a float, got '{diameter_str}'")

    if not math.isfinite(diameter) or diameter <= 0.0:
        raise ValueError(f"diameter must be a positive finite number, got {diameter}")

    node = Node(
        package='visual_servoing',
        executable='VS_node',
        name='VS_node',
        output='screen',
        parameters=[{
            'debug': LaunchConfiguration('debug'),
            'template_path': final_path,   # resolved file path
            'diameter': diameter,          # float
        }],
    )
    return [node]

def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('debug', default_value='0',
                              description='Enable debug prints (0/1).'),

        DeclareLaunchArgument(
            'template',
            default_value='circle',
            description=f"Template enum to use. Options: {list(TEMPLATES.keys())}"
        ),

        DeclareLaunchArgument(
            'template_path',
            default_value='',
            description='If set, this file path overrides the enum selection.'
        ),

        DeclareLaunchArgument(
            'diameter',
            default_value='60.0',
            description='Physical diameter (float).'
        ),

        OpaqueFunction(function=_launch_setup),
    ])
