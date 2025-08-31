#!/usr/bin/env python3
# launch/foundation_pose.launch.py
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


# ---------------------------------------------------------------------------
# 1.  Declare a *symbolic* argument instead of a literal path
# ---------------------------------------------------------------------------
mesh_select_arg = DeclareLaunchArgument(
    'mesh_name',
    default_value='connector',
    description='Which CAD model to load '
                '(connector | gear | bracket)'
    # In Humble there is no built‑in enum enforcement; listing the
    # options in the description is the usual pattern.  Your node or the
    # mapping code will handle unknown values.
)

# ---------------------------------------------------------------------------
# 2.  Callback that maps the name → real path and builds the Node
# ---------------------------------------------------------------------------
def launch_setup(context, *args, **kwargs):
    mesh_name = LaunchConfiguration('mesh_name').perform(context)

    # Your lookup table
    mesh_paths = {
        'connector': '/home/cv_ws/src/ros2_Jetpose/models/connector.obj',
        'chazi':     '/home/cv_ws/src/ros2_Jetpose/models/chazi.obj',
        'base_1':      '/home/cv_ws/src/ros2_Jetpose/models/base_1.obj',
        'base_2':   '/home/cv_ws/src/ros2_Jetpose/models/base_2.obj',
        'stop_sign':   '/home/cv_ws/src/ros2_Jetpose/models/stop_sign/stop_sign.obj',
        'base_cone_nohead': '/home/cv_ws/src/ros2_Jetpose/models/base_cone_nohead.obj',
        'base_ball':        '/home/cv_ws/src/ros2_Jetpose/models/base_ball.obj',
        'base_cube':       '/home/cv_ws/src/ros2_Jetpose/models/base_cube.obj',
        'base_cylinder':   '/home/cv_ws/src/ros2_Jetpose/models/base_cylinder.obj'
    }
    # Fallback if an unknown key is passed
    mesh_file = mesh_paths.get(mesh_name,
                               '/home/Jetpose/models/connector.obj')

    node = Node(
        package='ros2_Jetpose',
        executable='Jetpose_Node',
        name='jetpose_node',
        output='screen',
        parameters=[{
            'mesh_file':        mesh_file,  # resolved path
            'est_refine_iter':  ParameterValue(
                                    LaunchConfiguration('est_refine_iter'),
                                    value_type=int),
            'track_refine_iter': ParameterValue(
                                    LaunchConfiguration('track_refine_iter'),
                                    value_type=int),
            'debug':            ParameterValue(
                                    LaunchConfiguration('debug'),
                                    value_type=int),
        }],
    )
    return [node]

# ---------------------------------------------------------------------------
# 3.  Ordinary integer arguments (unchanged)
# ---------------------------------------------------------------------------
est_arg   = DeclareLaunchArgument('est_refine_iter',  default_value='5')
track_arg = DeclareLaunchArgument('track_refine_iter', default_value='2')
debug_arg = DeclareLaunchArgument('debug',            default_value='0')

# ---------------------------------------------------------------------------
# 4.  Assemble the LaunchDescription
# ---------------------------------------------------------------------------
def generate_launch_description():
    return LaunchDescription([
        mesh_select_arg,          # enum‑like selector
        est_arg, track_arg, debug_arg,
        OpaqueFunction(function=launch_setup),
    ])
