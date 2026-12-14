from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import ExecuteProcess, TimerAction, SetEnvironmentVariable
from ament_index_python.packages import get_package_share_directory
import os
import shutil

def generate_launch_description():

    pkg_desc = get_package_share_directory('description')
    xacro_file = os.path.join(pkg_desc, 'urdf', 'robot.urdf.xacro')
    
    pkg_sim = get_package_share_directory('simulation')

    world_file = os.path.join(
        pkg_sim,
        'worlds',
        'mercury.sdf'
    )
    images_dir = os.path.join(pkg_sim, 'models', 'images')

    import re
    with open(world_file, 'r') as f:
        world_content = f.read()

    for i in range(1, 7):
        world_content = world_content.replace(
            f'photo{i}.jpg',
            f'file://{images_dir}/photo{i}.jpg'
        )

    is_ign = bool(shutil.which('ign'))
    if is_ign:
        for gz_plg, ign_plg in [
            ('gz-sim-physics-system', 'ignition-gazebo-physics-system'),
            ('gz::sim::systems::Physics', 'ignition::gazebo::systems::Physics'),
            ('gz-sim-user-commands-system', 'ignition-gazebo-user-commands-system'),
            ('gz::sim::systems::UserCommands', 'ignition::gazebo::systems::UserCommands'),
            ('gz-sim-scene-broadcaster-system', 'ignition-gazebo-scene-broadcaster-system'),
            ('gz::sim::systems::SceneBroadcaster', 'ignition::gazebo::systems::SceneBroadcaster'),
            ('gz-sim-contact-system', 'ignition-gazebo-contact-system'),
            ('gz::sim::systems::Contact', 'ignition::gazebo::systems::Contact'),
            ('gz-sim-navsat-system', 'ignition-gazebo-navsat-system'),
            ('gz::sim::systems::NavSat', 'ignition::gazebo::systems::NavSat'),
            ('gz-sim-imu-system', 'ignition-gazebo-imu-system'),
            ('gz::sim::systems::Imu', 'ignition::gazebo::systems::Imu'),
            ('gz-sim-sensors-system', 'ignition-gazebo-sensors-system'),
            ('gz::sim::systems::Sensors', 'ignition::gazebo::systems::Sensors'),
        ]:
            world_content = world_content.replace(gz_plg, ign_plg)

    import tempfile
    tmp = tempfile.NamedTemporaryFile(mode='w', suffix='.sdf', delete=False)
    tmp.write(world_content)
    tmp.flush()
    world_file = tmp.name

    models_path = os.path.join(pkg_sim, 'models') + ':' + os.path.join(pkg_sim, 'models', 'images')
    sim_cmd = ['ign', 'gazebo', '-r', world_file] if is_ign else ['gz', 'sim', '-r', world_file]

    return LaunchDescription([

        SetEnvironmentVariable('GZ_IP', '127.0.0.1'),
        SetEnvironmentVariable('IGN_IP', '127.0.0.1'),

        SetEnvironmentVariable('GZ_SIM_RESOURCE_PATH', models_path),
        SetEnvironmentVariable('IGN_GAZEBO_RESOURCE_PATH', models_path),
        SetEnvironmentVariable('GZ_SIM_SYSTEM_PLUGIN_PATH', '/opt/ros/humble/lib'),
        SetEnvironmentVariable('IGN_GAZEBO_SYSTEM_PLUGIN_PATH', '/opt/ros/humble/lib'),

        ExecuteProcess(
            cmd=sim_cmd,
            output='screen'
        ),

        Node(
            package='ros_gz_sim',
            executable='create',
            arguments=[
                '-topic', 'robot_description',
                # '-x', '20.0',
                # '-y', '-38.0',
                # '-Y', '-3.14',
            ],
            parameters=[{'use_sim_time': True}],    
            output='screen'
        ),

        TimerAction(
            period=5.0,
            actions=[
                Node(
                    package='controller_manager',
                    executable='spawner',
                    arguments=['joint_state_broadcaster'],
                    parameters=[{'use_sim_time': True}],
                    output='screen'
                ),
                Node(
                    package='controller_manager',
                    executable='spawner',
                    arguments=['diff_drive_controller'],
                    parameters=[{'use_sim_time': True}],
                    output='screen'
                ),
                Node(
                    package='controller_manager',
                    executable='spawner',
                    arguments=['turret_controller'],
                    parameters=[{'use_sim_time': True}],
                    output='screen'
                ),
            ]
        ),
        
        Node(
            package='ros_gz_bridge',
            executable='parameter_bridge',
            arguments=[
                '/cmd_vel@geometry_msgs/msg/Twist@gz.msgs.Twist',
                '/odom@nav_msgs/msg/Odometry@gz.msgs.Odometry',
                '/imu@sensor_msgs/msg/Imu@gz.msgs.IMU',
                '/gps@sensor_msgs/msg/NavSatFix@gz.msgs.NavSat',
                '/scan@sensor_msgs/msg/LaserScan@gz.msgs.LaserScan',
                '/turret_camera/image_raw@sensor_msgs/msg/Image@gz.msgs.Image',
                '/camera/image_raw@sensor_msgs/msg/Image@gz.msgs.Image',
                '/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock',
                '/tf@tf2_msgs/msg/TFMessage@gz.msgs.Pose_V',
            ],
            parameters=[{'use_sim_time': True}],
            output='screen'
        ),

        Node(
            package='bringup',
            executable='twist_to_stamped',
            name='twist_to_stamped',
            parameters=[{'use_sim_time': True}],
            output='screen'
        ),
    ])