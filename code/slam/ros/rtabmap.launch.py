"""RTAB-Map on top of FAST-LIO2 for the simulated R1 Pro: loop closure and the map -> odometry correction.

Parameters are DREAM's (src/dream_ros2_bridge/launch/dream_rtabmap_slam.launch.py, "balanced" profile, MIT),
with the topics of this project, simulated time, and the database kept out of the shared home directory.
"""

import os

from launch import LaunchDescription
from launch_ros.actions import Node

DATABASE = os.environ.get("LIOSLAM_RTABMAP_DB", "/path/to/tmp/lioslam/rtabmap.db")
VOXEL = "0.1"


def generate_launch_description():
    shared = {
        "use_sim_time": True,
        "frame_id": "body",
        "qos": 1,
        "wait_for_transform": 0.5,
        "approx_sync": True,
        "approx_sync_max_interval": 0.1,
        "topic_queue_size": 20,
        "sync_queue_size": 20,
        "Icp/PointToPlane": "true",
        "Icp/Iterations": "30",
        "Icp/VoxelSize": VOXEL,
        "Icp/Epsilon": "0.001",
        "Icp/PointToPlaneK": "5",
        "Icp/PointToPlaneRadius": "0",
        "Icp/MaxTranslation": "0.6",
        "Icp/MaxCorrespondenceDistance": "0.2",
        "Icp/Strategy": "1",
        "Icp/OutlierRatio": "0.85",
    }
    rtabmap = {
        "database_path": DATABASE,
        "subscribe_depth": False,
        "subscribe_rgb": False,
        "subscribe_rgbd": True,
        "subscribe_odom_info": False,  # the odometry is FAST-LIO2's, not RTAB-Map's
        "subscribe_scan_cloud": True,
        "odom_sensor_sync": False,
        "map_frame_id": "map",
        "odom_frame_id": "camera_init",  # FAST-LIO2's odometry frame
        "Rtabmap/DetectionRate": "3.0",
        "RGBD/ProximityMaxGraphDepth": "0",
        "RGBD/ProximityPathMaxNeighbors": "0",
        "RGBD/AngularUpdate": "0.05",
        "RGBD/LinearUpdate": "0.05",
        "RGBD/CreateOccupancyGrid": "false",
        "RGBD/ForceOdom3DoF": "true",
        "Grid/3D": "false",
        "Grid/Sensor": "0",
        "Mem/NotLinkedNodesKept": "false",
        "Mem/STMSize": "60",
        "Mem/DepthCompressionFormat": ".png",
        "Reg/Force3DoF": "true",
        "Reg/RepeatOnce": "true",
        "Reg/Strategy": "2",  # visual, then ICP
        "Icp/CorrespondenceRatio": "0.1",
    }
    remappings = [
        ("odom", "/Odometry"),
        ("imu", "imu_not_used"),
        ("rgb/image", "/head/rgb"),
        ("rgb/camera_info", "/head/camera_info"),
        ("depth/image", "/head/depth"),
    ]
    return LaunchDescription([
        Node(package="rtabmap_sync", executable="rgbd_sync", output="screen", namespace="rtabmap",
             parameters=[{"approx_sync": True, "approx_sync_max_interval": 0.03, "use_sim_time": True}], remappings=remappings),
        Node(package="rtabmap_slam", executable="rtabmap", output="screen", namespace="rtabmap",
             parameters=[shared, rtabmap, {"rgbd_cameras": 1}],
             remappings=remappings + [("scan_cloud", "/cloud_registered_body")],
             arguments=["-d"]),  # start from an empty database every run
    ])
