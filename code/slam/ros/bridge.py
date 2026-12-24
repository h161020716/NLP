"""The ROS side of the SLAM link: runs FAST-LIO2 (and RTAB-Map), publishes each simulator step's sensor
data, and answers with the newest odometry and map correction. Protocol: lioslam/link.py.

Run in the ROS environment (scripts/ros_env.sh). One bridge per simulator; give each its own ROS_DOMAIN_ID.

A scan is answered only once FAST-LIO2 has returned the odometry for it, so a run does not depend on how
fast this machine happens to be. FAST-LIO2 runs on wall time on purpose: its main loop is a timer on the
node clock, which would stand still while the simulator waits for it. It stamps its output from the message
stamps, so everything downstream is on simulated time.

Frames: body = the LiDAR/IMU frame; camera_init = FAST-LIO2's odometry frame (the body at its first scan);
map = RTAB-Map's frame; head_optical = the head camera (z forward, x right, y down).
"""

from __future__ import annotations

import argparse
import array
import os
import signal
import subprocess
import sys
import time

import numpy as np
import rclpy
import zmq
from builtin_interfaces.msg import Time
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import CameraInfo, Image, Imu, PointCloud2, PointField
from tf2_msgs.msg import TFMessage

LIOSLAM = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, LIOSLAM)
from lioslam import link  # noqa: E402


def stamp(t: float) -> Time:
    nanoseconds = int(round(t * 1e9))
    return Time(sec=nanoseconds // 1_000_000_000, nanosec=nanoseconds % 1_000_000_000)


def seconds(t: Time) -> float:
    return t.sec + t.nanosec * 1e-9


def raw(a: np.ndarray) -> array.array:
    """A message's byte field. As an array it is taken as is; plain bytes would be checked one by one in Python."""
    return array.array("B", np.ascontiguousarray(a).tobytes())


class Bridge(Node):
    def __init__(self, out: str, rtabmap: bool, timeout: float) -> None:
        super().__init__("lioslam_bridge")
        self.out, self.rtabmap, self.timeout = out, rtabmap, timeout
        self.processes: list[subprocess.Popen] = []
        self.odometry: tuple[float, list[float]] | None = None
        self.correction = list(link.IDENTITY)
        self.episode = 0
        self.clock = self.create_publisher(Clock, "/clock", 10)
        self.imu = self.create_publisher(Imu, "/livox/imu", 200)
        self.lidar = self.create_publisher(PointCloud2, "/livox/lidar", 10)
        self.rgb = self.create_publisher(Image, "/head/rgb", 10)
        self.depth = self.create_publisher(Image, "/head/depth", 10)
        self.info = self.create_publisher(CameraInfo, "/head/camera_info", 10)
        self.tf = self.create_publisher(TFMessage, "/tf", 100)
        self.create_subscription(Odometry, "/Odometry", self._on_odometry, 50)
        self.create_subscription(TFMessage, "/tf", self._on_tf, 100)

    def _on_odometry(self, m: Odometry) -> None:
        p, q = m.pose.pose.position, m.pose.pose.orientation
        self.odometry = (seconds(m.header.stamp), [p.x, p.y, p.z, q.x, q.y, q.z, q.w])

    def _on_tf(self, m: TFMessage) -> None:
        for t in m.transforms:
            if t.header.frame_id == "map" and t.child_frame_id == "camera_init":
                p, q = t.transform.translation, t.transform.rotation
                self.correction = [p.x, p.y, p.z, q.x, q.y, q.z, q.w]

    def _spin_until(self, done, wall_seconds: float) -> bool:
        deadline = time.time() + wall_seconds
        while not done() and time.time() < deadline:
            rclpy.spin_once(self, timeout_sec=0.005)
        return done()

    def stop(self) -> None:
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGKILL):  # ask, insist, end
            alive = [p for p in self.processes if p.poll() is None]
            for process in alive:
                os.killpg(process.pid, sig)
            deadline = time.time() + 5
            while time.time() < deadline and any(p.poll() is None for p in alive):
                time.sleep(0.1)
        self.processes = []

    def restart(self) -> dict:
        """Start SLAM from nothing: the map, the odometry frame and the correction all begin again."""
        self.stop()
        self._spin_until(lambda: self.lidar.get_subscription_count() == 0, 5.0)  # let the old nodes leave the graph
        self.episode += 1
        self.odometry, self.correction = None, list(link.IDENTITY)
        os.makedirs(self.out, exist_ok=True)

        def launch(name: str, command: list[str], **environment: str) -> None:
            log = open(os.path.join(self.out, f"{name}.log"), "a")
            log.write(f"=== episode {self.episode}\n")
            log.flush()
            self.processes.append(subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                                                   env={**os.environ, **environment}))

        launch("fastlio", [os.path.join(LIOSLAM, "ws/install/fast_lio/lib/fast_lio/fastlio_mapping"), "--ros-args",
                           "--params-file", os.environ.get("LIOSLAM_FASTLIO_CONFIG", os.path.join(LIOSLAM, "config/fastlio_sim.yaml"))])
        if self.rtabmap:
            launch("rtabmap", ["ros2", "launch", os.path.join(LIOSLAM, "ros/rtabmap.launch.py")],
                   LIOSLAM_RTABMAP_DB=os.path.join(self.out, "rtabmap.db"))
        # The first scans are the static start FAST-LIO2 initializes from: do not send them into the void.
        ready = self._spin_until(lambda: self.lidar.get_subscription_count() >= 1 and self.imu.get_subscription_count() >= 1, 30.0)
        if self.rtabmap:
            ready = ready and self._spin_until(lambda: self.rgb.get_subscription_count() >= 1, 30.0)
        dead = [p.args[0] for p in self.processes if p.poll() is not None]
        return {"ok": bool(ready and not dead), "episode": self.episode, "error": f"exited: {dead}" if dead else ("" if ready else "SLAM nodes did not subscribe in 30 s")}

    def step(self, h: dict, a: dict[str, np.ndarray]) -> dict:
        t = h["t"]
        self.clock.publish(Clock(clock=stamp(t)))
        imu = Imu()
        imu.header.stamp, imu.header.frame_id = stamp(t), "body"
        imu.angular_velocity.x, imu.angular_velocity.y, imu.angular_velocity.z = h["gyro"]
        imu.linear_acceleration.x, imu.linear_acceleration.y, imu.linear_acceleration.z = h["force"]
        imu.orientation.w = 1.0
        self.imu.publish(imu)

        if "rgb" in a:
            pose, k = h["camera"], np.asarray(h["k"], dtype=np.float64).reshape(3, 3)
            tf = TransformStamped()
            tf.header.stamp, tf.header.frame_id, tf.child_frame_id = stamp(t), "body", "head_optical"
            tf.transform.translation.x, tf.transform.translation.y, tf.transform.translation.z = pose[:3]
            tf.transform.rotation.x, tf.transform.rotation.y, tf.transform.rotation.z, tf.transform.rotation.w = pose[3:]
            self.tf.publish(TFMessage(transforms=[tf]))
            height, width = a["rgb"].shape[:2]
            info = CameraInfo(height=height, width=width, distortion_model="plumb_bob", d=[0.0] * 5)
            info.header.stamp, info.header.frame_id = stamp(t), "head_optical"
            info.k, info.r = k.reshape(-1).tolist(), np.eye(3).reshape(-1).tolist()
            info.p = np.column_stack([k, np.zeros(3)]).reshape(-1).tolist()
            self.info.publish(info)
            for publisher, pixels, encoding in ((self.rgb, a["rgb"], "rgb8"), (self.depth, a["depth_mm"], "16UC1")):
                image = Image(height=height, width=width, encoding=encoding, is_bigendian=0, step=pixels.strides[0])
                image.header.stamp, image.header.frame_id = stamp(t), "head_optical"
                image.data = raw(pixels)
                publisher.publish(image)

        answered = None
        if "scan" in a:
            data = np.zeros((len(a["scan"]), 4), dtype=np.float32)
            data[:, :3] = a["scan"]
            cloud = PointCloud2(height=1, width=len(data), is_dense=True, is_bigendian=False, point_step=16, row_step=16 * len(data))
            cloud.header.stamp, cloud.header.frame_id = stamp(t), "body"
            cloud.fields = [PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1) for i, n in enumerate(("x", "y", "z", "intensity"))]
            cloud.data = raw(data)
            self.lidar.publish(cloud)
            # FAST-LIO2 re-stamps each IMU through a double and truncates the nanoseconds, so this step's IMU can
            # read 1 ns older than the scan; the scan then waits for the next IMU, which comes only after this
            # reply (40% of scans, 3 s each). A copy of the reading 1 us later releases the scan at once.
            imu.header.stamp = stamp(t + 1e-6)
            self.imu.publish(imu)
            # Until its IMU is initialized FAST-LIO2 answers nothing: wait only briefly for those first scans.
            answered = self._spin_until(lambda: self.odometry is not None and self.odometry[0] >= t - 1e-4,
                                        self.timeout if self.odometry else 0.3)
        else:
            rclpy.spin_once(self, timeout_sec=0.0)
        stamp_, pose = self.odometry if self.odometry else (None, None)
        return {"odom_stamp": stamp_, "odom": pose, "correction": self.correction, "answered": answered}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--address", required=True, help="where to listen, e.g. ipc:///path/to/tmp/lioslam/run/a.sock")
    p.add_argument("--out", required=True, help="directory for the SLAM processes' logs and RTAB-Map's database")
    p.add_argument("--rtabmap", action="store_true", help="run RTAB-Map on top of FAST-LIO2")
    p.add_argument("--timeout", type=float, default=3.0, help="wall seconds to wait for one scan's odometry")
    args = p.parse_args()

    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))  # so a plain kill still stops the SLAM processes below
    rclpy.init()
    bridge = Bridge(args.out, args.rtabmap, args.timeout)
    socket = zmq.Context.instance().socket(zmq.REP)
    socket.bind(args.address)
    print(f"[bridge] listening on {args.address}", flush=True)
    try:
        while True:
            if not socket.poll(20):
                rclpy.spin_once(bridge, timeout_sec=0.0)
                continue
            header, arrays = link.receive(socket)
            if header["op"] == "close":
                link.send(socket, {"ok": True})
                break
            link.send(socket, bridge.restart() if header["op"] == "reset" else bridge.step(header, arrays))
    finally:
        bridge.stop()
        bridge.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
