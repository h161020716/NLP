"""The Nav2 side of HV_NAV2=1: Nav2's controller server executes one constant-heading leg of the harness's own
route at a time, as a point robot on the free-space slice the harness sends. Protocol: nav2_link.py.

Run in the Nav2 environment (run/hv_one_explore.py starts it per episode), on a ROS domain of its own: on
the SLAM domain RTAB-Map already owns /map and the map frame. The nodes share this process group, so a group kill
reaches them too. Frames here: map -> odom is the identity (static), odom -> base_link is the
SLAM pose of each step; the slice is published on /map, where the local costmap's static layer reads it.

Time. Every node runs on /clock, the simulator's time, but the controller loop and the costmap update loop are
rclcpp::WallRate loops (nav2 1.1.20: controller_server.cpp computeControl, costmap_2d_ros.cpp mapUpdateLoop):
they keep cycling while the simulator waits, each time on the newest TF. A reply therefore waits for a command
computed from the pose of this step. DWB publishes local_plan with the header of the pose it used, which carries the
stamp of the TF it looked up, before the controller publishes cmd_vel (dwb_local_planner.cpp:
publishLocalPlan(pose.header, ...)); so the first cmd_vel after a local_plan stamped with this step's time is fresh.
A new goal starts only after the previous one has ended (cancelled), so no cycle of an old goal can answer for a new
one.
"""

from __future__ import annotations

import argparse
import math
import os
import signal
import subprocess
import sys
import time

import numpy as np
import rclpy
import zmq
from action_msgs.msg import GoalStatus
from builtin_interfaces.msg import Time
from geometry_msgs.msg import PoseStamped, TransformStamped, Twist
from nav2_msgs.action import FollowPath
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from rosgraph_msgs.msg import Clock
from std_srvs.srv import Trigger
from tf2_msgs.msg import TFMessage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nav2_link as link  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ENDED = {GoalStatus.STATUS_SUCCEEDED: "succeeded", GoalStatus.STATUS_ABORTED: "aborted",
         GoalStatus.STATUS_CANCELED: "canceled"}
NODES = (("nav2_controller", "controller_server"), ("nav2_lifecycle_manager", "lifecycle_manager"))


def stamp(t: float) -> Time:
    nanoseconds = int(round(t * 1e9))
    return Time(sec=nanoseconds // 1_000_000_000, nanosec=nanoseconds % 1_000_000_000)


def seconds(t: Time) -> float:
    return t.sec + t.nanosec * 1e-9


def place(pose, x, y, yaw):
    pose.position.x, pose.position.y = float(x), float(y)
    pose.orientation.z, pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)


class Side(Node):
    def __init__(self, timeout: float) -> None:
        super().__init__("hv_nav2_link")
        self.timeout = timeout
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.clock = self.create_publisher(Clock, "/clock", 10)
        self.tf = self.create_publisher(TFMessage, "/tf", 100)
        self.map = self.create_publisher(OccupancyGrid, "/map", latched)
        self.odom = self.create_publisher(Odometry, "/odom", 10)
        # local_plan first: when both wait in one spin, rclpy serves the subscriptions in creation order.
        self.create_subscription(Path, "/local_plan", self._on_plan, 10)
        self.create_subscription(Twist, "/cmd_vel", self._on_cmd, 10)
        self.follow = ActionClient(self, FollowPath, "follow_path")
        self.goal = self.result = self.need = self.fresh = None
        self.processes: list[subprocess.Popen] = []  # the Nav2 nodes: one that exits is an error, not a timeout
        self.planned = False
        # Every position goes out shifted so the slice's cell edges fall on the costmap's (multiples of the
        # resolution from 0): its cells then copy slice cells one to one instead of straddling two. Constant within
        # an episode (the slice grid is the SLAM map's); velocities do not change.
        self.shift = np.zeros(2)
        identity = TransformStamped()
        identity.header.frame_id, identity.child_frame_id = "map", "odom"
        identity.transform.rotation.w = 1.0
        self.create_publisher(TFMessage, "/tf_static", latched).publish(TFMessage(transforms=[identity]))

    def _on_plan(self, m: Path) -> None:
        if self.need is not None and seconds(m.header.stamp) >= self.need - 1e-6:
            self.planned = True

    def _on_cmd(self, m: Twist) -> None:
        if self.fresh is None and self.planned:
            self.fresh = [m.linear.x, m.linear.y, m.angular.z]

    def _spin_until(self, done, wall_seconds: float) -> bool:
        deadline = time.time() + wall_seconds
        while not done() and time.time() < deadline:
            rclpy.spin_once(self, timeout_sec=0.002)
        return done()

    def _expect(self, t: float) -> None:
        self.need, self.planned, self.fresh = t, False, None

    def publish(self, h: dict) -> None:
        """/clock, then odom -> base_link and the odometry of this step, all at its time."""
        t, (x, y, yaw), (vx, vy, wz) = h["t"], h["pose"], h["velocity"]
        x, y = np.subtract([x, y], self.shift)
        self.clock.publish(Clock(clock=stamp(t)))
        tf = TransformStamped()
        tf.header.stamp, tf.header.frame_id, tf.child_frame_id = stamp(t), "odom", "base_link"
        tf.transform.translation.x, tf.transform.translation.y = float(x), float(y)
        tf.transform.rotation.z, tf.transform.rotation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        self.tf.publish(TFMessage(transforms=[tf]))
        odom = Odometry()
        odom.header.stamp, odom.header.frame_id, odom.child_frame_id = stamp(t), "odom", "base_link"
        place(odom.pose.pose, x, y, yaw)
        odom.twist.twist.linear.x, odom.twist.twist.linear.y, odom.twist.twist.angular.z = map(float, (vx, vy, wz))
        self.odom.publish(odom)
        self._expect(t)

    def state(self) -> str:
        if self.goal is None:
            return "idle"
        return ENDED.get(self.result.result().status, "aborted") if self.result.done() else "active"

    def cancel(self) -> None:
        if self.goal is not None and not self.result.done():
            self.goal.cancel_goal_async()
            self._spin_until(self.result.done, self.timeout)
        self.goal = None

    def start(self, goal, t: float) -> str | None:
        """Send a goal. Returns the error when the action server does not answer or rejects it."""
        self.cancel()
        sent = self.follow.send_goal_async(goal)
        if not self._spin_until(sent.done, self.timeout):
            return f"Nav2 follow_path did not answer the goal within {self.timeout} s"
        if not sent.result().accepted:
            return "Nav2 follow_path rejected the goal (inactive server?)"
        self.goal = sent.result()
        self.result = self.goal.get_result_async()
        self._expect(t)  # only cycles of this goal from here on
        return None

    def answer(self, error: str | None = None) -> dict:
        """Wait for a command computed from the pose just published, or for the goal to end."""
        error = error or next((f"Nav2 {os.path.basename(p.args[0])} exited with code {p.returncode}"
                               for p in self.processes if p.poll() is not None), None)
        if error:  # not a controller abort: Nav2 itself is not working
            return dict(cmd_vel=[0.0, 0.0, 0.0], state="error", error=error, timeout=False)
        if self.goal is None:
            return dict(cmd_vel=[0.0, 0.0, 0.0], state="idle", timeout=False)
        arrived = self._spin_until(lambda: self.fresh is not None or self.result.done(), self.timeout)
        state = self.state()
        cmd = self.fresh if state == "active" and self.fresh is not None else [0.0, 0.0, 0.0]
        return dict(cmd_vel=cmd, state=state, timeout=not arrived)

    def show(self, h: dict, free: np.ndarray) -> None:
        """The slice as /map: 0 free, 100 lethal, row-major in y."""
        res = float(h["resolution"])
        self.shift = np.subtract(h["origin"], res * np.round(np.divide(h["origin"], res)))
        grid = OccupancyGrid()
        grid.header.stamp, grid.header.frame_id = stamp(h["t"]), "map"
        grid.info.resolution = float(h["resolution"])
        grid.info.width, grid.info.height = free.shape
        grid.info.origin.position.x, grid.info.origin.position.y = map(float, h["origin"] - self.shift)
        grid.info.origin.orientation.w = 1.0
        grid.data = np.where(free, 0, 100).astype(np.int8).T.ravel().tolist()
        self.map.publish(grid)

    def wait_active(self, seconds: float) -> bool:
        """Until the lifecycle manager has the controller server active. Its activation waits for the robot's
        transform (the costmap's), so a clock and a base pose at the origin go out meanwhile, at times before the first
        step's and rising (a repeated stamp is dropped)."""
        check = self.create_client(Trigger, "/lifecycle_manager/is_active")
        deadline, k = time.time() + seconds, 0
        while time.time() < deadline:
            k += 1
            self.publish(dict(t=1e-3 * k, pose=[0.0, 0.0, 0.0], velocity=[0.0, 0.0, 0.0]))
            if check.service_is_ready():
                answer = check.call_async(Trigger.Request())
                if self._spin_until(answer.done, 1.0) and answer.result().success:
                    return True
            self._spin_until(lambda: False, 0.2)
        return False

    def leg(self, h: dict, free: np.ndarray) -> dict:
        self.show(h, free)
        self.publish(h)
        path = Path()
        path.header.stamp, path.header.frame_id = stamp(h["t"]), "map"
        for x, y, yaw in h["path"]:
            pose = PoseStamped()
            pose.header = path.header
            place(pose.pose, x - self.shift[0], y - self.shift[1], yaw)
            path.poses.append(pose)
        return self.answer(self.start(FollowPath.Goal(path=path), h["t"]))


def launch(out: str, params: str, speed: float) -> list[subprocess.Popen]:
    """The Nav2 nodes, run directly (not through `ros2 run`, which leaves its child to a group signal), each with its
    log in the run directory."""
    from ament_index_python.packages import get_package_prefix

    limits = [f"FollowPath.{name}:={value}" for name, value in (
        ("max_vel_x", speed), ("min_vel_x", -speed), ("max_vel_y", speed), ("min_vel_y", -speed),
        ("max_speed_xy", speed))]
    processes = []
    for package, executable in NODES:
        command = [os.path.join(get_package_prefix(package), "lib", package, executable),
                   "--ros-args", "--params-file", params]
        if executable == "controller_server":
            command += [arg for limit in limits for arg in ("-p", limit)]
        with open(os.path.join(out, f"{executable}.log"), "a") as log:
            processes.append(subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT))
    return processes


def stop(processes: list[subprocess.Popen]) -> None:
    for process in processes:
        if process.poll() is not None:
            print(f"[nav2] {os.path.basename(process.args[0])} had exited with code {process.returncode}", flush=True)
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGKILL):  # ask, insist, end
        alive = [p for p in processes if p.poll() is None]
        for process in alive:
            process.send_signal(sig)
        deadline = time.time() + 5
        while time.time() < deadline and any(p.poll() is None for p in alive):
            time.sleep(0.1)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--address", required=True, help="where to listen, e.g. ipc://<run>/nav2.sock")
    p.add_argument("--out", required=True, help="directory for the Nav2 nodes' logs")
    p.add_argument("--params", default=os.path.join(HERE, "nav2_params.yaml"))
    p.add_argument("--speed", type=float, default=0.4 * float(os.environ.get("HV_NAV_SPEED", "1")) * 0.75,
                   help="m/s: the follower's translation command (0.4 x HV_NAV_SPEED) on the 0.75 m/s base")
    p.add_argument("--timeout", type=float, default=0.5, help="wall seconds to wait for one fresh command")
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)
    rclpy.init()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))  # after rclpy's own handlers: a plain kill stops the nodes
    side = Side(args.timeout)
    processes = side.processes = launch(args.out, args.params, args.speed)
    socket = zmq.Context.instance().socket(zmq.REP)
    try:
        if not side.wait_active(120.0):
            raise RuntimeError(f"Nav2's servers did not become active; see {args.out}")
        if not side.follow.wait_for_server(timeout_sec=30.0):
            raise RuntimeError(f"Nav2 action follow_path did not come up; see {args.out}")
        socket.bind(args.address)  # the socket appearing is the readiness signal
        print(f"[nav2] listening on {args.address}", flush=True)
        while True:
            if not socket.poll(20):
                rclpy.spin_once(side, timeout_sec=0.0)
                continue
            header, arrays = link.receive(socket)
            op = header["op"]
            if op == "close":
                side.cancel()
                link.send(socket, {"ok": True})
                break
            if op == "leg":
                reply = side.leg(header, arrays["free"])
            elif op == "step":
                side.publish(header)
                reply = side.answer()
            else:
                side.cancel()
                reply = dict(cmd_vel=[0.0, 0.0, 0.0], state="idle", timeout=False)
            link.send(socket, reply)
    finally:
        stop(processes)
        side.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
