"""The ROS 2 side of anybot's Nav2 link. Runs inside the ROS environment, never imported by anybot.

  anybot → ROS   /clock  /tf  /odom  /scan  /map      and goals for Nav2's NavigateToPose action
  ROS → anybot   /cmd_vel  /plan                      and how each goal ended
"""

from __future__ import annotations

import math
import os
import queue
import socket
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import wire  # noqa: E402

import rclpy  # noqa: E402
from action_msgs.msg import GoalStatus  # noqa: E402
from geometry_msgs.msg import TransformStamped, Twist  # noqa: E402
from lifecycle_msgs.srv import GetState  # noqa: E402
from nav2_msgs.action import NavigateToPose  # noqa: E402
from nav_msgs.msg import OccupancyGrid, Odometry, Path as PathMsg  # noqa: E402
from rclpy.action import ActionClient  # noqa: E402
from rclpy.clock import Clock, ClockType  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy  # noqa: E402
from rosgraph_msgs.msg import Clock as ClockMsg  # noqa: E402
from sensor_msgs.msg import LaserScan  # noqa: E402
from tf2_msgs.msg import TFMessage  # noqa: E402

LATCHED = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
ENDS = {GoalStatus.STATUS_SUCCEEDED: "succeeded", GoalStatus.STATUS_CANCELED: "canceled", GoalStatus.STATUS_ABORTED: "aborted"}


class Bridge(Node):
    def __init__(self, sock: socket.socket):
        super().__init__("anybot_bridge")
        self.sock, self.out = sock, threading.Lock()
        self.todo: queue.Queue = queue.Queue()
        self.clock_pub = self.create_publisher(ClockMsg, "/clock", 10)
        self.tf_pub = self.create_publisher(TFMessage, "/tf", 50)
        self.tf_static = self.create_publisher(TFMessage, "/tf_static", LATCHED)
        self.odom_pub = self.create_publisher(Odometry, "/odom", 10)
        self.scan_pub = self.create_publisher(LaserScan, "/scan", 5)
        self.map_pub = self.create_publisher(OccupancyGrid, "/map", LATCHED)
        self.create_subscription(Twist, "/cmd_vel", self.on_cmd, 10)
        self.create_subscription(PathMsg, "/plan", self.on_plan, 2)
        self.nav = ActionClient(self, NavigateToPose, "navigate_to_pose")
        self.bt_state = self.create_client(GetState, "/bt_navigator/get_state")
        self.goal_id, self.active_goal, self.ready, self.asking = None, None, False, False
        self.xy = (0.0, 0.0)
        wall = Clock(clock_type=ClockType.STEADY_TIME)
        self.create_timer(0.02, self.work, clock=wall)
        self.create_timer(0.5, self.check_ready, clock=wall)
        threading.Thread(target=self.read, daemon=True).start()

    # ------------------------------------------------------------------ to anybot

    def tell(self, msg: dict) -> None:
        try:
            with self.out:
                wire.send(self.sock, msg)
        except OSError:
            os._exit(0)  # anybot is gone: so are we

    def on_cmd(self, m: Twist) -> None:
        self.tell({"op": "cmd", "v": [m.linear.x, m.linear.y, m.angular.z]})

    def on_plan(self, m: PathMsg) -> None:
        pts = [[round(p.pose.position.x, 3), round(p.pose.position.y, 3)] for p in m.poses]
        self.tell({"op": "path", "points": pts[::4] + pts[-1:]})

    def check_ready(self) -> None:
        """Ready = the last lifecycle node (bt_navigator) is active, so a goal sent now will be taken."""
        if self.ready or self.asking or not self.bt_state.service_is_ready():
            return
        self.asking = True

        def answer(f) -> None:
            self.asking = False
            if f.result() is not None and f.result().current_state.label == "active" and self.nav.server_is_ready():
                self.ready = True
                self.tell({"op": "ready"})

        self.bt_state.call_async(GetState.Request()).add_done_callback(answer)

    # ------------------------------------------------------------------ from anybot

    def read(self) -> None:
        try:
            while True:
                msg, blob = wire.recv(self.sock)
                if msg["op"] in ("goal", "cancel"):
                    self.todo.put(msg)  # actions are handled in the executor's thread
                else:
                    getattr(self, "pub_" + msg["op"])(msg, blob)
        except (OSError, ConnectionError):
            os._exit(0)

    @staticmethod
    def stamp(t: float):
        from builtin_interfaces.msg import Time

        return Time(sec=int(t), nanosec=int((t % 1.0) * 1e9))

    def tf(self, parent: str, child: str, x: float, y: float, z: float, yaw: float, t: float) -> TransformStamped:
        m = TransformStamped()
        m.header.stamp, m.header.frame_id, m.child_frame_id = self.stamp(t), parent, child
        m.transform.translation.x, m.transform.translation.y, m.transform.translation.z = x, y, z
        m.transform.rotation.z, m.transform.rotation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        return m

    def pub_frames(self, msg: dict, _) -> None:
        # The simulator knows where the robot is: odometry does not drift, so map and odom coincide.
        self.tf_static.publish(TFMessage(transforms=[
            self.tf("map", "odom", 0.0, 0.0, 0.0, 0.0, 0.0),
            self.tf("base_link", "laser", 0.0, 0.0, float(msg["laser_z"]), 0.0, 0.0)]))

    def pub_state(self, msg: dict, _) -> None:
        t, (x, y, yaw), (vx, vy, w) = msg["t"], msg["pose"], msg["vel"]
        self.xy = (x, y)
        self.clock_pub.publish(ClockMsg(clock=self.stamp(t)))
        self.tf_pub.publish(TFMessage(transforms=[self.tf("odom", "base_link", x, y, 0.0, yaw, t)]))
        o = Odometry()
        o.header.stamp, o.header.frame_id, o.child_frame_id = self.stamp(t), "odom", "base_link"
        o.pose.pose.position.x, o.pose.pose.position.y = x, y
        o.pose.pose.orientation.z, o.pose.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        o.twist.twist.linear.x, o.twist.twist.linear.y, o.twist.twist.angular.z = vx, vy, w
        self.odom_pub.publish(o)

    def pub_scan(self, msg: dict, blob: bytes) -> None:
        import array

        s = LaserScan()
        s.header.stamp, s.header.frame_id = self.stamp(msg["t"]), "laser"
        s.angle_min, s.angle_increment = msg["amin"], msg["ainc"]
        s.range_min, s.range_max = 0.05, msg["rmax"]
        s.ranges = array.array("f", blob)  # inf = nothing hit: Nav2 clears along that ray
        s.angle_max = s.angle_min + s.angle_increment * (len(s.ranges) - 1)
        self.scan_pub.publish(s)

    def pub_map(self, msg: dict, blob: bytes) -> None:
        import array

        g = OccupancyGrid()
        g.header.frame_id = "map"
        g.info.resolution, g.info.width, g.info.height = msg["res"], msg["w"], msg["h"]
        g.info.origin.position.x, g.info.origin.position.y = msg["x"], msg["y"]
        g.info.origin.orientation.w = 1.0
        g.data = array.array("b", blob)
        self.map_pub.publish(g)

    # ------------------------------------------------------------------ goals

    def work(self) -> None:
        while True:
            try:
                msg = self.todo.get_nowait()
            except queue.Empty:
                return
            if msg["op"] == "cancel":
                self.goal_id = None
                if self.active_goal is not None:
                    self.active_goal.cancel_goal_async()
                    self.active_goal = None
            else:
                self.send_goal(msg)

    def send_goal(self, msg: dict) -> None:
        gid = self.goal_id = msg["id"]
        g = NavigateToPose.Goal()
        g.pose.header.frame_id = "map"  # stamp 0: the latest transform
        g.pose.pose.position.x, g.pose.pose.position.y = msg["x"], msg["y"]
        yaw = msg["yaw"]
        if yaw is None:  # any heading will do: the one it arrives with, or it would turn for nothing at the end
            yaw = math.atan2(msg["y"] - self.xy[1], msg["x"] - self.xy[0])
        g.pose.pose.orientation.z, g.pose.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        g.behavior_tree = msg["tree"]

        def accepted(f) -> None:
            h = f.result()
            if gid != self.goal_id:  # cancelled or replaced meanwhile
                if h is not None and h.accepted and self.goal_id is None:
                    h.cancel_goal_async()
                return
            if h is None or not h.accepted:
                self.tell({"op": "result", "id": gid, "status": "rejected"})
                return
            self.active_goal = h
            h.get_result_async().add_done_callback(finished)

        def finished(f) -> None:
            r = f.result()
            if gid == self.goal_id:
                self.active_goal = self.goal_id = None
                self.tell({"op": "result", "id": gid, "status": ENDS.get(r.status, str(r.status)),
                           "error": int(getattr(r.result, "error_code", 0))})

        self.nav.send_goal_async(g).add_done_callback(accepted)


def main() -> None:
    sock = socket.create_connection(("127.0.0.1", int(os.environ["ANYBOT_ROS_PORT"])), timeout=10)
    sock.settimeout(None)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    wire.send(sock, {"op": "hello", "token": os.environ["ANYBOT_ROS_TOKEN"]})
    rclpy.init()
    try:
        rclpy.spin(Bridge(sock))
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass


if __name__ == "__main__":
    main()
