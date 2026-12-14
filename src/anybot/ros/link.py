"""anybot's side of the Nav2 link: starts Nav2 for a robot, feeds it what the robot senses, takes back velocities.

Nav2 lives in its own process and its own environment (~/.anybot/ros, installed by `anybot ros setup`). The two
talk over a socket on this machine (see wire.py); anybot never imports ROS.

  source (a robot)  ──state 50 Hz, lidar 10 Hz, map──►  bridge_node.py ──►  Nav2
                    ◄──────velocity, path, result──────

A `source` is anything with: spec() → dict, state() → (t, (x, y, yaw), (vx, vy, w)), grid() → Planner,
sense() → the same state plus a lidar Scan of that very instant (a scan paired with an older pose smears walls).
Simulated time drives ROS time (/clock): if the laptop slows down, Nav2 slows down with the simulation.
"""

from __future__ import annotations

import json
import os
import secrets
import shutil
import signal
import socket
import subprocess
import threading
import time
from pathlib import Path

import numpy as np

from anybot.ros import wire

HERE = Path(__file__).parent
HOME = Path(os.environ.get("ANYBOT_ROS_HOME", Path.home() / ".anybot" / "ros"))
PIXI = HOME / "bin" / "pixi"
ENV = HOME / "env"
RUN = HOME / "run"
STATE_DT, SCAN_DT = 0.02, 0.1  # simulated seconds


def installed() -> bool:
    return PIXI.exists() and (ENV / ".pixi" / "envs" / "default" / "share" / "nav2_bt_navigator").exists()


def ros_env() -> dict:
    """Environment for ROS processes: only this machine, CycloneDDS, caches inside ~/.anybot/ros."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(("VIRTUAL_ENV", "PYTHON", "CONDA", "UV_"))}
    env.update(PIXI_HOME=str(HOME / "pixi"), PIXI_CACHE_DIR=str(HOME / "cache"), RMW_IMPLEMENTATION="rmw_cyclonedds_cpp",
               ROS_AUTOMATIC_DISCOVERY_RANGE="LOCALHOST", ROS_LOG_DIR=str(HOME / "log"),
               ROS_DOMAIN_ID=os.environ.get("ROS_DOMAIN_ID") or current_domain() or "87")
    return env


def current_domain() -> str | None:
    """The ROS domain of the Nav2 started last (each studio has its own, so two of them never mix)."""
    try:
        return (RUN / "domain").read_text().strip() or None
    except OSError:
        return None


def run_tool(args: list[str]) -> int:
    """`anybot ros exec ros2 topic list`: any command inside the ROS environment, on the running Nav2's domain."""
    if not installed():
        raise NavError("ROS 2 / Nav2 is not installed. Run `anybot ros setup` first.")
    return subprocess.call([str(PIXI), "run", "--frozen", "--manifest-path", str(ENV / "pixi.toml"), *args], env=ros_env())


# ---------------------------------------------------------------------- Nav2 configuration

def nav2_params(spec: dict) -> dict:
    """Nav2's parameters for a robot. spec: length, width (m), vmax, wmax, and optionally vmin and omni."""
    half_w = spec["width"] / 2
    front, back = spec.get("front", spec["length"] / 2), spec.get("back", spec["length"] / 2)
    half_l = max(front, back)
    long = spec["length"] > 1.3 * spec["width"]  # a long robot needs its real shape to pass a door lengthwise

    # Two sizes of the same robot. The planner keeps more room than needed, so that its paths do not graze walls.
    # The collision check takes one map cell (5 cm) off, because map and lidar cells are both rounded up: without it
    # a 0.57 m base is refused in a 0.75 m passage it fits through.
    def shape(pad: float) -> dict:
        f, b, w = front + pad, back + pad, half_w + pad
        l = half_l + pad
        return ({"footprint": json.dumps([[round(x, 3), round(y, 3)] for x, y in ((f, w), (f, -w), (-b, -w), (-b, w))])} if long
                else {"robot_radius": float(max(l, w))})

    inflation = float(max(half_l, half_w) + 0.25)
    wmax = float(spec["wmax"])
    scan = {"plugin": "nav2_costmap_2d::ObstacleLayer", "enabled": True, "observation_sources": "scan",
            "scan": {"topic": "/scan", "data_type": "LaserScan", "clearing": True, "marking": True, "inf_is_valid": True,
                     "max_obstacle_height": 2.0, "obstacle_max_range": 5.0, "raytrace_max_range": 6.0}}
    static = {"plugin": "nav2_costmap_2d::StaticLayer", "enabled": True, "map_subscribe_transient_local": True,
              "map_topic": "/map", "subscribe_to_updates": False}
    inflate = {"plugin": "nav2_costmap_2d::InflationLayer", "enabled": True, "cost_scaling_factor": 3.0,
               "inflation_radius": inflation}
    costmap = {"use_sim_time": True, "robot_base_frame": "base_link", "resolution": 0.05, "transform_tolerance": 0.3,
               "plugins": ["static_layer", "obstacle_layer", "inflation_layer"], "static_layer": static,
               "obstacle_layer": scan, "inflation_layer": inflate}

    def node(**kw) -> dict:
        return {"ros__parameters": {"use_sim_time": True, **kw}}

    return {
        "bt_navigator": node(global_frame="map", robot_base_frame="base_link", odom_topic="/odom", bt_loop_duration=20,
                             default_server_timeout=200, wait_for_service_timeout=5000, transform_tolerance=0.3,
                             navigators=["navigate_to_pose"],
                             navigate_to_pose={"plugin": "nav2_bt_navigator::NavigateToPoseNavigator"},
                             error_code_names=["compute_path_error_code", "follow_path_error_code"]),
        "planner_server": node(planner_plugins=["GridBased"], expected_planner_frequency=2.0,
                               GridBased={"plugin": "nav2_navfn_planner::NavfnPlanner", "tolerance": 0.5,
                                          "use_astar": False, "allow_unknown": True}),
        "controller_server": node(
            controller_frequency=20.0, failure_tolerance=1.0, min_theta_velocity_threshold=0.01,
            progress_checker_plugins=["progress"], goal_checker_plugins=["any_yaw", "with_yaw"],
            controller_plugins=["FollowPath"],
            progress={"plugin": "nav2_controller::PoseProgressChecker", "required_movement_radius": 0.15,
                      "required_movement_angle": 0.3, "movement_time_allowance": 6.0},
            any_yaw={"plugin": "nav2_controller::SimpleGoalChecker", "stateful": True,
                     "xy_goal_tolerance": float(spec.get("xy_tol", 0.1)), "yaw_goal_tolerance": 6.3},
            with_yaw={"plugin": "nav2_controller::SimpleGoalChecker", "stateful": True,
                      "xy_goal_tolerance": float(spec.get("xy_tol", 0.1)), "yaw_goal_tolerance": 0.08},
            FollowPath=_mppi(spec) if spec.get("omni") else _pursuit(spec)),
        "behavior_server": node(local_costmap_topic="local_costmap/costmap_raw", global_costmap_topic="global_costmap/costmap_raw",
                                local_footprint_topic="local_costmap/published_footprint",
                                global_footprint_topic="global_costmap/published_footprint",
                                cycle_frequency=10.0, behavior_plugins=["spin", "backup", "wait"],
                                spin={"plugin": "nav2_behaviors::Spin"}, backup={"plugin": "nav2_behaviors::BackUp"},
                                wait={"plugin": "nav2_behaviors::Wait"}, local_frame="odom", global_frame="map",
                                robot_base_frame="base_link", transform_tolerance=0.3, simulate_ahead_time=1.0,
                                max_rotational_vel=wmax, min_rotational_vel=0.3, rotational_acc_lim=3.0),
        "local_costmap": {"local_costmap": node(global_frame="odom", rolling_window=True, width=4, height=4,
                                                update_frequency=5.0, publish_frequency=2.0, **costmap, **shape(-0.05))},
        "global_costmap": {"global_costmap": node(global_frame="map", update_frequency=1.0, publish_frequency=0.5,
                                                  track_unknown_space=False, **costmap, **shape(0.0 if spec.get("omni") else 0.05))},
        "lifecycle_manager": node(autostart=True, bond_timeout=0.0,
                                  node_names=["controller_server", "planner_server", "behavior_server", "bt_navigator"]),
    }


def _pursuit(spec: dict) -> dict:
    """Robots that go where they face (Go2, G1, wheels)."""
    vmax, wmax, vmin = float(spec["vmax"]), float(spec["wmax"]), float(spec.get("vmin", 0.05))
    return {
        # Turn towards the path first, then follow it with a regulated pure pursuit: slower near
        # obstacles and in bends, stopping if what is ahead would be a collision.
        "plugin": "nav2_rotation_shim_controller::RotationShimController",
        "primary_controller": "nav2_regulated_pure_pursuit_controller::RegulatedPurePursuitController",
        "angular_dist_threshold": 0.4, "forward_sampling_distance": 0.4, "angular_disengage_threshold": 0.15,
        "rotate_to_heading_angular_vel": wmax, "max_angular_accel": 3.0, "simulate_ahead_time": 0.5,
        "rotate_to_goal_heading": True, "closed_loop": False,
        "desired_linear_vel": vmax, "lookahead_dist": 0.4, "min_lookahead_dist": 0.25, "max_lookahead_dist": 0.5,
        "lookahead_time": 1.0, "use_velocity_scaled_lookahead_dist": True, "use_rotate_to_heading": False,
        "min_approach_linear_velocity": max(vmin, 0.05), "approach_velocity_scaling_dist": 0.5,
        "use_regulated_linear_velocity_scaling": True, "regulated_linear_scaling_min_radius": 0.6,
        "regulated_linear_scaling_min_speed": max(vmin, 0.12),
        "use_cost_regulated_linear_velocity_scaling": True, "inflation_cost_scaling_factor": 3.0,
        "cost_scaling_dist": spec["width"] / 2 + 0.15, "cost_scaling_gain": 0.8, "use_collision_detection": True,
        "max_allowed_time_to_collision_up_to_carrot": 0.4, "allow_reversing": False, "transform_tolerance": 0.3}


def _mppi(spec: dict) -> dict:
    """Robots that can also step sideways and back (Spot, omnidirectional AMRs): Nav2's MPPI samples a thousand
    possible motions 20 times a second and checks the robot's real outline along each one."""
    vmax, wmax = float(spec["vmax"]), float(spec["wmax"])
    long = spec["length"] > 1.3 * spec["width"]

    def critic(weight: float, **kw) -> dict:
        return {"enabled": True, "cost_power": 1, "cost_weight": float(weight), **kw}

    return {
        "plugin": "nav2_mppi_controller::MPPIController", "motion_model": "Omni", "time_steps": 30 if long else 40, "model_dt": 0.05,
        "batch_size": 1000, "iteration_count": 1, "temperature": 0.3, "gamma": 0.015, "prune_distance": 1.5,
        "transform_tolerance": 0.3, "visualize": False, "regenerate_noises": False, "retry_attempt_limit": 1,
        "vx_max": vmax, "vx_min": -0.5 * vmax, "vy_max": 0.5 * vmax, "wz_max": wmax,
        # Small variations for a long body: in a tight passage, most bold ones would swing its tail into the wall.
        "vx_std": 0.2, "vy_std": 0.08 if long else 0.15, "wz_std": 0.25 if long else 0.5,
        # No GoalAngleCritic: these robots arrive facing any way and turn on the spot afterwards if a heading was asked.
        "critics": ["ConstraintCritic", "CostCritic", "GoalCritic", "PathAlignCritic",
                    "PathFollowCritic", "PathAngleCritic", "PreferForwardCritic", "TwirlingCritic"],
        "ConstraintCritic": critic(4.0),
        "CostCritic": critic(2.5, critical_cost=300.0, consider_footprint=long, collision_cost=1000000.0,
                             near_goal_distance=0.5, trajectory_point_step=2),
        "GoalCritic": critic(6.0, threshold_to_consider=0.8),
        "PathAlignCritic": critic(14.0, max_path_occupancy_ratio=0.05, trajectory_point_step=4,
                                  threshold_to_consider=0.5, offset_from_furthest=20, use_path_orientations=False),
        "PathFollowCritic": critic(8.0, offset_from_furthest=6, threshold_to_consider=0.8),
        "PathAngleCritic": critic(3.5, offset_from_furthest=6, threshold_to_consider=0.5, max_angle_to_furthest=0.6, mode=0),
        "PreferForwardCritic": critic(5.0, threshold_to_consider=0.5),
        "TwirlingCritic": critic(2.0, twirling_cost_power=1),
    }


def behavior_tree(goal_checker: str) -> str:
    """Nav2's standard tree (replan every second, recover when stuck), giving up sooner on impossible goals."""
    return f"""<root BTCPP_format="4" main_tree_to_execute="Go">
  <BehaviorTree ID="Go">
    <RecoveryNode number_of_retries="6" name="Navigate">
      <PipelineSequence name="NavigateWithReplanning">
        <RateController hz="1.0">
          <ComputePathToPose goal="{{goal}}" path="{{path}}" planner_id="GridBased" error_code_id="{{compute_path_error_code}}"/>
        </RateController>
        <FollowPath path="{{path}}" controller_id="FollowPath" goal_checker_id="{goal_checker}" error_code_id="{{follow_path_error_code}}"/>
      </PipelineSequence>
      <ReactiveFallback name="Recovery">
        <GoalUpdated/>
        <RoundRobin name="RecoveryActions">
          <Sequence name="ForgetOldObstacles">
            <ClearEntireCostmap name="ClearLocal" service_name="local_costmap/clear_entirely_local_costmap"/>
            <ClearEntireCostmap name="ClearGlobal" service_name="global_costmap/clear_entirely_global_costmap"/>
          </Sequence>
          <BackUp backup_dist="0.25" backup_speed="0.12"/>
          <Wait wait_duration="1.0"/>
        </RoundRobin>
      </ReactiveFallback>
    </RecoveryNode>
  </BehaviorTree>
</root>
"""


# ---------------------------------------------------------------------- the link

class NavError(RuntimeError):
    pass


class RosLink:
    """Nav2 running for one robot. start() → wait_ready() → goto(...) and read `cmd`, `path`, `result`."""

    def __init__(self, source, command: list[str] | None = None):
        self.source = source
        self.command = command  # tests replace the ROS process with a fake bridge
        self.status = "off"  # off → starting → ready → error
        self.error: str | None = None
        self.cmd, self.cmd_wall = (0.0, 0.0, 0.0), 0.0
        self.path: list[list[float]] = []
        self.result: dict | None = None
        self._goal = 0
        self._sock: socket.socket | None = None
        self._proc: subprocess.Popen | None = None
        self._out = threading.Lock()
        self._ready = threading.Event()
        self._closing = False
        self._grid = None
        self.domain = os.environ.get("ROS_DOMAIN_ID") or str(10 + secrets.randbelow(90))
        self.dir = RUN / f"domain_{self.domain}"
        self.log = self.dir / "nav2.log"

    # -- life cycle

    def start(self) -> None:
        if self.command is None and not installed():
            raise NavError("ROS 2 / Nav2 is not installed. Run `anybot ros setup` first.")
        self.status = "starting"
        server = socket.create_server(("127.0.0.1", 0))
        server.settimeout(60)
        token = secrets.token_hex(16)
        self.dir.mkdir(parents=True, exist_ok=True)
        (RUN / "domain").write_text(self.domain)
        params = self.dir / "nav2_params.yaml"  # JSON is valid YAML
        params.write_text(json.dumps(nav2_params(self.source.spec()), indent=1))
        for name in ("any_yaw", "with_yaw"):
            (self.dir / f"{name}.xml").write_text(behavior_tree(name))
        env = ros_env() if self.command is None else dict(os.environ)
        env.update(ROS_DOMAIN_ID=self.domain, ANYBOT_ROS_PORT=str(server.getsockname()[1]), ANYBOT_ROS_TOKEN=token, ANYBOT_ROS_PARAMS=str(params))
        cmd = self.command or [str(PIXI), "run", "--frozen", "--manifest-path", str(ENV / "pixi.toml"),
                               "ros2", "launch", str(HERE / "nav2.launch.py")]
        log = open(self.log, "w")
        self._proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        log.close()
        threading.Thread(target=self._serve, args=(server, token), name="anybot-ros", daemon=True).start()

    def _serve(self, server: socket.socket, token: str) -> None:
        try:
            with server:
                sock, _ = server.accept()
            sock.settimeout(10)
            hello, _ = wire.recv(sock)
            if hello.get("token") != token:
                raise ConnectionError("unexpected program on the ROS port")
            sock.settimeout(None)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self._sock = sock
            self._send({"op": "frames", "laser_z": float(self.source.spec().get("laser_z", 0.3))})
            threading.Thread(target=self._feed, name="anybot-ros-feed", daemon=True).start()
            while True:
                msg, _ = wire.recv(sock)
                self._on(msg)
        except Exception as e:  # noqa: BLE001 - whatever broke, Nav2 is gone: say so
            self._fail(f"Nav2 stopped ({e}). Log: {self.log}")

    def _on(self, msg: dict) -> None:
        op = msg["op"]
        if op == "cmd":
            self.cmd, self.cmd_wall = tuple(float(v) for v in msg["v"]), time.monotonic()
        elif op == "path":
            self.path = msg["points"]
        elif op == "result" and msg["id"] == self._goal:
            self.result = msg
        elif op == "ready":
            self.status = "ready"
            self._ready.set()

    def _fail(self, why: str) -> None:
        if not self._closing and self.status != "error":
            self.status, self.error = "error", why
            print(f"[anybot] {why}")
        self._ready.set()

    def wait_ready(self, timeout: float = 45.0) -> None:
        self._ready.wait(timeout)
        if self.status != "ready":
            raise NavError(self.error or f"Nav2 did not start within {timeout:.0f} s. Log: {self.log}")

    def stop(self) -> None:
        self._closing = True
        self.status = "off"
        if self._sock is not None:
            try:
                self._sock.shutdown(socket.SHUT_RDWR)
                self._sock.close()
            except OSError:
                pass
        p = self._proc
        if p is not None:  # the whole process group (launch, container, bridge): nothing to save, end it at once
            try:
                os.killpg(p.pid, signal.SIGKILL)
                p.wait(3)
            except (ProcessLookupError, PermissionError, subprocess.TimeoutExpired):
                pass
        if self.error is None:
            shutil.rmtree(self.dir, ignore_errors=True)  # keep the log only when something went wrong

    # -- robot → Nav2

    def _send(self, msg: dict, blob: bytes = b"") -> None:
        with self._out:
            if self._sock is None:
                raise NavError("Nav2 is not connected")
            wire.send(self._sock, msg, blob)

    def _feed(self) -> None:
        """Simulated time, pose and lidar for ROS. Time never goes back for ROS, even when the scene is reset."""
        shift, last, next_scan = 0.0, -1.0, 0.0
        try:
            while not self._closing:
                scan = None
                if last >= next_scan - STATE_DT:
                    t, pose, vel, scan = self.source.sense()
                else:
                    t, pose, vel = self.source.state()
                if t + shift < last:
                    shift = last + STATE_DT - t
                t += shift
                if t - last >= STATE_DT - 1e-6:
                    self._send({"op": "state", "t": t, "pose": pose, "vel": vel})
                    last = t
                    if scan is not None:
                        next_scan = t + SCAN_DT
                        self._send_map()
                        s = scan
                        self._send({"op": "scan", "t": t, "amin": s.angle_min, "ainc": s.angle_increment,
                                    "rmax": float(s.range_max)}, np.asarray(s.ranges, np.float32).tobytes())
                time.sleep(0.008)
        except (OSError, NavError):
            pass  # the reader reports it
        except Exception as e:  # noqa: BLE001
            self._fail(f"Could not read the robot's sensors for Nav2: {e}")

    def _send_map(self) -> None:
        grid = self.source.grid()
        if grid is self._grid and grid is not None:
            return
        first, self._grid = self._grid is None, grid
        if grid is None:  # an empty world: 20 x 20 m of free floor
            if first and not getattr(self, "_empty_sent", False):
                self._empty_sent = True
                self._send({"op": "map", "res": 0.05, "w": 400, "h": 400, "x": -10.0, "y": -10.0}, bytes(160000))
            return
        h, w = grid.static.shape
        self._send({"op": "map", "res": float(grid.cell), "w": int(w), "h": int(h), "x": float(grid.lo[0] - grid.cell / 2),
                    "y": float(grid.lo[1] - grid.cell / 2)}, (grid.static.astype(np.int8) * 100).tobytes())

    # -- goals

    def goto(self, x: float, y: float, yaw: float | None = None) -> None:
        self._goal += 1
        self.result, self.path, self.cmd, self.cmd_wall = None, [], (0.0, 0.0, 0.0), time.monotonic()
        self._send({"op": "goal", "id": self._goal, "x": float(x), "y": float(y), "yaw": None if yaw is None else float(yaw),
                    "tree": str(self.dir / ("any_yaw.xml" if yaw is None else "with_yaw.xml"))})

    def cancel(self) -> None:
        self._goal += 1  # late results of the old goal are ignored
        self.cmd = (0.0, 0.0, 0.0)
        try:
            self._send({"op": "cancel"})
        except (OSError, NavError):
            pass

    def alive(self) -> bool:
        return self.status == "ready"


# ---------------------------------------------------------------------- installing

def setup(say=print) -> None:
    """Download Pixi (checksum verified) and the ROS 2 + Nav2 environment, all inside ~/.anybot/ros."""
    import hashlib
    import platform
    import tarfile
    import urllib.request

    target = {("Darwin", "arm64"): "aarch64-apple-darwin", ("Linux", "x86_64"): "x86_64-unknown-linux-musl"}.get(
        (platform.system(), platform.machine()))
    if target is None:
        raise NavError("The ROS 2 environment is available for Apple Silicon Macs and x86-64 Linux.")
    if not PIXI.exists():
        say("downloading Pixi...")
        PIXI.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://github.com/prefix-dev/pixi/releases/latest/download/pixi-{target}.tar.gz"
        tar = PIXI.parent / "pixi.tar.gz"
        urllib.request.urlretrieve(url, tar)
        with urllib.request.urlopen(url + ".sha256") as r:
            want = r.read().decode().split()[0]
        if hashlib.sha256(tar.read_bytes()).hexdigest() != want:
            tar.unlink()
            raise NavError("The Pixi download is corrupted (checksum mismatch): try again.")
        with tarfile.open(tar) as t:
            t.extract("pixi", PIXI.parent, filter="data")
        tar.unlink()
    ENV.mkdir(parents=True, exist_ok=True)
    for f in ("pixi.toml", "pixi.lock"):
        if (HERE / f).exists():
            shutil.copy(HERE / f, ENV / f)
    say("installing ROS 2 Jazzy + Nav2 (about 700 MB on disk)...")
    frozen = ["--frozen"] if (ENV / "pixi.lock").exists() else []
    r = subprocess.run([str(PIXI), "install", *frozen, "--manifest-path", str(ENV / "pixi.toml")], env=ros_env())
    if r.returncode:
        raise NavError("Pixi could not install the ROS environment (see the messages above).")
    shutil.rmtree(HOME / "cache", ignore_errors=True)  # only needed while installing
    say("ready. Start with: anybot studio --nav nav2")


def remove() -> None:
    if HOME.name != "ros" or HOME.parent.name != ".anybot":
        raise NavError(f"Not removing {HOME}: it is not anybot's own ROS folder. Delete it by hand.")
    shutil.rmtree(HOME, ignore_errors=True)


def disk_mb() -> float:
    r = subprocess.run(["du", "-sk", str(HOME)], capture_output=True, text=True)
    return float(r.stdout.split()[0]) / 1024 if r.stdout else 0.0
