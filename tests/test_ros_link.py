"""The Nav2 link without ROS: a fake bridge (a small program speaking the same protocol) plays Nav2."""

import json
import sys
import textwrap
import threading
import time

import numpy as np
import pytest

from anybot.host import ToolHost
from anybot.ros import drive, link
from anybot.sim import Sim, SkillError

# Drives straight at the goal. Goals beyond x = 50 are "unreachable"; a goal at x = 40 makes it crash.
FAKE = """
import math, os, socket, sys, threading
sys.path.insert(0, %r)
import wire
s = socket.create_connection(("127.0.0.1", int(os.environ["ANYBOT_ROS_PORT"])))
wire.send(s, {"op": "hello", "token": os.environ["ANYBOT_ROS_TOKEN"]})
goal, seen = None, set()
while True:
    m, blob = wire.recv(s)
    seen.add(m["op"])
    if len(seen & {"state", "scan", "map", "frames"}) == 4 and "ready" not in seen:
        seen.add("ready"); wire.send(s, {"op": "ready"})
    if m["op"] == "goal":
        goal = m
        if m["x"] > 50: wire.send(s, {"op": "result", "id": m["id"], "status": "aborted", "error": 208}); goal = None
        elif m["x"] == 40: os._exit(1)
        else: wire.send(s, {"op": "path", "points": [[m["x"], m["y"]]]})
    elif m["op"] == "cancel": goal = None
    elif m["op"] == "state" and goal:
        x, y, h = m["pose"]; dx, dy = goal["x"] - x, goal["y"] - y
        if math.hypot(dx, dy) < 0.1:
            wire.send(s, {"op": "cmd", "v": [0, 0, 0]}); wire.send(s, {"op": "result", "id": goal["id"], "status": "succeeded"}); goal = None
            continue
        e = (math.atan2(dy, dx) - h + math.pi) %% (2 * math.pi) - math.pi
        wire.send(s, {"op": "cmd", "v": [0.35 * max(0, math.cos(e)) ** 2, 0, max(-1, min(1, 2 * e))]})
"""


@pytest.fixture
def nav(tmp_path, monkeypatch):
    monkeypatch.setattr(link, "RUN", tmp_path / "run")
    script = tmp_path / "fake.py"
    script.write_text(textwrap.dedent(FAKE % str(link.HERE)))
    sims = []

    def make(robot: str):
        sim = Sim(robot, realtime=True, world="warehouse")
        sims.append(sim)
        sim.nav2 = drive.Nav2Driver(sim, link.RosLink(drive.SimSource(sim), command=[sys.executable, str(script)]))
        sim.nav2.start()
        sim.nav2.link.wait_ready(20)
        return sim

    yield make
    for s in sims:
        s.close()


@pytest.mark.slow
@pytest.mark.parametrize("robot", ["amr", "tidybot", "go2"])
def test_velocities_from_the_bridge_drive_every_kind_of_base(nav, robot):
    sim = nav(robot)
    start = sim._base_pose()[0][:2].copy()
    goal = start + [1.0, 0.6]
    out = sim.navigate_to(*goal)
    assert out["navigator"] == "nav2" and out["reached"]
    assert np.linalg.norm(sim._base_pose()[0][:2] - goal) < 0.2
    assert not sim.navigating and sim.target is None


@pytest.mark.slow
def test_stop_retarget_and_errors(nav):
    sim = nav("tidybot")
    with pytest.raises(SkillError, match="no path"):
        sim.navigate_to(60.0, 0.0)
    # A new click while driving: the robot ends at the new goal.
    threading.Timer(1.0, lambda: setattr(sim, "target", [-0.5, -0.5, 0.0])).start()
    assert sim.navigate_to(2.0, 0.0)["reached"]
    assert np.linalg.norm(sim._base_pose()[0][:2] - [-0.5, -0.5]) < 0.2
    # Nav2 dies on the way: the robot stops and says why, it does not silently switch navigator.
    with pytest.raises(SkillError, match="Nav2"):
        sim.navigate_to(40.0, 0.0)
    p = sim._base_pose()[0][:2].copy()
    time.sleep(0.8)
    assert np.linalg.norm(sim._base_pose()[0][:2] - p) < 0.02


@pytest.mark.slow
def test_the_stop_button_stops_a_nav2_drive(nav):
    sim = nav("amr")
    host = ToolHost()
    host.sim = sim
    errors = []

    def go():
        try:
            host.call("navigate_to", {"x": 3.0, "y": 0.0})
        except SkillError as e:
            errors.append(str(e))

    th = threading.Thread(target=go)
    th.start()
    time.sleep(1.5)
    host.call("stop")
    th.join(5)
    assert not th.is_alive() and errors
    time.sleep(0.5)
    p = sim._base_pose()[0][:2].copy()
    time.sleep(0.6)
    assert np.linalg.norm(sim._base_pose()[0][:2] - p) < 0.02 and p[0] < 2.5


def test_nav2_is_optional(monkeypatch, tmp_path):
    host = ToolHost()
    host.sim = Sim("amr", realtime=False, world="warehouse")
    assert host.nav_info()["mode"] == "builtin" and host.sim.nav2 is None
    monkeypatch.setattr(link, "PIXI", tmp_path / "nothing")
    with pytest.raises(SkillError, match="anybot ros setup"):
        host.call("set_navigation", {"mode": "nav2"})
    assert host.navigation == "builtin" and "navigator" not in host.sim.navigate_to(0.6, 0.0)


def test_parameters_fit_the_robot():
    long = link.nav2_params({"length": 1.1, "width": 0.5, "vmax": 0.35, "wmax": 1.0})
    disc = link.nav2_params({"length": 0.5, "width": 0.5, "vmax": 0.45, "wmax": 0.9})
    # The planner keeps 5 cm more than the robot needs; the collision check, one map cell less (see nav2_params).
    g = long["global_costmap"]["global_costmap"]["ros__parameters"]
    assert json.loads(g["footprint"])[0] == [0.6, 0.3] and "robot_radius" not in g
    assert disc["local_costmap"]["local_costmap"]["ros__parameters"]["robot_radius"] == 0.2
    assert long["controller_server"]["ros__parameters"]["FollowPath"]["desired_linear_vel"] == 0.35
