"""The real ROS 2 Nav2 stack driving simulated robots. Skipped unless `anybot ros setup` was run."""

import numpy as np
import pytest

from anybot.host import ToolHost
from anybot.ros import link
from anybot.sim import SkillError

pytestmark = [pytest.mark.slow, pytest.mark.skipif(not link.installed(), reason="ROS 2 / Nav2 not installed")]


@pytest.fixture
def host():
    h = ToolHost()
    h.call("set_navigation", {"mode": "nav2"})
    yield h
    h.close()


def test_nav2_crosses_the_apartment_and_refuses_the_impossible(host):
    host.call("load_robot", {"robot": "go2", "world": "apartment"})
    out = host.call("go_to_zone", {"zone": "spot_3"})
    assert out["reached"] and out["navigator"] == "nav2"
    with pytest.raises(SkillError, match="Nav2"):
        host.call("navigate_to", {"x": 30.0, "y": 30.0})


def test_nav2_goes_around_a_box_only_the_lidar_knows(host):
    host.call("load_robot", {"robot": "amr", "world": "warehouse"})
    sim = host.sim
    a = sim._base_pose()[0][:2].copy()
    b = a + [2.4, 0.0]
    host.call("spawn_object", {"shape": "box", "size": 0.18, "x": float(a[0] + 1.2), "y": float(a[1]), "mass": 8.0, "name": "crate"})
    before = sim.d.xpos[sim._bid("crate")].copy()
    assert host.call("navigate_to", {"x": float(b[0]), "y": float(b[1])})["reached"]
    assert np.linalg.norm(sim.d.xpos[sim._bid("crate")] - before) < 0.03  # went around it, did not push it


def test_a_mobile_manipulator_carries_with_nav2(host):
    host.call("load_robot", {"robot": "tidybot", "world": "warehouse"})
    out = host.call("run_task", {"task": "carry_to_b"})
    assert not out.get("errors")
    assert host.sim.nav2.link.status == "ready"
