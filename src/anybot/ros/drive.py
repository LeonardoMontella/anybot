"""A simulated robot driven by Nav2: its sensors go out through RosLink, Nav2's velocities move its base.

Only the way there is Nav2's. The last half metre to a table (docking) stays with anybot's own controller, which
stops within a few centimetres: what a grasp needs.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

import numpy as np

from anybot.ros.link import NavError, RosLink

if TYPE_CHECKING:
    from anybot.sim import Sim

DEADMAN = 0.5  # seconds without a velocity command from Nav2: stop the base


def _wrap(a: float) -> float:
    return float((a + np.pi) % (2 * np.pi) - np.pi)


class SimSource:
    """What Nav2 gets to know about a simulated robot."""

    def __init__(self, sim: "Sim"):
        self.sim = sim
        self._last: tuple | None = None
        self._vel = np.zeros(3)

    def spec(self) -> dict:
        from anybot.sensors import LIDAR_HEIGHT

        sim = self.sim
        half_w = sim._base_radius()
        front = back = half_w
        if sim.profile.category == "quadruped":  # longer than wide, and not the same in front and behind
            front, back, half_w = self._outline()
        vmax = 0.7 * sim.gait.max_speed if sim.gait is not None else (0.45 if sim.profile.planar_base else 0.5)
        spec = {"front": front, "back": back, "length": front + back, "width": 2 * half_w, "vmax": vmax, "laser_z": LIDAR_HEIGHT,
                "wmax": min(1.0, getattr(sim.gait, "max_turn", 0.9)), "vmin": getattr(sim.gait, "min_speed", 0.05)}
        # Who can step sideways: omnidirectional bases, and a long quadruped (Spot) that has no room to turn around.
        spec["omni"] = bool(sim.profile.planar_base) or (sim.profile.category == "quadruped" and front + back > 1.0)
        if spec["omni"] and sim.gait is not None:
            spec["xy_tol"] = 0.06  # it slides a few centimetres while it stops stepping
        if hasattr(sim.gait, "hold_here"):
            spec["width"] = spec["length"] = max(spec["width"], 0.5)  # arms swing while walking
            spec["front"] = spec["back"] = spec["width"] / 2
            spec["xy_tol"] = 0.25  # a learned walk never stops exactly: its own docking does the last steps
        return spec

    def _outline(self) -> tuple[float, float, float]:
        """Front, back and half width of the robot's collision shapes around its base (metres), standing."""
        if getattr(self, "_shape", None) is None:
            import mujoco

            from anybot.introspect import body_geoms

            sim = self.sim
            m, root = sim.m, sim._bid(sim.profile.root_body)
            with sim._lock:
                pos, yaw = sim._base_pose()
                pts = []
                for g in body_geoms(m, sim._subtree(root)):
                    if not (m.geom_contype[g] or m.geom_conaffinity[g]):
                        continue
                    if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                        k = m.geom_dataid[g]
                        local = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]
                    else:
                        c, h = m.geom_aabb[g, :3], m.geom_aabb[g, 3:]
                        local = np.array([c + h * [a, b, e] for a in (-1, 1) for b in (-1, 1) for e in (-1, 1)])
                    pts.append(local @ sim.d.geom_xmat[g].reshape(3, 3).T + sim.d.geom_xpos[g])
            p = np.concatenate(pts)[:, :2] - pos[:2]
            x, y = p @ [np.cos(yaw), np.sin(yaw)], p @ [-np.sin(yaw), np.cos(yaw)]
            self._shape = float(x.max()), float(-x.min()), float(np.abs(y).max())
        return self._shape

    def state(self):
        sim = self.sim
        with sim._lock:
            t = float(sim.d.time)
            pos, yaw = sim._base_pose()
        now = np.array([pos[0], pos[1], yaw], float)
        if self._last is not None and t > self._last[0]:
            dt = t - self._last[0]
            d = now - self._last[1]
            c, s = np.cos(yaw), np.sin(yaw)
            v = np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1], _wrap(d[2])]) / dt
            self._vel += min(1.0, dt / 0.2) * (np.clip(v, -2, 2) - self._vel)  # smooth out the sway of each step
        if self._last is None or t != self._last[0]:
            self._last = (t, now)
        return t, [float(x) for x in now], [float(x) for x in self._vel]

    def sense(self):
        from anybot import sensors

        with self.sim._lock:  # pose and lidar of the same instant
            return (*self.state(), sensors.lidar(self.sim))

    def grid(self):
        return self.sim.scene.navmap()


class Nav2Driver:
    """Nav2 for one robot: started in the background when the robot is loaded, used by Sim.navigate_to."""

    def __init__(self, sim: "Sim", link: RosLink | None = None):
        self.sim = sim
        self.link = link or RosLink(SimSource(sim))

    def start(self) -> None:
        self.link.start()

    def stop(self) -> None:
        self.link.stop()

    # ------------------------------------------------------------------ going somewhere

    def navigate(self, x: float, y: float, tolerance: float, timeout: float, yaw: float | None) -> dict:
        from anybot.sim import SkillError, _quat_to_rpy, _r

        sim, link = self.sim, self.link
        plan = sim._check_mobile()
        walks = hasattr(sim.gait, "hold_here")  # learned policy: finishes with its own precise docking
        try:
            link.wait_ready()
        except NavError as e:
            raise SkillError(str(e)) from None
        omni = link.source.spec()["omni"]
        ask_yaw = None if walks or omni else yaw  # the others turn at the end by themselves
        base = _Planar(sim) if plan and plan.get("planar") else _Velocity(sim, plan, omni)
        dist = float(np.hypot(*(np.array([x, y]) - sim._base_pose()[0][:2])))
        timeout = max(timeout, 8.0 * dist / link.source.spec()["vmax"] + 30.0)
        sim.target, sim.navigating = [float(x), float(y), 0.0], True
        goal = list(sim.target[:2])
        t, sent = 0.0, time.monotonic()
        try:
            base.begin()
            link.goto(x, y, ask_yaw)
            while link.result is None:
                if t > timeout:
                    raise SkillError(f"Nav2 did not get {sim.name} to ({goal[0]:.2f}, {goal[1]:.2f}) in {timeout:.0f} s.")
                if not link.alive():
                    raise SkillError(link.error or "Nav2 stopped while the robot was moving.")
                if sim.target is not None and sim.target[:2] != goal:  # a new click: Nav2 takes the new goal over
                    goal = list(sim.target[:2])
                    link.goto(goal[0], goal[1], None)
                    t = 0.0
                fresh = time.monotonic() - max(link.cmd_wall, sent) < DEADMAN
                base.drive(*(link.cmd if fresh else (0.0, 0.0, 0.0)))
                if link.path:
                    sim.nav_path = link.path
                t += base.dt
                if sim.profile.floating_base and abs(_quat_to_rpy(
                        sim.d.xquat[sim._bid(sim.profile.root_body)])[0]) > 1.0:
                    raise SkillError("The robot fell over while walking. Call reset and try a shorter or straighter path.")
            if link.result["status"] != "succeeded":
                raise SkillError(f"Nav2 could not reach ({goal[0]:.2f}, {goal[1]:.2f}): {_why(link.result)}.")
            if omni and yaw is not None:
                for _ in range(int(8.0 / base.dt)):
                    err = _wrap(yaw - sim._base_pose()[1])
                    if abs(err) < 0.06:
                        break
                    base.drive(0.0, 0.0, float(np.clip(1.5 * err, -0.7, 0.7)))
                    t += base.dt
        finally:
            if link.result is None:
                link.cancel()
            base.end()
            sim.navigating, sim.target = False, None
        if walks:  # side-step and turn onto the exact spot, as the built-in navigator does
            was, sim._docking = getattr(sim, "_docking", False), True
            try:
                out = sim.navigate_to(goal[0], goal[1], tolerance=tolerance, yaw=yaw)
                return {**out, "time_s": round(out["time_s"] + t, 1), "navigator": "nav2"}
            finally:
                sim._docking = was
        end, _ = sim._base_pose()
        left = float(np.hypot(goal[0] - end[0], goal[1] - end[1]))
        # Like the built-in navigator: a goal on top of furniture ends at the nearest free spot (Nav2: within 0.5 m).
        stop = link.path[-1] if link.path else goal
        off = float(np.hypot(stop[0] - end[0], stop[1] - end[1]))
        return {"goal": _r(goal), "reached": min(left, off) < max(tolerance, 0.15), "end": _r(end),
                "distance_left_m": round(left, 3), "time_s": round(t, 1), "navigator": "nav2"}


def _why(result: dict) -> str:
    code = result.get("error", 0)
    if 200 <= code < 300:
        return "no path gets there (walls or furniture in the way)"
    if 100 <= code < 200:
        return "the way is blocked and its recoveries did not help"
    return f"it gave up ({result['status']})"


class _Velocity:
    """Legs and wheels: they take a forward speed and a turn rate."""

    dt = 0.05

    def __init__(self, sim: "Sim", plan, omni: bool = False):
        self.sim, self.plan, self.anchor, self.omni = sim, plan, None, omni
        self.trim = np.zeros(2)  # what has to be asked on top to really get the speed

    def begin(self) -> None:
        self.sim._start_locomotion()

    def drive(self, vx: float, vy: float, w: float) -> None:
        sim, gait = self.sim, self.sim.gait
        if gait is not None and self.omni:
            self._track(vx, vy, w)
            return
        turning = abs(vx) < 0.02 and abs(w) > 0.05
        if gait is not None and hasattr(gait, "hold_here"):
            if turning:
                vx = -0.08  # the walking policy creeps forward while turning on the spot: counter it
            elif 0.02 < vx < gait.min_speed:
                vx = gait.min_speed  # it ignores smaller forward commands
        if gait is not None and turning and not hasattr(gait, "hold_here"):
            pos, yaw = sim._base_pose()  # a scripted gait slips sideways when it pivots: hold the spot
            self.anchor = pos[:2].copy() if self.anchor is None else self.anchor
            c, s = np.cos(yaw), np.sin(yaw)
            off = self.anchor - pos[:2]
            gait.set_velocity(1.5 * (c * off[0] + s * off[1]), 1.5 * (-s * off[0] + c * off[1]), w)
        else:
            self.anchor = None
            sim._set_base_velocity(vx, w, self.plan)
        sim.wait(self.dt)

    def _track(self, vx: float, vy: float, w: float) -> None:
        """Velocity loop, as on a real robot's locomotion controller. Spot's scripted walk slides back about 10 cm/s
        whatever it is asked, so the slow last metre of an approach would never end without this."""
        sim, want = self.sim, np.array([vx, vy])
        p0, yaw = sim._base_pose()
        t0 = float(sim.d.time)
        ask = want + self.trim
        sim.gait.set_velocity(float(ask[0]), float(ask[1]), w)
        sim.wait(self.dt)
        p1, _ = sim._base_pose()
        dt = max(float(sim.d.time) - t0, 1e-3)
        c, s = np.cos(yaw), np.sin(yaw)
        d = (p1 - p0)[:2] / dt
        got = np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1]])
        self.trim = np.clip(self.trim + 0.6 * dt * (want - got), -0.2, 0.2)

    def end(self) -> None:
        self.sim._stop_locomotion(self.plan)


class _Planar:
    """Omnidirectional bases are position servos: integrate the velocity into a moving reference, with limited
    acceleration and the same feed-forward as the built-in follower."""

    dt = 0.02
    AMAX, WDOT = 0.6, 3.0

    def __init__(self, sim: "Sim"):
        self.sim = sim

    def begin(self) -> None:
        sim = self.sim
        self.j = jx, jy, jt = tuple(sim._jid(n) for n in sim.profile.planar_base)
        self.a = tuple(sim.pos_act[j] for j in self.j)
        with sim._lock:
            pos, yaw = sim._base_pose()
            self.q0 = [float(sim.d.qpos[sim.m.jnt_qposadr[j]]) for j in self.j]
            self.A = np.array([sim.d.xaxis[jx][:2], sim.d.xaxis[jy][:2]]).T
            self.spin = float(np.sign(sim.d.xaxis[jt][2])) or 1.0
        self.p0, self.yaw0 = pos[:2].copy(), float(yaw)
        self.ref, self.yaw, self.v = pos[:2].copy(), float(yaw), np.zeros(3)

    def drive(self, vx: float, vy: float, w: float) -> None:
        sim, dt = self.sim, self.dt
        step = np.array([self.AMAX, self.AMAX, self.WDOT]) * dt
        self.v += np.clip(np.array([vx, vy, w]) - self.v, -step, step)
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        vel = np.array([c * self.v[0] - s * self.v[1], s * self.v[0] + c * self.v[1]])
        self.ref = self.ref + vel * dt
        self.yaw += self.v[2] * dt
        pos, _ = sim._base_pose()
        lag = self.ref - pos[:2]
        if np.linalg.norm(lag) > 0.15:  # pushing against something: do not wind up
            self.ref = pos[:2] + lag / np.linalg.norm(lag) * 0.15
        dq = np.linalg.solve(self.A, self.ref - self.p0) + (2.0 / sim.BASE_OMEGA) * np.linalg.solve(self.A, vel)
        turn = self.spin * (self.yaw - self.yaw0 + (2.0 / sim.YAW_OMEGA) * self.v[2])
        sim._ramp_to({self.a[0]: self.q0[0] + float(dq[0]), self.a[1]: self.q0[1] + float(dq[1]),
                      self.a[2]: self.q0[2] + turn}, dt)
        sim.wait(dt)

    def end(self) -> None:
        for _ in range(60):  # brake smoothly
            if np.linalg.norm(self.v) < 1e-3:
                break
            self.drive(0.0, 0.0, 0.0)
        self.sim.wait(0.3)
