"""Runs the whole sorting loop (node.py) against a fake robot: no ROS, ideal joints, a ray-cast table with the pool's
objects as boxes and the three trays. It checks the logic end to end (home before every scan, scan, assignment, planning,
the waypoint sequence, the grip checks, verification by the next scan), not the physics.
Run: python3 -I tests/test_node.py [seed]"""
import os
import sys
import types

import numpy as np

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "src", "sorter"))
sys.path.insert(0, HERE)

sys.modules["rclpy"] = types.SimpleNamespace(init=lambda **k: None, ok=lambda: True, try_shutdown=lambda: None)

from sorter import perception as P  # noqa: E402
from sorter.chain_data import CHAINS  # noqa: E402
from sorter.kinematics import fk_chain  # noqa: E402
from sorter.objects_db import OBJECTS  # noqa: E402
import test_perception as TP  # noqa: E402


class Res:
    def __init__(self, ok=True):
        self.ok, self.reason, self.worst_joint, self.worst_err = ok, "", "", 0.0

    def __bool__(self):
        return self.ok


class FakeRobot:
    def __init__(self, seed):
        self.t = 0.0
        self.joints = {n: 0.0 for ch in ("right", "left") for n in [j["name"] for j in CHAINS[ch] if j["type"] == "revolute"]}
        self.joints.update(head_pitch_joint=0.0, head_yaw_joint=0.0, head_roll_joint=0.0)
        names = [n for n, v in OBJECTS.items() if v["pool"] == 5]
        rng = np.random.default_rng(seed)
        self.objs = []
        while len(self.objs) < len(names):
            n = names[len(self.objs)]
            dx, dy, h = (v / 100 for v in OBJECTS[n]["dims_cm"])
            c = (rng.uniform(0.28, 0.48), rng.uniform(-0.5, 0.5))
            clear_of_trays = all(abs(c[0] - tx) > 0.11 + 0.02 + 0.5 * max(dx, dy) or abs(c[1] - ty) > 0.16 + 0.02 + 0.5 * max(dx, dy) for tx, ty in P.TRAYS.values())
            if clear_of_trays and all(np.hypot(c[0] - o["c"][0], c[1] - o["c"][1]) > 0.5 * (max(dx, dy) + max(o["d"][:2])) + 0.04 for o in self.objs):
                self.objs.append({"n": n, "c": c, "d": (dx, dy, h)})
        self.task = {"task": "sort3", "objects": {n: OBJECTS[n]["category"] for n in names},
                     "categories": {"jar": "tray_left", "figure": "tray_right", "dish": "tray_center"}}
        self.names, self.info = self.task["objects"], TP.K
        self.depth = self.rgb = True
        self.hand = {"left": ([1.0] * 6, [0.0] * 6), "right": ([1.0] * 6, [0.0] * 6)}
        self.wrench = {s: np.array([0.0, 0.0, 0.0, 0, 0, 0]) for s in ("left", "right")}
        self.closes = 0
        self.log_lines = []

    # ROS-node surface used by Sorter
    def get_parameter(self, n):
        return types.SimpleNamespace(value={"grasp_mode": "side", "semantic": False}[n])

    def get_logger(self):
        return types.SimpleNamespace(info=self.say, warn=self.say, error=self.say)

    def say(self, m):
        self.log_lines.append(m)
        print("   |", m)

    def wait_for(self, *a):
        pass

    def now(self):
        return self.t

    def sleep(self, s):
        self.t += s

    def move(self, targets, tol=0.04):
        self.t += max(abs(v - self.joints[n]) for n, v in targets.items()) / 0.8
        self.joints.update(targets)
        return Res()

    def set_hand(self, side, v):
        closed = v[0] < 0.5
        if closed:
            self.closes += 1
            # the first closes (calibration, both hands) are on nothing; later ones hold the object
            held = self.closes > 2
            self.hand[side] = ([0.30 if held else 0.05] * 4 + [0.5, 0.2], [0.3 if held else 0.0] * 6)
            self.wrench[side] = np.array([0.0, 0.0, 2.0, 0, 0, 0]) if held else np.zeros(6)
        else:
            self.hand[side] = ([1.0] * 6, [0.0] * 6)
            self.wrench[side] = np.zeros(6)

    def camera_pose(self):
        return fk_chain(CHAINS["head_cam"], self.joints)

    def frames(self, n):
        TP.BOXES[:] = [(o["c"][0], o["c"][1], o["d"][0], o["d"][1], o["d"][2]) for o in self.objs]
        depth, rgb = TP.render(self.camera_pose())
        return [(depth, rgb)] * n

    def finish(self):
        self.log_lines.append("DONE")


def main(seed):
    fake = FakeRobot(seed)
    sys.modules["sorter.robot"] = types.SimpleNamespace(Robot=FakeRobot, MoveResult=Res, HAND_OPEN=[1.0] * 6)
    from sorter import node
    s = node.Sorter(fake)
    real_execute = s.execute

    def execute(plan, c):
        ok = real_execute(plan, c)
        if ok:   # the object leaves the table
            fake.objs = [o for o in fake.objs if o["n"] != c.name]
        return ok
    s.execute = execute
    n0 = len(fake.objs)
    s.run()
    placed = n0 - len(fake.objs)
    print(f"RESULT: {placed}/{n0} objects taken off the table, simulated time {fake.t:.0f} s")
    sys.exit(0 if placed >= 1 else 1)


main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
