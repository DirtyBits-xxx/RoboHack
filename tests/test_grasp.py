"""Offline check of the pick-and-place planner on random layouts of the team's pool: how often a reachable pick and
place pair exists, and how long planning takes. Run: python3 -I tests/test_grasp.py [seeds]"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "sorter"))
from sorter import grasp, perception as P  # noqa: E402
from sorter.kinematics import Arm  # noqa: E402
from sorter.objects_db import OBJECTS  # noqa: E402

POOL = 5
TALLEST = max(v["dims_cm"][2] for v in OBJECTS.values() if v["pool"] == POOL) / 100   # tallest object of the set
TRAY = {"jar": "tray_left", "figure": "tray_right", "dish": "tray_center"}


def cluster(name, x, y, yaw):
    dx, dy, h = (v / 100 for v in OBJECTS[name]["dims_cm"])
    ext = (max(dx, dy), min(dx, dy))
    return P.Cluster(center=np.array([x, y]), height=h, extents=ext, yaw=yaw, n_points=100, name=name,
                     category=OBJECTS[name]["category"], cat_margin=9.0)


def main(seeds):
    arms = {s: Arm(s) for s in ("left", "right")}
    names = [n for n, v in OBJECTS.items() if v["pool"] == POOL]
    rng = np.random.default_rng(0)
    q_ready = {s: grasp.ready_pose(a) for s, a in arms.items()}
    tot, ok, times, by_cat = 0, 0, [], {}
    for seed in range(seeds):
        r = np.random.default_rng(seed)
        for n in names:
            c = cluster(n, r.uniform(0.28, 0.48), r.uniform(-0.5, 0.5), r.uniform(-np.pi, np.pi))
            t0 = time.time()
            res = None
            for side in (("left", "right") if c.center[1] >= 0 else ("right", "left")):
                a = arms[side]
                pick = grasp.plan_pick(a, c, P.TABLE_Z, q_ready[side], rng)
                if pick is None:
                    continue
                hang = pick["z"] - P.TABLE_Z
                lift = grasp.lift_step(a, pick, grasp.lift_height(P.TABLE_Z, TALLEST, hang), rng)
                if lift is None:
                    continue
                place = grasp.plan_place(a, TRAY[c.category], 0.0, hang, lift.q, rng)
                if place is not None:
                    res = side
                    break
            times.append(time.time() - t0)
            tot += 1
            ok += res is not None
            by_cat.setdefault(c.category, []).append(res is not None)
    print(f"planned {ok}/{tot}; per category:", {k: f"{sum(v)}/{len(v)}" for k, v in by_cat.items()},
          f"; planning time per object: mean {np.mean(times):.1f} s, max {np.max(times):.1f} s")


main(int(sys.argv[1]) if len(sys.argv) > 1 else 3)
