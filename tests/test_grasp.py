"""Offline check of the pick-and-place planner on random layouts of the team's pool, with the other objects and the trays
as obstacles: how often a collision-free pick and place exists, in which mode, and how long planning takes.
Run: python3 -I tests/test_grasp.py [layouts] [modes: side,top | top,side]"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "sorter"))
from sorter import collision as col, grasp, perception as P  # noqa: E402
from sorter.kinematics import Arm  # noqa: E402
from sorter.objects_db import OBJECTS  # noqa: E402

POOL = 5
TRAY = {"jar": "tray_left", "figure": "tray_right", "dish": "tray_center"}
TALLEST = max(v["dims_cm"][2] for v in OBJECTS.values() if v["pool"] == POOL) / 100


def cluster(name, x, y, yaw):
    dx, dy, h = (v / 100 for v in OBJECTS[name]["dims_cm"])
    return P.Cluster(center=np.array([x, y]), height=h, extents=(max(dx, dy), min(dx, dy)), yaw=yaw, n_points=100,
                     name=name, category=OBJECTS[name]["category"], cat_margin=9.0)


def layout(names, r):
    out = []
    while len(out) < len(names):
        c = cluster(names[len(out)], r.uniform(0.28, 0.48), r.uniform(-0.5, 0.5), r.uniform(-np.pi, np.pi))
        ext = 0.5 * max(c.extents)
        free = all(abs(c.center[0] - tx) > 0.11 + 0.02 + ext or abs(c.center[1] - ty) > 0.16 + 0.02 + ext for tx, ty in P.TRAYS.values())
        if free and all(np.hypot(*(c.center - o.center)) > 0.5 * (max(c.extents) + max(o.extents)) + 0.03 for o in out):
            out.append(c)
    return out


def plan_one(arms, c, scene, maps, rng, modes):
    plan = grasp.plan_object(arms, c, P.TABLE_Z, scene, TALLEST, rng, modes, P.TRAYS, maps, TRAY, P.TRAY_HEIGHT)
    return None if plan is None else (plan.side, plan, plan.tray, plan.slot)


def clearing(layouts, modes):
    """The real run: pick the first object that has a plan, take it off the table, repeat until none has one."""
    arms = {s: Arm(s) for s in ("left", "right")}
    names = [n for n, v in OBJECTS.items() if v["pool"] == POOL]
    rng = np.random.default_rng(0)
    got, tot, t_all = 0, 0, []
    for seed in range(layouts):
        cl = layout(names, np.random.default_rng(seed))
        maps = {t: P.TrayMap(xy) for t, xy in P.TRAYS.items()}
        done = 0
        while True:
            hit = None
            t0 = time.time()
            for c in sorted(cl, key=lambda k: -k.height):
                scene = col.scene_from([k for k in cl if k is not c], P.TABLE_Z, P.TRAYS, P.TRAY_SIZE, P.TRAY_HEIGHT)
                r = plan_one(arms, c, scene, maps, rng, modes)
                if r:
                    hit = (c, r)
                    break
            t_all.append(time.time() - t0)
            if not hit:
                break
            c, (side, pick, tray, slot) = hit
            maps[tray].mark_placed(slot[:2], c.extents)
            cl = [k for k in cl if k is not c]
            done += 1
        print(f"  layout {seed}: {done}/{len(names)} objects have a plan once the easier ones are gone")
        got += done
        tot += len(names)
    print(f"clearing, modes {modes}: {got}/{tot}; real time per planning round: mean {np.mean(t_all):.1f} s")


def main(layouts, modes):
    arms = {s: Arm(s) for s in ("left", "right")}
    names = [n for n, v in OBJECTS.items() if v["pool"] == POOL]
    rng = np.random.default_rng(0)
    maps = {t: P.TrayMap(xy) for t, xy in P.TRAYS.items()}
    tot, ok, times, by = 0, 0, [], {}
    stage = {'picked': 0, 'placed': 0}
    for seed in range(layouts):
        r = np.random.default_rng(seed)
        cl = layout(names, r)
        for c in cl:
            scene = col.scene_from([k for k in cl if k is not c], P.TABLE_Z, P.TRAYS, P.TRAY_SIZE, P.TRAY_HEIGHT)
            t0 = time.time()
            result = None
            for side in (("left", "right") if c.center[1] >= 0 else ("right", "left")):
                a = arms[side]
                picks = grasp.plan_pick(a, c, P.TABLE_Z, scene, TALLEST, rng, modes)
                stage['picked'] += bool(picks)
                for pick in picks:
                    tray = TRAY[c.category]
                    for slot in maps[tray].slots(c.extents, k=3):
                        steps = grasp.plan_place(a, pick, P.TRAYS[tray], slot[:2], P.TABLE_Z, P.TRAY_HEIGHT, scene, rng)
                        if steps:
                            stage['placed'] += 1
                            result = (side, pick.mode)
                            break
                    if result:
                        break
                if result:
                    break
            times.append(time.time() - t0)
            tot += 1
            ok += result is not None
            by.setdefault(c.category, []).append(result)
    print(f"modes {modes}: planned {ok}/{tot}; arm-attempts with a feasible pick: {stage['picked']}, of them placed: {stage['placed']}")
    for k, v in by.items():
        got = [x for x in v if x]
        print(f"  {k:7s} {len(got)}/{len(v)}  modes used: {dict(zip(*np.unique([m for _, m in got], return_counts=True))) if got else {}}")
    print("  rejected picks:", dict(grasp.STATS))
    print(f"  planning time per object: mean {np.mean(times):.2f} s, max {np.max(times):.2f} s")


clearing(int(sys.argv[1]) if len(sys.argv) > 1 else 3, tuple(sys.argv[2].split(",")) if len(sys.argv) > 2 else ("side", "top"))
main(int(sys.argv[1]) if len(sys.argv) > 1 else 3, tuple(sys.argv[2].split(",")) if len(sys.argv) > 2 else ("side", "top"))
