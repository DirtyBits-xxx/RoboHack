"""Sorting solution: scan the table, match what is seen to the objects of /sim/task, then pick, check the grip, carry and
release one object at a time, re-scanning after each. Publishes /sim/task/done at the end (or on any failure)."""
import collections
import sys

import numpy as np
import rclpy

from . import grasp, perception as P
from .kinematics import Arm
from .objects_db import OBJECTS
from .robot import HAND_OPEN, Robot

SORT_TASKS = ("sort2", "sort3")
SECONDS_PER_OBJECT = 45.0          # the time limit of SCORING.md; we stop starting new objects near the end
TIME_RESERVE = 25.0
SCAN_FRAMES = 5
HEAD_PITCH = 0.4
MIN_CAT_MARGIN = 0.5               # skip an object whose category is not clearly better than the other ones (-10 vs 0)
MAX_ATTEMPTS = 2
HAND_CLOSE = [0.10, 0.10, 0.10, 0.10, 0.45, 0.10]   # fingers 1-4, thumb bend, thumb rotation; tune in the simulator
GRIP_STALL = 0.08                  # fingers stopped this far above the closed target: something is between them
GRIP_EFFORT = 0.05
WEIGHT_FRACTION = 0.5              # carried weight must reach this share of the catalogue weight
G = 9.81


class Sorter:
    def __init__(self, robot):
        self.r = robot
        self.arms = {s: Arm(s) for s in ("left", "right")}
        self.rng = np.random.default_rng(0)
        self.log = robot.get_logger().info

    # --- scan ----------------------------------------------------------------------------------------------------
    def scan(self, remaining):
        frames = self.r.depth_frames(SCAN_FRAMES)
        depth = P.median_depth(frames)
        T = self.r.camera_pose()
        pts, valid = P.cloud_in_pelvis(depth, self.r.info, T)
        tz = P.estimate_table_z(pts, valid)
        clusters = P.segment(pts, valid, self.r.rgb, tz)
        P.assign(clusters, {n: self.cats[n] for n in remaining})
        return clusters, tz

    # --- one object ----------------------------------------------------------------------------------------------
    def plan(self, c, tz, clusters):
        tray = self.tray_of[c.category]
        side_order = ("left", "right") if c.center[1] >= 0 else ("right", "left")
        for side in side_order:
            arm = self.arms[side]
            pick = grasp.plan_pick(arm, c, tz, self.q_ready[side], self.rng)
            if pick is None:
                continue
            hang = pick["z"] - tz                                  # object bottom below the hand origin
            lift = grasp.lift_step(arm, pick, grasp.lift_height(tz, max(self.tallest, *(k.height for k in clusters)), hang), self.rng)
            if lift is None:
                continue
            place = grasp.plan_place(arm, tray, grasp.slot_offsets(3)[self.placed_in[tray] % 3], hang, lift.q, self.rng)
            if place is None:
                continue
            return side, arm, pick["steps"] + [lift] + place
        return None

    def go(self, arm, q, **kw):
        return self.r.move(dict(zip(arm.names, q)), **kw)

    def gripped(self, side):
        pos, eff = self.r.hand[side]
        stalled = np.mean(pos[:4]) - np.mean(HAND_CLOSE[:4])
        return stalled > GRIP_STALL and np.mean(eff[:4]) > GRIP_EFFORT

    def carries(self, side, name):
        mass = OBJECTS[name]["mass"] or 0.1
        return float(np.linalg.norm(self.r.wrench[side][:3])) > WEIGHT_FRACTION * mass * G

    def execute(self, c, side, arm, steps):
        r = self.r
        ok = True
        for s in steps:
            self.go(arm, s.q)
            if s.hand == "open":
                r.set_hand(side, HAND_OPEN)
                r.sleep(0.9)
            elif s.hand == "close":
                r.set_hand(side, HAND_CLOSE)
                r.sleep(1.3)
                if not self.gripped(side):
                    self.log(f"{c.name}: nothing in the hand ({np.round(r.hand[side][0], 2)})")
                    ok = False
                    break
            elif s.label == "lift":
                r.sleep(0.4)
                if not self.carries(side, c.name):
                    self.log(f"{c.name}: weight {np.linalg.norm(r.wrench[side][:3]):.2f} N is too low, not held")
                    ok = False
                    break
        if not ok:
            r.set_hand(side, HAND_OPEN)
            r.sleep(0.9)
            self.go(arm, steps[0].q)
        self.go(arm, self.q_ready[side])
        return ok

    # --- main loop -----------------------------------------------------------------------------------------------
    def run(self):
        r = self.r
        r.wait_for(lambda: r.task and r.names and r.info and r.joints and r.depth is not None, 60, "task and sensors")
        if r.task.get("task") not in SORT_TASKS:
            self.log(f"task {r.task.get('task')} is not implemented, skipping")
            return
        self.cats, self.tray_of = dict(r.task["objects"]), dict(r.task["categories"])
        # Transit height is set by the tallest object of the whole set, not of what the scan happens to see now:
        # a merged or missed cluster or an already removed neighbour must not lower it.
        self.tallest = max(OBJECTS[n]["dims_cm"][2] for n in self.cats if n in OBJECTS) / 100.0
        self.placed_in = collections.Counter()
        t0, budget = r.now(), SECONDS_PER_OBJECT * len(self.cats)
        self.q_ready = {}
        for side, arm in self.arms.items():
            self.q_ready[side] = grasp.ready_pose(arm)
            r.set_hand(side, HAND_OPEN)
            self.go(arm, self.q_ready[side])
        r.move({"head_pitch_joint": HEAD_PITCH, "head_yaw_joint": 0.0, "head_roll_joint": 0.0})
        r.sleep(0.5)
        remaining, attempts = set(self.cats), collections.Counter()
        while remaining and r.now() - t0 < budget - TIME_RESERVE:
            clusters, tz = self.scan(remaining)
            cands = [c for c in clusters if c.name and attempts[c.name] < MAX_ATTEMPTS and c.cat_margin >= MIN_CAT_MARGIN]
            self.log(f"scan: {len(clusters)} clusters, {len(cands)} usable, remaining {len(remaining)}: " +
                     ", ".join(f"{c.name[:14]}({c.category},{c.cat_margin:.1f})" for c in clusters if c.name))
            if not cands:
                break
            c = max(cands, key=lambda k: k.cat_margin)
            attempts[c.name] += 1
            plan = self.plan(c, tz, clusters)
            if plan is None:
                self.log(f"{c.name}: no reachable pick and place, skipped")
                continue
            side, arm, steps = plan
            if self.execute(c, side, arm, steps):
                remaining.discard(c.name)
                self.placed_in[self.tray_of[c.category]] += 1
                self.log(f"{c.name} -> {self.tray_of[c.category]} with the {side} arm, t={r.now() - t0:.0f}s")


def main():
    rclpy.init(args=sys.argv)
    robot = Robot()
    try:
        Sorter(robot).run()
    except Exception as e:   # any failure still ends the run: a hung solution costs the whole time limit
        robot.get_logger().error(f"{type(e).__name__}: {e}")
    finally:
        robot.finish()
        robot.sleep(0.5)
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
