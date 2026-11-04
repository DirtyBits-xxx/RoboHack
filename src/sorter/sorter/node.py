"""Sorting solution. Every analysis step starts with both arms back in the initial pose (hanging at the sides, out of the
camera's view). Then: scan the table (extra head poses when the picture is uncertain), match what is seen to the objects
of /sim/task, choose an object that has a collision-free pick and place, and run it as a fixed sequence of waypoints:
approach, grasp, check the grip, lift above the tallest object, carry, lower into a free tray slot, release, back home.
The next scan shows whether the object really left the table. /sim/task/done goes out at the end or on any failure."""
import collections
import sys
import time
from dataclasses import dataclass

import numpy as np
import rclpy

from . import collision as col, grasp, perception as P
from .kinematics import Arm
from .objects_db import OBJECTS
from .robot import HAND_OPEN, Robot

SORT_TASKS = ("sort2", "sort3")
SECONDS_PER_OBJECT = 45.0          # the time limit of SCORING.md; no new object is started near the end
TIME_RESERVE = 20.0
SCAN_FRAMES = 3
HEAD_PITCH = 0.4
EXTRA_VIEWS = (0.3, -0.3)          # head yaw of the extra views taken when the picture is uncertain
MIN_CAT_MARGIN = 0.5               # skip an object whose category is not clearly better than the others (-10 vs 0)
MAX_ATTEMPTS = 2
PLAN_ROUND_BUDGET = 4.0            # s of real time to find one object that has a plan; the next round starts at the first untried one
HAND_CLOSE = [0.10, 0.10, 0.10, 0.10, 0.45, 0.10]   # fingers 1-4, thumb bend, thumb rotation; tune in the simulator
GRIP_STALL = 0.08                  # fingers stopped this far from where an empty hand ends up: something is between them
GRIP_EFFORT = 0.05
WEIGHT_FRACTION = 0.5              # carried weight must reach this share of the catalogue weight
SAME_SPOT = 0.04                   # a cluster this close to the old place is the same object, still not moved
G = 9.81


@dataclass
class Pending:
    name: str
    center: np.ndarray
    extents: tuple
    tray: str
    slot: tuple


class Sorter:
    def __init__(self, robot):
        self.r = robot
        self.arms = {s: Arm(s) for s in ("left", "right")}
        self.rng = np.random.default_rng(0)
        self.log = robot.get_logger().info
        mode = robot.get_parameter("grasp_mode").value
        self.modes = ("top", "side") if mode == "top" else ("side", "top")
        self.sem = None
        if robot.get_parameter("semantic").value:
            from .semantic import Semantic
            self.sem = Semantic(self.log)
        self.trays, self.maps, self.faulty = dict(P.TRAYS), {}, set()
        self.halted = False
        self.no_plan = collections.Counter()      # objects found to have no collision-free plan since the table last changed
        self.empty_closed = {"left": np.array(HAND_CLOSE[:4]), "right": np.array(HAND_CLOSE[:4])}

    # --- motion helpers ------------------------------------------------------------------------------------------
    def go(self, arm, q):
        return self.r.move(dict(zip(arm.names, q)))

    def home(self):
        """Both arms and the waist to the initial pose, one retry. True when they are there."""
        targets = {}
        for arm in self.arms.values():
            targets.update(zip(arm.names, grasp.home_pose(arm)))
        for attempt in range(2):
            res = self.r.move(targets)
            if res:
                return True
            self.log(f"home: {res.reason}, {res.worst_joint} off by {res.worst_err:.2f} rad (attempt {attempt + 1})")
        return False

    def look(self, yaw):
        result = self.r.move({"head_pitch_joint": HEAD_PITCH, "head_yaw_joint": yaw, "head_roll_joint": 0.0})
        if not result:
            raise RuntimeError(f"head movement failed: {result.reason}, {result.worst_joint}")
        # The servo can keep moving after crossing the position tolerance.  Capture only after it settles;
        # otherwise a depth frame transformed with a later camera pose smears separate objects together.
        self.r.sleep(0.8)

    def calibrate_hands(self):
        """Where do the fingers stop when the hand closes on nothing? The state channels do not read like the command."""
        r = self.r
        for side in self.arms:
            r.set_hand(side, HAND_CLOSE)
        r.sleep(1.4)
        for side in self.arms:
            self.empty_closed[side] = np.array(r.hand[side][0][:4])
            r.set_hand(side, HAND_OPEN)
        r.sleep(0.8)
        self.log("empty closed hands: " + ", ".join(f"{s} {np.round(v, 2)}" for s, v in self.empty_closed.items()))

    # --- perception ----------------------------------------------------------------------------------------------
    def grab(self, yaw):
        self.look(yaw)
        frames = self.r.frames(SCAN_FRAMES)
        if len(frames) < SCAN_FRAMES:
            raise RuntimeError(f"camera: expected {SCAN_FRAMES} synchronized frames, got {len(frames)}")
        depth = P.median_depth([d for d, _ in frames])
        rgb = frames[-1][1]
        T = self.r.camera_pose()
        pts, valid = P.cloud_in_pelvis(depth, self.r.info, T)
        Pp, C = P.flatten(pts, valid, rgb)
        return Pp, C, rgb, T

    def scan(self, remaining):
        """Clusters named from the remaining objects, and the table height. When fewer objects are seen than are left, or
        one is uncertain, the head looks from two more sides and the clouds are fused."""
        Pp, C, rgb, T = self.grab(0.0)
        tz = P.estimate_table_z(Pp)
        if not self.maps:
            self.trays = P.refine_trays(Pp, C, tz, self.trays)
            self.maps = {t: P.TrayMap(xy) for t, xy in self.trays.items()}
            self.log("trays at " + ", ".join(f"{t} ({x:.2f},{y:.2f})" for t, (x, y) in self.trays.items()))
        cats = {n: self.cats[n] for n in remaining}
        clusters = P.segment_points(Pp, C, tz, self.trays)
        P.assign(clusters, cats)
        unsure = len(clusters) < len(remaining) or any(c.name and c.cat_margin < MIN_CAT_MARGIN for c in clusters)
        if unsure:
            allP, allC = [Pp], [C]
            views = [(clusters, Pp, C)]
            for yaw in EXTRA_VIEWS:
                p2, c2, _, _ = self.grab(yaw)
                allP.append(p2)
                allC.append(c2)
                view = P.segment_points(p2, c2, tz, self.trays)
                P.assign(view, cats)
                views.append((view, p2, c2))
            self.look(0.0)
            fusedP, fusedC = np.concatenate(allP), np.concatenate(allC)
            fused = P.segment_points(fusedP, fusedC, tz, self.trays)
            P.assign(fused, cats)
            # Fusion can connect neighbouring objects through stray points. Keep a single view when it
            # yields more independently assignable objects; never let fusion reduce the available candidates.
            def quality(cs):
                return (sum(c.name is not None and c.cat_margin >= MIN_CAT_MARGIN for c in cs),
                        sum(c.name is not None for c in cs))
            clusters, Pp, C = max(views + [(fused, fusedP, fusedC)], key=lambda v: quality(v[0]))
        if self.sem is not None and clusters:
            names = [n for n in cats if n in OBJECTS]
            sem = self.sem.matrix(rgb, self.r.info, T, clusters, names)
            if sem is not None:
                P.assign(clusters, cats, semantic=sem)
        for m in self.maps.values():
            m.observe(Pp, tz)
        return clusters, tz

    # --- choosing and running a plan -----------------------------------------------------------------------------
    def choose(self, cands, clusters, tz):
        """First object, in order of: not yet tried since the table last changed, tall first, that has a plan."""
        deadline = time.monotonic() + PLAN_ROUND_BUDGET
        for c in sorted(cands, key=lambda k: (self.no_plan[k.name], -k.height)):
            if time.monotonic() > deadline:
                break
            scene = col.scene_from([k for k in clusters if k is not c], tz, self.trays, P.TRAY_SIZE, P.TRAY_HEIGHT)
            plan = grasp.plan_object(self.arms, c, tz, scene, self.tallest, self.rng, self.modes, self.trays, self.maps,
                                     self.tray_of, P.TRAY_HEIGHT, skip_sides=self.faulty)
            if plan is not None:
                return c, plan
            self.no_plan[c.name] += 1
            self.log(f"{c.name}: no collision-free pick and place")
        return None

    def gripped(self, side):
        pos, eff = self.r.hand[side]
        stalled = float(np.mean(pos[:4]) - np.mean(self.empty_closed[side]))
        effort = float(np.mean(eff[:4]))
        self.log(f"{side} grip: stall={stalled:.3f}, effort={effort:.3f}, "
                 f"thresholds=({GRIP_STALL:.3f}, {GRIP_EFFORT:.3f})")
        return stalled > GRIP_STALL and effort > GRIP_EFFORT

    def carries(self, side, name):
        mass = OBJECTS[name]["mass"] or 0.1
        return float(np.linalg.norm(self.r.wrench[side][:3])) > WEIGHT_FRACTION * mass * G

    def retrace(self, arm, reached):
        """Back along the waypoints already passed (they were collision-checked)."""
        for s in reversed(reached[:-1]):
            if not self.go(arm, s.q):
                return False
        return True

    def abort(self, side, arm, reached, holding):
        """Stop a sequence. Holding an object: put it back where it was picked up, open the hand there, and withdraw."""
        r = self.r
        if holding:
            grasp_i = max(i for i, s in enumerate(reached) if s.label == "grasp")
            for s in reversed(reached[grasp_i:-1]):
                if not self.go(arm, s.q):
                    self.faulty.add(side)
                    self.halted = True
                    self.log(f"{side} arm could not return the held object; stopping without opening the hand")
                    return False
            r.set_hand(side, HAND_OPEN)
            r.sleep(0.6)
            reached = reached[:grasp_i + 1]
        elif reached and reached[-1].hand == "close":
            r.set_hand(side, HAND_OPEN)
            r.sleep(0.6)
        if not self.retrace(arm, reached):
            self.faulty.add(side)
            self.halted = True
            self.log(f"{side} arm could not withdraw; stopping the run")
            return False
        if not self.home():
            self.halted = True
        return False

    def execute(self, plan, c):
        r, side = self.r, plan.side
        arm = self.arms[side]
        reached, holding = [], False
        for s in plan.steps:
            res = self.go(arm, s.q)
            if not res:
                self.log(f"{c.name}: {s.label}: {res.reason}, {res.worst_joint} off by {res.worst_err:.2f} rad")
                return self.abort(side, arm, reached, holding)
            reached.append(s)
            if s.hand == "open":
                r.set_hand(side, HAND_OPEN)
                r.sleep(0.6)
                holding = False
            elif s.hand == "close":
                r.set_hand(side, HAND_CLOSE)
                r.sleep(1.0)
                if not self.gripped(side):
                    self.log(f"{c.name}: nothing in the hand ({np.round(r.hand[side][0], 2)})")
                    return self.abort(side, arm, reached, False)
                holding = True
            elif s.label == "lift":
                r.sleep(0.3)
                if not self.carries(side, c.name):
                    self.log(f"{c.name}: weight {np.linalg.norm(r.wrench[side][:3]):.2f} N is too low, not held")
                    return self.abort(side, arm, reached, True)
        return True

    def run(self):
        r = self.r
        r.wait_for(lambda: r.task and r.names and r.info and r.joints and r.depth is not None and r.rgb is not None,
                   90, "task and sensors")
        if r.task.get("task") not in SORT_TASKS:
            self.log(f"task {r.task.get('task')} is not implemented, skipping")
            return
        self.cats, self.tray_of = dict(r.task["objects"]), dict(r.task["categories"])
        # Transit height is set by the tallest object of the whole set, not of what the scan sees now: a merged or
        # missed cluster, or an already removed neighbour, must not lower it.
        self.tallest = max(OBJECTS[n]["dims_cm"][2] for n in self.cats if n in OBJECTS) / 100.0
        t0, budget = r.now(), SECONDS_PER_OBJECT * len(self.cats)
        if not self.home():
            self.log("cannot reach the initial pose, giving up")
            return
        self.calibrate_hands()
        remaining, attempts, pending = set(self.cats), collections.Counter(), None
        while remaining and r.now() - t0 < budget - TIME_RESERVE:
            if not self.home():
                break
            clusters, tz = self.scan(remaining)
            if pending is not None:       # did the last object really leave its place?
                if any(np.linalg.norm(k.center - pending.center) < SAME_SPOT for k in clusters):
                    self.log(f"{pending.name}: still on the table after the sequence")
                else:
                    remaining.discard(pending.name)
                    self.no_plan.clear()      # the table changed: what had no plan may have one now
                    self.maps[pending.tray].mark_placed(pending.slot[:2], pending.extents)
                    self.log(f"{pending.name}: gone from the original spot; placement in {pending.tray} "
                             f"not verified, t={r.now() - t0:.0f}s")
                pending = None
            cands = [c for c in clusters if c.name in remaining and attempts[c.name] < MAX_ATTEMPTS
                     and c.cat_margin >= MIN_CAT_MARGIN]
            self.log(f"scan: {len(clusters)} clusters, {len(cands)} usable, remaining {len(remaining)}: " +
                     ", ".join(f"{c.name[:14]}({c.category},{c.cat_margin:.1f})" for c in clusters if c.name))
            chosen = self.choose(cands, clusters, tz)
            if chosen is None:
                if all(self.no_plan[c.name] >= 1 for c in cands):     # every candidate tried: nothing more to do here
                    break
                continue
            c, plan = chosen
            attempts[c.name] += 1
            self.log(f"{c.name}: {plan.mode} grasp with the {plan.side} arm into {plan.tray}")
            if self.execute(plan, c):
                pending = Pending(c.name, c.center.copy(), c.extents, plan.tray, plan.slot)
            if self.halted:
                break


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
