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
from .robot import HAND_OPEN, MoveResult, Robot

SORT_TASKS = ("sort2", "sort3")
SECONDS_PER_OBJECT = 45.0          # the time limit of SCORING.md; no new object is started near the end
TIME_RESERVE = 20.0
SCAN_FRAMES = 3
HEAD_PITCH = 0.4
HEAD_SETTLE = 0.5
EXTRA_VIEWS = (0.3, -0.3)          # head yaw of the extra views taken when the picture is uncertain
MIN_CAT_MARGIN = 0.5               # skip an object whose category is not clearly better than the others (-10 vs 0)
MAX_ATTEMPTS = 2
LEVEL_BUDGET = (2.5, 1.5, 1.5)     # s of real time per collision level to find one object that has a plan
GRASP_JOINT_TOL = 0.012             # tighter than transit: 0.04 rad left the hand base 3.2 cm from the planned side grasp
HAND_CLOSE = [0.10, 0.10, 0.10, 0.10, 0.45, 0.10]   # fingers 1-4, thumb bend, thumb rotation; tune in the simulator
GRIP_STALL = 0.08                  # fingers stopped this far from where an empty hand ends up: something is between them
GRIP_EFFORT = 0.05
GRIP_FINGERS = 2                   # one stalled edge finger lifted the bottle briefly, then lost it during transit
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
        self.modes = ("top", "side") if mode == "top" else ("side",)
        self.sem = None
        if robot.get_parameter("semantic").value:
            from .semantic import Semantic
            self.sem = Semantic(self.log)
        self.trays, self.maps, self.faulty = dict(P.TRAYS), {}, set()
        self.no_plan = collections.Counter()      # objects found to have no collision-free plan since the table last changed
        self.empty_closed = {"left": np.array(HAND_CLOSE[:4]), "right": np.array(HAND_CLOSE[:4])}

    # --- motion helpers ------------------------------------------------------------------------------------------
    def go(self, arm, q, tol=None):
        targets = dict(zip(arm.names, q))
        return self.r.move(targets) if tol is None else self.r.move(targets, tol=tol)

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
        self.r.move({"head_pitch_joint": HEAD_PITCH, "head_yaw_joint": yaw, "head_roll_joint": 0.0})
        self.r.sleep(HEAD_SETTLE)         # the camera must stop swinging before a frame is used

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
            for yaw in EXTRA_VIEWS:
                p2, c2, _, _ = self.grab(yaw)
                allP.append(p2)
                allC.append(c2)
            self.look(0.0)
            fused_P, fused_C = np.concatenate(allP), np.concatenate(allC)
            fused = P.segment_points(fused_P, fused_C, tz, self.trays)
            P.assign(fused, cats)
            # a fusion with a pose error can merge neighbours: keep it only if it did not find fewer objects
            if len(fused) >= len(clusters):
                Pp, C, clusters = fused_P, fused_C, fused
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
        """First object, in order of: not yet tried since the table last changed, tall first, that has a plan. Each
        collision level gets its own slice of real time, so the bolder ones are always tried."""
        order = sorted(cands, key=lambda k: (self.no_plan[k.name], -k.height))
        try:
            for level, budget in enumerate(LEVEL_BUDGET):
                col.set_level(level)
                deadline = time.monotonic() + budget
                for c in order:
                    if time.monotonic() > deadline:
                        break
                    scene = col.scene_from([k for k in clusters if k is not c], tz, self.trays, P.TRAY_SIZE, P.TRAY_HEIGHT)
                    plan = grasp.plan_object(self.arms, c, tz, scene, self.tallest, self.rng, self.modes, self.trays,
                                             self.maps, self.tray_of, P.TRAY_HEIGHT, skip_sides=self.faulty)
                    if plan is not None:
                        self.log(f"{c.name}: plan at collision level {level}")
                        return c, plan
                self.log(f"no plan at collision level {level}")
        finally:
            col.set_level(0)
        for c in order:
            self.no_plan[c.name] += 1
        return None

    def gripped(self, side):
        pos, eff = self.r.hand[side]
        stalled = np.asarray(pos[:4]) - self.empty_closed[side]
        return int(np.count_nonzero(stalled > GRIP_STALL)) >= GRIP_FINGERS and float(np.mean(eff[:4])) > GRIP_EFFORT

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
                self.go(arm, s.q)
            r.set_hand(side, HAND_OPEN)
            r.sleep(0.6)
            reached = reached[:grasp_i + 1]
        elif reached and reached[-1].hand == "close":
            r.set_hand(side, HAND_OPEN)
            r.sleep(0.6)
        if not self.retrace(arm, reached):
            self.faulty.add(side)
            self.log(f"{side} arm could not withdraw and is not used any more")
        self.home()
        return False

    def execute(self, plan, c):
        r, side = self.r, plan.side
        arm = self.arms[side]
        reached, holding = [], False
        for s in plan.steps:
            res = self.go(arm, s.q, GRASP_JOINT_TOL if s.label == "grasp" else None)
            if not res and s.label == "grasp" and res.reason == "blocked" and abs(res.worst_err) < 0.25:
                # pressed against the object or the table on the last centimetres: close the hand anyway, the grip and
                # weight checks decide whether anything was caught
                self.log(f"{c.name}: grasp pose reached within {abs(res.worst_err):.2f} rad, closing")
                res = MoveResult(True)
            if not res and s.label == "above_tray" and holding and plan.held is not None:
                q_now = np.array([r.joints[j] for j in arm.names])
                TH = arm.skeleton(q_now)[1]
                centre = TH[:3, :3] @ plan.held.centre_H + TH[:3, 3]
                tray_xy = np.asarray(self.trays[plan.tray])
                radius = plan.held.radius
                room = np.asarray(P.TRAY_SIZE) / 2 - radius - 0.01
                if np.all(np.abs(centre[:2] - tray_xy) < room):
                    self.log(f"{c.name}: {s.label} blocked, but held centre {np.round(centre, 3)} is inside "
                             f"{plan.tray}; releasing there")
                    r.set_hand(side, HAND_OPEN)
                    r.sleep(0.8)
                    if reached and not self.go(arm, reached[-1].q):
                        self.faulty.add(side)
                        self.log(f"{side} arm could not return from the tray and is not used any more")
                    elif not self.retrace(arm, reached):
                        self.faulty.add(side)
                        self.log(f"{side} arm could not withdraw and is not used any more")
                    self.home()
                    return True
            if not res:
                self.log(f"{c.name}: {s.label}: {res.reason}, {res.worst_joint} off by {res.worst_err:.2f} rad")
                if res.reason == "blocked":
                    q_now = np.array([r.joints[j] for j in arm.names])
                    self.log(f"{c.name}: blocked joints target={np.round(s.q, 3)}, measured={np.round(q_now, 3)}")
                return self.abort(side, arm, reached, holding)
            reached.append(s)
            if s.hand == "open":
                r.set_hand(side, HAND_OPEN)
                r.sleep(0.6)
                holding = False
            elif s.hand == "close":
                q_now = np.array([r.joints[j] for j in arm.names])
                h_plan, h_now = arm.skeleton(s.q)[0]["H"], arm.skeleton(q_now)[0]["H"]
                self.log(f"{c.name}: closing at hand base {np.round(h_now, 3)} (planned {np.round(h_plan, 3)}), object at "
                         f"({c.center[0]:.3f},{c.center[1]:.3f}) h={c.height:.3f} yaw={np.degrees(c.yaw):.0f} ext={np.round(c.extents, 3)}")
                r.set_hand(side, HAND_CLOSE)
                r.sleep(1.0)
                self.log(f"{c.name}: grip position {np.round(r.hand[side][0], 2)}, "
                         f"effort {np.round(r.hand[side][1], 2)}")
                if not self.gripped(side):
                    self.log(f"{c.name}: nothing in the hand (position {np.round(r.hand[side][0], 2)}, "
                             f"effort {np.round(r.hand[side][1], 2)})")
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
                    self.log(f"{pending.name}: gone from its original spot; placement in {pending.tray} is not verified, "
                             f"t={r.now() - t0:.0f}s")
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
