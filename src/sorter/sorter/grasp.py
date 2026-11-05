"""Pick and place as waypoints in the object's frame, with candidates ranked and checked for collisions.

Two grasp modes, both with the hand frame H of kinematics.py (z along the fingers, y out of the palm):
  top  - fingers point down, the palm looks at the object from the side: the hand comes from above and the curled
         fingers grip the lower part. The only way for flat objects (dishes) and for anything the side mode cannot reach.
  side - fingers point forward (horizontal), the palm looks at the object's side, thumb and fingers wrap it like a
         hand around a bottle. Needs an object tall enough for the whole hand to fit beside it above the table.

A candidate is a hand pose from the object (position, yaw, size) plus the pre-grasp pose, the lift, and the carried
object's cylinder in the hand frame. Candidates are filtered by IK and by collision along every motion, then ranked
by a grasp-quality proxy (grip thickness against the hand span, centre-of-mass offset from the grip: the Ferrari-Canny
idea reduced to what a simulator hand can use), by clearance and by joint travel. Once the object is held, the lift to
a fixed height (tallest object of the set + margin), the transit, the lowering into a free tray slot and the release are
a fixed sequence of waypoints. All numbers that need tuning in the simulator are in the block below.
"""
import time
import collections
from dataclasses import dataclass

import numpy as np

from . import collision as col
from .kinematics import FINGER_REACH, look_down

# ---- tuning block -----------------------------------------------------------------------------------------------
TIP_CLEARANCE = 0.02       # top mode: fingertips stop this high above the table
PALM_GAP = 0.015           # palm face to the object
HOVER = 0.08               # top mode: pre-grasp height above the grasp
SIDE_STANDOFF = 0.07       # side mode: the pre-grasp is this far back from the object along the palm normal
OBJ_Z = -0.055             # measured in the GUI: -0.02 left the object at the fingertips after tracking error; move it toward the wrist
SIDE_TILTS = (35, 25, 50, 15, 70)   # side mode: fingers point this many degrees below horizontal
SIDE_TABLE_GAP = 0.008     # side mode: lowest part of the hand above the table
ROW_HALF = 0.035           # half width of the finger row
MIN_SIDE_HEIGHT = 0.06     # lower objects are not picked from the side
LIFT_MARGIN = 0.05         # error allowance: the carried object's bottom clears the tallest object of the set by this much
MAX_GRIP = 0.075           # thickest object (palm to the curled fingers) the hand can hold
WIDE = 0.085               # objects wider than this on both sides (dishes) are taken by the rim from above
RIM_GRIP = 0.05            # grip thickness of such a rim grasp, and its quality penalty
RIM_PENALTY = 0.6
GOOD_GRIP = 0.05
MAX_WAIST = 1.0            # rad, do not let IK spin the body
RELEASE_ABOVE_RIM = 0.02   # the carried object's lowest point is this far above the tray rim when the hand opens
RELEASE_EXTRA = (0.0, 0.02, 0.04)    # if the lowest release height is not reachable, try these higher, never above
RELEASE_APPROACHES = [(1.0, 0.0, 0.0), (0.9, 0.0, -0.45), (0.7, 0.0, -0.7), (0.5, 0.0, -0.87)]
N_PICK = 4                 # feasible picks to rank before the place is planned
PICK_BUDGET = 0.8          # s of real time to find picks for one object and arm
PLACE_BUDGET = 1.2         # s of real time to find a way into one tray slot
# -----------------------------------------------------------------------------------------------------------------


STATS = collections.Counter()   # why candidates were rejected, for tests and tuning


@dataclass
class Step:
    label: str
    q: np.ndarray          # target for Arm.names (waist first)
    hand: str = None       # "open" / "close" to apply after reaching this step


@dataclass
class Pick:
    mode: str
    side: str
    steps: list            # pregrasp(open), grasp(close), lift
    held: col.Held
    R: np.ndarray          # hand orientation at the grasp
    score: float
    thickness: float


@dataclass
class Plan:
    side: str
    mode: str
    steps: list
    tray: str
    slot: tuple
    score: float = 0.0
    held: col.Held = None


def home_pose(arm):
    """The simulator's initial arm pose: all arm joints zero, arms hanging at the sides, below the table and clear of
    the head camera."""
    return np.zeros(len(arm.names))


RAISE_ROLL = 1.5           # rad, shoulder roll outwards of the raise pose: the hand is lifted beside the body to above the
                           # table top before it moves forward (the table edge is 0.22 m from the robot, a hanging arm swung
                           # forward passes through it)


def raise_pose(arm):
    q = home_pose(arm)
    q[arm.names.index(f"shoulder_roll_{arm.side[0]}_joint")] = RAISE_ROLL * (-1.0 if arm.side == "right" else 1.0)
    return q


def solve(arm, T, seed, rng, tries=6):
    """IK solution for the hand pose T: first from `seed`, then from random restarts, alternating between configurations
    perturbed around the seed and ones spread over most of the joint range. The waist is kept sane."""
    for k in range(tries):
        if k == 0:
            q0 = seed
        elif k % 2:
            q0 = np.clip(seed + rng.normal(0, 0.5, len(seed)), arm.lo, arm.hi)
        else:
            q0 = rng.uniform(arm.lo * 0.6, arm.hi * 0.6)
        q, ok, _, _ = arm.ik(T, q0)
        if ok and abs(q[0]) <= MAX_WAIST:
            return q
    return None


def connect(arm, qa, qb, scene, held, rng, finger_floor=0.004):
    """Waypoints leading from qa to qb without a collision: straight if clear, else with the arm first lifted beside the
    body (raise pose), else through a via-pose above the goal. Returns configurations after qa (the last is qb) or None."""
    clear = lambda x, y: col.path_clear(arm, x, y, scene, held, finger_floor)   # noqa: E731
    if clear(qa, qb):
        return [qb]
    qr = raise_pose(arm)
    starts = [[]] + ([[qr]] if clear(qa, qr) else [])
    TB = arm.fk(qb)
    for first in starts:
        here = first[-1] if first else qa
        if first and clear(here, qb):
            return first + [qb]
        for up in (0.10, 0.25):
            T = TB.copy()
            T[2, 3] += up
            qv = solve(arm, T, here, rng, tries=3)
            if qv is not None and clear(here, qv) and clear(qv, qb):
                return first + [qv, qb]
    return None


def connect_back(arm, qa, qb, scene, held, rng):
    """connect() for a path that ends at the hanging pose, planned from that end (joint-space motions are reversible)."""
    way = connect(arm, qb, qa, scene, held, rng)
    if way is None:
        return None
    pts = [qb] + way          # qb, w1, ..., qa
    return list(reversed(pts[:-1]))


def _half_along(cluster, d):
    c, s = np.cos(cluster.yaw), np.sin(cluster.yaw)
    return 0.5 * (abs(d[0] * c + d[1] * s) * cluster.extents[0] + abs(-d[0] * s + d[1] * c) * cluster.extents[1])


def pre_side(p):
    """Pre-grasp offsets to try, in order: straight back from the object along the palm normal, then raised and a little
    back (the arm comes down on the object), then straight up."""
    return [-p * SIDE_STANDOFF, np.array([0.0, 0.0, 0.08]) - p * 0.03, np.array([0.0, 0.0, 0.10])]


def candidates(cluster, arm_side, modes):
    """(mode, approach, palm, hand origin, pre-grasp offset, thickness, height of the grip) in the preferred order of `modes`."""
    out = []
    h = cluster.height
    for mode in modes:
        if mode == "top":
            long_ax = np.array([np.cos(cluster.yaw), np.sin(cluster.yaw), 0.0])
            short_ax = np.array([-np.sin(cluster.yaw), np.cos(cluster.yaw), 0.0])
            dirs = [short_ax, -short_ax] + [np.array([np.cos(a), np.sin(a), 0.0]) for a in np.radians(np.arange(0, 360, 45))]
            if cluster.extents[0] < 1.25 * cluster.extents[1]:
                dirs = dirs[2:]
            z = FINGER_REACH + TIP_CLEARANCE
            for d in dirs:
                xy = cluster.center - d[:2] * (_half_along(cluster, d) + PALM_GAP)
                thick = 2 * _half_along(cluster, d)
                if cluster.extents[1] > WIDE:      # a rim grasp: the hand straddles the edge, not the whole object
                    xy = cluster.center - d[:2] * (_half_along(cluster, d) + PALM_GAP - 0.02)
                    thick = RIM_GRIP
                out.append(("top", (0, 0, -1.0), d, np.array([xy[0], xy[1], z]), [np.array([0, 0, HOVER])], thick, FINGER_REACH * 0.5 + TIP_CLEARANCE))
        elif mode == "side" and h >= MIN_SIDE_HEIGHT:
            # Palm normal `p` horizontal, pointing at the object's thin side; fingers `a` along the horizontal direction
            # `u` perpendicular to it, tilted down by `tilt`. The hand's closed cavity (URDF: curled fingers and thumb stand
            # 5 cm in front of the palm, within 4 cm of the finger bases) holds the object BEHIND the finger bases, so its
            # centre is OBJ_Z along the fingers from them. A flat hand (tilt 0) cannot reach the table: the wrist would
            # have to be lower than the arm allows (tools/reach.py), hence the tilted hands.
            long_ax = np.array([np.cos(cluster.yaw), np.sin(cluster.yaw)])
            short_ax = np.array([-long_ax[1], long_ax[0]])
            ps = [short_ax, -short_ax]
            if cluster.extents[0] < 1.25 * cluster.extents[1]:        # round-ish: any side will do
                ps = [np.array([np.cos(t), np.sin(t)]) for t in np.radians(np.arange(0, 360, 45))]
            side_c = []
            for p2 in ps:
                p = np.array([p2[0], p2[1], 0.0])
                thick = 2 * _half_along(cluster, p)
                for sgn in ((1, -1) if arm_side == "right" else (-1, 1)):
                    u = sgn * np.array([-p[1], p[0], 0.0])
                    for tilt in np.radians(SIDE_TILTS):
                        # lowest the finger bases may be: fingertips and the finger row clear the table
                        z_min = SIDE_TABLE_GAP + FINGER_REACH * np.sin(tilt) + ROW_HALF * np.cos(tilt)
                        gz = float(np.clip(0.5 * h, 0.04, h))             # wanted height of the grip, above the table
                        z = max(gz + OBJ_Z * np.sin(tilt), z_min)
                        gz = z - OBJ_Z * np.sin(tilt)                      # where the centre of the cavity really is
                        if gz > h + 0.005:                                 # the cavity would hang above the object
                            continue
                        a = np.array([u[0] * np.cos(tilt), u[1] * np.cos(tilt), -np.sin(tilt)])
                        xy = cluster.center - a[:2] * OBJ_Z - p[:2] * (_half_along(cluster, p) + PALM_GAP)
                        off = np.array([xy[0], xy[1], z])
                        # `z_min` lifts a tilted hand to clear the table. Since the hand-frame x axis is then not
                        # horizontal, that lift also moves the object across the finger row. Re-centre it explicitly;
                        # the first simulator lift otherwise caught a bottle on only the little finger (x_H=-2.8 cm).
                        x_axis = np.cross(p, a)
                        object_centre = np.array([cluster.center[0], cluster.center[1], h / 2])
                        off += x_axis * float(x_axis @ (object_centre - off))
                        side_c.append(("side", tuple(a), p, off, pre_side(p), thick, gz,
                                       (-u[0], abs(tilt - np.radians(35)))))
            side_c.sort(key=lambda c: c[7])                               # fingers pointing forward first, tilt near 40 deg
            out += [c[:7] for c in side_c]
    return out


def quality(mode, thickness, h, grip_z):
    """Grasp-quality proxy in 0..1: the thickness across the curled fingers against the hand span, and how far the grip is
    from the centre of mass (the torque that the grip has to resist)."""
    if thickness > MAX_GRIP:
        return 0.0
    if thickness == RIM_GRIP:
        return RIM_PENALTY
    fit = 1.0 - 0.8 * float(np.clip((thickness - GOOD_GRIP) / (MAX_GRIP - GOOD_GRIP), 0.0, 1.0))
    com = abs(grip_z - h / 2) / max(h, 0.04)
    return fit * float(np.clip(1.0 - 0.8 * com, 0.2, 1.0))


def plan_pick(arm, cluster, table_z, scene, tallest, rng, modes=("side",), n_wanted=N_PICK):
    """Feasible, collision-free picks of `cluster` with `arm`, best first. `scene` holds every other object."""
    q_home = home_pose(arm)
    scene_t = scene          # `scene` holds every object except the target
    picks, t_end = [], time.monotonic() + PICK_BUDGET
    for mode, app, palm, off, pre_offs, thick, gz in candidates(cluster, arm.side, modes):
        if time.monotonic() > t_end:
            break
        qual = quality(mode, thick, cluster.height, gz)
        if qual <= 0.0:
            STATS[mode + ": too thick for the hand"] += 1
            continue
        pos = np.array([off[0], off[1], table_z + off[2]])
        T_g = look_down(app, palm, pos)
        # the grasp pose is the hard one for IK; the pre-grasp and the lift are close to it and follow by continuation
        q_g = solve(arm, T_g, raise_pose(arm), rng, tries=8)
        if q_g is None:
            STATS[mode + ": grasp IK"] += 1
            continue
        q_pre = None
        for pre in pre_offs:
            T_p = look_down(app, palm, pos + pre)
            q = solve(arm, T_p, q_g, rng, tries=2)
            if q is None:
                STATS[mode + ": pre-grasp IK"] += 1
            elif not col.path_clear(arm, q, q_g, scene_t, None):
                STATS[mode + ": pre-grasp descent"] += 1
            else:
                q_pre = q
                break
        if q_pre is None:
            continue
        via = connect(arm, q_home, q_pre, scene_t, None, rng)
        if via is None:
            STATS[mode + ": no path from home"] += 1
            continue
        T_l = T_g.copy()
        T_l[2, 3] += tallest + LIFT_MARGIN
        q_l = solve(arm, T_l, q_g, rng)
        # held object: a vertical cylinder in the world at the grasp, as seen from the hand frame
        centre = np.array([cluster.center[0], cluster.center[1], table_z + cluster.height / 2])
        held = col.Held(centre_H=T_g[:3, :3].T @ (centre - T_g[:3, 3]), axis_H=T_g[:3, :3].T @ np.array([0, 0, 1.0]),
                        radius=0.5 * max(cluster.extents), length=cluster.height)
        if q_l is None or not col.path_clear(arm, q_g, q_l, scene_t, held):
            STATS[mode + ": lift"] += 1
            continue
        clear = col.clearance(arm, q_pre, scene_t)
        score = 3.0 * qual - 0.25 * float(np.abs(q_g - q_home).sum()) - 0.5 * abs(float(q_g[0])) + 2.0 * min(clear, 0.05)
        steps = [Step(f"via{k}", q) for k, q in enumerate(via[:-1])] + [Step("pregrasp", q_pre, "open"), Step("grasp", q_g, "close"), Step("lift", q_l)]
        STATS[mode + ": feasible"] += 1
        picks.append(Pick(mode, arm.side, steps, held, T_g[:3, :3].copy(), score, thick))
        if len(picks) >= n_wanted:
            break
    return sorted(picks, key=lambda p: -p.score)


def _lowest(T_H, held):
    """Height of the carried object's lowest point relative to the object's centre, for a hand orientation."""
    ax = T_H[:3, :3] @ held.axis_H
    return abs(ax[2]) * held.length / 2 + held.radius * float(np.sqrt(max(0.0, 1 - ax[2] ** 2)))


def plan_place(arm, pick, tray_xy, slot, table_z, tray_height, scene, rng):
    """[transit..., above, release(open), retreat, home...] for the slot, or None. The inside of the tray is entered from
    above only: the carried object's lowest point stays above the rim until the hand opens. First the hand keeps the
    orientation it grasped with (the object stays upright); then it tilts as the arm needs to reach the side trays (see
    tools/reach.py), and the carried object tilts with it."""
    q_home = home_pose(arm)
    rim = table_z + tray_height
    q_from = pick.steps[-1].q
    shoulder = arm.skeleton(q_home)[0]["shoulder"][:2]
    az_tray = float(np.arctan2(slot[1] - shoulder[1], slot[0] - shoulder[0]))
    inward = 1.0 if arm.side == "right" else -1.0
    t_end = time.monotonic() + PLACE_BUDGET

    def attempt(R):
        for extra in RELEASE_EXTRA:
            if time.monotonic() > t_end:
                return None
            centre = np.array([slot[0], slot[1], rim + RELEASE_ABOVE_RIM + extra + _lowest(R, pick.held)])
            T_lo = np.eye(4)
            T_lo[:3, :3] = R
            T_lo[:3, 3] = centre - R @ pick.held.centre_H
            T_hi = T_lo.copy()
            T_hi[2, 3] += 0.10
            q_hi = solve(arm, T_hi, q_from, rng, tries=2)
            q_lo = None if q_hi is None else solve(arm, T_lo, q_hi, rng, tries=2)
            if q_lo is None or not col.path_clear(arm, q_hi, q_lo, scene, pick.held):
                continue
            to_hi = connect(arm, q_from, q_hi, scene, pick.held, rng)
            back = connect_back(arm, q_hi, q_home, scene, None, rng) if to_hi is not None else None
            if to_hi is None or back is None:
                continue
            steps = [Step(f"transit{k}", q) for k, q in enumerate(to_hi[:-1])]
            steps += [Step("above_tray", q_hi), Step("release", q_lo, "open"), Step("retreat", q_hi)]
            return steps + [Step(f"home{k}", q) for k, q in enumerate(back)]
        return None

    steps = attempt(pick.R)
    if steps:
        return steps
    for az in (0.0, 0.5 * az_tray, az_tray):          # fingers forward (tested reachable), half way, towards the tray
        c, s = np.cos(az), np.sin(az)
        palm = np.array([-s, c, 0.0]) * inward
        for app in RELEASE_APPROACHES:
            a = np.array([app[0] * c - app[1] * s, app[0] * s + app[1] * c, app[2]])
            R = look_down(a, palm + np.array([0.0, 0.0, -0.3]), np.zeros(3))[:3, :3]
            steps = attempt(R)
            if steps:
                return steps
            if time.monotonic() > t_end:
                return None
    return None


def plan_object(arms, cluster, table_z, scene, tallest, rng, modes, trays, tray_maps, tray_of, tray_height, tray_size_slots=3,
                skip_sides=()):
    """Best full plan (pick, lift, transit, place, back home) for one object: the arm on its side first, the grasp
    candidates ranked, the tray slot with the most room. Returns a Plan or None."""
    tray = tray_of[cluster.category]
    sides = ("left", "right") if cluster.center[1] >= 0 else ("right", "left")
    for side in sides:
        if side in skip_sides:
            continue
        arm = arms[side]
        for pick in plan_pick(arm, cluster, table_z, scene, tallest, rng, modes):
            for slot in tray_maps[tray].slots(cluster.extents, k=tray_size_slots):
                steps = plan_place(arm, pick, trays[tray], slot[:2], table_z, tray_height, scene, rng)
                if steps:
                    return Plan(side, pick.mode, pick.steps + steps, tray, slot, pick.score, pick.held)
    return None
