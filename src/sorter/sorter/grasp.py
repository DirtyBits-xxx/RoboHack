"""Pick and place as waypoints in the object's frame: every point is a hand pose, derived from the detected object
(position, yaw, size) or from the tray, solved with IK from the previous point. The lift and the transit are fixed
heights. All numbers that need tuning in the simulator are in the block below.

The hand frame H (see kinematics.py): origin at the finger bases, z along the fingers, y out of the palm.
"""
from dataclasses import dataclass

import numpy as np

from .kinematics import look_down, pose
from .perception import TABLE_Z, TRAY_HEIGHT, TRAYS

# ---- tuning block -----------------------------------------------------------------------------------------------
FINGER_LEN = 0.075       # finger bases to fingertips, fingers pointing down
TIP_CLEARANCE = 0.012    # fingertips stop this high above the table
PALM_GAP = 0.018         # palm face to the object
HOVER = 0.10             # pre-grasp height above the grasp height
LIFT_MARGIN = 0.05       # error allowance: the carried object's bottom clears the tallest object of the set by this much
MAX_WAIST = 1.0          # rad, do not let IK spin the body
RELEASE_ABOVE_RIM = 0.02 # object bottom height above the tray rim when the hand opens
SLOT_DY = 0.09           # slots along the tray's long side
READY_ELBOW = -0.6       # rad, arms hang at the sides with the elbow slightly bent: below the table, out of the camera's view
RELEASE_APPROACH = (0.7, 0.0, -0.7)   # fingers 45 degrees down and forward: reaches the side trays, see tools/reach.py
# -----------------------------------------------------------------------------------------------------------------


@dataclass
class Step:
    label: str
    q: np.ndarray          # target for Arm.names (waist first)
    hand: str = None       # "open" / "close" to apply after reaching this step


def ready_pose(arm):
    q = np.zeros(len(arm.names))
    q[arm.names.index(f"elbow_pitch_{arm.side[0]}_joint")] = READY_ELBOW
    return q


def solve(arm, T, seed, rng, tries=5):
    """First IK solution close to `seed` with a sane waist."""
    for k in range(tries):
        q0 = seed if k == 0 else np.clip(seed + rng.normal(0, 0.6, len(seed)), arm.lo, arm.hi)
        q, ok, _, _ = arm.ik(T, q0)
        if ok and abs(q[0]) <= MAX_WAIST:
            return q
    return None


def palm_candidates(arm_side, cluster):
    """Horizontal directions from the hand towards the object. The palm looks along the object's short side so the
    curled fingers grip across the thin dimension."""
    yaw = cluster.yaw
    long_ax = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    short_ax = np.array([-np.sin(yaw), np.cos(yaw), 0.0])
    elongated = cluster.extents[0] > 1.25 * cluster.extents[1]
    inward = np.array([0.0, 1.0 if arm_side == "right" else -1.0, 0.0])
    cands = [short_ax, -short_ax] if elongated else [inward, np.array([1.0, 0, 0]), -inward]
    if elongated:
        cands += [long_ax, -long_ax] if cluster.extents[0] < 0.09 else []
    return cands


def plan_pick(arm, cluster, table_z, q_ready, rng):
    """[pregrasp, grasp(close), lift] steps for `arm`, or None. The lift height is set by the caller."""
    best = None
    for d in palm_candidates(arm.side, cluster):
        half = 0.5 * (abs(d[0] * np.cos(cluster.yaw) + d[1] * np.sin(cluster.yaw)) * cluster.extents[0] +
                      abs(-d[0] * np.sin(cluster.yaw) + d[1] * np.cos(cluster.yaw)) * cluster.extents[1])
        xy = cluster.center - d[:2] * (half + PALM_GAP)
        z = table_z + TIP_CLEARANCE + FINGER_LEN
        grasp_T = look_down((0, 0, -1), d, (xy[0], xy[1], z))
        pre_T = look_down((0, 0, -1), d, (xy[0], xy[1], z + HOVER))
        q_pre = solve(arm, pre_T, q_ready, rng)
        if q_pre is None:
            continue
        q_grasp = solve(arm, grasp_T, q_pre, rng)
        if q_grasp is None:
            continue
        cost = np.abs(q_pre - q_ready).sum()
        if best is None or cost < best[0]:
            best = (cost, d, xy, z, q_pre, q_grasp)
    if best is None:
        return None
    _, d, xy, z, q_pre, q_grasp = best
    return {"palm": d, "xy": xy, "z": z, "steps": [Step("pregrasp", q_pre, "open"), Step("grasp", q_grasp, "close")]}


def lift_step(arm, pick, lift_z, rng):
    """Straight up from the grasp, hand orientation unchanged."""
    T = look_down((0, 0, -1), pick["palm"], (pick["xy"][0], pick["xy"][1], lift_z))
    q = solve(arm, T, pick["steps"][-1].q, rng)
    return None if q is None else Step("lift", q)


def lift_height(table_z, tallest, hang):
    """Hand-origin height that keeps the carried object, hanging `hang` below the hand, above the tallest object of the
    set (`tallest`, m) plus LIFT_MARGIN."""
    return table_z + tallest + LIFT_MARGIN + hang


def plan_place(arm, tray, dy0, hang, q_from, rng):
    """[above, release(open), retreat] for the slot at offset dy0 along the tray's long (y) side; the neighbours are the fallback."""
    cx, cy = TRAYS[tray]
    inward = np.array([0.0, 1.0 if arm.side == "right" else -1.0, 0.0])
    rim = TABLE_Z + TRAY_HEIGHT
    app = np.array(RELEASE_APPROACH, float)
    drop = hang * abs(app[2]) / np.linalg.norm(app)         # how far the object bottom is below the hand origin
    for dy in (dy0, 0.0, -dy0):
        xy = (cx, cy + dy)
        z_hi = rim + drop + RELEASE_ABOVE_RIM + 0.10
        z_lo = rim + drop + RELEASE_ABOVE_RIM
        pal = inward + np.array([0, 0, -0.3])
        q_hi = solve(arm, look_down(app, pal, (*xy, z_hi)), q_from, rng)
        if q_hi is None:
            continue
        q_lo = solve(arm, look_down(app, pal, (*xy, z_lo)), q_hi, rng)
        q_lo = q_hi if q_lo is None else q_lo
        return [Step("above_tray", q_hi), Step("release", q_lo, "open"), Step("retreat", q_hi)]
    return None


def slot_offsets(n):
    return [0.0, SLOT_DY, -SLOT_DY][:max(n, 1)]
