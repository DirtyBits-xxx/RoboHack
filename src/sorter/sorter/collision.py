"""Collision check of a joint-space path against the table (a slab starting at its front edge), the trays and the other objects, with the carried object
attached to the hand. The arm is a few capsules from the forward kinematics; obstacles are vertical cylinders and boxes
from the scan. Cheap enough to run for every candidate (a path is ~20 forward-kinematics calls).

Contacts that a grasp needs are allowed explicitly: the target object is left out of the obstacles while approaching it,
and the fingertips may come down to `FINGER_FLOOR` above the table.
"""
from dataclasses import dataclass, field

import numpy as np

# (skeleton start, end, radius against objects and trays, radius against the table, table margin)
SEGMENTS = [("shoulder", "elbow", 0.060, 0.060, 0.010),
            ("elbow", "wrist", 0.065, 0.065, 0.010),
            ("wrist", "tcp", 0.050, 0.050, 0.010),
            ("tcp", "H", 0.050, 0.040, 0.005),
            ("H", "tip", 0.035, 0.0, 0.004)]
# How careful the check is. Skipping an object scores 0, a bold attempt can score +10 and a knocked neighbour costs
# nothing unless it lands in the wrong tray, so the planner tries the strict level first and then the bolder ones:
# (scale of all capsule radii, segments checked against objects, object inflation)
LEVELS = [(1.0, ("shoulder", "elbow", "wrist", "tcp"), 0.01), (0.8, ("wrist", "tcp"), 0.005), (0.6, ("tcp",), 0.0)]
LEVEL = 0
SAMPLE = 0.02          # spacing of the points checked along every capsule, m
PATH_STEP = 0.08       # rad, joint-space step between checked configurations


@dataclass
class Cylinder:
    xy: np.ndarray
    radius: float
    z0: float
    z1: float


@dataclass
class Box:
    xy: np.ndarray
    half: tuple
    z1: float


TABLE_X0 = 0.22        # front edge of the table in pelvis, m (simulator scene.yaml front_gap)
TABLE_HALF_WIDTH = 1.2


@dataclass
class Scene:
    table_z: float
    cylinders: list = field(default_factory=list)
    boxes: list = field(default_factory=list)


@dataclass
class Held:
    """The carried object as a cylinder in the hand frame H: centre, axis (unit), radius, length."""
    centre_H: np.ndarray
    axis_H: np.ndarray
    radius: float
    length: float


def scene_from(clusters, table_z, trays, tray_size, tray_height, skip=None):
    """Obstacles: every cluster except `skip` (the object being handled) and the trays as low boxes."""
    cyl = []
    for c in clusters:
        if c.name is not None and c.name == skip:
            continue
        r = 0.5 * max(c.extents) + LEVELS[LEVEL][2]
        cyl.append(Cylinder(np.asarray(c.center, float), r, table_z, table_z + c.height))
    boxes = [Box(np.asarray(xy, float), (tray_size[0] / 2, tray_size[1] / 2), table_z + tray_height) for xy in trays.values()]
    return Scene(table_z, cyl, boxes)


def _samples(a, b):
    n = max(2, int(np.ceil(np.linalg.norm(b - a) / SAMPLE)) + 1)
    t = np.linspace(0.0, 1.0, n)[:, None]
    return a + (b - a) * t


def set_level(k):
    global LEVEL
    LEVEL = k


def _hits(p, r_obj, r_tab, scene, table_margin, objects=True):
    """True if spheres at points p touch the table (radius r_tab), a cylinder or a tray box (radius r_obj)."""
    over_table = (p[:, 0] > TABLE_X0 - r_tab) & (np.abs(p[:, 1]) < TABLE_HALF_WIDTH)
    if np.any(over_table & (p[:, 2] - r_tab < scene.table_z + table_margin)):
        return True
    if objects:
        for c in scene.cylinders:
            d = np.linalg.norm(p[:, :2] - c.xy, axis=1)
            if np.any((d < c.radius + r_obj) & (p[:, 2] > c.z0 - r_obj) & (p[:, 2] < c.z1 + r_obj)):
                return True
    for b in scene.boxes:
        inside = (np.abs(p[:, 0] - b.xy[0]) < b.half[0] + r_obj) & (np.abs(p[:, 1] - b.xy[1]) < b.half[1] + r_obj)
        if np.any(inside & (p[:, 2] - r_obj < b.z1)):
            return True
    return False


def config_clear(arm, q, scene, held=None, finger_floor=0.004):
    sk, TH = arm.skeleton(q)
    scale, vs_objects, _ = LEVELS[LEVEL]
    for a, b, r_obj, r_tab, margin in SEGMENTS:
        pts = _samples(sk[a], sk[b])
        r_obj, r_tab = r_obj * scale, r_tab * scale
        if a == "H":
            # fingers: touching the target object is the point of a grasp; only the table and the trays count
            if _hits(pts, r_obj, r_tab, scene, finger_floor, objects=False):
                return False
        elif _hits(pts, r_obj, r_tab, scene, margin, objects=a in vs_objects):
            return False
    if held is not None:
        c = TH[:3, :3] @ held.centre_H + TH[:3, 3]
        ax = TH[:3, :3] @ held.axis_H
        pts = _samples(c - ax * held.length / 2, c + ax * held.length / 2)
        # the carried object rests on the table at the grasp, so its own bottom may touch it: no table radius, small slack
        if _hits(pts, held.radius, 0.0, scene, -0.004):
            return False
    return True


def path_clear(arm, q0, q1, scene, held=None, finger_floor=0.004):
    """Straight joint-space motion q0 -> q1 (the motors arrive together, so this is the real path)."""
    n = max(1, int(np.ceil(np.max(np.abs(q1 - q0)) / PATH_STEP)))
    for k in range(1, n + 1):
        if not config_clear(arm, q0 + (q1 - q0) * k / n, scene, held, finger_floor):
            return False
    return True


def clearance(arm, q, scene):
    """Smallest gap between the arm capsules and the objects/boxes at q, m; for ranking candidates."""
    sk, _ = arm.skeleton(q)
    best = 1.0
    for a, b, r_obj, _, _ in SEGMENTS:
        pts = _samples(sk[a], sk[b])
        for c in scene.cylinders:
            d = np.linalg.norm(pts[:, :2] - c.xy, axis=1) - c.radius - r_obj
            ok = (pts[:, 2] < c.z1 + r_obj) & (pts[:, 2] > c.z0 - r_obj)
            if np.any(ok):
                best = min(best, float(d[ok].min()))
        best = min(best, float((pts[:, 2] - r_obj - scene.table_z).min()))
    return best
