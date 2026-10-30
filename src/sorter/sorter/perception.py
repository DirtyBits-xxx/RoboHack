"""Table-top perception from the head RGB-D camera: depth to a point cloud in `pelvis`, object clusters on the table,
and the assignment of clusters to the object names published in /sim/objects/names.

Everything here is plain numpy/scipy, no ROS, so it can be tested on synthetic frames (tests/test_perception.py).
"""
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

from .objects_db import OBJECTS

TABLE_Z = -0.18           # table top in pelvis, simulator default (pelvis 0.88 m, table 0.70 m); refined from the cloud
REGION_X = (0.15, 0.75)   # where objects and trays can be, pelvis frame
REGION_Y = (-0.80, 0.80)
CELL = 0.006              # top-down occupancy grid, m
MIN_HEIGHT = 0.02
MAX_HEIGHT = 0.30
# Tray centres in pelvis (x, y) and size (x, y): simulator scene.yaml. Used to ignore tray walls and as a prior.
TRAYS = {"tray_left": (0.34, 0.69), "tray_right": (0.34, -0.69), "tray_center": (0.53, 0.0)}
TRAY_SIZE = (0.22, 0.32)
TRAY_HEIGHT = 0.07


@dataclass
class Cluster:
    center: np.ndarray            # x, y of the footprint centre in pelvis
    height: float                 # above the table
    extents: tuple                # footprint sides (long, short), m
    yaw: float                    # direction of the long side in pelvis
    n_points: int
    hue_hist: np.ndarray = field(default=None)
    name: str = None
    category: str = None
    cat_margin: float = 0.0       # cost gap to the best name of another category; small = unsure about the category


def rgb_to_hsv(rgb):
    x = rgb.astype(np.float32) / 255.0
    mx, mn = x.max(-1), x.min(-1)
    d = mx - mn
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    h = np.zeros_like(mx)
    nz = d > 1e-6
    rc = nz & (mx == r)
    gc = nz & (mx == g) & ~rc
    bc = nz & ~rc & ~gc
    h[rc] = ((g - b)[rc] / d[rc]) % 6
    h[gc] = (b - r)[gc] / d[gc] + 2
    h[bc] = (r - g)[bc] / d[bc] + 4
    s = np.where(mx > 1e-6, d / np.maximum(mx, 1e-6), 0.0)
    return h / 6.0, s, mx


def cloud_in_pelvis(depth_mm, K, T_pelvis_cam):
    """depth_mm HxW (0 = no data), K = (fx, fy, cx, cy), T_pelvis_cam 4x4 of the optical frame. Returns HxWx3, valid."""
    fx, fy, cx, cy = K
    h, w = depth_mm.shape
    z = depth_mm.astype(np.float32) / 1000.0
    u, v = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    pc = np.stack([(u - cx) * z / fx, (v - cy) * z / fy, z], -1)
    pp = pc @ T_pelvis_cam[:3, :3].T + T_pelvis_cam[:3, 3]
    return pp, depth_mm > 0


def median_depth(frames):
    """Per-pixel median over several depth frames, ignoring pixels without data."""
    a = np.stack(frames).astype(np.float32)
    a[a == 0] = np.nan
    with np.errstate(all="ignore"):
        m = np.nanmedian(a, axis=0)
    return np.nan_to_num(m, nan=0.0).astype(np.uint16)


def estimate_table_z(pts, valid, prior=TABLE_Z):
    z = pts[..., 2][valid & _in_region(pts)]
    z = z[np.abs(z - prior) < 0.05]
    return float(np.median(z)) if z.size > 2000 else prior


def _in_region(pts):
    return ((pts[..., 0] > REGION_X[0]) & (pts[..., 0] < REGION_X[1]) &
            (pts[..., 1] > REGION_Y[0]) & (pts[..., 1] < REGION_Y[1]))


def _in_tray(xy, margin=0.01):
    for cx, cy in TRAYS.values():
        if abs(xy[0] - cx) < TRAY_SIZE[0] / 2 + margin and abs(xy[1] - cy) < TRAY_SIZE[1] / 2 + margin:
            return True
    return False


def segment(pts, valid, rgb, table_z):
    """Objects standing on the table as clusters of the cloud above the table plane."""
    above = valid & _in_region(pts) & (pts[..., 2] > table_z + 0.012) & (pts[..., 2] < table_z + MAX_HEIGHT)
    idx = np.argwhere(above)
    if len(idx) < 30:
        return []
    p = pts[above]
    gx = ((p[:, 0] - REGION_X[0]) / CELL).astype(int)
    gy = ((p[:, 1] - REGION_Y[0]) / CELL).astype(int)
    occ = np.zeros((int((REGION_X[1] - REGION_X[0]) / CELL) + 1, int((REGION_Y[1] - REGION_Y[0]) / CELL) + 1), bool)
    occ[gx, gy] = True
    occ = ndimage.binary_closing(occ, iterations=2)
    lab, n = ndimage.label(occ, structure=np.ones((3, 3)))
    point_lab = lab[gx, gy]
    hsv = rgb_to_hsv(rgb[above])
    out = []
    for k in range(1, n + 1):
        sel = point_lab == k
        if sel.sum() < 40:
            continue
        q = p[sel]
        xy = q[:, :2]
        mu = xy.mean(0)
        u, s, vt = np.linalg.svd(xy - mu, full_matrices=False)
        ax = vt[0]
        along, across = (xy - mu) @ ax, (xy - mu) @ vt[1]
        lo_a, hi_a = np.percentile(along, [2, 98])
        lo_b, hi_b = np.percentile(across, [2, 98])
        center = mu + ax * (lo_a + hi_a) / 2 + vt[1] * (lo_b + hi_b) / 2
        height = float(np.percentile(q[:, 2], 98) - table_z)
        if height < MIN_HEIGHT or _in_tray(center):
            continue
        hue, sat = hsv[0][sel], hsv[1][sel]
        hist = np.bincount((hue * 12).astype(int) % 12, weights=sat, minlength=12)
        out.append(Cluster(center=center, height=height, extents=(float(hi_a - lo_a), float(hi_b - lo_b)),
                           yaw=float(np.arctan2(ax[1], ax[0])), n_points=int(sel.sum()),
                           hue_hist=hist / max(hist.sum(), 1e-6)))
    return out


def _cost(c, name):
    """Mismatch between a cluster and a catalogue object, in 3 cm units. The camera sees only the near faces, so
    the footprint counts less than the height."""
    x, y, h = (v / 100.0 for v in OBJECTS[name]["dims_cm"])
    a, b = max(x, y), min(x, y)
    return (abs(c.height - h) + 0.5 * abs(c.extents[0] - a) + 0.5 * abs(c.extents[1] - b)) / 0.03


def assign(clusters, categories):
    """Match clusters to the names of `categories` ({name: category} from /sim/task); a name takes at most one
    cluster. Fills name, category and cat_margin. Sizes come from the catalogue, categories from the task."""
    names = [n for n in categories if n in OBJECTS]
    if not clusters or not names:
        return clusters
    cost = np.array([[_cost(c, n) for n in names] for c in clusters])
    rows, cols = linear_sum_assignment(cost)
    for i, j in zip(rows, cols):
        c = clusters[i]
        c.name, c.category = names[j], categories[names[j]]
        other = [cost[i, k] for k, n in enumerate(names) if categories[n] != c.category]
        same = [cost[i, k] for k, n in enumerate(names) if categories[n] == c.category]
        c.cat_margin = float((min(other) if other else 9.9) - min(same))
    return clusters
