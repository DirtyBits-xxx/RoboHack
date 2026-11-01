"""Table-top perception from the head RGB-D camera: depth to a point cloud in `pelvis`, clouds of several head poses
fused into one, object clusters on the table, the trays (colour-refined position and an occupancy grid for choosing
where to put the next object), and the assignment of clusters to the object names of /sim/task.

Plain numpy/scipy, no ROS, so it runs on synthetic frames (tests/test_perception.py).
"""
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

from .objects_db import OBJECTS

TABLE_Z = -0.18           # table top in pelvis, simulator default (pelvis 0.88 m, table 0.70 m); refined from the cloud
REGION_X = (0.15, 0.75)   # where objects and trays can be, pelvis frame
REGION_Y = (-0.80, 0.80)
CELL = 0.006              # top-down occupancy grid of the object search, m
MIN_HEIGHT = 0.02
MAX_HEIGHT = 0.30
# Tray centres in pelvis (x, y) and size (x, y): simulator scene.yaml defaults; the centres are refined by colour.
TRAYS = {"tray_left": (0.34, 0.69), "tray_right": (0.34, -0.69), "tray_center": (0.53, 0.0)}
TRAY_SIZE = (0.22, 0.32)
TRAY_HEIGHT = 0.07
TRAY_FLOOR = 0.008        # tray bottom thickness
TRAY_COLOR = {"tray_left": "red", "tray_right": "blue", "tray_center": "green"}


@dataclass
class Cluster:
    center: np.ndarray            # x, y of the footprint centre in pelvis
    height: float                 # above the table
    extents: tuple                # footprint sides (long, short), m
    yaw: float                    # direction of the long side in pelvis
    n_points: int
    hue_hist: np.ndarray = None
    points: np.ndarray = field(default=None, repr=False)   # up to 400 cloud points, for cropping the image
    name: str = None
    category: str = None
    cat_margin: float = 0.0       # cost gap to the best name of another category; small = unsure about the category


# --- cloud -----------------------------------------------------------------------------------------------------------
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


def flatten(pts, valid, rgb):
    """Image-shaped cloud to (N, 3) points and (N, 3) colours; fused views are concatenations of these."""
    return pts[valid], rgb[valid]


def project(P, T_pelvis_cam, K):
    """Pixels (u, v) and depth of pelvis-frame points seen from a camera pose."""
    Tinv = np.linalg.inv(T_pelvis_cam)
    pc = P @ Tinv[:3, :3].T + Tinv[:3, 3]
    z = np.maximum(pc[:, 2], 1e-6)
    return np.stack([K[0] * pc[:, 0] / z + K[2], K[1] * pc[:, 1] / z + K[3]], 1), pc[:, 2]


def _in_region(p):
    return ((p[:, 0] > REGION_X[0]) & (p[:, 0] < REGION_X[1]) & (p[:, 1] > REGION_Y[0]) & (p[:, 1] < REGION_Y[1]))


def estimate_table_z(P, prior=TABLE_Z):
    z = P[_in_region(P), 2]
    z = z[np.abs(z - prior) < 0.05]
    return float(np.median(z)) if z.size > 2000 else prior


# --- objects ---------------------------------------------------------------------------------------------------------
def segment_points(P, C, table_z, trays=None):
    """Objects standing on the table as clusters of the points above the table plane."""
    trays = trays or TRAYS
    sel = _in_region(P) & (P[:, 2] > table_z + 0.012) & (P[:, 2] < table_z + MAX_HEIGHT)
    for cx, cy in trays.values():      # the walls and whatever lies in a tray are not objects on the table
        sel &= ~((np.abs(P[:, 0] - cx) < TRAY_SIZE[0] / 2 + 0.01) & (np.abs(P[:, 1] - cy) < TRAY_SIZE[1] / 2 + 0.01))
    if sel.sum() < 30:
        return []
    p, col = P[sel], C[sel]
    gx = ((p[:, 0] - REGION_X[0]) / CELL).astype(int)
    gy = ((p[:, 1] - REGION_Y[0]) / CELL).astype(int)
    occ = np.zeros((int((REGION_X[1] - REGION_X[0]) / CELL) + 1, int((REGION_Y[1] - REGION_Y[0]) / CELL) + 1), bool)
    occ[gx, gy] = True
    occ = ndimage.binary_closing(occ, iterations=2)
    lab, n = ndimage.label(occ, structure=np.ones((3, 3)))
    point_lab = lab[gx, gy]
    hue, sat, _ = rgb_to_hsv(col[None])
    hue, sat = hue[0], sat[0]
    rng = np.random.default_rng(0)
    out = []
    for k in range(1, n + 1):
        m = point_lab == k
        if m.sum() < 40:
            continue
        q = p[m]
        xy = q[:, :2]
        mu = xy.mean(0)
        _, _, vt = np.linalg.svd(xy - mu, full_matrices=False)
        ax = vt[0]
        along, across = (xy - mu) @ ax, (xy - mu) @ vt[1]
        lo_a, hi_a = np.percentile(along, [2, 98])
        lo_b, hi_b = np.percentile(across, [2, 98])
        center = mu + ax * (lo_a + hi_a) / 2 + vt[1] * (lo_b + hi_b) / 2
        height = float(np.percentile(q[:, 2], 98) - table_z)
        if height < MIN_HEIGHT:
            continue
        hist = np.bincount((hue[m] * 12).astype(int) % 12, weights=sat[m], minlength=12)
        keep = rng.choice(len(q), min(400, len(q)), replace=False)
        out.append(Cluster(center=center, height=height, extents=(float(hi_a - lo_a), float(hi_b - lo_b)),
                           yaw=float(np.arctan2(ax[1], ax[0])), n_points=int(m.sum()),
                           hue_hist=hist / max(hist.sum(), 1e-6), points=q[keep]))
    return out


def segment(pts, valid, rgb, table_z, trays=None):
    """Single image-shaped view; see segment_points."""
    P, C = flatten(pts, valid, rgb)
    return segment_points(P, C, table_z, trays)


def _cost(c, name):
    """Mismatch between a cluster and a catalogue object, in 3 cm units. The camera sees only the near faces, so
    the footprint counts less than the height."""
    x, y, h = (v / 100.0 for v in OBJECTS[name]["dims_cm"])
    a, b = max(x, y), min(x, y)
    return (abs(c.height - h) + 0.5 * abs(c.extents[0] - a) + 0.5 * abs(c.extents[1] - b)) / 0.03


def assign(clusters, categories, semantic=None, semantic_weight=2.0):
    """Match clusters to the names of `categories` ({name: category} from /sim/task); a name takes at most one
    cluster. `semantic` is an optional (n_clusters, n_names) matrix of probabilities from a vision-language model that
    lowers the cost of likely pairs. Fills name, category and cat_margin."""
    names = [n for n in categories if n in OBJECTS]
    if not clusters or not names:
        return clusters
    cost = np.array([[_cost(c, n) for n in names] for c in clusters])
    if semantic is not None and semantic.shape == cost.shape:
        cost = cost - semantic_weight * semantic
    rows, cols = linear_sum_assignment(cost)
    for i, j in zip(rows, cols):
        c = clusters[i]
        c.name, c.category = names[j], categories[names[j]]
        other = [cost[i, k] for k, n in enumerate(names) if categories[n] != c.category]
        same = [cost[i, k] for k, n in enumerate(names) if categories[n] == c.category]
        c.cat_margin = float((min(other) if other else 9.9) - min(same))
    return clusters


# --- trays -----------------------------------------------------------------------------------------------------------
_HUE = {"red": lambda h, s: ((h < 0.04) | (h > 0.96)) & (s > 0.5),
        "blue": lambda h, s: (h > 0.55) & (h < 0.72) & (s > 0.5),
        "green": lambda h, s: (h > 0.25) & (h < 0.45) & (s > 0.4)}


def refine_trays(P, C, table_z, prior=None, max_shift=0.08):
    """Tray centres from the coloured walls and floor. A tray whose colour is seen too little, or whose extent is
    not the known size, keeps the prior on that axis."""
    prior = dict(prior or TRAYS)
    hue, sat, val = rgb_to_hsv(C[None])
    hue, sat, val = hue[0], sat[0], val[0]
    low = (P[:, 2] > table_z - 0.01) & (P[:, 2] < table_z + TRAY_HEIGHT + 0.02)
    out = dict(prior)
    for name, (cx, cy) in prior.items():
        near = low & (np.abs(P[:, 0] - cx) < 0.25) & (np.abs(P[:, 1] - cy) < 0.28)
        m = near & _HUE[TRAY_COLOR[name]](hue, sat) & (val > 0.2)
        if m.sum() < 150:
            continue
        new = [cx, cy]
        for ax in (0, 1):
            lo, hi = np.percentile(P[m, ax], [3, 97])
            if abs((hi - lo) - TRAY_SIZE[ax]) < 0.05 and abs((lo + hi) / 2 - prior[name][ax]) < max_shift:
                new[ax] = float((lo + hi) / 2)
        out[name] = tuple(new)
    return out


class TrayMap:
    """Occupancy grid of the inside of one tray: what the camera sees there plus what we put there ourselves.
    `slots` returns the free spots with the most room around them, so objects are not dropped on each other or onto
    the walls."""
    CELL = 0.01

    def __init__(self, center, size=TRAY_SIZE):
        self.center, self.size = np.asarray(center, float), size
        self.shape = (int(round(size[0] / self.CELL)), int(round(size[1] / self.CELL)))
        self.seen = np.zeros(self.shape, bool)
        self.placed = np.zeros(self.shape, bool)

    def _cells(self, xy):
        return ((np.asarray(xy) - self.center + np.asarray(self.size) / 2) / self.CELL).astype(int)

    def observe(self, P, table_z, wall=0.02):
        inside = ((np.abs(P[:, 0] - self.center[0]) < self.size[0] / 2 - wall) &
                  (np.abs(P[:, 1] - self.center[1]) < self.size[1] / 2 - wall))
        q = P[inside & (P[:, 2] > table_z + TRAY_FLOOR + 0.02)]
        grid = np.zeros(self.shape, bool)
        if len(q):
            ij = self._cells(q[:, :2])
            ok = (ij[:, 0] >= 0) & (ij[:, 0] < self.shape[0]) & (ij[:, 1] >= 0) & (ij[:, 1] < self.shape[1])
            grid[ij[ok, 0], ij[ok, 1]] = True
        self.seen = ndimage.binary_dilation(grid, iterations=1)

    def mark_placed(self, xy, extents):
        r = int(np.ceil(0.5 * max(extents) / self.CELL))
        i, j = self._cells(xy)
        self.placed[max(i - r, 0):i + r + 1, max(j - r, 0):j + r + 1] = True

    def slots(self, extents, k=4, margin=0.015):
        """[(x, y, room)] best first; room = distance in m to the nearest wall or occupied cell."""
        occ = np.pad(self.seen | self.placed, 1, constant_values=True)
        dist = ndimage.distance_transform_edt(~occ)[1:-1, 1:-1] * self.CELL
        need = 0.5 * max(extents) + margin
        work = np.where(dist >= need, dist, -1.0)
        out = []
        for _ in range(k):
            i, j = np.unravel_index(np.argmax(work), work.shape)
            if work[i, j] < 0:
                break
            x = self.center[0] - self.size[0] / 2 + (i + 0.5) * self.CELL
            y = self.center[1] - self.size[1] / 2 + (j + 0.5) * self.CELL
            out.append((float(x), float(y), float(dist[i, j])))
            r = int(np.ceil(need / self.CELL))
            work[max(i - r, 0):i + r + 1, max(j - r, 0):j + r + 1] = -1.0
        return out
