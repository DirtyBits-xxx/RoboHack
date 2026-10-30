"""Synthetic check of the camera geometry and the table segmentation: ray-cast a table with a few boxes seen from the
head camera (pitched down 0.4 rad like in the docs) and compare the recovered footprint centres with the truth.
Run: python3 -I tests/test_perception.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "sorter"))
from sorter.kinematics import fk_chain  # noqa: E402
from sorter.chain_data import CHAINS  # noqa: E402
from sorter import perception as P  # noqa: E402

W, H, HFOV = 640, 360, np.radians(86)
FX = (W / 2) / np.tan(HFOV / 2)
K = (FX, FX, W / 2, H / 2)
# (centre x, centre y, size x, size y, height) in pelvis, resting on the table
BOXES = [(0.35, 0.20, 0.05, 0.09, 0.14), (0.42, -0.26, 0.06, 0.06, 0.10), (0.30, -0.35, 0.12, 0.12, 0.04)]


def render(T):
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    d_cam = np.stack([(u - K[2]) / K[0], (v - K[3]) / K[1], np.ones_like(u, float)], -1)
    d = d_cam @ T[:3, :3].T
    o = T[:3, 3]
    t_best = np.full((H, W), np.inf)
    tz = (P.TABLE_Z - o[2]) / np.where(np.abs(d[..., 2]) < 1e-9, 1e-9, d[..., 2])
    t_best = np.where(tz > 0, tz, np.inf)
    for cx, cy, sx, sy, h in BOXES:
        lo = np.array([cx - sx / 2, cy - sy / 2, P.TABLE_Z])
        hi = np.array([cx + sx / 2, cy + sy / 2, P.TABLE_Z + h])
        with np.errstate(all="ignore"):
            t1, t2 = (lo - o) / d, (hi - o) / d
        tn = np.minimum(t1, t2).max(-1)
        tf = np.maximum(t1, t2).min(-1)
        hit = (tn <= tf) & (tn > 0)
        t_best = np.where(hit & (tn < t_best), tn, t_best)
    z = t_best * d_cam[..., 2]   # optical z = range along the optical axis
    z = np.where(np.isfinite(z) & (z < 6.0), z, 0)
    return (z * 1000).astype(np.uint16)


def main():
    T = fk_chain(CHAINS["head_cam"], {"head_pitch_joint": 0.4})
    print("camera in pelvis:", T[:3, 3].round(3), "looking along", (T[:3, 2]).round(2))
    depth = render(T)
    pts, valid = P.cloud_in_pelvis(depth, K, T)
    rgb = np.full((H, W, 3), 128, np.uint8)
    tz = P.estimate_table_z(pts, valid)
    cl = P.segment(pts, valid, rgb, tz)
    print(f"table z {tz:.3f}, {len(cl)} clusters")
    ok = True
    for cx, cy, sx, sy, h in BOXES:
        near = min(cl, key=lambda c: np.hypot(*(c.center - (cx, cy))), default=None)
        if near is None:
            print("MISSING", (cx, cy)); ok = False; continue
        err = np.hypot(*(near.center - (cx, cy)))
        print(f"truth ({cx:.2f},{cy:.2f}) h={h:.2f} -> found ({near.center[0]:.3f},{near.center[1]:.3f}) h={near.height:.3f} err {err*100:.1f} cm")
        ok &= err < 0.03 and abs(near.height - h) < 0.02
    print("RESULT:", "OK" if ok else "FAIL")
    sys.exit(0 if ok else 1)


main()
