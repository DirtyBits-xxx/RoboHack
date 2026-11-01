"""Synthetic check of the camera geometry and the table perception: ray-cast a table with a few boxes and three coloured
trays seen from the head camera (pitched down 0.4 rad like in the docs), from one and from three head poses, and compare
the recovered footprints and tray centres with the truth. Also the tray slot map.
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
TRAY_TRUE = {"tray_left": (0.355, 0.70), "tray_right": (0.33, -0.68), "tray_center": (0.53, 0.0)}   # a bit off the priors
TRAY_RGB = {"tray_left": (217, 64, 51), "tray_right": (51, 115, 217), "tray_center": (64, 179, 77)}
OBJ_RGB = (130, 130, 130)


def render(T):
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    d_cam = np.stack([(u - K[2]) / K[0], (v - K[3]) / K[1], np.ones_like(u, float)], -1)
    d = d_cam @ T[:3, :3].T
    o = T[:3, 3]
    tz = (P.TABLE_Z - o[2]) / np.where(np.abs(d[..., 2]) < 1e-9, 1e-9, d[..., 2])
    t_best = np.where(tz > 0, tz, np.inf)
    rgb = np.full((H, W, 3), (150, 120, 90), np.uint8)

    def hit_box(lo, hi, color):
        nonlocal t_best
        with np.errstate(all="ignore"):
            t1, t2 = (lo - o) / d, (hi - o) / d
        tn, tf = np.minimum(t1, t2).max(-1), np.maximum(t1, t2).min(-1)
        hit = (tn <= tf) & (tn > 0) & (tn < t_best)
        t_best = np.where(hit, tn, t_best)
        rgb[hit] = color

    for cx, cy, sx, sy, h in BOXES:
        hit_box(np.array([cx - sx / 2, cy - sy / 2, P.TABLE_Z]), np.array([cx + sx / 2, cy + sy / 2, P.TABLE_Z + h]), OBJ_RGB)
    for name, (cx, cy) in TRAY_TRUE.items():          # hollow trays: a floor and four 8 mm walls
        hx, hy, w, top = P.TRAY_SIZE[0] / 2, P.TRAY_SIZE[1] / 2, 0.008, P.TABLE_Z + P.TRAY_HEIGHT
        f = P.TABLE_Z + P.TRAY_FLOOR
        hit_box(np.array([cx - hx, cy - hy, P.TABLE_Z]), np.array([cx + hx, cy + hy, f]), TRAY_RGB[name])
        for lo, hi in (((cx - hx, cy - hy), (cx + hx, cy - hy + w)), ((cx - hx, cy + hy - w), (cx + hx, cy + hy)),
                       ((cx - hx, cy - hy), (cx - hx + w, cy + hy)), ((cx + hx - w, cy - hy), (cx + hx, cy + hy))):
            hit_box(np.array([lo[0], lo[1], P.TABLE_Z]), np.array([hi[0], hi[1], top]), TRAY_RGB[name])
    z = t_best * d_cam[..., 2]
    z = np.where(np.isfinite(z) & (z < 6.0), z, 0)
    return (z * 1000).astype(np.uint16), rgb


def view(head_yaw):
    T = fk_chain(CHAINS["head_cam"], {"head_pitch_joint": 0.4, "head_yaw_joint": head_yaw})
    depth, rgb = render(T)
    pts, valid = P.cloud_in_pelvis(depth, K, T)
    return P.flatten(pts, valid, rgb), T


def check_objects(clusters, label):
    ok = True
    for cx, cy, sx, sy, h in BOXES:
        near = min(clusters, key=lambda c: np.hypot(*(c.center - (cx, cy))), default=None)
        if near is None:
            print(label, "MISSING", (cx, cy))
            ok = False
            continue
        err = np.hypot(*(near.center - (cx, cy)))
        print(f"{label}: truth ({cx:.2f},{cy:.2f}) h={h:.2f} -> ({near.center[0]:.3f},{near.center[1]:.3f}) h={near.height:.3f} err {err*100:.1f} cm")
        ok &= err < 0.03 and abs(near.height - h) < 0.02
    return ok


def main():
    ok = True
    (P1, C1), T = view(0.0)
    print("camera in pelvis:", T[:3, 3].round(3), "looking along", T[:3, 2].round(2))
    tz = P.estimate_table_z(P1)
    trays = P.refine_trays(P1, C1, tz)
    for n, (x, y) in trays.items():
        e = np.hypot(x - TRAY_TRUE[n][0], y - TRAY_TRUE[n][1])
        e0 = np.hypot(P.TRAYS[n][0] - TRAY_TRUE[n][0], P.TRAYS[n][1] - TRAY_TRUE[n][1])
        print(f"{n}: prior error {e0*100:.1f} cm -> refined {e*100:.1f} cm")
        ok &= e < 0.03
    ok &= check_objects(P.segment_points(P1, C1, tz, trays), "one view")
    (P2, C2), _ = view(0.3)
    (P3, C3), _ = view(-0.3)
    fused = P.segment_points(np.concatenate([P1, P2, P3]), np.concatenate([C1, C2, C3]), tz, trays)
    ok &= check_objects(fused, "3 views fused")

    tm = P.TrayMap((0.34, 0.69))
    free = tm.slots((0.08, 0.06), k=3)
    print("empty tray, room of the best slots, m:", [round(s[2], 3) for s in free])
    ok &= len(free) == 3 and free[0][2] > 0.08
    tm.mark_placed(free[0][:2], (0.08, 0.06))
    again = tm.slots((0.08, 0.06), k=1)
    gap = np.hypot(again[0][0] - free[0][0], again[0][1] - free[0][1]) if again else 0
    print(f"after one object the next slot is {gap*100:.1f} cm away")
    ok &= gap > 0.06
    print("RESULT:", "OK" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
