"""Dev tool: can each arm put the hand at the table points and above the three trays, and with which approach?

Pelvis frame, z up. Table top and tray rim are the simulator's defaults (pelvis 0.88 m, table 0.70 m, tray 0.07 m).
Usage: python3 -I tools/reach.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "sorter"))
from sorter.kinematics import Arm, look_down  # noqa: E402

TABLE_Z = -0.18
RIM_Z = TABLE_Z + 0.07
TRAYS = {"tray_left": (0.34, 0.69), "tray_right": (0.34, -0.69), "tray_center": (0.53, 0.0)}


def approaches(side):
    inward = np.array([0.0, 1.0 if side == "right" else -1.0, 0.0])
    return {"fingers_down": ((0, 0, -1), inward),
            "claw_forward": ((1, 0, 0), (0, 0, -1)),
            "angled_45": ((0.7, 0, -0.7), inward + np.array([0, 0, -0.3]))}


def best(arm, target, lock):
    res = arm.ik_multi(target, np.zeros(len(arm.names)), lock=lock, tries=6)
    return res


def main():
    arms = {s: Arm(s) for s in ("left", "right")}
    for waist_label, free_waist in (("waist locked at 0", False), ("waist free", True)):
        print(f"\n=== {waist_label}")
        for side, arm in arms.items():
            lock = None if free_waist else {"body_yaw_joint": 0.0}
            print(f"-- {side} arm: hand frame above the trays (hand origin {0.12:.2f} m over the rim)")
            for tname, (x, y) in TRAYS.items():
                row = []
                for aname, (app, palm) in approaches(side).items():
                    q, ok, pe, re = best(arm, look_down(app, palm, (x, y, RIM_Z + 0.12)), lock)
                    row.append(f"{aname}:{'ok ' if ok else 'NO '}(waist {np.degrees(q[0]):+4.0f})")
                print(f"   {tname:12s} " + "  ".join(row))
            print(f"-- {side} arm: table grid, hand origin {0.05:.2f} m over the table (ok count / total; the full run takes a couple of minutes)")
            for aname, (app, palm) in approaches(side).items():
                oks, tot, miss = 0, 0, []
                for x in (0.26, 0.50):
                    for y in np.linspace(-0.52, 0.52, 7):
                        _, ok, _, _ = best(arm, look_down(app, palm, (x, y, TABLE_Z + 0.05)), lock)
                        oks += ok
                        tot += 1
                        if not ok:
                            miss.append((x, round(float(y), 2)))
                print(f"   {aname:13s} {oks}/{tot}  unreachable y at x=0.26..0.50: {sorted({m[1] for m in miss})}")


if __name__ == "__main__":
    main()
