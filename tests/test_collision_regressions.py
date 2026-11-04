"""Regression checks for clearance of neighbouring and carried objects."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "sorter"))
from sorter import collision as col  # noqa: E402


class FixedArm:
    def __init__(self, skeleton, hand_pose=None):
        self._skeleton = skeleton
        self._hand_pose = np.eye(4) if hand_pose is None else hand_pose

    def skeleton(self, q):
        return self._skeleton, self._hand_pose


class CollisionRegressions(unittest.TestCase):
    def test_fingers_cannot_pass_through_a_neighbour(self):
        base = np.array([0.0, 0.0, 0.1])
        skeleton = {key: base for key in ("shoulder", "elbow", "wrist", "tcp", "H")}
        skeleton["tip"] = np.array([0.0, 0.0, 0.2])
        scene = col.Scene(-1.0, [col.Cylinder(np.array([0.0, 0.0]), 0.01, 0.17, 0.22)])
        self.assertFalse(col.config_clear(FixedArm(skeleton), np.zeros(1), scene))

    def test_horizontal_held_cylinder_cannot_intersect_table(self):
        base = np.array([-1.0, 0.0, 0.2])
        skeleton = {key: base for key in ("shoulder", "elbow", "wrist", "tcp", "H", "tip")}
        hand_pose = np.eye(4)
        hand_pose[:3, 3] = [0.4, 0.0, 0.05]
        held = col.Held(np.zeros(3), np.array([1.0, 0.0, 0.0]), 0.08, 0.1)
        self.assertFalse(col.config_clear(FixedArm(skeleton, hand_pose), np.zeros(1), col.Scene(0.0), held))


if __name__ == "__main__":
    unittest.main()
