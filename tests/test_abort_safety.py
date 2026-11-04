"""A failed retreat must not release a possibly held object in an unknown position."""
import sys
import types
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "sorter"))
sys.modules["rclpy"] = types.SimpleNamespace()
sys.modules["sorter.robot"] = types.SimpleNamespace(Robot=object, HAND_OPEN=[1.0] * 6)
from sorter import grasp, node  # noqa: E402


class AbortSafety(unittest.TestCase):
    def test_failed_return_keeps_hand_closed_and_stops(self):
        commands = []
        sorter = node.Sorter.__new__(node.Sorter)
        sorter.r = types.SimpleNamespace(set_hand=lambda *args: commands.append(args), sleep=lambda _: None)
        sorter.go = lambda *_: False
        sorter.log = lambda _: None
        sorter.faulty = set()
        sorter.halted = False
        reached = [grasp.Step("grasp", None, "close"), grasp.Step("lift", None)]

        self.assertFalse(sorter.abort("left", object(), reached, True))
        self.assertTrue(sorter.halted)
        self.assertIn("left", sorter.faulty)
        self.assertEqual(commands, [])


if __name__ == "__main__":
    unittest.main()
