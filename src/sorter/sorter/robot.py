"""ROS 2 side: subscriptions, joint and hand commands, waiting in simulation time. The planner calls these from the
main thread while an executor spins the node in a background thread.

Motion is closed-loop on /joint_states: the simulator ramps its target towards the command at the commanded speed and
holds it with a PD controller, so a loaded arm stops short (the shoulder by up to 15 %). `move` therefore adds an
integrated error to the command, and gives up early when a joint stops making progress (an arm pressed against
something), instead of waiting out a timeout.
"""
import json
import threading
import time
from dataclasses import dataclass

import numpy as np
import rclpy
import tf2_ros
from bodyctrl_msgs.msg import CmdSetMotorPosition, SetMotorPosition
from geometry_msgs.msg import WrenchStamped
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, Image, JointState
from std_msgs.msg import Empty, String

from .chain_data import CHAINS
from .kinematics import fk_chain

MOTOR_ID = {"head_roll_joint": 1, "head_pitch_joint": 2, "head_yaw_joint": 3, "body_yaw_joint": 31,
            **{f"{j}_{s}_joint": base + i for s, base in (("l", 11), ("r", 21))
               for i, j in enumerate(["shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow_pitch", "elbow_yaw",
                                      "wrist_pitch", "wrist_roll"])}}
TOPIC = {"head": "/head/cmd_pos", "waist": "/waist/cmd_pos", "arm": "/arm/cmd_pos"}
MAX_SPEED = 0.8       # rad/s, the limit of every arm, head and waist motor
HAND_OPEN = [1.0] * 6
TOL = 0.04            # rad, a joint counts as arrived within this
CMD_PERIOD = 0.1      # s of simulation time between commands
WALL_LIMIT = 40.0     # s of real time for one motion, whatever the simulation clock does


def group(joint):
    return "head" if joint.startswith("head") else "waist" if joint.startswith("body") else "arm"


@dataclass
class MoveResult:
    ok: bool
    reason: str = ""
    worst_joint: str = ""
    worst_err: float = 0.0

    def __bool__(self):
        return self.ok


class Robot(Node):
    def __init__(self):
        super().__init__("sorter")
        self.declare_parameter("grasp_mode", "side")      # which grasp is tried first: side | top
        self.declare_parameter("semantic", False)         # SigLIP 2 classification of crops, see semantic.py
        self.joints, self.depth, self.rgb, self.info = {}, None, None, None
        self.task, self.names = None, None
        self.hand = {"left": ([1.0] * 6, [0.0] * 6), "right": ([1.0] * 6, [0.0] * 6)}
        self.wrench = {"left": np.zeros(6), "right": np.zeros(6)}
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(JointState, "/joint_states", self._on_joints, 10)
        self.create_subscription(Image, "/cam_head/depth/image_raw", self._on_depth, 2)
        self.create_subscription(Image, "/cam_head/color/image_raw", self._on_rgb, 2)
        self.create_subscription(CameraInfo, "/cam_head/depth/camera_info", self._on_info, 2)
        self.create_subscription(String, "/sim/task", self._on_task, latched)
        self.create_subscription(String, "/sim/objects/names", self._on_names, latched)
        for s in ("left", "right"):
            self.create_subscription(JointState, f"/inspire_hand/state/{s}_hand", lambda m, s=s: self._on_hand(m, s), 10)
            self.create_subscription(WrenchStamped, f"/arm_6dof_{s}", lambda m, s=s: self._on_wrench(m, s), 10)
        self.pub = {g: self.create_publisher(CmdSetMotorPosition, t, 10) for g, t in TOPIC.items()}
        self.pub_hand = {s: self.create_publisher(JointState, f"/inspire_hand/ctrl/{s}_hand", 10) for s in ("left", "right")}
        self.pub_done = self.create_publisher(Empty, "/sim/task/done", 10)
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self._ex = MultiThreadedExecutor(num_threads=3)
        self._ex.add_node(self)
        threading.Thread(target=self._ex.spin, daemon=True).start()

    # --- subscriptions -------------------------------------------------------------------------------------------
    def _on_joints(self, m):
        self.joints = dict(zip(m.name, m.position))

    def _on_depth(self, m):
        a = np.frombuffer(bytes(m.data), np.uint16).reshape(m.height, m.width)
        self.depth = (m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, a)

    def _on_rgb(self, m):
        a = np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.width, 3)
        self.rgb = (m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, a)

    def _on_info(self, m):
        self.info = (m.k[0], m.k[4], m.k[2], m.k[5])

    def _on_task(self, m):
        self.task = json.loads(m.data)

    def _on_names(self, m):
        self.names = json.loads(m.data)

    def _on_hand(self, m, side):
        self.hand[side] = (list(m.position), list(m.effort))

    def _on_wrench(self, m, side):
        f, t = m.wrench.force, m.wrench.torque
        self.wrench[side] = np.array([f.x, f.y, f.z, t.x, t.y, t.z])

    # --- time ----------------------------------------------------------------------------------------------------
    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def sleep(self, seconds):
        """Wait in simulation time, but never longer than 6x that in real time (a stopped /clock must not hang us)."""
        t0, w0 = self.now(), time.monotonic()
        while self.now() - t0 < seconds and time.monotonic() - w0 < 6 * seconds + 1 and rclpy.ok():
            time.sleep(0.005)

    def wait_for(self, cond, timeout, what):
        """Wait for `cond`, `timeout` seconds of real time."""
        w0 = time.monotonic()
        while not cond():
            if time.monotonic() - w0 > timeout:
                raise TimeoutError(f"waiting for {what}")
            time.sleep(0.02)

    # --- camera --------------------------------------------------------------------------------------------------
    def frames(self, n):
        """n distinct depth frames paired with a recent colour frame (at most 50 ms apart)."""
        out, last, w0 = [], None, time.monotonic()
        while len(out) < n and time.monotonic() - w0 < 15:
            d, c = self.depth, self.rgb
            if d is not None and c is not None and d[0] != last and abs(d[0] - c[0]) <= 0.05:
                out.append((d[1].copy(), c[1].copy()))
                last = d[0]
            time.sleep(0.02)
        return out

    def camera_pose(self):
        """Optical frame of the head camera in pelvis: /tf first (what the simulator really has), forward kinematics
        of the URDF chain if /tf is not there. A disagreement is logged once: it would move every object."""
        fk = fk_chain(CHAINS["head_cam"], self.joints)
        try:
            t = self.tf_buffer.lookup_transform("pelvis", "camera_head_link", rclpy.time.Time())
        except Exception:
            return fk
        q, p = t.transform.rotation, t.transform.translation
        x, y, z, w = q.x, q.y, q.z, q.w
        T = np.eye(4)
        T[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
        T[:3, 3] = [p.x, p.y, p.z]
        if not getattr(self, "_tf_checked", False):
            self._tf_checked = True
            off = np.linalg.norm(T[:3, 3] - fk[:3, 3])
            self.get_logger().info(f"camera pose from /tf; the URDF chain differs by {off * 100:.1f} cm")
        return T

    # --- motion --------------------------------------------------------------------------------------------------
    def _publish(self, targets, speeds):
        by_group = {}
        for name, pos in targets.items():
            by_group.setdefault(group(name), []).append(
                SetMotorPosition(name=MOTOR_ID[name], pos=float(pos), spd=float(speeds[name]), cur=1.0))
        for g, cmds in by_group.items():
            self.pub[g].publish(CmdSetMotorPosition(cmds=cmds))

    def move(self, targets, tol=TOL):
        """Drive joints (name -> rad) to their targets together. Returns a MoveResult; it fails early when a joint
        far from its target has stopped improving (blocked), or when the time is up."""
        cur = {n: self.joints[n] for n in targets}
        dist = {n: abs(targets[n] - cur[n]) for n in targets}
        T = max(max(dist.values()) / MAX_SPEED, 0.4)
        sync = {n: max(dist[n] / T, 0.05) for n in targets}     # all joints arrive together
        fast = {n: MAX_SPEED for n in targets}
        corr = {n: 0.0 for n in targets}
        t0, w0, last, hist = self.now(), time.monotonic(), -1.0, []
        timeout = T * 1.6 + 2.0
        while rclpy.ok():
            err = {n: targets[n] - self.joints[n] for n in targets}
            worst = max(err, key=lambda n: abs(err[n]))
            t = self.now() - t0
            if abs(err[worst]) < tol:
                return MoveResult(True)
            if t > timeout or time.monotonic() - w0 > WALL_LIMIT:
                return MoveResult(False, "timeout", worst, err[worst])
            hist.append((t, abs(err[worst])))
            if t > T + 0.8:
                old = [e for tt, e in hist if tt <= t - 1.0]
                if old and abs(err[worst]) > 0.12 and old[-1] - abs(err[worst]) < 0.01:
                    return MoveResult(False, "blocked", worst, err[worst])
            if t - last >= CMD_PERIOD:
                last = t
                if t > T:            # the nominal travel is over: what is left is sag, so integrate it
                    for n in targets:
                        if abs(err[n]) < 0.35:
                            corr[n] = float(np.clip(corr[n] + 0.4 * err[n], -0.6, 0.6))
                self._publish({n: targets[n] + corr[n] for n in targets}, fast if t > T else sync)
            time.sleep(0.01)
        return MoveResult(False, "shutdown")

    def set_hand(self, side, values):
        m = JointState()
        m.name = [str(i) for i in range(1, 7)]
        m.position = [float(v) for v in values]
        self.pub_hand[side].publish(m)

    def finish(self):
        self.pub_done.publish(Empty())
