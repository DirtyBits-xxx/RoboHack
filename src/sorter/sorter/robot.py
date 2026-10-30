"""ROS 2 side: subscriptions, joint and hand commands, waiting in simulation time. The planner calls these from the
main thread while an executor spins the node in a background thread."""
import json
import threading
import time

import numpy as np
import rclpy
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
MAX_SPEED = 0.8   # rad/s, the limit of every arm, head and waist motor
HAND_OPEN = [1.0] * 6


def group(joint):
    return "head" if joint.startswith("head") else "waist" if joint.startswith("body") else "arm"


class Robot(Node):
    def __init__(self):
        super().__init__("sorter")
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
        self._lock = threading.Lock()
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
        self.rgb = np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.width, 3)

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
        t0 = self.now()
        while self.now() - t0 < seconds and rclpy.ok():
            time.sleep(0.005)

    def wait_for(self, cond, timeout, what):
        t0 = self.now()
        while not cond():
            if self.now() - t0 > timeout:
                raise TimeoutError(f"waiting for {what}")
            time.sleep(0.02)

    # --- camera --------------------------------------------------------------------------------------------------
    def depth_frames(self, n):
        """n depth frames with different stamps."""
        out, last = [], None
        t0 = self.now()
        while len(out) < n and self.now() - t0 < 20:
            d = self.depth
            if d is not None and d[0] != last:
                out.append(d[1].copy())
                last = d[0]
            time.sleep(0.02)
        return out

    def camera_pose(self):
        return fk_chain(CHAINS["head_cam"], self.joints)

    # --- motion --------------------------------------------------------------------------------------------------
    def _publish(self, targets, speeds):
        by_group = {}
        for name, pos in targets.items():
            by_group.setdefault(group(name), []).append(
                SetMotorPosition(name=MOTOR_ID[name], pos=float(pos), spd=float(speeds[name]), cur=1.0))
        for g, cmds in by_group.items():
            self.pub[g].publish(CmdSetMotorPosition(cmds=cmds))

    def move(self, targets, tol=0.03, timeout=None):
        """Drive joints (name -> rad) to their targets together, closing the loop on /joint_states. The arms sag
        under their weight, so the command is the target plus an integrated error."""
        cur = {n: self.joints[n] for n in targets}
        dist = {n: abs(targets[n] - cur[n]) for n in targets}
        T = max(max(dist.values()) / MAX_SPEED, 0.3)
        speeds = {n: max(dist[n] / T, 0.05) for n in targets}
        timeout = timeout or T * 2 + 4
        corr = {n: 0.0 for n in targets}
        t0, last = self.now(), 0.0
        while rclpy.ok():
            err = {n: targets[n] - self.joints[n] for n in targets}
            if max(abs(e) for e in err.values()) < tol:
                return True
            if self.now() - t0 > timeout:
                self.get_logger().warn(f"move timeout, worst error {max(abs(e) for e in err.values()):.3f} rad")
                return False
            if self.now() - last > 0.1:
                if self.now() - t0 > T:   # past the nominal travel time: start integrating the sag
                    for n in targets:
                        corr[n] = float(np.clip(corr[n] + 0.3 * err[n], -0.15, 0.15))
                self._publish({n: targets[n] + corr[n] for n in targets}, speeds)
                last = self.now()
            time.sleep(0.01)
        return False

    def set_hand(self, side, values):
        m = JointState()
        m.name = [str(i) for i in range(1, 7)]
        m.position = [float(v) for v in values]
        self.pub_hand[side].publish(m)

    def finish(self):
        self.pub_done.publish(Empty())
