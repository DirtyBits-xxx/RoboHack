"""Forward and inverse kinematics of one arm (waist yaw included), in the `pelvis` frame.

Joint order of `Arm.names`: body_yaw, then the seven arm joints. The tool frame `H` is the hand frame:
origin at the finger bases, +z along the fingers, +y out of the palm, +x = y cross z.
"""
import numpy as np

from .chain_data import CHAINS


def rpy_matrix(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def axis_matrix(axis, angle):
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * (k @ k)


def rot_error(r_target, r_now):
    """Rotation vector that turns r_now into r_target."""
    d = r_target @ r_now.T
    c = np.clip((np.trace(d) - 1) / 2, -1, 1)
    ang = np.arccos(c)
    if ang < 1e-9:
        return np.zeros(3)
    v = np.array([d[2, 1] - d[1, 2], d[0, 2] - d[2, 0], d[1, 0] - d[0, 1]])
    if np.pi - ang < 1e-4:
        return ang * v / (np.linalg.norm(v) + 1e-12)
    return ang / (2 * np.sin(ang)) * v


def pose(R, p):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, p
    return T


# Tool frame H in the URDF tcp frame (read off the finger links at q=0): fingers point along -z_tcp, the palm looks
# along +y_tcp on the right hand and along -y_tcp on the (mirrored) left hand. Verify in the simulator with
# `ros2 run tf2_ros tf2_echo pelvis right_tcp_link`.
HAND_IN_TCP = {"right": pose(np.diag([-1.0, 1.0, -1.0]), [0.0, 0.0, -0.14]),
               "left": pose(np.diag([1.0, -1.0, -1.0]), [0.0, 0.0, -0.14])}


FINGER_REACH = 0.08   # finger bases to fingertips along the hand z axis, m


class Arm:
    def __init__(self, side):
        self.side = side
        self.joints = CHAINS[side]
        self.names = [j["name"] for j in self.joints if j["type"] == "revolute"]
        self.lo = np.array([j["limit"][0] for j in self.joints if j["type"] == "revolute"])
        self.hi = np.array([j["limit"][1] for j in self.joints if j["type"] == "revolute"])
        self.tool = HAND_IN_TCP[side]
        self._static = [pose(rpy_matrix(*j["rpy"]), j["xyz"]) for j in self.joints]
        self._axis = [np.asarray(j["axis"], float) / (np.linalg.norm(j["axis"]) or 1.0) for j in self.joints]
        self._K = [np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]]) for a in self._axis]
        self._K2 = [K @ K for K in self._K]

    def frames(self, q):
        """Hand pose, joint axes and origins (pelvis frame) and the origin of every chain frame, in one pass."""
        T, k = np.eye(4), 0
        axes, origins, pts = [], [], [T[:3, 3].copy()]
        I3 = np.eye(3)
        for j, S, a, K, K2 in zip(self.joints, self._static, self._axis, self._K, self._K2):
            T = T @ S
            if j["type"] == "revolute":
                axes.append(T[:3, :3] @ a)
                origins.append(T[:3, 3].copy())
                c, s_ = np.cos(q[k]), np.sin(q[k])
                T[:3, :3] = T[:3, :3] @ (I3 + s_ * K + (1 - c) * K2)
                k += 1
            pts.append(T[:3, 3].copy())
        return T, axes, origins, pts

    def fk_tcp(self, q):
        return self.frames(q)[0]

    def fk(self, q):
        """Pose of the hand frame H in pelvis."""
        return self.fk_tcp(q) @ self.tool

    def skeleton(self, q):
        """Pelvis-frame points for collision capsules: shoulder, elbow, wrist, tcp, hand origin H, fingertips, and
        the hand pose."""
        T, _, _, pts = self.frames(q)
        TH = T @ self.tool
        tip = TH[:3, 3] + TH[:3, 2] * FINGER_REACH
        return {"shoulder": pts[3], "elbow": pts[5], "wrist": pts[7], "tcp": pts[9], "H": TH[:3, 3], "tip": tip}, TH

    def jacobian(self, q):
        T, axes, origins, _ = self.frames(q)
        TH = T @ self.tool
        A = np.array(axes)
        r = TH[:3, 3] - np.array(origins)
        J = np.empty((6, len(q)))
        J[0] = A[:, 1] * r[:, 2] - A[:, 2] * r[:, 1]
        J[1] = A[:, 2] * r[:, 0] - A[:, 0] * r[:, 2]
        J[2] = A[:, 0] * r[:, 1] - A[:, 1] * r[:, 0]
        J[3:] = A.T
        return J, TH

    def ik(self, target, q0, lock=None, w_rot=0.5, iters=80, damping=0.05, tol_pos=2e-3, tol_rot=0.05):
        """Damped least squares. `lock` maps a joint name to a fixed value (e.g. the waist). Returns (q, ok, pos_err, rot_err)."""
        lock = lock or {}
        q = np.clip(np.array(q0, float), self.lo, self.hi)
        free = [i for i, n in enumerate(self.names) if n not in lock]
        for n, v in lock.items():
            q[self.names.index(n)] = v
        w = np.array([1, 1, 1, w_rot, w_rot, w_rot])
        for _ in range(iters):
            J, T = self.jacobian(q)
            e = np.concatenate([target[:3, 3] - T[:3, 3], rot_error(target[:3, :3], T[:3, :3])])
            pe, re = np.linalg.norm(e[:3]), np.linalg.norm(e[3:])
            if pe < tol_pos and re < tol_rot:
                return q, True, pe, re
            Jf = (J * w[:, None])[:, free]
            dq = Jf.T @ np.linalg.solve(Jf @ Jf.T + damping ** 2 * np.eye(6), w * e)
            q[free] = np.clip(q[free] + np.clip(dq, -0.3, 0.3), self.lo[free], self.hi[free])
        J, T = self.jacobian(q)
        return q, False, np.linalg.norm(target[:3, 3] - T[:3, 3]), np.linalg.norm(rot_error(target[:3, :3], T[:3, :3]))

    def ik_multi(self, target, q_seed, lock=None, tries=12, seed=0, **kw):
        """Seed from q_seed first, then random restarts inside the limits; best result wins."""
        rng = np.random.default_rng(seed)
        best = None
        for k in range(tries):
            q0 = q_seed if k == 0 else rng.uniform(self.lo, self.hi)
            res = self.ik(target, q0, lock, **kw)
            if res[1]:
                return res
            if best is None or res[2] + res[3] < best[2] + best[3]:
                best = res
        return best


def look_down(approach, palm, position):
    """Hand pose with fingers pointing along `approach` and the palm looking along `palm` (world vectors)."""
    z = np.asarray(approach, float)
    z = z / np.linalg.norm(z)
    y = np.asarray(palm, float)
    y = y - z * (y @ z)
    y = y / np.linalg.norm(y)
    return pose(np.column_stack([np.cross(y, z), y, z]), position)


def fk_chain(joints, q_by_name):
    """Pose of a chain's last frame in pelvis for the measured joints `q_by_name` (fixed joints need no value)."""
    T = np.eye(4)
    for j in joints:
        T = T @ pose(rpy_matrix(*j["rpy"]), j["xyz"])
        if j["type"] == "revolute":
            T = T @ pose(axis_matrix(j["axis"], q_by_name.get(j["name"], 0.0)), np.zeros(3))
    return T
