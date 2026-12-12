"""Render one hand-held turn scan with exact ground truth.

Example:
  .venv-sim/bin/python sim/make_scan.py --object nips_box --views 8 --turn 30 \
      --curl 0.6 --wrist_share 0.5 --light room --out sim/out/demo_scan
"""
import os
import sys

os.environ.setdefault("MUJOCO_GL", "cgl" if sys.platform == "darwin" else "egl")
import argparse
import csv
import json
import time

import mujoco
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scene as S  # noqa: E402

GEOM = int(mujoco.mjtObj.mjOBJ_GEOM)
CV_FROM_MJ = np.diag([1.0, -1.0, -1.0])  # MuJoCo camera axes (x right, y up, -z fwd) -> OpenCV


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--object", default="nips_box", choices=sorted(S.OBJECTS))
    p.add_argument("--views", type=int, default=8, help="number of views (4/8/16/32)")
    p.add_argument("--turn", type=float, default=30.0, help="object turn between consecutive views, deg (15/30/60)")
    p.add_argument("--curl", type=float, default=0.6, help="finger curl 0 (open) .. 1 (closed until contact)")
    p.add_argument("--wrist_share", type=float, default=0.0, help="fraction of each turn done by the wrist joint")
    p.add_argument("--light", default="room", choices=["room", "object"])
    p.add_argument("--size", default="518x518", help="WxH, e.g. 518x518 or 640x480")
    p.add_argument("--seed", type=int, default=0, help="seeds gyro bias and noise")
    p.add_argument("--out", required=True)
    # secondary controls
    p.add_argument("--axis", default="vertical", choices=["vertical", "horizontal"], help="turn axis in the image")
    p.add_argument("--grip_depth", type=float, default=0.06, help="object centre along palm (m from wrist)")
    p.add_argument("--grip_shift", type=float, default=0.0, help="object shift along the turn axis in the hand (m)")
    p.add_argument("--grip_spin", type=float, default=0.0, help="object rotation about the palm normal (deg)")
    p.add_argument("--phase", type=float, default=0.0, help="rotate the whole frame-0 grasp about the turn axis (deg)")
    p.add_argument("--cam_dist", type=float, default=0.5, help="camera to object centre (m), 0.4-0.6")
    p.add_argument("--cam_elev", type=float, default=10.0, help="camera elevation above object (deg)")
    p.add_argument("--fovy", type=float, default=50.0, help="vertical field of view (deg)")
    p.add_argument("--turn_rate", type=float, default=60.0, help="mean turn speed (deg/s)")
    p.add_argument("--speed_wobble", type=float, default=0.6, help="0..1 speed dip at each frame")
    p.add_argument("--wobble_cycles", type=int, default=0,
                   help="0: speed dips once per frame interval (frames even in time and rotation); "
                        "N>0: N slow-fast speed cycles over the whole scan (frames even in time, not in rotation)")
    p.add_argument("--hide_hand", action="store_true", help="hand and forearm are posed as usual but not rendered")
    p.add_argument("--gyro_rate", type=float, default=100.0, help="Hz")
    p.add_argument("--gyro_bias_dps", type=float, default=0.5, help="std of per-axis constant bias (deg/s)")
    p.add_argument("--gyro_noise_dps", type=float, default=0.1, help="std of white noise per sample (deg/s)")
    p.add_argument("--hand_look", default="skin", choices=["skin", "robot"])
    # motion replayed from a file (e.g. a real HOT3D track), see Scan.plan_path; replaces --views/--turn motion
    p.add_argument("--path", default=None, help="JSON per-frame motion: object rotation and centre shift and "
                                                "camera pose, all relative to camera 0 (moving camera allowed)")
    p.add_argument("--fps", type=float, default=30.0, help="frame rate with --path")
    p.add_argument("--marker_r", type=float, default=0.004, help="check-marker radius (m)")
    p.add_argument("--backdrop", default=None, help="cube-cross skybox PNG (3x4) shown instead of the room")
    a = p.parse_args(argv)
    a.width, a.height = (int(x) for x in a.size.lower().split("x"))
    assert 0 <= a.wrist_share <= 1 and 0 <= a.curl <= 1 and a.views >= 2
    return a


def angle_deg(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


class Scan:
    def __init__(self, cfg):
        self.cfg = cfg
        S.ensure_room_assets()
        gso = S.OBJECTS[cfg.object][0]
        self.obj_path = os.path.join(S.GSO_DIR, gso, "model.obj")
        if not os.path.exists(self.obj_path):
            sys.exit(f"missing {self.obj_path}: run sim/fetch_assets.py")
        self.path = None
        if cfg.path:
            self.path = json.load(open(cfg.path))
            cfg.views = len(self.path["frames"])
        self.R_mesh = S.mesh_rot(cfg.object)  # OBJ file axes -> object axes (identity for most objects)
        self.verts = S.read_obj_vertices(self.obj_path) @ self.R_mesh.T * getattr(cfg, "obj_scale", 1.0)
        self.rig = S.Rig(cfg, self.verts)
        self.model = mujoco.MjModel.from_xml_string(S.build_xml(cfg, self.rig, cfg.object))
        self.data = mujoco.MjData(self.model)
        m = self.model
        nid = lambda t, n: mujoco.mj_name2id(m, t, n)
        self.obj_body = nid(mujoco.mjtObj.mjOBJ_BODY, "object")
        self.fa_body = nid(mujoco.mjtObj.mjOBJ_BODY, "rh_forearm")
        self.fa_mocap = m.body_mocapid[self.fa_body]
        self.cam = nid(mujoco.mjtObj.mjOBJ_CAMERA, "cam")
        self.obj_geom = nid(mujoco.mjtObj.mjOBJ_GEOM, "object_geom")
        self.marker0 = nid(mujoco.mjtObj.mjOBJ_GEOM, "marker0")
        self.qadr = {m.joint(j).name: m.jnt_qposadr[j] for j in range(m.njnt)}
        # geom -> label (0 background, 1 hand, 2 object)
        hand_bodies = {b for b in range(m.nbody) if self._is_desc(b, self.fa_body)}
        self.geom_label = np.zeros(m.ngeom, np.uint8)
        for g in range(m.ngeom):
            b = m.geom_bodyid[g]
            self.geom_label[g] = 2 if b == self.obj_body else (1 if b in hand_bodies else 0)
        palm = nid(mujoco.mjtObj.mjOBJ_BODY, "rh_palm")  # forearm + wrist = hand geoms not under the palm
        self.forearm_geom = np.array([self.geom_label[g] == 1 and not self._is_desc(m.geom_bodyid[g], palm)
                                      for g in range(m.ngeom)])
        self.finger_of_geom = {}
        for f, (root, _) in S.FINGERS.items():
            rid = nid(mujoco.mjtObj.mjOBJ_BODY, root)
            for g in range(m.ngeom):
                if self._is_desc(m.geom_bodyid[g], rid):
                    self.finger_of_geom[g] = f

    def _is_desc(self, b, root):
        while b > 0:
            if b == root:
                return True
            b = self.model.body_parentid[b]
        return root == 0

    # ---------------------------------------------------------------- grasp
    def _set_fingers(self, us):
        for f, u in us.items():
            for j, tgt in S.FINGERS[f][1].items():
                self.data.qpos[self.qadr[j]] = u * tgt

    def _finger_contacts(self):
        mujoco.mj_forward(self.model, self.data)
        hit = set()
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            g1, g2 = int(c.geom[0]), int(c.geom[1])  # geom[2] exists in 3.x and 4.x
            if self.obj_geom in (g1, g2):
                other = g2 if g1 == self.obj_geom else g1
                if other in self.finger_of_geom:
                    hit.add(self.finger_of_geom[other])
        return hit

    def close_hand(self):
        """Frozen grasp. Per finger, joints close in order proximal -> distal, each from 0 toward
        curl * target, stopping just before that finger first touches the object (convex hull), so
        the distal links wrap around the object. Kinematic only: no forces, no friction."""
        curl = self.cfg.curl
        self._set_fingers({f: 0.0 for f in S.FINGERS})
        self.finger_curl, self.contact_limited = {}, []
        for f, (_, joints) in S.FINGERS.items():
            frac = {}
            for j, tgt in joints.items():
                adr, goal = self.qadr[j], curl * tgt
                if goal != 0:
                    n, prev = max(1, int(np.ceil(abs(goal) / 0.03))), 0.0
                    for i in range(1, n + 1):
                        v = goal * i / n
                        self.data.qpos[adr] = v
                        if f in self._finger_contacts():
                            a, b = prev, v
                            for _ in range(16):
                                mid = (a + b) / 2
                                self.data.qpos[adr] = mid
                                a, b = (a, mid) if f in self._finger_contacts() else (mid, b)
                            self.data.qpos[adr] = a
                            self.contact_limited.append(j)
                            break
                        prev = v
                frac[j] = float(self.data.qpos[adr] / tgt) if tgt else 0.0
            self.finger_curl[f] = frac
        mujoco.mj_forward(self.model, self.data)

    # ---------------------------------------------------------------- motion
    def schedule(self):
        c = self.cfg
        if self.path is not None:
            self.lead = 0.5
            self.t_frames = self.lead + np.arange(c.views) / c.fps
            self.t_end = self.t_frames[-1] + self.lead
            self.plan_path()
            return
        self.turn = np.radians(c.turn)
        self.total = self.turn * (c.views - 1)
        self.T_view = c.turn / c.turn_rate
        self.lead = 0.5
        self.t_frames = self.lead + self.T_view * np.arange(c.views)
        self.t_end = self.t_frames[-1] + self.lead

    def theta_dot(self, t):
        """Turn rate (rad/s). Between frames: mean*(1 - wobble*cos(2*pi*tau)), so the angle at frame k is
        exactly k*turn. The rate ramps smoothly from 0 in the 0.3 s before frame 0 and back to 0 in the
        0.3 s after the last frame (outside the rendered window), so the signal has no steps."""
        t = np.asarray(t, float)
        t0, t1, Tr = self.t_frames[0], self.t_frames[-1], 0.3
        mean = self.turn / self.T_view
        edge = mean * (1 - self.cfg.speed_wobble)
        tau = np.mod((t - t0) / self.T_view, 1.0)
        if self.cfg.wobble_cycles > 0:  # slow-fast cycles over the whole scan instead of per frame
            tau = (t - t0) / (t1 - t0) * self.cfg.wobble_cycles
        rate = np.where((t >= t0) & (t <= t1), mean * (1 - self.cfg.speed_wobble * np.cos(2 * np.pi * tau)), 0.0)
        rate = np.where((t >= t0 - Tr) & (t < t0), edge * 0.5 * (1 - np.cos(np.pi * (t - t0 + Tr) / Tr)), rate)
        rate = np.where((t > t1) & (t <= t1 + Tr), edge * 0.5 * (1 + np.cos(np.pi * (t - t1) / Tr)), rate)
        return rate

    def frame_theta(self, k):
        """Turn (rad) at frame k: the integral of theta_dot from frame 0. Exactly k*turn unless wobble_cycles > 0."""
        if self.cfg.wobble_cycles <= 0:
            return k * self.turn
        t0, t1 = self.t_frames[0], self.t_frames[-1]
        P, dt = (t1 - t0) / self.cfg.wobble_cycles, self.t_frames[k] - t0
        mean = self.turn / self.T_view
        return mean * dt - mean * self.cfg.speed_wobble * P / (2 * np.pi) * np.sin(2 * np.pi * dt / P)

    def pose_frame(self, theta):
        """Set state so the object is turned by `theta` (rad) about the axis through its centre."""
        m, d, rig, s = self.model, self.data, self.rig, self.cfg.wrist_share
        q = s * (theta - self.total / 2)  # wrist sweep centred on neutral
        d.qpos[self.qadr[S.WRIST_DEV]] = 0.0
        d.qpos[self.qadr[S.WRIST_FLEX]] = q
        # object pose in forearm frame at this wrist angle
        d.mocap_pos[self.fa_mocap] = 0.0
        d.mocap_quat[self.fa_mocap] = [1, 0, 0, 0]
        mujoco.mj_forward(m, d)
        p_fo, R_fo = d.xpos[self.obj_body].copy(), d.xmat[self.obj_body].reshape(3, 3).copy()
        R_obj = S.rot_axis_angle(rig.axis, theta) @ rig.R_obj0
        R_fa = R_obj @ R_fo.T
        p_fa = rig.center - R_fa @ p_fo
        d.mocap_pos[self.fa_mocap] = p_fa
        d.mocap_quat[self.fa_mocap] = S.mat2quat(R_fa)
        mujoco.mj_forward(m, d)
        err = np.abs(d.xmat[self.obj_body].reshape(3, 3) - R_obj).max() + np.abs(d.xpos[self.obj_body] - rig.center).max()
        assert err < 1e-6, f"object pose mismatch {err}"
        return q

    # ---------------------------------------------------------------- replayed motion (--path)
    def _fo(self, dev, flex):
        """Object pose in the forearm frame for wrist angles (deviation, flexion)."""
        m, d = self.model, self.data
        d.qpos[self.qadr[S.WRIST_DEV]] = dev
        d.qpos[self.qadr[S.WRIST_FLEX]] = flex
        d.mocap_pos[self.fa_mocap] = 0.0
        d.mocap_quat[self.fa_mocap] = [1, 0, 0, 0]
        mujoco.mj_kinematics(m, d)
        return d.xmat[self.obj_body].reshape(3, 3).copy(), d.xpos[self.obj_body].copy()

    def plan_path(self):
        """Per-frame world poses from the path file. Path frame k gives, relative to camera 0 (OpenCV axes):
        R_obj_c0 (object rotation since frame 0), dp_obj_c0 (object-centre shift, m), R_c0_ck / t_c0_ck (pose of
        camera k: p_c0 = R_c0_ck p_ck + t_c0_ck). Camera 0 sits where the rig puts it, turned about its centre so
        the object centre is seen along u0_cam; all shifts are scaled by cam_dist / d0_m (same image motion at a
        different distance). Then R_rel_cam[k] = R_c0_ck^T R_obj_c0[k], exactly as in the source.
        The hand: palm and fingers stay rigid on the object; the forearm keeps the direction of its long axis
        and follows through roll about that axis plus wrist deviation and flexion (joint limits ignored)."""
        from scipy.optimize import least_squares
        from scipy.spatial.transform import Rotation
        P, rig, c = self.path, self.rig, self.cfg
        R_s = np.stack([rig.cam_right, -rig.cam_up, rig.cam_fwd], 1)   # world-from-camera0, OpenCV
        R_s = R_s @ S.rot_between(P.get("u0_cam", [0, 0, 1]), [0, 0, 1])
        sc = c.cam_dist / P["d0_m"] if P.get("d0_m") else 1.0
        self.path_scale, self.R_wc0 = sc, R_s
        R_fo0, _ = self._fo(0.0, 0.0)
        R_fa0 = rig.R_obj0 @ R_fo0.T
        a = R_fa0[:, 2]                                                  # forearm long axis (world)
        states, x = [], np.zeros(3)
        for k, fr in enumerate(P["frames"]):
            R_o = R_s @ np.array(fr["R_obj_c0"]) @ R_s.T @ rig.R_obj0
            p_o = rig.center + sc * R_s @ np.array(fr.get("dp_obj_c0", [0, 0, 0]))
            R_c = R_s @ np.array(fr.get("R_c0_ck", np.eye(3)))
            p_c = rig.cam_pos + sc * R_s @ np.array(fr.get("t_c0_ck", [0, 0, 0]))

            def res(v):
                Rf, _ = self._fo(v[1], v[2])
                return Rotation.from_matrix((S.rot_axis_angle(a, v[0]) @ R_fa0 @ Rf).T @ R_o).as_rotvec()
            best = None
            for x0 in [x, x + [0.3, 0, 0], x - [0.3, 0, 0], x + [0, 0.3, 0.3], x - [0, 0.3, 0.3]]:
                sol = least_squares(res, x0, method="lm", xtol=1e-14, ftol=1e-14, gtol=1e-14)
                if best is None or np.abs(sol.fun).max() < np.abs(best.fun).max():
                    best = sol
                if np.abs(best.fun).max() < 1e-9:
                    break
            if np.abs(best.fun).max() > 1e-6:
                raise RuntimeError(f"wrist solve failed at frame {k}: residual {np.abs(best.fun).max():.2e} rad")
            x = best.x
            Rf, pf = self._fo(x[1], x[2])
            R_fa = R_o @ Rf.T                                            # exact object pose
            states.append({"dev": float(x[1]), "flex": float(x[2]), "roll": float(x[0]), "R_fa": R_fa,
                           "p_fa": p_o - R_fa @ pf, "R_obj": R_o, "p_obj": p_o, "R_wc": R_c, "p_cam": p_c,
                           "fa_axis_dev_deg": angle_deg(S.rot_between(a, R_fa[:, 2])) if np.dot(a, R_fa[:, 2]) > -0.99 else 180.0})
        self.path_states = states

    def pose_path(self, k):
        m, d, st = self.model, self.data, self.path_states[k]
        d.qpos[self.qadr[S.WRIST_DEV]] = st["dev"]
        d.qpos[self.qadr[S.WRIST_FLEX]] = st["flex"]
        d.mocap_pos[self.fa_mocap] = st["p_fa"]
        d.mocap_quat[self.fa_mocap] = S.mat2quat(st["R_fa"])
        m.cam_pos[self.cam] = st["p_cam"]
        m.cam_quat[self.cam] = S.mat2quat(st["R_wc"] @ CV_FROM_MJ)
        mujoco.mj_forward(m, d)
        err = np.abs(d.xmat[self.obj_body].reshape(3, 3) - st["R_obj"]).max() + np.abs(d.xpos[self.obj_body] - st["p_obj"]).max()
        assert err < 1e-6, f"object pose mismatch {err}"
        return st["flex"]

    def pose(self, k):
        """Pose frame k; returns (wrist flexion rad, turn rad or None)."""
        if self.path is not None:
            return self.pose_path(k), None
        theta = self.frame_theta(k)
        return self.pose_frame(theta), theta

    def cam_from_world(self):
        d = self.data
        R_wc = d.cam_xmat[self.cam].reshape(3, 3) @ CV_FROM_MJ
        t_wc = d.cam_xpos[self.cam]
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R_wc.T, -R_wc.T @ t_wc
        return T

    def world_T(self, body):
        T = np.eye(4)
        T[:3, :3] = self.data.xmat[body].reshape(3, 3)
        T[:3, 3] = self.data.xpos[body]
        return T

    # ---------------------------------------------------------------- run
    def run(self):
        cfg, m = self.cfg, self.model
        out = cfg.out
        for sub in ("rgb", "mask", "mask_objfree", "markers"):
            os.makedirs(os.path.join(out, sub), exist_ok=True)
        self.schedule()
        self.pose(0)
        self.close_hand()
        W, H = cfg.width, cfg.height
        fy = (H / 2) / np.tan(np.radians(cfg.fovy) / 2)
        K = np.array([[fy, 0, W / 2], [0, fy, H / 2], [0, 0, 1.0]])
        r = mujoco.Renderer(m, H, W)
        opt_all = mujoco.MjvOption()
        opt_nohand = mujoco.MjvOption(); opt_nohand.geomgroup[2] = 0
        if cfg.hide_hand:
            opt_all = opt_nohand
        opt_mk = mujoco.MjvOption()
        for g in range(6):
            opt_mk.geomgroup[g] = 1 if g == 4 else 0

        def seg(opt):
            r.update_scene(self.data, camera="cam", scene_option=opt)
            r.scene.flags[mujoco.mjtRndFlag.mjRND_SKYBOX] = 0  # no-op without a backdrop
            r.enable_segmentation_rendering()
            s = r.render().copy()
            r.disable_segmentation_rendering()
            r.scene.flags[mujoco.mjtRndFlag.mjRND_SKYBOX] = 1
            return s

        frames, t_rgb, t_all = [], [], []
        T_co0 = T_fa0 = None
        self.R_w_obj, self.R_w_fa, self.T_cw_frames = [], [], []
        for k in range(cfg.views):
            q, theta = self.pose(k)
            t0 = time.perf_counter()
            r.update_scene(self.data, camera="cam", scene_option=opt_all)
            rgb = r.render().copy()
            t1 = time.perf_counter()
            s_hand, s_free, s_mk = seg(opt_all), seg(opt_nohand), seg(opt_mk)
            t2 = time.perf_counter()
            t_rgb.append(t1 - t0); t_all.append(t2 - t0)

            def labels(sg):
                lab = np.zeros(sg.shape[:2], np.uint8)
                isg = (sg[..., 1] == GEOM) & (sg[..., 0] >= 0)
                lab[isg] = self.geom_label[sg[..., 0][isg]]
                return lab
            lab = labels(s_hand)
            free = labels(s_free) == 2
            gid = np.where((s_hand[..., 1] == GEOM) & (s_hand[..., 0] >= 0), s_hand[..., 0], 0)
            n_fa = int((free & (lab == 1) & self.forearm_geom[gid]).sum())
            mk = np.zeros((H, W), np.uint8)
            ism = (s_mk[..., 1] == GEOM) & (s_mk[..., 0] >= self.marker0) & (s_mk[..., 0] < self.marker0 + 6)
            mk[ism] = (s_mk[..., 0][ism] - self.marker0 + 1).astype(np.uint8)
            name = f"{k:03d}.png"
            Image.fromarray(rgb).save(os.path.join(out, "rgb", name))
            Image.fromarray(lab).save(os.path.join(out, "mask", name))
            Image.fromarray(free.astype(np.uint8) * 255).save(os.path.join(out, "mask_objfree", name))
            Image.fromarray(mk).save(os.path.join(out, "markers", name))

            T_cw = self.cam_from_world()
            T_co = T_cw @ self.world_T(self.obj_body)
            T_cf = T_cw @ self.world_T(self.fa_body)
            if k == 0:
                T_co0, T_fa0 = T_co.copy(), T_cf.copy()
            R_rel_cam = T_co[:3, :3] @ T_co0[:3, :3].T
            R_rel_obj = T_co0[:3, :3].T @ T_co[:3, :3]
            n_free, n_vis = int(free.sum()), int((lab == 2).sum())
            self.R_w_obj.append(self.data.xmat[self.obj_body].reshape(3, 3).copy())
            self.R_w_fa.append(self.data.xmat[self.fa_body].reshape(3, 3).copy())
            self.T_cw_frames.append(T_cw)
            extra = {}
            if self.path is not None:  # moving camera allowed: per-frame camera and wrist state
                st = self.path_states[k]
                extra = {"cam_from_world": T_cw.tolist(), "wrist_dev_deg": float(np.degrees(st["dev"])),
                         "forearm_roll_deg": float(np.degrees(st["roll"])),
                         "forearm_axis_change_deg": st["fa_axis_dev_deg"]}
            frames.append({
                "index": k, "rgb": f"rgb/{name}", "mask": f"mask/{name}", "mask_objfree": f"mask_objfree/{name}",
                "markers": f"markers/{name}", "t_s": float(self.t_frames[k]),
                "turn_deg": float(np.degrees(theta)) if theta is not None else angle_deg(R_rel_cam),
                "T_cam_obj": T_co.tolist(),
                "R_rel_cam": R_rel_cam.tolist(), "R_rel_obj": R_rel_obj.tolist(),
                "rel_angle_deg": angle_deg(R_rel_cam),
                "objcentric_cam_from_cam0": (T_co @ np.linalg.inv(T_co0)).tolist(),
                "T_cam_forearm": T_cf.tolist(),
                "forearm_rel_angle_deg": angle_deg(T_cf[:3, :3] @ T_fa0[:3, :3].T),
                "wrist_flex_deg": float(np.degrees(q)),
                "object_px_visible": n_vis, "object_px_handfree": n_free,
                "hand_coverage": float(1 - n_vis / n_free) if n_free else None,
                "forearm_coverage": float(n_fa / n_free) if n_free else None,
                **extra,
            })
        r.close()
        self.write_gyro(out, T_cw)
        self.write_gt(out, frames, K, T_cw, t_rgb, t_all)
        make_contact_sheet(out, frames)
        cov = [np.nan if f["hand_coverage"] is None else f["hand_coverage"] for f in frames]
        print(f"[make_scan] {out}: {cfg.views} views x {cfg.turn} deg, object={cfg.object}, curl={cfg.curl}, "
              f"wrist_share={cfg.wrist_share}, light={cfg.light}")
        print(f"[make_scan] hand coverage per frame: {np.round(cov, 3).tolist()}  mean={np.mean(cov):.3f}")
        print(f"[make_scan] fingers stopped by contact: {self.contact_limited or 'none'}")
        print(f"[make_scan] render ms/frame: rgb={1e3 * np.mean(t_rgb[1:] or t_rgb):.1f}  "
              f"rgb+3 seg passes={1e3 * np.mean(t_all[1:] or t_all):.1f}")

    def write_gyro(self, out, T_cw):
        cfg, rig = self.cfg, self.rig
        ts = np.arange(0.0, self.t_end + 1e-9, 1.0 / cfg.gyro_rate)
        if self.path is not None:
            w_obj, w_fa = self.path_rates(ts, self.R_w_obj), self.path_rates(ts, self.R_w_fa)
        else:
            thd = self.theta_dot(ts)
            # constant turn direction in each mount frame (object body / forearm body)
            self.pose_frame(0.0)
            R_fa0 = self.data.xmat[self.fa_body].reshape(3, 3).copy()
            u_obj = rig.R_obj0.T @ rig.axis
            u_fa = R_fa0.T @ rig.axis
            w_obj = thd[:, None] * u_obj[None]
            w_fa = (1 - cfg.wrist_share) * thd[:, None] * u_fa[None]
        rng = np.random.default_rng(cfg.seed)
        b_obj, b_fa = (np.radians(rng.normal(0, cfg.gyro_bias_dps, 3)) for _ in range(2))
        n_obj = np.radians(rng.normal(0, cfg.gyro_noise_dps, w_obj.shape))
        n_fa = np.radians(rng.normal(0, cfg.gyro_noise_dps, w_fa.shape))
        meas_obj, meas_fa = w_obj + b_obj + n_obj, w_fa + b_fa + n_fa
        with open(os.path.join(out, "gyro.csv"), "w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["t_s", "obj_wx", "obj_wy", "obj_wz", "fa_wx", "fa_wy", "fa_wz",
                         "obj_wx_true", "obj_wy_true", "obj_wz_true", "fa_wx_true", "fa_wy_true", "fa_wz_true"])
            for i, t in enumerate(ts):
                wr.writerow([f"{t:.4f}"] + [f"{v:.7f}" for v in
                            (*meas_obj[i], *meas_fa[i], *w_obj[i], *w_fa[i])])
        with open(os.path.join(out, "frame_times.csv"), "w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["frame", "t_s", "rgb"])
            for k, t in enumerate(self.t_frames):
                wr.writerow([k, f"{t:.4f}", f"rgb/{k:03d}.png"])
        self.gyro_meta = {
            "rate_hz": cfg.gyro_rate, "units": "rad/s, in the mount's own body frame",
            "mounts": {"obj": "object body frame (origin = mesh bbox centre, axes = GSO OBJ axes)",
                       "fa": "forearm body frame (Menagerie rh_forearm); does not see the wrist joint"},
            "columns": "obj_*/fa_* = true + bias + white noise; *_true = noise-free analytic rate",
            "bias_rad_s": {"obj": b_obj.tolist(), "fa": b_fa.tolist()},
            "noise_std_dps": cfg.gyro_noise_dps,
            "R_cam_objmount_at_frame0": "frames[0].T_cam_obj[:3,:3]",
            "R_cam_famount_at_frame0": "frames[0].T_cam_forearm[:3,:3]",
            "speed_profile": "with --path: body rate of a rotation spline (scipy RotationSpline) through the frame "
                             "rotations, one extra frame extrapolated at each end, zero outside; relative to the "
                             "world (head motion is NOT in it). Otherwise: "
                             "theta_dot = turn/T_view*(1-wobble*cos(2*pi*tau)) between frames (tau = phase "
                             "within the inter-frame interval, or wobble_cycles*(t-t0)/(t_last-t0) if "
                             "wobble_cycles > 0, so frame angles are then uneven); smooth 0.3 s ramps from/to rest just before frame 0 "
                             "and just after the last frame (object turns slightly there; nothing is rendered)",
        }

    def path_rates(self, ts, Rs):
        """Body-frame angular rate (rad/s) at times ts of a rotation spline through the world rotations Rs at
        the frame times, padded with one extrapolated frame at each end; zero outside the padded span."""
        from scipy.spatial.transform import Rotation, RotationSpline
        Rs, tf, dt = np.array(Rs), self.t_frames, 1.0 / self.cfg.fps
        first, last = Rs[0] @ (Rs[0].T @ Rs[1]).T, Rs[-1] @ (Rs[-2].T @ Rs[-1])
        tp = np.concatenate([[tf[0] - dt], tf, [tf[-1] + dt]])
        sp = RotationSpline(tp, Rotation.from_matrix(np.concatenate([first[None], Rs, last[None]])))
        w, h = np.zeros((len(ts), 3)), 1e-5
        ok = (ts >= tp[0] + h) & (ts <= tp[-1] - h)
        w[ok] = (sp(ts[ok] - h).inv() * sp(ts[ok] + h)).as_rotvec() / (2 * h)
        return w

    def write_gt(self, out, frames, K, T_cw, t_rgb, t_all):
        cfg, rig = self.cfg, self.rig
        if self.path is not None:
            T_cw = self.T_cw_frames[0]  # the camera may move: frame 0 here, every frame in frames[k]
        R_cw = T_cw[:3, :3]
        rng = np.random.default_rng(0)
        idx = rng.choice(len(self.verts), size=min(300, len(self.verts)), replace=False)
        gt = {
            "generator": "sim/make_scan.py", "mujoco_version": mujoco.__version__,
            "config": {k: v for k, v in vars(cfg).items()},
            "image_size": {"width": cfg.width, "height": cfg.height},
            "intrinsics": {"fx": K[0, 0], "fy": K[1, 1], "cx": K[0, 2], "cy": K[1, 2], "K": K.tolist(),
                           "pixel_convention": "continuous coords: pixel (i,j) spans [i,i+1)x[j,j+1), so the "
                                               "top-left pixel centre is (0.5,0.5). For OpenCV integer-centre "
                                               "indexing use cx-0.5, cy-0.5."},
            "camera": {"convention": "OpenCV: x right, y down, z forward; cam_from_world maps world->camera",
                       "cam_from_world": T_cw.tolist(), "fovy_deg": cfg.fovy, "distance_m": cfg.cam_dist,
                       "world": "MuJoCo world, z up, metres"},
            "turn_axis_cam": None if self.path is not None else (R_cw @ rig.axis).tolist(),
            "object": {"key": cfg.object, "gso_name": S.OBJECTS[cfg.object][0], "texture": S.OBJECTS[cfg.object][1],
                       "mesh": os.path.relpath(self.obj_path, S.SIM_DIR),
                       "frame": "object body: origin at OBJ bbox centre, axes = OBJ axes turned by R_obj_from_file "
                                "(p_obj = R_obj_from_file @ (v_file - bbox_centre_in_file))",
                       "R_obj_from_file": self.R_mesh.tolist(),
                       "bbox_centre_in_file": (self.R_mesh.T @ rig.obj_center_in_file).tolist(),
                       "extent_m": rig.extent.tolist(),
                       "marker_points_obj": rig.marker_points.tolist(), "marker_radius_m": cfg.marker_r,
                       "sample_points_obj": (self.verts[idx] - rig.obj_center_in_file).tolist()},
            "hand": {"model": "MuJoCo Menagerie shadow_hand/right_hand.xml (forearm as mocap body)",
                     "finger_curl_used": self.finger_curl, "fingers_stopped_by_contact": self.contact_limited,
                     "wrist_joint": S.WRIST_FLEX, "grip_pos_in_palm": rig.grip_pos.tolist()},
            "masks": {"mask": "uint8 labels 0=background 1=hand 2=object (with hand)",
                      "mask_objfree": "uint8 255 = object silhouette rendered with the hand hidden",
                      "markers": "uint8 k+1 = marker k (marker-only render), check use only",
                      "hand_coverage": "1 - visible object px / hand-free object px",
                      "forearm_coverage": "share of hand-free object px hidden by the forearm or wrist "
                                          "(part of hand_coverage)"},
            "gyro": self.gyro_meta,
            "timing_ms_per_frame": {"rgb": 1e3 * float(np.mean(t_rgb[1:] or t_rgb)),
                                    "rgb_plus_3_seg": 1e3 * float(np.mean(t_all[1:] or t_all)),
                                    "note": "excludes frame 0 (GL warm-up)"},
            "frames": frames,
        }
        if self.path is not None:
            gt["camera"]["moving"] = "camera follows the path: per-frame frames[k].cam_from_world; cam_from_world above is frame 0"
            gt["path"] = {"file": os.path.basename(cfg.path), "source": self.path.get("source"),
                          "d0_m": self.path.get("d0_m"), "u0_cam": self.path.get("u0_cam"),
                          "shift_scale": self.path_scale, "fps": cfg.fps,
                          "hand": "palm and fingers rigid on the object; forearm keeps its long-axis direction, "
                                  "follows by roll about it + wrist deviation/flexion (joint limits ignored)"}
        with open(os.path.join(out, "gt.json"), "w") as f:
            json.dump(gt, f, indent=1)


def _font():
    try:
        from PIL import ImageFont
        return ImageFont.load_default(size=16)
    except Exception:
        return None


def make_contact_sheet(out, frames):
    tiles, font = [], _font()
    for fr in frames:
        im = Image.open(os.path.join(out, fr["rgb"])).convert("RGB")
        d = ImageDraw.Draw(im)
        d.rectangle([0, 0, 300, 22], fill=(0, 0, 0))
        cv = fr["hand_coverage"]
        d.text((4, 3), f"#{fr['index']}  turn {fr['turn_deg']:.0f} deg  cov {'-' if cv is None else f'{cv:.2f}'}", fill=(255, 255, 255), font=font)
        tiles.append(im)
    rgb0 = np.asarray(Image.open(os.path.join(out, frames[0]["rgb"])).convert("RGB"), float)
    lab = np.asarray(Image.open(os.path.join(out, frames[0]["mask"])))
    ov = rgb0.copy()
    ov[lab == 1] = 0.45 * ov[lab == 1] + 0.55 * np.array([230, 40, 40])
    ov[lab == 2] = 0.45 * ov[lab == 2] + 0.55 * np.array([40, 220, 60])
    im = Image.fromarray(ov.astype(np.uint8))
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 300, 22], fill=(0, 0, 0))
    d.text((4, 3), "#0 mask: red=hand green=object", fill=(255, 255, 255), font=font)
    tiles.append(im)
    n = len(tiles)
    cols = int(np.ceil(np.sqrt(n)))
    rows = int(np.ceil(n / cols))
    w, h = tiles[0].size
    sheet = Image.new("RGB", (cols * w, rows * h), (255, 255, 255))
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % cols) * w, (i // cols) * h))
    if sheet.width > 2400:
        sheet = sheet.resize((2400, int(sheet.height * 2400 / sheet.width)))
    sheet.save(os.path.join(out, "contact_sheet.png"))


if __name__ == "__main__":
    Scan(parse_args()).run()
