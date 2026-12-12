"""Scene construction for the Turn-to-Scan MuJoCo generator.

Builds an MJCF string: textured room, one still camera, a right Shadow Hand
(Menagerie) whose forearm is a mocap body, and one Google Scanned Objects mesh
rigidly attached to the palm as a child body. Works on MuJoCo 3.10 and 4.x
(no MjSpec, no version-specific XML attributes).
"""
import os
import re
import numpy as np

SIM_DIR = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(SIM_DIR, "assets")
HAND_DIR = os.path.join(ASSETS, "menagerie", "shadow_hand")
GSO_DIR = os.path.join(ASSETS, "gso", "models")
ROOM_DIR = os.path.join(ASSETS, "room")

# Object registry: key -> (Google Scanned Objects folder, texture class[, (axis, deg) mesh turn]).
# Add an object with one line here, then run `python sim/fetch_assets.py`.
# GSO meshes are z-up; the object's z axis is aligned with the turn axis. The optional third entry
# turns the mesh by a multiple of 90 deg about one of its file axes first (see mesh_rot).
OBJECTS = {
    "nips_box": ("Nestle_Nips_Hard_Candy_Peanut_Butter", "rich"),
    "white_mug": ("Threshold_Porcelain_Coffee_Mug_All_Over_Bead_White", "plain"),
    "pill_bottle": ("Jarrow_Formulas_Glucosamine_Hci_Mega_1000_100_ct", "mixed"),  # near-symmetric; label on one side
    "mario_figure": ("Nintendo_Mario_Action_Figure", "rich"),                      # irregular toy
    "wooden_sheep": ("LACING_SHEEP", "plain", ("z", -90)),       # matte wood + cord; long axis along the fingers
    "gaming_mouse": ("Razer_Abyssus_Ambidextrous_Gaming_Mouse", "plain", ("x", 90)),  # held upright, cable coil on top
}

# Finger chains: root body of each chain, and joint targets at curl = 1.
FINGERS = {
    "ff": ("rh_ffknuckle", {"rh_FFJ4": 0.0, "rh_FFJ3": 1.5, "rh_FFJ2": 1.5, "rh_FFJ1": 1.2}),
    "mf": ("rh_mfknuckle", {"rh_MFJ4": 0.0, "rh_MFJ3": 1.5, "rh_MFJ2": 1.5, "rh_MFJ1": 1.2}),
    "rf": ("rh_rfknuckle", {"rh_RFJ4": 0.0, "rh_RFJ3": 1.5, "rh_RFJ2": 1.5, "rh_RFJ1": 1.2}),
    "lf": ("rh_lfmetacarpal", {"rh_LFJ5": 0.3, "rh_LFJ4": 0.0, "rh_LFJ3": 1.5, "rh_LFJ2": 1.5, "rh_LFJ1": 1.2}),
    "th": ("rh_thbase", {"rh_THJ5": 0.6, "rh_THJ4": 1.2, "rh_THJ3": 0.0, "rh_THJ2": 0.5, "rh_THJ1": 0.8}),
}
WRIST_FLEX = "rh_WRJ1"   # axis = palm x; the turn axis is aligned with it
WRIST_DEV = "rh_WRJ2"    # held at 0
PALM_FRONT_Y = -0.012    # palm surface (palm faces -y in the palm frame)
SKIN_RGBA = {"black": "0.78 0.58 0.47 1", "gray": "0.84 0.65 0.54 1", "metallic": "0.80 0.61 0.50 1"}


# ---------------------------------------------------------------- geometry utils
def rot_axis_angle(axis, ang):
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K


def rot_between(a, b):
    """Smallest rotation R with R @ a = b (unit vectors, not opposite)."""
    a = np.asarray(a, float) / np.linalg.norm(a)
    b = np.asarray(b, float) / np.linalg.norm(b)
    v, c = np.cross(a, b), float(np.dot(a, b))
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)


def mat2quat(R):
    """Rotation matrix -> MuJoCo quaternion (w, x, y, z)."""
    R = np.asarray(R, float)
    w = np.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = np.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2
    y = np.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2
    z = np.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2
    x = np.copysign(x, R[2, 1] - R[1, 2])
    y = np.copysign(y, R[0, 2] - R[2, 0])
    z = np.copysign(z, R[1, 0] - R[0, 1])
    q = np.array([w, x, y, z])
    return q / np.linalg.norm(q)


def fmt(v):
    return " ".join(f"{x:.9g}" for x in np.ravel(v))


def mesh_rot(key):
    """Rotation from OBJ file axes to object-frame axes: identity unless OBJECTS[key] has (axis, deg)."""
    if len(OBJECTS[key]) < 3:
        return np.eye(3)
    ax, deg = OBJECTS[key][2]
    assert deg % 90 == 0, "90-degree multiples only, so the bounding box maps onto itself"
    return np.round(rot_axis_angle(np.eye(3)["xyz".index(ax)], np.radians(deg)))


def read_obj_vertices(path):
    with open(path) as f:
        return np.array([l.split()[1:4] for l in f if l.startswith("v ")], float)


# ---------------------------------------------------------------- room assets
def _lowfreq(rng, h, w, cells, ch=1):
    from PIL import Image
    small = (rng.random((cells, cells, ch)) * 255).astype(np.uint8)
    img = Image.fromarray(small.squeeze() if ch == 1 else small).resize((w, h), Image.BICUBIC)
    return np.asarray(img, float) / 255.0


def _box_obj(path, sx, sy, sz):
    """Closed box OBJ centred at origin; the +z face carries the full [0,1]^2 UV square."""
    hx, hy, hz = sx / 2, sy / 2, sz / 2
    faces = [  # (normal, 4 corners CCW seen from outside, uv)
        ((0, 0, 1), [(-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz)]),
        ((0, 0, -1), [(-hx, hy, -hz), (hx, hy, -hz), (hx, -hy, -hz), (-hx, -hy, -hz)]),
        ((1, 0, 0), [(hx, -hy, -hz), (hx, hy, -hz), (hx, hy, hz), (hx, -hy, hz)]),
        ((-1, 0, 0), [(-hx, hy, -hz), (-hx, -hy, -hz), (-hx, -hy, hz), (-hx, hy, hz)]),
        ((0, 1, 0), [(hx, hy, -hz), (-hx, hy, -hz), (-hx, hy, hz), (hx, hy, hz)]),
        ((0, -1, 0), [(-hx, -hy, -hz), (hx, -hy, -hz), (hx, -hy, hz), (-hx, -hy, hz)]),
    ]
    uv = [(0, 0), (1, 0), (1, 1), (0, 1)]
    lines, vi = [], 1
    for fi, (n, corners) in enumerate(faces):
        s = 1.0 if fi == 0 else 0.02  # side faces sample a thin strip of the texture
        for c in corners:
            lines.append("v %.6f %.6f %.6f" % c)
        for u in uv:
            lines.append("vt %.6f %.6f" % (u[0] * (1 if fi == 0 else s), u[1] * (1 if fi == 0 else s)))
        lines.append("vn %d %d %d" % n)
        lines.append("f " + " ".join(f"{vi + k}/{vi + k}/{fi + 1}" for k in range(4)))
        vi += 4
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def ensure_room_assets():
    """Procedural, feature-rich textures + UV boxes. Generated once (fixed seed)."""
    os.makedirs(ROOM_DIR, exist_ok=True)
    if os.path.exists(os.path.join(ROOM_DIR, "done.txt")):
        return
    from PIL import Image, ImageDraw
    rng = np.random.default_rng(1234)
    N = 2048
    # wall: plaster with posters, frames and scribbles
    base = 0.78 + 0.10 * (_lowfreq(rng, N, N, 6) - 0.5) + 0.06 * (_lowfreq(rng, N, N, 60) - 0.5)
    wall = np.stack([base * 0.98, base * 0.95, base * 0.88], -1)
    img = Image.fromarray((np.clip(wall, 0, 1) * 255).astype(np.uint8))
    d = ImageDraw.Draw(img)
    for _ in range(34):
        w, h = rng.integers(120, 480, 2)
        x, y = rng.integers(0, N - w), rng.integers(0, N - h)
        col = tuple(int(c) for c in rng.integers(30, 230, 3))
        d.rectangle([x, y, x + w, y + h], fill=col, outline=(20, 20, 20), width=6)
        kind = rng.integers(0, 3)
        for _ in range(int(rng.integers(6, 30))):
            c2 = tuple(int(c) for c in rng.integers(0, 255, 3))
            if kind == 0:
                r = int(rng.integers(8, 60)); cx, cy = x + rng.integers(0, w), y + rng.integers(0, h)
                d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=c2)
            elif kind == 1:
                yy = y + rng.integers(0, h); d.rectangle([x + 10, yy, x + w - 10, yy + rng.integers(4, 25)], fill=c2)
            else:
                xx, yy = x + rng.integers(0, w), y + rng.integers(0, h)
                d.line([xx, yy, x + rng.integers(0, w), y + rng.integers(0, h)], fill=c2, width=int(rng.integers(3, 12)))
    for _ in range(160):  # sticky notes / small marks
        x, y = rng.integers(0, N - 60, 2)
        d.rectangle([x, y, x + 50, y + 50], fill=tuple(int(c) for c in rng.integers(80, 255, 3)))
    img.save(os.path.join(ROOM_DIR, "wall.png"))
    # table: wood grain with knots and stains
    yy, xx = np.mgrid[0:N, 0:N] / N
    warp = _lowfreq(rng, N, N, 8) * 6 + _lowfreq(rng, N, N, 40) * 0.6
    grain = 0.5 + 0.5 * np.sin(2 * np.pi * (yy * 38 + warp))
    fine = _lowfreq(rng, N, N, 300)
    t = 0.55 * grain + 0.25 * fine + 0.2 * _lowfreq(rng, N, N, 5)
    table = np.stack([0.35 + 0.35 * t, 0.22 + 0.25 * t, 0.12 + 0.15 * t], -1)
    img = Image.fromarray((np.clip(table, 0, 1) * 255).astype(np.uint8))
    d = ImageDraw.Draw(img)
    for _ in range(25):
        x, y = rng.integers(0, N, 2); r = int(rng.integers(10, 70))
        d.ellipse([x - r, y - r, x + r, y + r], outline=tuple(int(c) for c in rng.integers(20, 120, 3)), width=int(rng.integers(2, 10)))
    img.save(os.path.join(ROOM_DIR, "table.png"))
    # floor: tiles with per-tile colour, grout and dirt
    n = 8
    tile = rng.random((n, n, 3)) * 0.25 + 0.45
    fl = np.repeat(np.repeat(tile, N // n, 0), N // n, 1)
    fl = fl * (0.85 + 0.3 * _lowfreq(rng, N, N, 80)[..., None])
    grout = ((np.arange(N) % (N // n)) < 10)
    fl[grout, :, :] = 0.25; fl[:, grout, :] = 0.25
    Image.fromarray((np.clip(fl, 0, 1) * 255).astype(np.uint8)).save(os.path.join(ROOM_DIR, "floor.png"))
    # boxes (front face = +z, carries the texture)
    _box_obj(os.path.join(ROOM_DIR, "wall_back.obj"), 3.0, 2.6, 0.02)
    _box_obj(os.path.join(ROOM_DIR, "wall_side.obj"), 3.0, 2.6, 0.02)
    _box_obj(os.path.join(ROOM_DIR, "floor.obj"), 3.0, 3.0, 0.02)
    _box_obj(os.path.join(ROOM_DIR, "table.obj"), 1.6, 1.0, 0.04)
    open(os.path.join(ROOM_DIR, "done.txt"), "w").write("generated\n")


# ---------------------------------------------------------------- rig
class Rig:
    """Frame-0 geometry of camera, object and hand. All world-frame, z up."""

    def __init__(self, cfg, obj_verts):
        self.cfg = cfg
        self.center = np.array([0.0, 0.0, 1.0])  # object centre at frame 0 (and always)
        e = np.deg2rad(cfg.cam_elev)
        self.cam_pos = self.center + cfg.cam_dist * np.array([0.0, -np.cos(e), np.sin(e)])
        f = self.center - self.cam_pos; f /= np.linalg.norm(f)
        r = np.cross(f, [0, 0, 1.0]); r /= np.linalg.norm(r)
        u = np.cross(r, f)
        self.cam_right, self.cam_up, self.cam_fwd = r, u, f
        # Palm at frame 0 (before tilt): thumb up (+x_palm = +z), palm facing the
        # camera, fingers to image-left, forearm entering from image-right.
        x_p = np.array([0, 0, 1.0])
        d = -f - np.dot(-f, x_p) * x_p; d /= np.linalg.norm(d)   # horizontal dir to camera
        y_p = -d                                                   # palm faces -y_palm
        z_p = np.cross(x_p, y_p)
        R_palm = np.stack([x_p, y_p, z_p], 1)
        tilt = {"vertical": 0.0, "horizontal": 90.0}[cfg.axis]
        R_tilt = rot_axis_angle(f, np.deg2rad(tilt))
        R_phase = rot_axis_angle(x_p, np.deg2rad(cfg.phase))
        self.R_palm0 = R_tilt @ R_phase @ R_palm
        self.axis = self.R_palm0[:, 0].copy()                      # turn axis = palm x = wrist-flex axis
        # Grip: object z (up) -> palm x, object y -> palm normal, object x -> -palm z
        R_g = np.array([[0, 0, 1.0], [0, 1.0, 0], [-1.0, 0, 0]])
        R_g = rot_axis_angle([0, 1, 0], np.deg2rad(cfg.grip_spin)) @ R_g
        if getattr(cfg, "grip_R", None) is not None:  # pilot: any object orientation in the palm (rows = palm axes)
            R_g = np.asarray(cfg.grip_R, float)
        if getattr(cfg, "palm_R0", None) is not None:  # pilot: palm orientation at frame 0 given directly (world)
            self.R_palm0 = np.asarray(cfg.palm_R0, float)
            self.axis = self.R_palm0[:, 0].copy()
        self.bbox_min, self.bbox_max = obj_verts.min(0), obj_verts.max(0)
        self.obj_center_in_file = (self.bbox_min + self.bbox_max) / 2
        ext = self.bbox_max - self.bbox_min
        half_n = 0.5 * np.abs(R_g[1]) @ ext                        # half extent along palm normal
        self.grip_pos = np.array([cfg.grip_shift, PALM_FRONT_Y - half_n - 0.003, cfg.grip_depth])
        self.grip_R = R_g
        self.R_obj0 = self.R_palm0 @ R_g
        self.extent = ext


def build_xml(cfg, rig, obj_key):
    gso_name = OBJECTS[obj_key][0]
    obj_dir = os.path.join(GSO_DIR, gso_name)
    hand_xml = open(os.path.join(HAND_DIR, "right_hand.xml")).read()
    hand_xml = hand_xml.replace('meshdir="assets"', f'meshdir="{os.path.join(HAND_DIR, "assets")}"')
    if cfg.hand_look == "skin":
        for name, rgba in SKIN_RGBA.items():
            hand_xml = re.sub(rf'(<material name="{name}"[^>]*rgba=")[^"]*(")', rf"\g<1>{rgba}\g<2>", hand_xml)
    hand_xml = hand_xml.replace('<body name="rh_forearm" childclass="right_hand"',
                                '<body name="rh_forearm" mocap="true" childclass="right_hand"', 1)
    assert 'mocap="true"' in hand_xml

    # lights: identical placement at frame 0 in both modes
    c = rig.center
    lights = [  # (offset from object centre, diffuse, castshadow)
        (np.array([-0.45, -0.55, 0.65]), 0.65, True),
        (np.array([0.70, -0.35, 0.15]), 0.30, False),
        (np.array([0.10, 0.45, 0.80]), 0.25, False),
    ]
    if getattr(cfg, "lights", None):  # pilot: random lights [(offset xyz, diffuse, castshadow), ...]
        lights = [(np.asarray(o, float), float(dif), bool(sh)) for o, dif, sh in cfg.lights]

    def light_xml(pos, dirv, dif, shadow, name):
        return (f'<light name="{name}" pos="{fmt(pos)}" dir="{fmt(dirv)}" diffuse="{dif} {dif} {dif}" '
                f'specular="0.15 0.15 0.15" cutoff="60" exponent="2" castshadow="{"true" if shadow else "false"}"/>')

    world_lights, obj_lights = [], []
    for i, (off, dif, sh) in enumerate(lights):
        pos_w, dir_w = c + off, -off / np.linalg.norm(off)
        if cfg.light == "room":
            world_lights.append(light_xml(pos_w, dir_w, dif, sh, f"light{i}"))
        else:  # rigidly attached to the object body: express in object frame
            obj_lights.append(light_xml(rig.R_obj0.T @ (pos_w - c), rig.R_obj0.T @ dir_w, dif, sh, f"light{i}"))

    # object body (child of the palm) with hidden check markers
    ext = rig.extent
    mr = getattr(cfg, "marker_r", 0.004)  # 4 mm by default; larger for far / small objects so check (a) sees them
    markers = []
    for ax in range(3):
        for s in (-1, 1):
            p = np.zeros(3); p[ax] = s * (ext[ax] / 2 + mr + 0.002)
            markers.append(p)
    rig.marker_points = np.array(markers)
    mk = "\n".join(f'<geom name="marker{i}" type="sphere" size="{mr:.9g}" pos="{fmt(p)}" group="4" '
                   f'contype="0" conaffinity="0" rgba="1 0 1 1"/>' for i, p in enumerate(markers))
    obj_body = f"""
          <body name="object" pos="{fmt(rig.grip_pos)}" quat="{fmt(mat2quat(rig.grip_R))}">
            <geom name="object_geom" type="mesh" mesh="obj_mesh" material="obj_mat" pos="{fmt(-rig.obj_center_in_file)}"
                  quat="{fmt(mat2quat(mesh_rot(obj_key)))}"
                  group="1" contype="1" conaffinity="1"/>
            {mk}
            {"".join(obj_lights)}
          </body>"""
    hand_xml, n = re.subn(r'(<site name="grasp_site"[^>]*/>)', r"\1" + obj_body.replace("\\", "/"), hand_xml, count=1)
    assert n == 1

    assets = f"""
    <texture name="obj_tex" type="2d" file="{os.path.join(GSO_DIR, getattr(cfg, 'texture_from', None) or gso_name, 'texture.png')}"/>
    <material name="obj_mat" texture="obj_tex" specular="0.3" shininess="0.3"/>
    <mesh name="obj_mesh" file="{os.path.join(obj_dir, 'model.obj')}" scale="{fmt([getattr(cfg, 'obj_scale', 1.0)] * 3)}"/>
    <texture name="tex_wall" type="2d" file="{os.path.join(ROOM_DIR, 'wall.png')}"/>
    <texture name="tex_table" type="2d" file="{os.path.join(ROOM_DIR, 'table.png')}"/>
    <texture name="tex_floor" type="2d" file="{os.path.join(ROOM_DIR, 'floor.png')}"/>
    <material name="mat_wall" texture="tex_wall" specular="0.05" emission="0.25"/>
    <material name="mat_table" texture="tex_table" specular="0.2" shininess="0.4" emission="0.15"/>
    <material name="mat_floor" texture="tex_floor" specular="0.1" emission="0.2"/>
    <mesh name="m_wall_back" file="{os.path.join(ROOM_DIR, 'wall_back.obj')}"/>
    <mesh name="m_wall_side" file="{os.path.join(ROOM_DIR, 'wall_side.obj')}"/>
    <mesh name="m_floor" file="{os.path.join(ROOM_DIR, 'floor.obj')}"/>
    <mesh name="m_table" file="{os.path.join(ROOM_DIR, 'table.obj')}"/>
"""
    backdrop = getattr(cfg, "backdrop", None)
    if backdrop:  # photo panorama as a cube-map skybox (3 x 4 cross), drawn behind everything; no room geoms
        assets += f'    <texture name="tex_sky" type="skybox" file="{backdrop}" gridsize="3 4" gridlayout=".U..LFRB.D.."/>\n'
    hand_xml = hand_xml.replace("</asset>", assets + "  </asset>", 1)

    cam_x, cam_y = rig.cam_right, rig.cam_up
    room_geoms = "" if backdrop else """
    <geom name="wall_back" type="mesh" mesh="m_wall_back" material="mat_wall" pos="0 1.3 1.3" xyaxes="1 0 0 0 0 1" contype="0" conaffinity="0"/>
    <geom name="wall_left" type="mesh" mesh="m_wall_side" material="mat_wall" pos="-1.5 0 1.3" xyaxes="0 1 0 0 0 1" contype="0" conaffinity="0"/>
    <geom name="wall_right" type="mesh" mesh="m_wall_side" material="mat_wall" pos="1.5 0 1.3" xyaxes="0 -1 0 0 0 1" contype="0" conaffinity="0"/>
    <geom name="floor" type="mesh" mesh="m_floor" material="mat_floor" pos="0 0 -0.01" contype="0" conaffinity="0"/>
    <geom name="table" type="mesh" mesh="m_table" material="mat_table" pos="0 0.25 0.54" contype="0" conaffinity="0"/>
"""
    room = f"""
    <camera name="cam" pos="{fmt(rig.cam_pos)}" xyaxes="{fmt(cam_x)} {fmt(cam_y)}" fovy="{cfg.fovy}"/>
    {"".join(world_lights)}{room_geoms}"""
    hand_xml = hand_xml.replace("</worldbody>", room + "  </worldbody>", 1)
    visual = f"""
  <visual>
    <global offwidth="2048" offheight="2048"/>
    <quality shadowsize="4096"/>
    <headlight ambient="{fmt([getattr(cfg, 'ambient', 0.22)] * 3)}" diffuse="0 0 0" specular="0 0 0"/>
    <map znear="0.01" zfar="50"/>
  </visual>
  <statistic extent="1" center="{fmt(c)}"/>
"""
    hand_xml = re.sub(r"(<option[^>]*/>)", r"\1" + visual, hand_xml, count=1)
    return hand_xml
