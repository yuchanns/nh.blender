#!/usr/bin/env python3
"""Build an eye-level Chinese mountain-gate stone terrace stage strictly from nh.soluna's
existing Blender asset builders (xian2_build, xian2_land, v6_blender foliage & chiseled rocks),
raycast at exact native pixel centers (800x450 Desktop & 378x672 Mobile) into G-buffer .npz files
matching clibs/lit/lit.glsl.
"""
import math
import os
import random
import sys
from math import cos, pi, sin, sqrt, tau
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "map"))
sys.path.insert(0, str(ROOT / "arch"))
sys.path.insert(0, str(ROOT / "foliage"))
if os.environ.get("XIAN8_PACKAGES"):
    sys.path.append(os.environ["XIAN8_PACKAGES"])

try:
    from PIL import Image
except ImportError:
    Image = None
import build_all_foliage_blender as baf
import build_foliage_blender as bfb
import build_rocks_blender as brb
import render
import scenery
import xian2_build as kit
import xian2_land as land
from render import color, fx, px, rp
from render_v8 import Geometry
from scenery import at, blob, box, cyl, d, grid, lathe, pipe
from surfaces_v8 import PIGMENTS, pigment

OUT_DIR = ROOT / "out" / "stage"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Material IDs matching repos/nh.soluna/clibs/lit/lit.glsl
MAT_WOOD = 1
MAT_STONE = 2
MAT_ROOF = 3
MAT_PLASTER = 4
MAT_LEAF = 5
MAT_WATER = 6
MAT_CLOTH = 7
MAT_METAL = 8
MAT_EARTH = 9
MAT_PETAL = 10
MAT_SKIN = 11

# Eye-level front camera (looking slightly down at 18 deg from -Y toward +Y)
PITCH_DEG = 18.0
PITCH = math.radians(PITCH_DEG)
COS_P = cos(PITCH)
SIN_P = sin(PITCH)
CAM_RAY = Vector((0.0, COS_P, -SIN_P)).normalized()       # into scene (+Y, slight -Z)
CAM_FWD = (-CAM_RAY).normalized()                         # toward viewer (-Y, slight +Z)
CAM_RIGHT = Vector((1.0, 0.0, 0.0))                       # screen right (+X)
CAM_UP = CAM_FWD.cross(CAM_RIGHT).normalized()            # wait: check sign!
if CAM_UP.z < 0:
    CAM_UP = -CAM_UP                                      # (0, sin_p, cos_p)


def mat_id_from_arch(mat_name: str, kind_name: str) -> int:
    if kind_name == "roof" or mat_name in ("basalt", "deep"):
        return MAT_ROOF
    if mat_name in ("wood", "nut", "oak", "lightwood", "honey", "sand", "ochre") or kind_name in ("maple", "pine", "ginkgo"):
        return MAT_WOOD
    if mat_name == "ivory":
        return MAT_PLASTER
    if mat_name in ("iron", "black"):
        return MAT_METAL
    if mat_name in ("red", "wine", "paper", "pane"):
        return MAT_CLOTH
    if mat_name in ("fern", "moss", "leaf", "fir", "shadow"):
        return MAT_LEAF
    if mat_name in ("paver", "silhouette"):
        return MAT_EARTH
    return MAT_STONE


def build_architecture() -> tuple[Geometry, list[dict]]:
    """Build the mountain-gate stone terrace strictly from nh.soluna's existing Blender kits."""
    geo = Geometry(0)
    rng = random.Random(20261217)
    lights: list[dict] = []

    with patch.object(d, "mesh", geo.mesh):
        # ------------------------------------------------------------------
        # 1. Wide flat carved flagstone terrace (x = -5.8..+5.8, y = -1.35..+1.70, z = 0)
        # ------------------------------------------------------------------
        with geo.assembly("floor"):
            # Solid dark stone sub-base so zero cracks show sky through slab seams
            box("rock", 0.0, 0.20, -0.58, 12.2, 3.30, 1.04)

            # Staggered carved stone flagstones (real 3D blocks -> natural 1px joint strokes!)
            rows_y = [-1.10, -0.56, -0.02, 0.52, 1.06, 1.52]
            row_depths = [0.52, 0.52, 0.52, 0.52, 0.52, 0.36]
            stone_mats = ("slate", "slate2", "blue", "slate", "edge")
            for ri, (ry, rd) in enumerate(zip(rows_y, row_depths)):
                x_cur = -5.75 + (0.42 if ri % 2 else 0.0)
                while x_cur < 5.75:
                    sw = rng.uniform(0.76, 1.08)
                    cx = x_cur + sw * 0.5
                    # Keep circular medallion area clear of raised seam clutter right at center
                    dz = rng.uniform(-0.004, 0.004)
                    sm = rng.choice(stone_mats)
                    box(sm, cx, ry, -0.055 + dz, sw - 0.018, rd - 0.018, 0.11)
                    x_cur += sw

            # Front dressed stone terrace lip slabs (curb at y = -1.36)
            for ci in range(-6, 7):
                box("edge" if ci % 2 == 0 else "slate2", ci * 0.96, -1.37, -0.045, 0.94, 0.18, 0.12)

            # Central carved circular stone medallion inlaid flush at (0.0, -0.25, z=+0.012)
            # (clean subtle concentric stone dais for the selected hero!)
            with at(0.0, -0.25, 0.0):
                cyl("edge", 0.0, 0.0, 0.006, 1.12, 0.022, 24)
                cyl("slate2", 0.0, 0.0, 0.010, 0.96, 0.022, 24)
                cyl("blue", 0.0, 0.0, 0.013, 0.68, 0.022, 24)
                cyl("slate", 0.0, 0.0, 0.015, 0.48, 0.022, 24)
                # Subtle 8 radial carved stone notches around outer ring
                for k in range(8):
                    ang = k * pi / 4
                    with at(cos(ang) * 0.82, sin(ang) * 0.82, 0.016, ang):
                        box("deep", 0.0, 0.0, 0.0, 0.18, 0.04, 0.020)

        # ------------------------------------------------------------------
        # 2. Front descending carved stone steps + side retaining masonry walls
        # ------------------------------------------------------------------
        with geo.assembly("stairs_down"):
            # Wide center staircase (x = -2.45 .. +2.45) extending deep enough for 9:16 mobile portrait!
            for si in range(13):
                sy = -1.58 - si * 0.34
                sz = -0.15 - si * 0.17
                box("rock", 0.0, sy, sz - 0.25, 4.92, 0.36, 0.42)
                # Split each step into 5 carved granite slabs for authentic seam strokes
                for bi in range(5):
                    bx = -1.96 + bi * 0.98
                    box("slate" if (si + bi) % 2 == 0 else "slate2", bx, sy, sz, 0.96, 0.33, 0.14)
                    box("edge", bx, sy - 0.12, sz + 0.055, 0.96, 0.09, 0.045)

            # Left & right terraced stone retaining walls framing the stairs
            for side in (-1, 1):
                # Cheek parapet bordering the staircase
                for si in range(12):
                    sy = -1.55 - si * 0.35
                    sz = -0.06 - si * 0.16
                    box("slate", side * 2.58, sy, sz - 0.32, 0.28, 0.37, 0.78)
                    box("edge", side * 2.58, sy, sz + 0.08, 0.32, 0.37, 0.065)
                # Outer retaining stone wall facade (x = ±2.72 .. ±6.1), deep enough for 9:16 mobile!
                wall_cx = side * 4.45
                box("rock", wall_cx, -1.55, -1.65, 3.50, 0.44, 3.20)
                # Courses of dressed stone blocks facing front IN FRONT OF rock backing (y = -1.80)
                for rj in range(12):
                    bz = -0.22 - rj * 0.24
                    for bk in range(5):
                        bx = side * (3.08 + bk * 0.74) + (0.20 * side if rj % 2 else 0.0)
                        box("slate" if (rj + bk) % 2 else "blue", bx, -1.78, bz, 0.71, 0.14, 0.21)
                # Top stone coping overhang
                box("edge", wall_cx, -1.64, -0.04, 3.50, 0.56, 0.11)

        # ------------------------------------------------------------------
        # 3. Back carved stone balustrade along y = +1.70 (reusing kit.fence!)
        # ------------------------------------------------------------------
        with at(-5.40, 1.70, 0.0):
            kit.fence(geo, 10.80, 9, 0.58, timber=False)
        # Carved mid-panels inside each balustrade bay for richer temple stone detail
        with geo.assembly("wall"):
            bay_w = 10.80 / 9.0
            for bi in range(9):
                bx = -5.40 + (bi + 0.5) * bay_w
                box("slate2", bx, 1.70, 0.22, bay_w - 0.22, 0.09, 0.24)
                box("slate", bx, 1.66, 0.22, bay_w - 0.36, 0.05, 0.14)
            # Stone cliff plinth below balustrade
            box("rock", 0.0, 1.75, -0.65, 11.4, 0.45, 1.25)

        # ------------------------------------------------------------------
        # 4. Left Wooden Pavilion Wing (reusing kit.wall + kit.tiles + kit.lantern!)
        #    Positioned cleanly on the left (x = -5.5 .. -2.55) so eave & hanging
        #    lantern also peek cleanly into the 9:16 mobile frame!
        # ------------------------------------------------------------------
        with geo.assembly("floor"):
            # Slightly raised pavilion timber porch floor + 2 small stone steps down onto terrace
            box("wood", -4.15, 0.95, 0.04, 3.10, 1.75, 0.16)
            for k in range(5):
                box("honey" if k % 2 == 0 else "sand", -4.15, 0.26 + k * 0.34, 0.11, 3.04, 0.32, 0.06)
            # Porch edge stone steps facing center (+X) at x = -2.55
            box("slate2", -2.52, 0.72, 0.03, 0.26, 1.20, 0.10)
            box("edge", -2.36, 0.72, -0.01, 0.22, 1.24, 0.07)

        # Front-facing timber pavilion wall with glowing warm lattice windows!
        # Placed along X from x=-5.65 to x=-2.60 at y=+0.95 (facing -Y toward camera!)
        with at(-5.65, 0.95, 0.12):
            kit.wall(
                geo,
                3.05,
                posts=(0.12, 1.45, 2.95),
                windows=((0.78, 0.98), (2.20, 0.98)),
            )
            # Timber porch railing along front edge
            with at(0.0, -0.78, 0.0):
                kit.fence(geo, 2.95, 3, 0.36, timber=True)
            # Front open veranda columns supporting the curved tile eave
            with geo.assembly("wall"):
                for px in (0.12, 1.52, 2.95):
                    box("wood", px, -0.78, 0.92, 0.15, 0.15, 1.84)
                    box("slate", px, -0.78, 0.11, 0.21, 0.21, 0.22)
                    box("nut", px, -0.78, 1.66, 0.22, 0.22, 0.11)
                # Top front lintel beam
                box("wood", 1.52, -0.78, 1.76, 3.12, 0.18, 0.16)
                box("nut", 1.52, -0.78, 1.64, 3.06, 0.14, 0.08)

        # Swept curved charcoal tile roof over the pavilion (exact kit.tiles!)
        with at(-4.08, 0.56, 0.12):
            kit.tiles(geo, 3.72, 1.82, 1.02, 0.48, spacing=0.155, curl=0.11)

        # Hanging Red Paper Lantern mounted from the front-right pavilion pillar!
        # Note: kit.lantern uses grid(x, y, 1.331, angle), where grid negates y -> pass y=-0.12 for world y=+0.12!
        with at(-2.54, 0.14, 1.32):
            # Bracket sticking right (+X) cleanly past eave so entire red lantern + tassel hang in open air!
            with geo.assembly("lantern"):
                box("wood", 0.16, -0.04, 0.32, 0.44, 0.08, 0.07)
                with at(0.32, -0.04, 0.0):
                    cyl("iron", 0, 0, 0.26, 0.022, 0.15)
                    for s in (-1, 1):
                        cyl("wood", 0, 0, s * 0.20, 0.125, 0.072)
                        kit.hoop("wine", 0, 0, s * 0.14, 0.165, 0.014)
                    cyl("wine", 0, 0, -0.26, 0.018, 0.12)
                    lathe("red", 0, 0, -0.44, [(0.044, 0), (0.022, 0.12), (0.042, 0.16)])
                    with geo.assembly("lightbox"):
                        lathe(
                            "red",
                            0,
                            0,
                            0,
                            [
                                (0.105, -0.186),
                                (0.165, -0.138),
                                (0.200, -0.044),
                                (0.200, 0.044),
                                (0.165, 0.138),
                                (0.105, 0.186),
                            ],
                            16,
                        )
        lights.append({
            "kind": "paper_lamp",
            "pos": (-2.22, 0.10, 1.32),
            "color": (1.00, 0.54, 0.24),
            "radius": 3.10,
            "strength": 1.45,
        })
        # Warm glowing pavilion windows light pool
        lights.append({
            "kind": "window",
            "pos": (-3.45, 0.85, 1.15),
            "color": (1.00, 0.68, 0.34),
            "radius": 2.40,
            "strength": 0.95,
        })
        lights.append({
            "kind": "window",
            "pos": (-4.85, 0.85, 1.15),
            "color": (1.00, 0.68, 0.34),
            "radius": 2.10,
            "strength": 0.85,
        })

        # ------------------------------------------------------------------
        # 5. Right Mossy Stone Garden Lantern (exact land.lantern!)
        #    Placed at world (x=+2.60, y=+0.95, z=0) -> visible cleanly in BOTH Desktop & Mobile!
        # ------------------------------------------------------------------
        land.lantern(geo, 2.62, -0.98, 0.0, 0.88)
        lights.append({
            "kind": "stone_lamp",
            "pos": (2.62, 0.98, 0.78),
            "color": (1.00, 0.74, 0.38),
            "radius": 2.65,
            "strength": 1.15,
        })

    return geo, lights


def transform_leaf_builder(fb, offset: tuple[float, float, float], scale: float = 1.0, yaw: float = 0.0):
    """Transform a LeafBuilder / RockBuilder's vertices and normals into world space."""
    ox, oy, oz = offset
    rot = Matrix.Rotation(yaw, 3, "Z")
    verts = []
    for vx, vy, vz in fb.vertices:
        p = rot @ Vector((vx * scale, vy * scale, vz * scale))
        verts.append((p.x + ox, p.y + oy, p.z + oz))
    nrms = []
    for n in fb.normals:
        if n is None:
            nrms.append(None)
        else:
            nv = (rot @ Vector(n)).normalized()
            nrms.append((nv.x, nv.y, nv.z))
    return verts, list(fb.faces), list(fb.part_ids), list(fb.kinds), list(fb.colors), list(fb.inks), nrms


def build_v6_props() -> dict:
    """Build v6 approved Blender foliage & chiseled rocks oriented natively for our eye-level camera!"""
    # Bind eye-level camera basis into v6 foliage builders so leaf clusters shingle straight toward camera!
    bfb.CAM_FWD = CAM_FWD
    bfb.CAM_RIGHT = CAM_RIGHT
    bfb.CAM_UP = CAM_UP
    baf.CAM_FWD = CAM_FWD
    baf.CAM_RIGHT = CAM_RIGHT
    baf.CAM_UP = CAM_UP

    all_v = []
    all_f = []
    all_pid = []
    all_kind = []
    all_col = []
    all_ink = []
    all_nrm = []
    all_is_rock = []
    all_is_tree = []
    all_is_low = []
    pid_base = 1000

    def append_fb(fb, offset, scale=1.0, yaw=0.0, is_rock=False, is_tree=False, is_low=False):
        nonlocal pid_base
        v, f, pids, kinds, cols, inks, nrms = transform_leaf_builder(fb, offset, scale=scale, yaw=yaw)
        v_off = len(all_v)
        all_v.extend(v)
        for tri in f:
            all_f.append((tri[0] + v_off, tri[1] + v_off, tri[2] + v_off))
        for p in pids:
            all_pid.append(p + pid_base)
        all_kind.extend(kinds)
        all_col.extend(cols)
        all_ink.extend(inks)
        all_nrm.extend(nrms)
        n_f = len(f)
        all_is_rock.extend([is_rock] * n_f)
        all_is_tree.extend([is_tree] * n_f)
        all_is_low.extend([is_low] * n_f)
        pid_base += (max(pids) + 10) if pids else 10

    def append_geo_trunk(geo, offset, scale=1.0, yaw=0.0, is_tree=True):
        """Append a Geometry trunk (from land.maple / land.pine) directly into the 3D prop batch."""
        nonlocal pid_base
        ox, oy, oz = offset
        rot = Matrix.Rotation(yaw, 3, "Z")
        v_off = len(all_v)
        for vx, vy, vz in geo.vertices:
            p = rot @ Vector((vx * scale, vy * scale, vz * scale))
            all_v.append((p.x + ox, p.y + oy, p.z + oz))
        for fi, poly in enumerate(geo.faces):
            # Triangulate polygon
            for k in range(1, len(poly) - 1):
                all_f.append((poly[0] + v_off, poly[k] + v_off, poly[k + 1] + v_off))
                all_pid.append(pid_base + int(geo.parts[fi]))
                all_kind.append("bark")
                all_col.append((136, 72, 50))
                all_ink.append((54, 24, 26))
                all_nrm.append(None)
                all_is_rock.append(False)
                all_is_tree.append(is_tree)
                all_is_low.append(False)
        pid_base += 500

    # 1. Right Gnarled Crimson Maple (exact v6 build_maple_geometry + its 3D trunk!)
    maple_geo = Geometry(0)
    crowns_m = []
    def cap_m(x, y, z, w, *args):
        crowns_m.append((tuple(d.frame @ Vector((x, y, z))), w * d.frame.to_scale().x))
    with patch.object(d, "mesh", maple_geo.mesh), patch.object(land, "foliage", cap_m):
        land.maple(maple_geo, 0, 0, 0, 1.039)
    fb_maple, _ = bfb.build_maple_geometry()
    # Place rooted at right terrace corner (x=3.68, y=1.35, z=-0.04) so lush crimson boughs frame BOTH desktop & mobile!
    append_geo_trunk(maple_geo, (3.68, 1.35, -0.04), scale=1.26, yaw=0.40, is_tree=True)
    append_fb(fb_maple, (3.68, 1.35, -0.04), scale=1.26, yaw=0.40, is_tree=True)

    # 2. Right Foreground Segmented Bamboo Grove (exact v6 build_bamboo_geometry!)
    fb_bamboo, _ = baf.build_bamboo_geometry()
    append_fb(fb_bamboo, (4.35, -0.25, -0.08), scale=1.08, yaw=0.0, is_tree=True)
    # Second bamboo tuft peeking softly behind far-left pavilion
    append_fb(fb_bamboo, (-4.95, 2.20, -0.20), scale=1.02, yaw=0.25, is_tree=True)

    # 3. Mountain Pines rising behind the balustrade cliff (left & far right!)
    pine_geo = Geometry(0)
    with patch.object(d, "mesh", pine_geo.mesh), patch.object(land, "foliage", lambda *a: None):
        land.pine(pine_geo, 0, 0, 0, 1.0)
    fb_pine, _ = baf.build_pine_geometry(0)
    append_geo_trunk(pine_geo, (-2.15, 2.48, -1.25), scale=1.05, yaw=-0.20, is_tree=True)
    append_fb(fb_pine, (-2.15, 2.48, -1.25), scale=1.05, yaw=-0.20, is_tree=True)

    fb_pine_sm, _ = baf.build_pine_geometry(1)
    append_fb(fb_pine_sm, (4.75, 2.35, -0.95), scale=1.05, yaw=0.15, is_tree=True)

    # 4. Chiseled v6 Blender Rocks + Boxwood + Ferns + Wildflowers tucked at corners
    rb_garden, _ = brb.build_rock_spec("garden_rock")
    rb_med, z0_med = brb.build_rock_spec("boulder_medium")
    fb_box, _ = bfb.build_box_geometry()
    fb_fern, _ = baf.build_fern_geometry()
    fb_grass, _ = bfb.build_grass_geometry()
    fb_fl_w, _ = baf.build_flower_geometry("white")
    fb_fl_p, _ = baf.build_flower_geometry("pink")

    # Right garden corner around stone lantern & maple base
    append_fb(rb_garden, (3.28, 1.18, -0.02), scale=1.05, yaw=0.25, is_rock=True)
    append_fb(fb_box, (3.42, 0.72, 0.0), scale=1.08, yaw=0.0, is_low=True)
    append_fb(fb_fern, (2.98, 0.56, 0.0), scale=1.0, yaw=0.0, is_low=True)
    append_fb(fb_fl_p, (3.65, 0.42, 0.0), scale=1.0, yaw=0.0, is_low=True)

    # Left garden accent tucked beside pavilion steps & front left cheek wall
    append_fb(fb_box, (-2.90, -0.68, 0.0), scale=0.95, yaw=0.0, is_low=True)
    append_fb(fb_fl_w, (-2.55, -0.95, 0.0), scale=0.95, yaw=0.0, is_low=True)
    append_fb(rb_med, (-4.10, -1.05, -z0_med - 0.04), scale=0.88, yaw=-0.30, is_rock=True)
    append_fb(fb_grass, (-3.45, -1.18, 0.0), scale=0.95, yaw=0.0, is_low=True)
    append_fb(fb_grass, (3.20, -1.10, 0.0), scale=0.95, yaw=0.0, is_low=True)

    return {
        "vertices": all_v,
        "faces": all_f,
        "part_ids": np.asarray(all_pid, np.int32),
        "kinds": np.asarray(all_kind),
        "colors": np.asarray(all_col, np.uint8),
        "inks": np.asarray(all_ink, np.uint8),
        "normals": all_nrm,
        "is_rock": np.asarray(all_is_rock, bool),
        "is_tree": np.asarray(all_is_tree, bool),
        "is_low": np.asarray(all_is_low, bool),
    }


def render_camera(
    name: str,
    W: int,
    H: int,
    scale_px: float,
    origin_uv: tuple[float, float],
    arch_geo: Geometry,
    arch_tree: BVHTree,
    props: dict,
    props_tree: BVHTree,
    lights: list[dict],
) -> Path:
    """Orthographic front-facing pixel-center raycast producing exact lit.glsl G-buffer."""
    u0, v0 = origin_uv
    print(f"Raycasting {name} ({W}x{H}, scale={scale_px} px/u)...", flush=True)

    # Precompute arch metadata arrays
    arch_parts = np.asarray(arch_geo.parts, np.int32)
    arch_mat_idx, arch_kinds_raw, _ = zip(*arch_geo.tags)
    arch_mat_idx = np.asarray(arch_mat_idx, np.int32)
    arch_kinds_arr = np.asarray(arch_kinds_raw)
    arch_mat_names = np.asarray(list(rp.INDEX))[arch_mat_idx]
    arch_groups = np.asarray(arch_geo.groups)

    # Output buffers
    live = np.zeros((H, W), bool)
    src_is_prop = np.zeros((H, W), bool)
    hit_dist = np.full((H, W), 1e9, np.float32)
    hit_pos = np.zeros((H, W, 3), np.float32)
    hit_nrm = np.zeros((H, W, 3), np.float32)
    hit_face = np.full((H, W), -1, np.int32)

    # Ray origin plane at d_cam = -14.0 along CAM_RAY (far in front of all scene geometry)
    # Screen (u, v) -> world offset: right * (u - u0)/S + up * (v0 - v)/S - CAM_RAY * 14.0
    D_START = 14.0
    inv_s = 1.0 / scale_px

    # 1) Cast against architecture BVH
    for row in range(H):
        sv = (v0 - (row + 0.5)) * inv_s
        base_y = CAM_UP.y * sv - CAM_RAY.y * D_START
        base_z = CAM_UP.z * sv - CAM_RAY.z * D_START
        for col in range(W):
            su = ((col + 0.5) - u0) * inv_s
            orig = Vector((su, base_y, base_z))
            pt, nrm, fi, dist = arch_tree.ray_cast(orig, CAM_RAY)
            if fi is not None:
                live[row, col] = True
                hit_dist[row, col] = dist
                hit_pos[row, col] = (pt.x, pt.y, pt.z)
                nv = -nrm if nrm.dot(CAM_RAY) > 0 else nrm
                hit_nrm[row, col] = (nv.x, nv.y, nv.z)
                hit_face[row, col] = fi

    # 2) Cast against v6 foliage & rock BVH, keeping closer hit
    p_nrms = props["normals"]
    for row in range(H):
        sv = (v0 - (row + 0.5)) * inv_s
        base_y = CAM_UP.y * sv - CAM_RAY.y * D_START
        base_z = CAM_UP.z * sv - CAM_RAY.z * D_START
        for col in range(W):
            su = ((col + 0.5) - u0) * inv_s
            orig = Vector((su, base_y, base_z))
            pt, nrm, fi, dist = props_tree.ray_cast(orig, CAM_RAY)
            if fi is not None and dist < hit_dist[row, col]:
                live[row, col] = True
                src_is_prop[row, col] = True
                hit_dist[row, col] = dist
                hit_pos[row, col] = (pt.x, pt.y, pt.z)
                cn = p_nrms[fi]
                if cn is not None:
                    hit_nrm[row, col] = cn
                else:
                    nv = -nrm if nrm.dot(CAM_RAY) > 0 else nrm
                    hit_nrm[row, col] = (nv.x, nv.y, nv.z)
                hit_face[row, col] = fi

    # 3) Shade albedo, 1px pixel ink outlines, joint lines, emission, and material IDs!
    albedo = np.zeros((H, W, 4), np.uint8)
    emission = np.zeros((H, W, 3), np.uint8)
    mat_id = np.zeros((H, W), np.uint8)
    flags = np.zeros((H, W), np.uint8)  # bit0=floor, bit1=tree, bit2=low_plant, bit3=custom_leaf, bit4=custom_rock

    arch_mask = live & ~src_is_prop
    prop_mask = live & src_is_prop

    # --- Architecture pigment + 1px ink/joint strokes (matching surfaces_v8.py!) ---
    if arch_mask.any():
        af = np.where(arch_mask, hit_face, 0)
        part = arch_parts[af]
        p_mat = arch_mat_idx[part]
        p_kind = arch_kinds_arr[part]
        p_mat_name = arch_mat_names[part]
        p_group = arch_groups[part]

        ns = SimpleNamespace(
            live=arch_mask,
            pos=hit_pos,
            mat=p_mat,
            kind=p_kind,
            material=p_mat_name,
            group=p_group,
            variant=0,
        )
        base_rgb = pigment(ns)  # float [0..255]

        # Crisp 1px silhouette ink & stone/wood joint lines using hit depth & part boundaries!
        ink = np.zeros((H, W), bool)
        joint = np.zeros((H, W), bool)
        is_floor = np.isin(p_kind, ["floor", "stairs_down"])
        for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            o_live = np.roll(arch_mask, (dy, dx), axis=(0, 1))
            o_part = np.roll(part, (dy, dx), axis=(0, 1))
            o_dist = np.roll(hit_dist, (dy, dx), axis=(0, 1))
            o_nz = np.roll(hit_nrm[..., 2], (dy, dx), axis=(0, 1))
            # Outer silhouette against sky
            ink |= arch_mask & ~o_live
            # Depth step jump between distinct architectural parts (closer occluder draws crisp ink)
            diff = arch_mask & o_live & (part != o_part)
            djump = o_dist - hit_dist
            ink |= diff & (djump > 0.14)
            # Flush stone slab / plank / step joints
            joint |= diff & (part > o_part) & (np.abs(djump) <= 0.14)
            # Top-to-front crease on steps & rails
            joint |= arch_mask & o_live & (part == o_part) & (hit_nrm[..., 2] < 0.45) & (o_nz > 0.85) & ~is_floor

        # Zero-border cleanup on screen edges
        ink[0, :] = ink[-1, :] = ink[:, 0] = ink[:, -1] = False
        ink = px.thin(ink)
        ink &= ~px.isolated(ink)
        joint = px.thin(joint & ~ink)

        base_rgb[joint & is_floor] *= 0.78
        base_rgb[joint & ~is_floor] *= 0.64
        base_rgb[ink] *= [0.38, 0.37, 0.43]

        albedo[arch_mask, :3] = np.clip(np.rint(base_rgb[arch_mask]), 0, 255).astype(np.uint8)
        albedo[arch_mask, 3] = 255

        # Emissive windows, red paper lantern globe & stone garden lantern core!
        em_pane = arch_mask & (p_mat_name == "pane")
        em_stone_lamp = arch_mask & (p_mat_name == "paper") & (p_kind == "stone_lamp")
        em_paper_lamp = arch_mask & (p_kind == "lightbox")
        emission[em_pane] = (145, 112, 66)
        emission[em_stone_lamp] = (188, 140, 62)
        emission[em_paper_lamp] = (232, 92, 34)

        # Assign exact lit.glsl mat_id per pixel
        ys_a, xs_a = np.where(arch_mask)
        for y, x in zip(ys_a, xs_a):
            mn = p_mat_name[y, x]
            kn = p_kind[y, x]
            mat_id[y, x] = mat_id_from_arch(mn, kn)
            if kn in ("floor", "stairs_down"):
                flags[y, x] |= 1  # floor receiver

    # --- v6 Foliage & Chiseled Rock colors + same-hue 1px outlines + shadow crevices ---
    if prop_mask.any():
        pf = np.where(prop_mask, hit_face, 0)
        p_col = props["colors"][pf].astype(np.float32)
        p_ink = props["inks"][pf].astype(np.float32)
        p_pid = props["part_ids"][pf]
        p_knd = props["kinds"][pf]
        p_rk = props["is_rock"][pf]
        p_tr = props["is_tree"][pf]
        p_lw = props["is_low"][pf]

        # Subtle bark ridge shading on maple/pine trunks
        is_bark = prop_mask & (p_knd == "bark")
        if is_bark.any():
            bx, by, bz = hit_pos[..., 0], hit_pos[..., 1], hit_pos[..., 2]
            ridge = fx.noise((bx + by) * 18.0 + 0.5 * np.sin(bz * 7.0), bz * 3.5, 53)
            bark_pal = np.array([[102, 50, 57], [147, 75, 54], [178, 105, 67]], np.float32)
            p_col[is_bark] = bark_pal[np.digitize(ridge[is_bark], [0.34, 0.70])]

        # Crisp 1px outer silhouette & shadow-side overlapping cluster crevice outlines
        p_outer = np.zeros((H, W), bool)
        p_crev = np.zeros((H, W), bool)
        for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            o_pm = np.roll(prop_mask, (dy, dx), axis=(0, 1))
            o_pid = np.roll(p_pid, (dy, dx), axis=(0, 1))
            o_dist = np.roll(hit_dist, (dy, dx), axis=(0, 1))
            p_outer |= prop_mask & ~o_pm
            # Only outline shadow-side (down/right) overlaps with meaningful depth jump -> zero stained-glass loops!
            if dy >= 0 and dx >= 0:
                p_crev |= prop_mask & o_pm & (p_pid != o_pid) & ((o_dist - hit_dist) > 0.085)

        p_outer[0, :] = p_outer[-1, :] = p_outer[:, 0] = p_outer[:, -1] = False
        p_outer = px.thin(p_outer)
        p_crev = px.thin(p_crev & ~p_outer)

        p_col[p_crev] = p_col[p_crev] * 0.45 + p_ink[p_crev] * 0.55
        p_col[p_outer] = p_ink[p_outer]

        albedo[prop_mask, :3] = np.clip(np.rint(p_col[prop_mask]), 0, 255).astype(np.uint8)
        albedo[prop_mask, 3] = 255

        # Material IDs & custom flags
        ys_p, xs_p = np.where(prop_mask)
        for y, x in zip(ys_p, xs_p):
            kn = p_knd[y, x]
            if p_rk[y, x]:
                if kn in ("leaf", "moss"):
                    mat_id[y, x] = MAT_LEAF
                    flags[y, x] |= 8  # custom_leaf
                else:
                    mat_id[y, x] = MAT_STONE
                    flags[y, x] |= 16  # custom_rock
            elif kn in ("bark", "twig"):
                mat_id[y, x] = MAT_WOOD
            elif kn == "petal":
                mat_id[y, x] = MAT_PETAL
                flags[y, x] |= 8
            else:
                mat_id[y, x] = MAT_LEAF
                flags[y, x] |= 8
            if p_tr[y, x]:
                flags[y, x] |= 2
            if p_lw[y, x]:
                flags[y, x] |= 4

    # Project light 3D positions into screen space for Pass 8 LAMP!
    light_proj = []
    for L in lights:
        lx, ly, lz = L["pos"]
        lu = u0 + lx * scale_px
        lv = v0 - (lz * COS_P + ly * SIN_P) * scale_px
        light_proj.append({**L, "uv": (lu, lv), "radius_px": L["radius"] * scale_px})

    out_npz = OUT_DIR / f"gbuf_{name}.npz"
    np.savez_compressed(
        out_npz,
        albedo=albedo,
        normal=hit_nrm,
        pos=hit_pos,
        dist=hit_dist,
        mat_id=mat_id,
        emission=emission,
        flags=flags,
        scale_px=np.float32(scale_px),
        origin_uv=np.asarray(origin_uv, np.float32),
        pitch=np.float32(PITCH),
        lights_json=np.asarray([str(light_proj)]),
    )
    # Save quick raw unlit albedo preview for immediate visual verification
    Image.fromarray(albedo).save(OUT_DIR / f"raw_albedo_{name}.png")
    print(f"Saved {out_npz} ({live.sum()} covered pixels, {len(light_proj)} lights)", flush=True)
    return out_npz


def main():
    print("Building architecture geometry from existing nh.soluna kits...", flush=True)
    arch_geo, lights = build_architecture()
    arch_tree = BVHTree.FromPolygons(arch_geo.vertices, arch_geo.faces)
    print(f"Arch: {len(arch_geo.vertices)} verts, {len(arch_geo.faces)} faces", flush=True)

    print("Building v6 Blender foliage & chiseled rocks...", flush=True)
    props = build_v6_props()
    props_tree = BVHTree.FromPolygons(props["vertices"], props["faces"])
    print(f"Props: {len(props['vertices'])} verts, {len(props['faces'])} faces", flush=True)

    # 1. Desktop Wide 800x450 (2x -> 1600x900)
    render_camera("desktop", 800, 450, scale_px=82.0, origin_uv=(400.0, 326.0), arch_geo=arch_geo, arch_tree=arch_tree, props=props, props_tree=props_tree, lights=lights)

    # 2. Mobile Portrait 378x672 (2x -> 756x1344) — exact same 3D scene framed cleanly for portrait!
    render_camera("mobile", 378, 672, scale_px=64.0, origin_uv=(189.0, 392.0), arch_geo=arch_geo, arch_tree=arch_tree, props=props, props_tree=props_tree, lights=lights)

    print("DONE building eye-level Blender stage G-buffers!", flush=True)


if __name__ == "__main__":
    main()
