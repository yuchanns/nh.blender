"""Build ALL remaining 3D pixel-art foliage props in Blender using the exact v5 chiseled/shingled craft:
  jade, fern, herb, grass_small, flowers_{white,pink,red,lily}, pine, pine_small, ginkgo, bamboo.
Combined with already-built maple, box, grass + chiseled rocks, EVERY plant & rock in level1 is 3D Blender pixel art!
"""

import json
import math
import os
import random
import sys
from math import cos, pi, sin, sqrt, tau
from pathlib import Path
from unittest.mock import patch

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "map"))
if os.environ.get("XIAN8_PACKAGES"):
    sys.path.append(os.environ["XIAN8_PACKAGES"])
sys.path.insert(0, str(Path(__file__).resolve().parent))

try:
    from PIL import Image
except ImportError:
    Image = None
from atlas_v8 import HALF, PIXEL, RISE, UNIT, ZERO, encode, phase_origin
from effects_v8 import repair
from render import px
from render_v8 import Geometry
from scenery import d, land
from surfaces_v8 import RAY, decorate, raster
import build_foliage_blender as bfb

OUT_DIR = Path(__file__).resolve().parents[2] / "build/v6_sprites"
CAM_FWD = bfb.CAM_FWD
CAM_RIGHT = bfb.CAM_RIGHT
CAM_UP = bfb.CAM_UP
LeafBuilder = bfb.LeafBuilder
basis_from_up_and_dir = bfb.basis_from_up_and_dir
fibonacci_hemisphere = bfb.fibonacci_hemisphere


def add_cupped_blossom(fb, center, radius, tilt_vec, petal_rgb, petal_ink, center_rgb, pid_base, bough_id=1):
    """Add a 3D 5-petal cupped flower blossom + raised stamen center dome (~6x5 px native!)."""
    c = Vector(center)
    up = tilt_vec.normalized()
    # Pick stable horizontal direction for petal 0
    rot_f = basis_from_up_and_dir(up, CAM_RIGHT)

    # 5 cupped petals arranged radially around center, each tilted upward ~32 deg like a shallow cup!
    for k in range(5):
        ang = k * tau / 5.0 + 0.25
        prot = rot_f @ Matrix.Rotation(ang, 3, "Z") @ Matrix.Rotation(-0.48, 3, "Y")
        # Each petal is a plump rounded-tip sculpted diamond slightly offset from center
        p_off = prot @ Vector((radius * 0.52, 0.0, 0.0))
        # Real 3D petal normal tilts inward/upward like a flower cup so sun-side petals glow & far petals shade!
        p_macro = (rot_f @ Vector((cos(ang) * 0.45, sin(ang) * 0.45, 0.90))).normalized()
        fb.add_sculpted_teardrop_leaf(
            c + p_off,
            prot,
            length=radius * 1.15,
            width=radius * 0.92,
            thickness=radius * 0.26,
            pid=pid_base,
            rgb=petal_rgb,
            ink=petal_ink,
            macro_nrm=p_macro,
            bough_id=bough_id,
            macro_weight=0.55,
            tip_bright=1.08,
            base_dark=0.86,
        )

    # Raised stamen center button (1-2 bright pixels in the heart of the blossom!)
    c_pid = fb.new_part()
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=1, radius=radius * 0.36)
    cc = c + up * (radius * 0.16)
    for v in bm.verts:
        v.co = cc + Vector((v.co.x, v.co.y, v.co.z * 0.7))
    bm.faces.ensure_lookup_table()
    for f in bm.faces:
        pts = [v.co.copy() for v in f.verts]
        fb.add_poly(pts, c_pid, "leaf", center_rgb, petal_ink, up, bough_id=bough_id)
    bm.free()


def build_jade_geometry():
    """Cool jade-teal layered Chinese garden shrub (~34x27 px, shingled teardrop leaves, ZERO cotton ball!)."""
    rng = random.Random(20261301)
    fb = LeafBuilder("jade_shrub")

    ink = (18, 51, 51)        # #123333 deep jade-teal ink
    core_rgb = (28, 72, 62)   # recessed deep jade interior
    # xian7 jade palette (123333 1c5046 2c7252 4d965e 8abb69)
    leaf_swatches = [
        (56, 128, 88),   # rich jade green
        (72, 142, 92),   # sunlit jade leaf
        (46, 114, 82),   # deeper cool jade
        (64, 134, 88),   # balanced jade
        (84, 152, 96),   # fresh shoot highlight
    ]

    rx, ry, rz = 0.30, 0.28, 0.24
    cz = 0.20

    core_pid = fb.new_part()
    fb.add_core_ellipsoid(
        (-CAM_FWD.x * rx * 0.14, -CAM_FWD.y * ry * 0.14, cz - 0.04),
        rx * 0.66, ry * 0.66, rz * 0.54,
        core_pid, core_rgb, ink, bough_id=1, subdiv=2,
    )

    dirs = fibonacci_hemisphere(46, z_min=-0.38, z_max=0.92)
    crown_caps = [
        Vector((-0.22,  0.20, 0.95)).normalized(),
        Vector(( 0.22,  0.20, 0.95)).normalized(),
        Vector(( 0.12, -0.24, 0.95)).normalized(),
        Vector((-0.16, -0.20, 0.96)).normalized(),
        Vector(( 0.00,  0.00, 1.00)).normalized(),
        (CAM_FWD * 0.58 + Vector((0.0, 0.0, 0.80))).normalized(),
        (CAM_FWD * 0.55 - CAM_RIGHT * 0.25 + Vector((0.0, 0.0, 0.78))).normalized(),
        (CAM_FWD * 0.55 + CAM_RIGHT * 0.25 + Vector((0.0, 0.0, 0.76))).normalized(),
        (CAM_FWD * 0.70 + Vector((0.0, 0.0, 0.52))).normalized(),
    ]
    for dvec, is_cap in [(dv, False) for dv in dirs] + [(dv, True) for dv in crown_caps]:
        if not is_cap and dvec.dot(CAM_FWD) < -0.52 and dvec.z < 0.18:
            continue
        jvec = (dvec + Vector((rng.uniform(-0.09, 0.09), rng.uniform(-0.09, 0.09), rng.uniform(-0.07, 0.07)))).normalized()
        r_scale = rng.uniform(0.92, 1.02) if is_cap else rng.uniform(0.84, 1.02)
        lx, ly, lz = jvec.x * rx * r_scale, jvec.y * ry * r_scale, cz + jvec.z * rz * r_scale
        surf_n = Vector((jvec.x / rx, jvec.y / ry, jvec.z / rz)).normalized()
        leaf_up = (surf_n * 0.70 + Vector((0, 0, 0.26)) + CAM_FWD * 0.18).normalized()
        tip_dir = (Vector((rng.uniform(-0.6, 0.6), rng.uniform(-0.6, 0.6), 0.35)).normalized()
                   if is_cap else Vector((jvec.x, jvec.y, 0.45 if jvec.z > 0.28 else -0.32)).normalized())
        rot = basis_from_up_and_dir(leaf_up, tip_dir) @ Matrix.Rotation(rng.uniform(-0.26, 0.26), 3, "Z")
        sc = rng.uniform(0.88, 1.12)
        elev_tint = 0.88 + 0.18 * max(0.0, (jvec.z + 0.35) / 1.30)
        rgb = tuple(min(255, max(0, int(c * elev_tint))) for c in rng.choice(leaf_swatches))
        fb.add_sculpted_teardrop_leaf(
            (lx, ly, lz), rot,
            length=0.148 * sc, width=0.100 * sc, thickness=0.040 * sc,
            pid=fb.new_part(), rgb=rgb, ink=ink, macro_nrm=surf_n,
            bough_id=1, macro_weight=0.44, tip_bright=1.09, base_dark=0.86,
        )
    return fb, None


def build_herb_geometry():
    """Crisp layered 3D botanical herb rosette (~20x13 px) — replaces that hollow flat ring!"""
    rng = random.Random(20261302)
    fb = LeafBuilder("herb_rosette")

    ink = (32, 60, 44)        # #203c2f deep forest ink
    core_rgb = (46, 78, 48)
    # xian7 herb palette (203c2f 375c37 557c35 88a338 bdd353)
    swatches = [(96, 134, 54), (116, 148, 56), (82, 118, 50), (128, 158, 60)]

    # Compact grounded heart
    fb.add_core_ellipsoid((0.0, 0.0, 0.05), 0.11, 0.10, 0.05, fb.new_part(), core_rgb, ink, subdiv=1)

    # Outer whorl (7 broad rosette leaves fanning out flat-to-slightly-upward)
    for i in range(7):
        ang = i * tau / 7.0 + 0.3 + rng.uniform(-0.15, 0.15)
        r = 0.105
        lx, ly, lz = cos(ang) * r, sin(ang) * r, 0.055
        surf_n = Vector((cos(ang) * 0.35, sin(ang) * 0.35, 0.92)).normalized()
        tip_dir = Vector((cos(ang), sin(ang), 0.18)).normalized()
        rot = basis_from_up_and_dir(surf_n, tip_dir)
        fb.add_sculpted_teardrop_leaf(
            (lx, ly, lz), rot,
            length=0.145 * rng.uniform(0.92, 1.08), width=0.095, thickness=0.028,
            pid=fb.new_part(), rgb=rng.choice(swatches), ink=ink, macro_nrm=surf_n,
            macro_weight=0.40, tip_bright=1.10, base_dark=0.82,
        )

    # Inner upright tender crown whorl (5 smaller raised leaves)
    for i in range(5):
        ang = i * tau / 5.0 + 0.7 + rng.uniform(-0.15, 0.15)
        r = 0.048
        lx, ly, lz = cos(ang) * r, sin(ang) * r, 0.095
        surf_n = Vector((cos(ang) * 0.25, sin(ang) * 0.25, 0.96)).normalized()
        tip_dir = Vector((cos(ang), sin(ang), 0.55)).normalized()
        rot = basis_from_up_and_dir(surf_n, tip_dir)
        fb.add_sculpted_teardrop_leaf(
            (lx, ly, lz), rot,
            length=0.110, width=0.075, thickness=0.024,
            pid=fb.new_part(), rgb=rng.choice(swatches), ink=ink, macro_nrm=surf_n,
            macro_weight=0.38, tip_bright=1.12, base_dark=0.84,
        )
    return fb, None


def build_fern_geometry():
    """Graceful arching 3D serrated fern fronds (~24x15 px) radiating from a dark forest center."""
    rng = random.Random(20261303)
    fb = LeafBuilder("fern_clump")

    ink = (25, 57, 41)        # #193929 deep fern ink
    swatches = [(76, 122, 52), (96, 138, 56), (64, 108, 48), (110, 148, 58)]

    # 7 arching fronds fanning gracefully outward across the camera view
    frond_specs = [
        # (ang_deg_world, length, arch_h, scale)
        (-155, 0.25, 0.14, 0.96),
        (-112, 0.27, 0.17, 1.02),
        ( -62, 0.24, 0.16, 0.96),
        ( -15, 0.26, 0.15, 1.00),
        (  32, 0.27, 0.17, 1.04),
        (  80, 0.25, 0.15, 0.96),
        ( 138, 0.24, 0.14, 0.94),
    ]
    for deg, flen, fh, sc in frond_specs:
        ang = math.radians(deg)
        fdir = Vector((cos(ang), sin(ang), 0.0))
        side = Vector((-sin(ang), cos(ang), 0.0))
        pid = fb.new_part()
        col = rng.choice(swatches)
        # 4 stepped leaflet pairs along the arching spine -> crisp serrated fern silhouette!
        for k, t in enumerate((0.20, 0.44, 0.68, 0.92)):
            p_spine = fdir * (flen * t) + Vector((0.0, 0.0, fh * sin(t * pi * 0.72) + 0.02))
            # Frond normal curves from shaded center to sunlit arching upper crest to drooping tip
            n_up = (fdir * (0.35 * (t - 0.35)) + Vector((0.0, 0.0, 0.92)) + CAM_FWD * 0.15).normalized()
            l_scale = (1.0 - 0.42 * abs(t - 0.42)) * sc
            # Central blade segment + notched side pinnae
            rot_c = basis_from_up_and_dir(n_up, (fdir + Vector((0, 0, 0.35 - 0.6 * t))).normalized())
            c_col = tuple(min(255, int(v * (0.82 + 0.26 * t))) for v in col)
            fb.add_sculpted_teardrop_leaf(
                p_spine, rot_c,
                length=0.105 * l_scale, width=0.092 * l_scale, thickness=0.022,
                pid=pid, rgb=c_col, ink=ink, macro_nrm=n_up,
                macro_weight=0.42, tip_bright=1.08, base_dark=0.84,
            )
    return fb, None


def build_grass_small_geometry():
    """Compact 5-blade arching 3D grass tuft (~15x10 px)."""
    rng = random.Random(20261304)
    fb = LeafBuilder("grass_small_tuft")

    ink = (42, 62, 28)
    swatches = [(122, 148, 52), (138, 162, 58), (110, 136, 48), (146, 168, 60)]
    specs = [
        (-0.055, -0.03, -0.036, 0.130, -0.062, -0.03, 0.048, 0.94),
        (-0.024, -0.04, -0.015, 0.185, -0.042, -0.01, 0.050, 1.02),
        ( 0.012, -0.04,  0.012, 0.195,  0.030, -0.01, 0.050, 1.05),
        ( 0.052, -0.03,  0.034, 0.135,  0.062, -0.03, 0.048, 0.94),
        (-0.008,  0.04, -0.016, 0.118, -0.034,  0.04, 0.048, 0.98),
    ]
    for ro, fo, lx, h, ax, dl, wb, tint in specs:
        base = CAM_RIGHT * ro + CAM_FWD * fo
        base.z = 0.0
        rgb = tuple(min(255, max(0, int(c * tint))) for c in rng.choice(swatches))
        fb.add_grass_blade(base, lx, h, ax, dl, wb, fb.new_part(), rgb, ink)
    return fb, None


def build_flower_geometry(color_name):
    """3D layered botanical flower cluster (~22x19 px): sculpted leafy rosette + 3-4 3D cupped blossoms!"""
    seed_map = {"white": 20261311, "pink": 20261312, "red": 20261313, "lily": 20261314}
    rng = random.Random(seed_map[color_name])
    fb = LeafBuilder(f"flowers_{color_name}")

    leaf_ink = (26, 56, 38)
    leaf_swatches = [(80, 120, 48), (98, 136, 52), (68, 108, 44), (108, 144, 56)]

    flower_styles = {
        # (petal_rgb, petal_ink, center_rgb, n_blooms, tall)
        "white": ((236, 232, 206), (88, 86, 56),  (242, 186, 58), 3, False),
        "pink":  ((238, 114, 152), (112, 34, 66), (252, 214, 96), 3, False),
        "red":   ((232, 72, 54),   (108, 32, 46), (255, 206, 76), 3, False),
        "lily":  ((248, 146, 44),  (118, 52, 26), (138, 48, 22),  3, True),
    }
    p_rgb, p_ink, c_rgb, _, is_lily = flower_styles[color_name]

    # Compact dark-green base core
    fb.add_core_ellipsoid((0.0, 0.0, 0.06), 0.11, 0.10, 0.06, fb.new_part(), (46, 76, 42), leaf_ink, subdiv=1)

    # 8 sculpted 3D base rosette leaves framing the flowers
    n_leaves = 8
    for i in range(n_leaves):
        ang = i * tau / n_leaves + rng.uniform(-0.18, 0.18)
        r = 0.115
        lx, ly, lz = cos(ang) * r, sin(ang) * r, 0.075
        surf_n = Vector((cos(ang) * 0.42, sin(ang) * 0.42, 0.88)).normalized()
        tip_dir = Vector((cos(ang), sin(ang), 0.35 if is_lily else 0.18)).normalized()
        rot = basis_from_up_and_dir(surf_n, tip_dir)
        fb.add_sculpted_teardrop_leaf(
            (lx, ly, lz), rot,
            length=0.160 if is_lily else 0.140,
            width=0.076 if is_lily else 0.092,
            thickness=0.028,
            pid=fb.new_part(), rgb=rng.choice(leaf_swatches), ink=leaf_ink,
            macro_nrm=surf_n, macro_weight=0.40, tip_bright=1.10, base_dark=0.82,
        )

    # 3 staggered 3D cupped blossoms rising cleanly above the leaves (fuller ~7x6 px blooms!)
    z_boost = 0.06 if is_lily else 0.0
    bloom_specs = [
        # (right_off, fwd_off, z_h, radius, tilt_toward_cam_left)
        (-0.084, -0.01, 0.185 + z_boost, 0.082, Vector((-0.26, 0.14, 0.90)) + CAM_FWD * 0.36),
        ( 0.012, -0.03, 0.258 + z_boost, 0.090, Vector((-0.08, 0.10, 0.95)) + CAM_FWD * 0.42),
        ( 0.088,  0.03, 0.175 + z_boost, 0.080, Vector(( 0.24,-0.10, 0.88)) + CAM_FWD * 0.38),
    ]
    for ro, fo, zh, brad, tilt in bloom_specs:
        pos_b = CAM_RIGHT * ro + CAM_FWD * fo + Vector((0.0, 0.0, zh))
        add_cupped_blossom(fb, pos_b, brad, tilt, p_rgb, p_ink, c_rgb, fb.new_part(), bough_id=2)

    return fb, None


def build_pine_geometry(variant=0):
    """Gnarled Chinese pine (迎客松) trunk + flat-topped layered 3D pine-needle cloud pads!"""
    geo = Geometry(variant)
    crowns = []

    def capture_crown(x, y, z, w, *args):
        pos = tuple(d.frame @ Vector((x, y, z)))
        crowns.append((pos, w * d.frame.to_scale().x))

    with patch.object(d, "mesh", geo.mesh), patch.object(land, "foliage", capture_crown):
        land.pine(geo, 0, 0, 0, 0.81 if variant else 0.97, bool(variant))

    p_trunk = raster(geo, 0)
    trunk_px = decorate(p_trunk, False)

    rng = random.Random(20261321 + variant * 17)
    fb = LeafBuilder(f"pine_{variant}")

    # xian7 pine palette (0f2b36 133e42 195b51 308264 69ac75) — rich Chinese blue-emerald pine!
    ink = (15, 43, 54)         # #0f2b36 deep Prussian pine ink
    core_rgb = (22, 66, 66)    # deep shaded needle interior
    twig_rgb = (122, 62, 46)
    twig_ink = (52, 24, 28)
    swatches = [
        (36, 114, 92),   # rich teal-pine
        (48, 130, 100),  # bright emerald-pine
        (28, 98, 84),    # deep blue-pine
        (56, 138, 102),  # sunlit needle accent
        (32, 106, 88),   # balanced Chinese pine
    ]

    for b_idx, (cpos, rad) in enumerate(crowns):
        cx, cy, cz = cpos
        # Classic Chinese pine (迎客松) pad: sleek, flat-topped horizontal layered cloud plate!
        # Keeps all 6-8 tiers clearly separated so crooked gnarled branches peek between pads (matching user_ref_terrace!)
        rx = rad * 0.88
        ry = rad * 0.82
        rz = rad * 0.24

        # Flat horizontal rear-bottom dark backing core
        fb.add_core_ellipsoid(
            (cx - CAM_FWD.x * rx * 0.10, cy - CAM_FWD.y * ry * 0.10, cz - rz * 0.25),
            rx * 0.72, ry * 0.70, rz * 0.56,
            fb.new_part(), core_rgb, ink, bough_id=b_idx + 1, subdiv=2,
        )

        # Short dark pine branches peeking beneath the flat belly of the pad
        for sign in (-1, 1):
            tdir = (CAM_RIGHT * sign * 0.65 + CAM_FWD * 0.35).normalized()
            fb.add_twig(
                [
                    (cx, cy, cz - rz * 0.85),
                    (cx + tdir.x * rx * 0.36, cy + tdir.y * ry * 0.36, cz - rz * 0.55),
                    (cx + tdir.x * rx * 0.62, cy + tdir.y * ry * 0.62, cz - rz * 0.35),
                ],
                [0.030, 0.020, 0.011], fb.new_part(), twig_rgb, twig_ink, bough_id=b_idx + 1,
            )

        # Shingled horizontal 3D pine-needle fan sprays across the sleek flat-topped cloud pad!
        dirs = fibonacci_hemisphere(28, z_min=-0.20, z_max=0.92)
        crown_caps = [
            Vector((-0.28,  0.18, 0.94)).normalized(),
            Vector(( 0.26,  0.18, 0.94)).normalized(),
            Vector(( 0.10, -0.26, 0.95)).normalized(),
            Vector((-0.20, -0.20, 0.96)).normalized(),
            Vector(( 0.00,  0.00, 1.00)).normalized(),
        ]
        for dvec, is_cap in [(dv, False) for dv in dirs] + [(dv, True) for dv in crown_caps]:
            if not is_cap and dvec.dot(CAM_FWD) < -0.55 and dvec.z < 0.22:
                continue
            jvec = (dvec + Vector((rng.uniform(-0.09, 0.09), rng.uniform(-0.09, 0.09), rng.uniform(-0.06, 0.06)))).normalized()
            r_scale = rng.uniform(0.88, 1.02) if is_cap else rng.uniform(0.82, 1.02)
            px_w = cx + jvec.x * rx * r_scale
            py_w = cy + jvec.y * ry * r_scale
            pz_w = cz + jvec.z * rz * r_scale

            surf_n = Vector((jvec.x / rx, jvec.y / ry, jvec.z / max(rz, 0.08))).normalized()
            leaf_up = (surf_n * 0.58 + Vector((0, 0, 0.45)) + CAM_FWD * 0.12).normalized()
            fan_dir = Vector((jvec.x, jvec.y, 0.05 if is_cap else -0.14)).normalized()
            rot = basis_from_up_and_dir(leaf_up, fan_dir) @ Matrix.Rotation(rng.uniform(-0.22, 0.22), 3, "Z")

            # Sleeker crisp needle-fan clusters -> crisp flat tiered pine silhouette!
            cl_size = rad * rng.uniform(0.32, 0.41)
            elev_tint = 0.86 + 0.20 * max(0.0, (jvec.z + 0.25) / 1.25)
            rgb = tuple(min(255, max(0, int(c * elev_tint))) for c in rng.choice(swatches))

            fb.add_maple_cluster(
                (px_w, py_w, pz_w), rot, cl_size, fb.new_part(), rgb, ink,
                macro_nrm=surf_n, bough_id=b_idx + 1, macro_weight=0.52,
            )
    return fb, (p_trunk.anchor, trunk_px)


def build_ginkgo_geometry():
    """Golden autumn ginkgo tree (~75x95 px) — gnarled trunk + layered 3D golden fan-leaf clusters!"""
    geo = Geometry(0)
    crowns = []

    def capture_crown(x, y, z, w, *args):
        pos = tuple(d.frame @ Vector((x, y, z)))
        crowns.append((pos, w * d.frame.to_scale().x))

    with patch.object(d, "mesh", geo.mesh):
        with geo.assembly("ginkgo"), d.grid(0, 0, 0, pi / 4, 0.9):
            d.pipe("wood", [(0, 0, 0), (-0.07, 0, 0.54), (0.02, 0, 1.19), (-0.11, 0, 1.89)], [0.115, 0.099, 0.069, 0.027])
            for dx, z, radius in [
                (-0.43, 1.03, 0.33), (0.41, 1.20, 0.34), (-0.28, 1.56, 0.32),
                (0.23, 1.69, 0.29), (-0.08, 1.97, 0.30), (0.04, 1.29, 0.25),
            ]:
                pos = (dx, -0.15 if abs(dx) < 0.07 else 0.02, z)
                d.pipe("wood", [(0, 0, z - 0.59), (dx * 0.73, 0, z - 0.27), pos], [0.055, 0.045, 0.017])
                capture_crown(*pos, radius * 0.98 / 0.9)

    p_trunk = raster(geo, 0)
    trunk_px = decorate(p_trunk, False)

    rng = random.Random(20261331)
    fb = LeafBuilder("ginkgo_foliage")

    # xian7 ginkgo palette (603029 a95c20 d78820 f5b731 ffe475)
    ink = (96, 48, 41)        # #603029 rich warm umber ink
    core_rgb = (158, 92, 34)
    swatches = [
        (228, 152, 38),   # warm autumn gold
        (242, 176, 48),   # bright ginkgo yellow
        (212, 134, 34),   # rich amber
        (248, 192, 62),   # sunlit golden crown
    ]

    for b_idx, (cpos, rad) in enumerate(crowns):
        cx, cy, cz = cpos
        rx, ry, rz = rad * 0.90, rad * 0.88, rad * 0.68
        fb.add_core_ellipsoid(
            (cx - CAM_FWD.x * rx * 0.14, cy - CAM_FWD.y * ry * 0.14, cz - rz * 0.14),
            rx * 0.66, ry * 0.66, rz * 0.54,
            fb.new_part(), core_rgb, ink, bough_id=b_idx + 1, subdiv=2,
        )
        dirs = fibonacci_hemisphere(24, z_min=-0.35, z_max=0.92)
        caps = [Vector((-0.2, 0.2, 0.96)).normalized(), Vector((0.2, -0.2, 0.96)).normalized(), Vector((0, 0, 1))]
        for dvec, is_cap in [(dv, False) for dv in dirs] + [(dv, True) for dv in caps]:
            if not is_cap and dvec.dot(CAM_FWD) < -0.55 and dvec.z < 0.20:
                continue
            jvec = (dvec + Vector((rng.uniform(-0.10, 0.10), rng.uniform(-0.10, 0.10), rng.uniform(-0.08, 0.08)))).normalized()
            r_sc = rng.uniform(0.86, 1.02)
            px_w, py_w, pz_w = cx + jvec.x * rx * r_sc, cy + jvec.y * ry * r_sc, cz + jvec.z * rz * r_sc
            surf_n = Vector((jvec.x / rx, jvec.y / ry, jvec.z / rz)).normalized()
            leaf_up = (surf_n * 0.70 + Vector((0, 0, 0.30)) + CAM_FWD * 0.15).normalized()
            drape = Vector((jvec.x, jvec.y, -0.45)).normalized()
            rot = basis_from_up_and_dir(leaf_up, drape) @ Matrix.Rotation(rng.uniform(-0.28, 0.28), 3, "Z")
            cl_size = rad * rng.uniform(0.48, 0.60)
            elev = 0.90 + 0.15 * max(0.0, (jvec.z + 0.35) / 1.30)
            rgb = tuple(min(255, max(0, int(c * elev))) for c in rng.choice(swatches))
            fb.add_maple_cluster(
                (px_w, py_w, pz_w), rot, cl_size, fb.new_part(), rgb, ink,
                macro_nrm=surf_n, bough_id=b_idx + 1, macro_weight=0.50,
            )
    return fb, (p_trunk.anchor, trunk_px)


def build_bamboo_geometry():
    """Crisp 3D jointed Chinese bamboo grove (~74x102 px): segmented culms + drooping 3D leaf fans!"""
    rng = random.Random(20261341)
    fb = LeafBuilder("bamboo_grove")

    ink = (34, 53, 27)         # #22351b deep bamboo ink
    culm_rgb = (118, 162, 58)
    node_rgb = (68, 104, 44)
    leaf_swatches = [(110, 156, 56), (132, 174, 64), (92, 138, 52), (146, 186, 70)]

    # 4 gracefully leaning segmented bamboo canes matching xian8 bamboo layout
    canes = [
        # (screen_x, fwd_off, lean_x, height)
        (-0.24, -0.04, -0.09, 1.72),
        (-0.06,  0.03, -0.02, 2.15),
        ( 0.09, -0.02,  0.06, 1.56),
        ( 0.27,  0.02,  0.12, 1.96),
    ]
    for ci, (rx_o, fo, lx, h_tot) in enumerate(canes):
        base = CAM_RIGHT * rx_o + CAM_FWD * fo
        base.z = 0.0
        n_segs = 8
        pts = []
        for s in range(n_segs + 1):
            t = s / n_segs
            p = base + CAM_RIGHT * (lx * (t ** 1.4)) + Vector((0.0, 0.0, h_tot * t))
            pts.append(p)
        # Segmented culm sections with crisp node rings
        for s in range(n_segs):
            p0, p1 = pts[s], pts[s + 1]
            # Alternating subtle bamboo internode tint
            c_col = culm_rgb if (s + ci) % 2 == 0 else (106, 148, 54)
            fb.add_twig([p0, p1], [0.036, 0.034], fb.new_part(), c_col, ink, bough_id=ci + 1, sides=6)
            # Crisp dark node band at joint
            if s > 0:
                pn_a = p0 - Vector((0, 0, 0.015))
                pn_b = p0 + Vector((0, 0, 0.015))
                fb.add_twig([pn_a, pn_b], [0.042, 0.042], fb.new_part(), node_rgb, ink, bough_id=ci + 1, sides=6)

        # Drooping 3D bamboo leaf-fan sprays at upper nodes!
        sign = 1 if ci % 2 == 0 else -1
        for s_idx, side_s in ((n_segs // 2, sign), (n_segs - 2, -sign), (n_segs - 1, sign), (n_segs, -sign)):
            origin = pts[min(s_idx, n_segs)]
            spray_dir = (CAM_RIGHT * side_s * 0.85 + CAM_FWD * 0.25).normalized()
            tip_twig = origin + spray_dir * 0.16 + Vector((0, 0, 0.06))
            fb.add_twig([origin, tip_twig], [0.014, 0.009], fb.new_part(), node_rgb, ink, bough_id=ci + 1, sides=4)

            # 3-4 sleek drooping bamboo leaves radiating in a fan from the twig tip!
            for lk, (yaw_d, droop_d, llen) in enumerate(((-0.45, -0.35, 0.22), (0.0, -0.55, 0.26), (0.42, -0.45, 0.22), (0.18, -0.20, 0.19))):
                ldir = (spray_dir + CAM_RIGHT * (yaw_d * 0.45) + Vector((0, 0, droop_d))).normalized()
                n_up = (Vector((0, 0, 0.78)) + CAM_FWD * 0.45 + CAM_RIGHT * (side_s * 0.22)).normalized()
                rot = basis_from_up_and_dir(n_up, ldir)
                fb.add_sculpted_teardrop_leaf(
                    tip_twig + ldir * 0.04, rot,
                    length=llen, width=0.072, thickness=0.018,
                    pid=fb.new_part(), rgb=rng.choice(leaf_swatches), ink=ink,
                    macro_nrm=n_up, bough_id=ci + 1, macro_weight=0.45,
                    tip_bright=1.10, base_dark=0.84,
                )
    return fb, None


def main():
    meta_path = OUT_DIR / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}

    builders = [
        ("jade",          build_jade_geometry,                         0.030, False),
        ("herb",          build_herb_geometry,                         0.024, False),
        ("fern",          build_fern_geometry,                         0.024, False),
        ("grass_small",   build_grass_small_geometry,                  0.018, True),
        ("flowers_white", lambda: build_flower_geometry("white"),      0.022, False),
        ("flowers_pink",  lambda: build_flower_geometry("pink"),       0.022, False),
        ("flowers_red",   lambda: build_flower_geometry("red"),        0.022, False),
        ("flowers_lily",  lambda: build_flower_geometry("lily"),       0.022, False),
        ("pine",          lambda: build_pine_geometry(0),              0.052, False),
        ("pine_small",    lambda: build_pine_geometry(1),              0.052, False),
        ("ginkgo",        build_ginkgo_geometry,                       0.048, False),
        ("bamboo",        build_bamboo_geometry,                       0.035, False),
    ]

    for name, fn, c_jump, is_gr in builders:
        fb, trunk_data = fn()
        px_arr, anc = bfb.rasterize_foliage(fb, trunk_data=trunk_data, crevice_jump=c_jump, is_grass=is_gr)
        meta[name] = bfb.save_sprite(name, px_arr, anc)

    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print("Done building ALL 12 remaining Blender foliage assets!", flush=True)


if __name__ == "__main__":
    main()
