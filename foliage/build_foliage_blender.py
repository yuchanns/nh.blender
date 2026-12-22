"""Iteration 3: Build and rasterize crisp, lush, Stardew-craft 3D pixel-art foliage (maple, box, grass) in Blender.

Refinements from Iteration 2 visual audit:
- Eliminated the top-center crown bald spot on maple boughs and box shrub via dedicated crown-cap leaves.
- Tightened maple bough radii & leaf cluster sizes slightly so all 6 Chinese layered maple tiers separate cleanly,
  showing gnarled inner branches while packing denser, crisper 3-lobed maple clusters per bough.
- Refined box shrub to lush ~38x30 px with ~48 sculpted teardrop leaves (crisp Stardew-like shingled relief).
- Redesigned grass tuft into 7 cleanly separated arching 3D blades with airy gaps between tips, grounded dark base,
  and zero merged blocky middle or broken 1px specks.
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

OUT_DIR = Path(__file__).resolve().parents[2] / "build/v6_sprites"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CAM_FWD = (-RAY).normalized()                           # toward camera
CAM_RIGHT = Vector((1.0, 1.0, 0.0)).normalized()        # screen right
CAM_UP = CAM_FWD.cross(CAM_RIGHT).normalized()          # screen up


def basis_from_up_and_dir(n_up, dir_hint):
    z = n_up.normalized()
    x = dir_hint - z * dir_hint.dot(z)
    if x.length < 1e-4:
        ref = Vector((1, 0, 0)) if abs(z.x) < 0.8 else Vector((0, 1, 0))
        x = ref - z * ref.dot(z)
    x.normalize()
    y = z.cross(x).normalized()
    return Matrix((
        (x.x, y.x, z.x),
        (x.y, y.y, z.y),
        (x.z, y.z, z.z),
    ))


class LeafBuilder:
    def __init__(self, name):
        self.name = name
        self.vertices = []
        self.faces = []
        self.part_ids = []
        self.kinds = []
        self.colors = []
        self.inks = []
        self.normals = []
        self.bough_ids = []
        self._next_part = 1

    def new_part(self):
        pid = self._next_part
        self._next_part += 1
        return pid

    def add_poly(self, pts, pid, kind, rgb, ink, custom_nrm=None, bough_id=0):
        base = len(self.vertices)
        for p in pts:
            self.vertices.append((float(p[0]), float(p[1]), float(p[2])))
        for i in range(1, len(pts) - 1):
            self.faces.append((base, base + i, base + i + 1))
            self.part_ids.append(pid)
            self.kinds.append(kind)
            self.colors.append(rgb)
            self.inks.append(ink)
            self.normals.append(custom_nrm)
            self.bough_ids.append(bough_id)

    def add_sculpted_teardrop_leaf(
        self,
        center,
        rot_mat,
        length,
        width,
        thickness,
        pid,
        rgb,
        ink,
        macro_nrm,
        bough_id=0,
        macro_weight=0.45,
        tip_bright=1.08,
        base_dark=0.88,
    ):
        c = Vector(center)
        L, W, T = length, width, thickness

        rim = [
            Vector((-0.38 * L,  0.00 * W, -0.15 * T)),  # 0: stem base
            Vector((-0.12 * L,  0.46 * W,  0.00 * T)),  # 1: back-left
            Vector(( 0.24 * L,  0.48 * W,  0.05 * T)),  # 2: front-left
            Vector(( 0.66 * L,  0.00 * W, -0.10 * T)),  # 3: pointed tip
            Vector(( 0.24 * L, -0.48 * W,  0.05 * T)),  # 4: front-right
            Vector((-0.12 * L, -0.46 * W,  0.00 * T)),  # 5: back-right
        ]
        apex_top = Vector((0.12 * L, 0.0, T))
        apex_bot = Vector((0.06 * L, 0.0, -0.45 * T))

        w_rim = [c + rot_mat @ p for p in rim]
        w_top = c + rot_mat @ apex_top
        w_bot = c + rot_mat @ apex_bot

        rgb_tip = tuple(min(255, int(v * tip_bright)) for v in rgb)
        rgb_mid = rgb
        rgb_base = tuple(max(0, int(v * base_dark)) for v in rgb)

        for i in range(6):
            p0 = w_top
            p1 = w_rim[i]
            p2 = w_rim[(i + 1) % 6]
            geo_n = (p1 - p0).cross(p2 - p0)
            if geo_n.length > 1e-6:
                geo_n.normalize()
            else:
                geo_n = macro_nrm
            if geo_n.dot(rot_mat @ Vector((0, 0, 1))) < 0:
                geo_n = -geo_n
            n_blend = (geo_n * (1.0 - macro_weight) + macro_nrm * macro_weight).normalized()
            col = rgb_tip if i in (2, 3) else (rgb_base if i in (0, 5) else rgb_mid)
            self.add_poly([p0, p1, p2], pid, "leaf", col, ink, n_blend, bough_id)

        for i in range(6):
            p0 = w_bot
            p1 = w_rim[(i + 1) % 6]
            p2 = w_rim[i]
            geo_n = (p1 - p0).cross(p2 - p0)
            if geo_n.length > 1e-6:
                geo_n.normalize()
            else:
                geo_n = -macro_nrm
            n_blend = (geo_n * 0.7 + Vector((0, 0, -0.6)) * 0.3).normalized()
            self.add_poly([p0, p1, p2], pid, "leaf", rgb_base, ink, n_blend, bough_id)

    def add_maple_cluster(
        self,
        center,
        rot_mat,
        size,
        pid,
        rgb,
        ink,
        macro_nrm,
        bough_id=0,
        macro_weight=0.50,
    ):
        c = Vector(center)
        lobes = [
            (0.0,   Vector((0.16 * size,  0.00 * size,  0.02 * size)), 1.00 * size, 0.70 * size, 0.24 * size),
            (0.74,  Vector((0.02 * size,  0.22 * size, -0.02 * size)), 0.84 * size, 0.60 * size, 0.20 * size),
            (-0.74, Vector((0.02 * size, -0.22 * size, -0.02 * size)), 0.84 * size, 0.60 * size, 0.20 * size),
        ]
        for ang, off, l_len, l_w, l_t in lobes:
            lrot = rot_mat @ Matrix.Rotation(ang, 3, "Z")
            if ang != 0.0:
                lrot = lrot @ Matrix.Rotation(-0.18 * (1 if ang > 0 else -1), 3, "X")
            lc = c + rot_mat @ off
            self.add_sculpted_teardrop_leaf(
                lc,
                lrot,
                l_len,
                l_w,
                l_t,
                pid,
                rgb,
                ink,
                macro_nrm,
                bough_id=bough_id,
                macro_weight=macro_weight,
                tip_bright=1.07,
                base_dark=0.90,
            )

    def add_core_ellipsoid(self, center, rx, ry, rz, pid, rgb, ink, bough_id=0, subdiv=2):
        bm = bmesh.new()
        bmesh.ops.create_icosphere(bm, subdivisions=subdiv, radius=1.0)
        c = Vector(center)
        for v in bm.verts:
            v.co = Vector((c.x + v.co.x * rx, c.y + v.co.y * ry, c.z + v.co.z * rz))
        bm.faces.ensure_lookup_table()
        for f in bm.faces:
            pts = [v.co.copy() for v in f.verts]
            n = Vector((0.45, -0.25, -0.85)).normalized()
            self.add_poly(pts, pid, "core", rgb, ink, n, bough_id=bough_id)
        bm.free()

    def add_twig(self, pts, radii, pid, rgb, ink, bough_id=0, sides=5):
        rings = []
        for idx, (p, r) in enumerate(zip(pts, radii)):
            p = Vector(p)
            if idx == 0:
                t = (Vector(pts[1]) - p).normalized()
            elif idx == len(pts) - 1:
                t = (p - Vector(pts[-2])).normalized()
            else:
                t = (Vector(pts[idx + 1]) - Vector(pts[idx - 1])).normalized()
            ref = Vector((0, 0, 1)) if abs(t.z) < 0.9 else Vector((1, 0, 0))
            u = t.cross(ref).normalized()
            v = t.cross(u).normalized()
            rings.append([p + (u * cos(s * tau / sides) + v * sin(s * tau / sides)) * r for s in range(sides)])
        for i in range(len(rings) - 1):
            r0, r1 = rings[i], rings[i + 1]
            for s in range(sides):
                ns = (s + 1) % sides
                self.add_poly([r0[s], r0[ns], r1[ns], r1[s]], pid, "twig", rgb, ink, None, bough_id)

    def add_grass_blade(self, base, lean_x, height, arch_x, depth_lean, w_base, pid, rgb, ink):
        """Crisp, cleanly tapered 3D arching grass blade built broadside to the isometric camera.

        Stays >= 1.3px wide near the tip so blades never shatter into 1px dots, while leaving
        clean open air between upper blade arches!
        """
        b = Vector(base)
        ts = [0.0, 0.34, 0.70, 1.0]
        ws = [w_base, w_base * 0.84, w_base * 0.58, w_base * 0.34]
        rhs = [0.016, 0.020, 0.016, 0.008]

        centers = []
        for t in ts:
            sx = lean_x * t + arch_x * (t ** 1.85)
            sz = height * sin(t * pi * 0.53)
            sf = depth_lean * (t ** 1.4)
            centers.append(b + CAM_RIGHT * sx + CAM_FWD * sf + Vector((0, 0, sz)))

        lefts, mids, rights = [], [], []
        for i, (c, w, rh) in enumerate(zip(centers, ws, rhs)):
            # Perpendicular to blade tangent in screen plane (always stays broadside to camera!)
            if i == 0:
                tang = (centers[1] - centers[0]).normalized()
            elif i == len(centers) - 1:
                tang = (centers[-1] - centers[-2]).normalized()
            else:
                tang = (centers[i + 1] - centers[i - 1]).normalized()
            # Project tangent perpendicular to CAM_FWD, then cross with CAM_FWD for screen-plane width!
            t_scr = tang - CAM_FWD * tang.dot(CAM_FWD)
            if t_scr.length < 1e-4:
                side = CAM_RIGHT
            else:
                side = t_scr.normalized().cross(CAM_FWD).normalized()
            mids.append(c + CAM_FWD * rh)
            lefts.append(c - side * (w * 0.5))
            rights.append(c + side * (w * 0.5))

        for i in range(3):
            tip_frac = (i + 0.5) / 3.0
            # Normals curve from shaded root toward skyward/sunward arching tips
            horiz_bias = (lean_x + arch_x) * 1.4
            base_n = (
                Vector((0, 0, -0.45 + 1.40 * tip_frac))
                + CAM_RIGHT * (horiz_bias * 0.65)
                + CAM_FWD * 0.20
            ).normalized()
            n_l = (base_n - CAM_RIGHT * 0.30).normalized()
            n_r = (base_n + CAM_RIGHT * 0.30).normalized()

            shade_f = 0.72 + 0.36 * tip_frac
            col = tuple(min(255, max(0, int(v * shade_f))) for v in rgb)
            self.add_poly([lefts[i], mids[i], mids[i + 1], lefts[i + 1]], pid, "leaf", col, ink, n_l, 0)
            self.add_poly([mids[i], rights[i], rights[i + 1], mids[i + 1]], pid, "leaf", col, ink, n_r, 0)

    def to_blender_object(self):
        mesh = bpy.data.meshes.new(self.name)
        mesh.from_pydata(self.vertices, [], self.faces)
        mesh.update()
        obj = bpy.data.objects.new(self.name, mesh)
        bpy.context.collection.objects.link(obj)
        return obj


def fibonacci_hemisphere(n, z_min=-0.35, z_max=0.98):
    pts = []
    golden = pi * (3.0 - sqrt(5.0))
    for i in range(n):
        t = (i + 0.5) / n
        z = z_min + (z_max - z_min) * t
        r = sqrt(max(0.0, 1.0 - z * z))
        theta = golden * i
        pts.append(Vector((r * cos(theta), r * sin(theta), z)))
    return pts


def build_maple_geometry():
    """Gnarled Chinese maple trunk + 6 distinct layered boughs shingled with crisp 3-lobed maple clusters."""
    geo = Geometry(0)
    crowns = []

    def capture_crown(x, y, z, w, *args):
        pos = tuple(d.frame @ Vector((x, y, z)))
        crowns.append((pos, w * d.frame.to_scale().x))

    with patch.object(d, "mesh", geo.mesh), patch.object(land, "foliage", capture_crown):
        land.maple(geo, 0, 0, 0, 1.039)

    p_trunk = raster(geo, 0)
    trunk_px = decorate(p_trunk, False)

    rng = random.Random(20261231)
    fb = LeafBuilder("maple_foliage")

    ink = (69, 23, 40)         # #451728 deep wine-plum
    core_rgb = (132, 28, 42)   # recessed crimson interior
    twig_rgb = (132, 68, 48)
    twig_ink = (56, 26, 28)
    # Luminous xian7 crimson-vermilion leaf swatches
    leaf_swatches = [
        (216, 54, 42),   # vibrant scarlet-vermilion
        (230, 66, 40),   # luminous autumn red-orange
        (202, 46, 44),   # rich crimson
        (224, 58, 40),   # balanced maple red
        (190, 42, 46),   # deeper crimson accent
    ]

    for b_idx, (cpos, rad) in enumerate(crowns):
        cx, cy, cz = cpos
        # Tight horizontal-layered Chinese canopy bough proportions -> keeps 6 tiers clearly separated!
        rx = rad * 0.85
        ry = rad * 0.85
        rz = rad * 0.58

        # Compact inner shadow backing tucked slightly behind camera-facing front:
        # seals any background-peeking holes without ever showing as a smooth ball on top!
        core_pid = fb.new_part()
        fb.add_core_ellipsoid(
            (cx - CAM_FWD.x * rx * 0.14, cy - CAM_FWD.y * ry * 0.14, cz - rz * 0.16),
            rx * 0.70,
            ry * 0.70,
            rz * 0.54,
            core_pid,
            core_rgb,
            ink,
            bough_id=b_idx + 1,
            subdiv=2,
        )

        # Subtle dark wood branch forks peeking just under the bottom belly of each bough
        for t_i in range(2):
            sign = -1 if t_i == 0 else 1
            tdir = (CAM_RIGHT * sign * 0.62 + CAM_FWD * 0.45).normalized()
            tpid = fb.new_part()
            fb.add_twig(
                [
                    (cx, cy, cz - rz * 0.56),
                    (cx + tdir.x * rx * 0.34, cy + tdir.y * ry * 0.34, cz - rz * 0.40),
                    (cx + tdir.x * rx * 0.62, cy + tdir.y * ry * 0.62, cz - rz * 0.28),
                ],
                [0.034, 0.024, 0.013],
                tpid,
                twig_rgb,
                twig_ink,
                bough_id=b_idx + 1,
            )

        # 34 shingled 3-lobed maple clusters across the dome + 4 dedicated crown-cap clusters
        # right across the top-front apex so ZERO bald spot / cowlick ever appears!
        dirs = fibonacci_hemisphere(34, z_min=-0.38, z_max=0.94)
        # Add 4 top-crown cap clusters slightly offset around the upper apex
        crown_caps = [
            Vector((-0.24,  0.18, 0.95)).normalized(),
            Vector(( 0.24,  0.22, 0.94)).normalized(),
            Vector(( 0.12, -0.26, 0.95)).normalized(),
            Vector((-0.18, -0.20, 0.96)).normalized(),
        ]
        all_specs = [(dv, False) for dv in dirs] + [(dv, True) for dv in crown_caps]

        for dvec, is_cap in all_specs:
            if not is_cap and dvec.dot(CAM_FWD) < -0.58 and dvec.z < 0.22:
                continue
            jvec = (dvec + Vector((rng.uniform(-0.10, 0.10), rng.uniform(-0.10, 0.10), rng.uniform(-0.08, 0.08)))).normalized()
            r_scale = rng.uniform(0.92, 1.04) if is_cap else rng.uniform(0.84, 1.03)
            px_w = cx + jvec.x * rx * r_scale
            py_w = cy + jvec.y * ry * r_scale
            pz_w = cz + jvec.z * rz * r_scale

            surf_n = Vector((jvec.x / rx, jvec.y / ry, jvec.z / rz)).normalized()
            leaf_up = (surf_n * 0.72 + Vector((0, 0, 0.28)) + CAM_FWD * 0.15).normalized()
            if is_cap:
                # Top crown clusters fan gently across the apex rather than parting away from center!
                drape_dir = (Vector((-jvec.x, -jvec.y, 0.15)) + CAM_FWD * 0.4).normalized()
            else:
                drape_dir = Vector((jvec.x, jvec.y, -0.50)).normalized()
            rot = basis_from_up_and_dir(leaf_up, drape_dir)
            rot = rot @ Matrix.Rotation(rng.uniform(-0.30, 0.30), 3, "Z")

            cl_size = rad * rng.uniform(0.41, 0.50)
            elev_tint = 0.90 + 0.16 * max(0.0, (jvec.z + 0.35) / 1.30)
            base_col = rng.choice(leaf_swatches)
            rgb = tuple(min(255, max(0, int(c * elev_tint))) for c in base_col)

            pid = fb.new_part()
            fb.add_maple_cluster(
                (px_w, py_w, pz_w),
                rot,
                cl_size,
                pid,
                rgb,
                ink,
                macro_nrm=surf_n,
                bough_id=b_idx + 1,
                macro_weight=0.50,
            )

    return fb, (p_trunk.anchor, trunk_px)


def build_box_geometry():
    """Lush ~38x30 px 3D garden shrub (boxwood) tiled seamlessly with Stardew-style sculpted teardrop leaves."""
    rng = random.Random(20261232)
    fb = LeafBuilder("box_shrub")

    ink = (25, 54, 41)        # #193629 deep pine-forest ink
    core_rgb = (38, 68, 44)   # deep recessed interior pocket green
    leaf_swatches = [
        (94, 132, 56),   # lively olive-moss
        (112, 146, 58),  # warm sunlit moss
        (80, 118, 54),   # deeper garden green
        (102, 138, 56),  # balanced boxwood
        (120, 152, 60),  # tender bright shoot
    ]

    rx, ry, rz = 0.34, 0.31, 0.26
    cz = 0.22

    # Tucked rear shadow backing -> seals any background pinholes while staying completely behind front leaves!
    core_pid = fb.new_part()
    fb.add_core_ellipsoid(
        (-CAM_FWD.x * rx * 0.14, -CAM_FWD.y * ry * 0.14, cz - 0.05),
        rx * 0.68,
        ry * 0.68,
        rz * 0.54,
        core_pid,
        core_rgb,
        ink,
        bough_id=1,
        subdiv=2,
    )

    dirs = fibonacci_hemisphere(52, z_min=-0.38, z_max=0.92)
    # Dedicated front-upper & crown-cap leaves shingles over center so ZERO bare core shows!
    crown_caps = [
        Vector((-0.24,  0.20, 0.95)).normalized(),
        Vector(( 0.22,  0.22, 0.95)).normalized(),
        Vector(( 0.14, -0.25, 0.95)).normalized(),
        Vector((-0.18, -0.22, 0.96)).normalized(),
        Vector(( 0.02, -0.02, 1.00)).normalized(),
        # Front-upper center shingle cluster facing camera-top (closes the front-top cowlick cleanly!)
        (CAM_FWD * 0.58 + Vector((0.0, 0.0, 0.80))).normalized(),
        (CAM_FWD * 0.55 - CAM_RIGHT * 0.26 + Vector((0.0, 0.0, 0.78))).normalized(),
        (CAM_FWD * 0.55 + CAM_RIGHT * 0.26 + Vector((0.0, 0.0, 0.76))).normalized(),
        (CAM_FWD * 0.72 + Vector((0.0, 0.0, 0.52))).normalized(),
    ]
    all_specs = [(dv, False) for dv in dirs] + [(dv, True) for dv in crown_caps]

    for dvec, is_cap in all_specs:
        if not is_cap and dvec.dot(CAM_FWD) < -0.52 and dvec.z < 0.18:
            continue
        jvec = (dvec + Vector((rng.uniform(-0.09, 0.09), rng.uniform(-0.09, 0.09), rng.uniform(-0.07, 0.07)))).normalized()
        r_scale = rng.uniform(0.92, 1.02) if is_cap else rng.uniform(0.84, 1.02)
        lx = jvec.x * rx * r_scale
        ly = jvec.y * ry * r_scale
        lz = cz + jvec.z * rz * r_scale

        surf_n = Vector((jvec.x / rx, jvec.y / ry, jvec.z / rz)).normalized()
        leaf_up = (surf_n * 0.70 + Vector((0, 0, 0.26)) + CAM_FWD * 0.18).normalized()
        if is_cap:
            tip_dir = (Vector((rng.uniform(-0.6, 0.6), rng.uniform(-0.6, 0.6), 0.35))).normalized()
        else:
            tip_z = 0.42 if jvec.z > 0.30 else -0.35
            tip_dir = Vector((jvec.x, jvec.y, tip_z)).normalized()
        rot = basis_from_up_and_dir(leaf_up, tip_dir)
        rot = rot @ Matrix.Rotation(rng.uniform(-0.28, 0.28), 3, "Z")

        sc = rng.uniform(0.88, 1.12)
        elev_tint = 0.88 + 0.18 * max(0.0, (jvec.z + 0.35) / 1.30)
        base_col = rng.choice(leaf_swatches)
        rgb = tuple(min(255, max(0, int(c * elev_tint))) for c in base_col)

        pid = fb.new_part()
        fb.add_sculpted_teardrop_leaf(
            (lx, ly, lz),
            rot,
            length=0.155 * sc,
            width=0.112 * sc,
            thickness=0.042 * sc,
            pid=pid,
            rgb=rgb,
            ink=ink,
            macro_nrm=surf_n,
            bough_id=1,
            macro_weight=0.44,
            tip_bright=1.09,
            base_dark=0.86,
        )

    return fb, None


def build_grass_geometry():
    """Crisp Stardew-inspired fanning 3D grass tuft (~22x14 px) with 7 distinct separated arching blades!"""
    rng = random.Random(20261233)
    fb = LeafBuilder("grass_tuft")

    ink = (42, 62, 28)  # deep olive-forest ink
    swatches = [
        (122, 148, 52),
        (138, 162, 58),
        (110, 136, 48),
        (148, 170, 62),
    ]

    # 7 cleanly separated blades fanning gracefully outward (~22x13 px compact footprint):
    # (root_right, root_fwd, lean_x, height, arch_x, depth_lean, w_base, tint)
    blade_specs = [
        # Back row (5 taller gracefully separated arching blades -> clear air gaps between upper tips!)
        (-0.085, -0.04, -0.048, 0.165, -0.088, -0.04, 0.055, 0.94),  # far left sweeping
        (-0.044, -0.05, -0.024, 0.240, -0.062, -0.02, 0.058, 1.00),  # tall mid-left
        ( 0.004, -0.05,  0.008, 0.255,  0.028, -0.01, 0.058, 1.05),  # tall center-right arch
        ( 0.050, -0.04,  0.032, 0.220,  0.070, -0.02, 0.056, 1.00),  # mid-right arching
        ( 0.090, -0.03,  0.048, 0.155,  0.088, -0.04, 0.053, 0.92),  # far right sweeping
        # Front row (2 shorter accent blades grounding the base with depth contrast!)
        (-0.032,  0.05, -0.032, 0.145, -0.055,  0.05, 0.054, 0.98),  # front-left
        ( 0.028,  0.05,  0.032, 0.138,  0.058,  0.05, 0.054, 0.96),  # front-right
    ]

    for ro, fo, lx, h, ax, dl, wb, tint in blade_specs:
        base = CAM_RIGHT * ro + CAM_FWD * fo
        base.z = 0.0
        base_col = rng.choice(swatches)
        rgb = tuple(min(255, max(0, int(c * tint))) for c in base_col)
        pid = fb.new_part()
        fb.add_grass_blade(
            base,
            lean_x=lx,
            height=h,
            arch_x=ax,
            depth_lean=dl,
            w_base=wb,
            pid=pid,
            rgb=rgb,
            ink=ink,
        )

    return fb, None


def rasterize_foliage(fb, trunk_data=None, crevice_jump=0.055, is_grass=False):
    u0, v0 = phase_origin(0)
    pts = np.array(fb.vertices, dtype=np.float64)
    x, y, z = pts.T
    u = u0 + HALF * (x + y)
    v = v0 + (HALF / 2) * (x - y) - RISE * z
    x0, y0 = math.floor(u.min()) - 4, math.floor(v.min()) - 4
    w, h = math.ceil(u.max()) - x0 + 4, math.ceil(v.max()) - y0 + 4

    rows, cols = np.mgrid[:h, :w]
    a = (x0 + cols + 0.5 - u0) / (2 * HALF)
    b = (y0 + rows + 0.5 - v0 + 6 * RISE) / HALF
    starts = np.stack((a + b, a - b, np.full_like(a, 6.0)), axis=2).astype(np.float32)

    tree = BVHTree.FromPolygons(fb.vertices, fb.faces)
    face = np.full((h, w), -1, np.int32)
    pos = np.zeros((h, w, 3), np.float32)
    nrm = np.zeros((h, w, 3), np.float32)
    dist = np.full((h, w), 1e9, np.float32)

    for j, start in enumerate(starts.reshape(-1, 3)):
        point, normal, i, d_hit = tree.ray_cast(Vector(start), RAY)
        if i is not None:
            r_i, c_i = divmod(j, w)
            face[r_i, c_i] = i
            pos[r_i, c_i] = point
            cn = fb.normals[i]
            if cn is not None:
                nrm[r_i, c_i] = cn
            else:
                nf = -normal if normal.dot(RAY) > 0 else normal
                nrm[r_i, c_i] = nf
            dist[r_i, c_i] = d_hit

    live = face >= 0
    if live.any():
        live &= ~px.isolated(live)
        if not is_grass:
            # Seal any small enclosed interior pinholes (<= 8 px) inside dense canopy/shrub
            # so background pavement/stone never pokes unexpectedly through a single tiny slot!
            air = ~live
            visited = np.zeros_like(air)
            for rr0, cc0 in zip(*np.where(air)):
                if visited[rr0, cc0]:
                    continue
                comp = [(int(rr0), int(cc0))]
                visited[rr0, cc0] = True
                touches_border = False
                idx = 0
                while idx < len(comp):
                    cy_, cx_ = comp[idx]
                    idx += 1
                    if cy_ == 0 or cx_ == 0 or cy_ == h - 1 or cx_ == w - 1:
                        touches_border = True
                    for dy_, dx_ in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        ny_, nx_ = cy_ + dy_, cx_ + dx_
                        if 0 <= ny_ < h and 0 <= nx_ < w and air[ny_, nx_] and not visited[ny_, nx_]:
                            visited[ny_, nx_] = True
                            comp.append((ny_, nx_))
                if not touches_border and len(comp) <= 8:
                    # Fill pinhole iteratively from adjacent live pixels (inherits deepest recessed neighbor!)
                    rem = set(comp)
                    while rem:
                        progressed = False
                        for cy_, cx_ in list(rem):
                            nbs = [
                                (cy_ + dy_, cx_ + dx_)
                                for dy_, dx_ in ((-1, 0), (1, 0), (0, -1), (0, 1))
                                if 0 <= cy_ + dy_ < h and 0 <= cx_ + dx_ < w and live[cy_ + dy_, cx_ + dx_]
                            ]
                            if nbs:
                                # Pick deepest neighbor so filled pinhole naturally reads as recessed dark leaf!
                                best = max(nbs, key=lambda p_: dist[p_])
                                face[cy_, cx_] = face[best]
                                pos[cy_, cx_] = pos[best]
                                nrm[cy_, cx_] = np.array([0.45, -0.25, -0.85], np.float32)
                                dist[cy_, cx_] = dist[best] + 0.08
                                live[cy_, cx_] = True
                                rem.remove((cy_, cx_))
                                progressed = True
                        if not progressed:
                            break
        face[~live] = -1

    part_arr = np.asarray(fb.part_ids, np.int32)
    kind_arr = np.asarray(fb.kinds)
    col_arr = np.asarray(fb.colors, np.float32)
    ink_arr = np.asarray(fb.inks, np.float32)
    bough_arr = np.asarray(fb.bough_ids, np.int32)

    pid = np.where(live, part_arr[np.maximum(face, 0)], -1)
    knd = np.where(live, kind_arr[np.maximum(face, 0)], "")
    bid = np.where(live, bough_arr[np.maximum(face, 0)], -1)
    rgb = np.zeros((h, w, 3), np.float32)
    ink = np.zeros((h, w, 3), np.float32)
    rgb[live] = col_arr[face[live]]
    ink[live] = ink_arr[face[live]]

    outer_edge = np.zeros((h, w), bool)
    soft_crevice = np.zeros((h, w), bool)
    bough_crevice = np.zeros((h, w), bool)

    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        nb_live = np.roll(live, (dy, dx), axis=(0, 1))
        nb_pid = np.roll(pid, (dy, dx), axis=(0, 1))
        nb_bid = np.roll(bid, (dy, dx), axis=(0, 1))
        nb_dist = np.roll(dist, (dy, dx), axis=(0, 1))

        outer_edge |= live & ~nb_live

        diff_part = live & nb_live & (pid != nb_pid)
        gap = dist - nb_dist
        if (dy, dx) in ((1, 0), (0, 1)):
            soft_crevice |= diff_part & (gap > crevice_jump)
            bough_crevice |= diff_part & (bid != nb_bid) & (gap > crevice_jump * 1.4)

    if is_grass:
        # Stardew-style clean grass tuft: grounded dark root border at base + crisp shadow separation between blades,
        # NO clunky black outline strangling the slender sunlit tips!
        bot_air = live & ~np.roll(live, -1, axis=0)   # ground-touching bottom edge
        right_air = live & ~np.roll(live, -1, axis=1) # right shadow edge of blades
        base_zone = live & (pos[..., 2] < 0.065)
        ground_ink = px.thin((bot_air & base_zone) | (outer_edge & (pos[..., 2] < 0.045)))
        crev = px.thin(soft_crevice & ~ground_ink)
        # Subtle root contact shadow + blade overlap darkening
        rgb[crev] = rgb[crev] * 0.64 + ink[crev] * 0.36
        rgb[ground_ink] = rgb[ground_ink] * 0.25 + ink[ground_ink] * 0.75
        # Soft right-edge shade on lower blade flanks for crisp pop against pale earth/stone
        flank = right_air & ~ground_ink & (pos[..., 2] < 0.14)
        rgb[flank] = rgb[flank] * 0.78 + ink[flank] * 0.22
    else:
        out_line = px.thin(outer_edge) & ~px.isolated(outer_edge)
        b_crev = px.thin(bough_crevice & ~out_line & (knd != "twig"))
        s_crev = px.thin(soft_crevice & ~out_line & ~b_crev & (knd != "twig"))
        is_core = live & (knd == "core")

        rgb[is_core] = rgb[is_core] * 0.55 + ink[is_core] * 0.45
        rgb[s_crev] = rgb[s_crev] * 0.54 + ink[s_crev] * 0.46
        rgb[b_crev] = rgb[b_crev] * 0.26 + ink[b_crev] * 0.74
        rgb[out_line] = ink[out_line]

    n_grid = nrm.copy()
    n_grid[..., 1] *= -1

    z_out = pos[..., 2].copy()
    if trunk_data is None:
        z_out = np.maximum(0.005, z_out)

    foliage_px = np.zeros((h, w), PIXEL)
    foliage_px[live] = encode(rgb[live], n_grid[live], z_out[live])
    repair(foliage_px)
    anchor = (u0 - x0, v0 - y0)

    if trunk_data is not None:
        (tax, tay), trunk_px = trunk_data
        th, tw = trunk_px.shape
        fax, fay = anchor
        f_left, f_top = -round(fax), -round(fay)
        t_left, t_top = -round(tax), -round(tay)
        left = min(f_left, t_left)
        top = min(f_top, t_top)
        right = max(f_left + w, t_left + tw)
        bottom = max(f_top + h, t_top + th)
        cw, ch = right - left, bottom - top
        canvas = np.zeros((ch, cw), PIXEL)
        ty0, tx0 = t_top - top, t_left - left
        canvas[ty0 : ty0 + th, tx0 : tx0 + tw] = trunk_px
        fy0, fx0 = f_top - top, f_left - left
        sub = canvas[fy0 : fy0 + h, fx0 : fx0 + w]
        sub_cov = sub["albedo"][..., 3] != 0
        win = live & (~sub_cov | (foliage_px["height"] >= sub["height"]))
        sub[win] = foliage_px[win]
        canvas[fy0 : fy0 + h, fx0 : fx0 + w] = sub
        anchor = (fax - (left - f_left), fay - (top - f_top))
        result = canvas
    else:
        result = foliage_px

    cov = result["albedo"][..., 3] != 0
    rr, cc = np.where(cov)
    r0, r1 = int(rr.min()), int(rr.max()) + 1
    c0, c1 = int(cc.min()), int(cc.max()) + 1
    cropped = result[r0:r1, c0:c1].copy()
    final_anchor = [round(float(anchor[0] - c0), 5), round(float(anchor[1] - r0), 5)]
    return cropped, final_anchor


def save_sprite(name, pixels, anchor):
    Image.fromarray(np.ascontiguousarray(pixels["albedo"])).save(OUT_DIR / f"{name}_albedo.png")
    Image.fromarray(np.ascontiguousarray(pixels["normal"])).save(OUT_DIR / f"{name}_normal.png")
    Image.fromarray(np.ascontiguousarray(pixels["height"])).save(OUT_DIR / f"{name}_height.png")
    Image.fromarray(np.ascontiguousarray(pixels["emission"])).save(OUT_DIR / f"{name}_emission.png")
    h, w = pixels.shape
    cov = pixels["albedo"][..., 3] != 0
    z = (pixels["height"][cov].astype(float) - ZERO) * UNIT
    print(f"Saved {name}: {w}x{h}, anchor={anchor}, z=[{z.min():.3f}, {z.max():.3f}]", flush=True)
    return {"size": [w, h], "anchor": anchor}


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    meta = {}

    fb_maple, trunk_data = build_maple_geometry()
    fb_maple.to_blender_object()
    px_maple, anc_maple = rasterize_foliage(fb_maple, trunk_data=trunk_data, crevice_jump=0.052, is_grass=False)
    meta["maple"] = save_sprite("maple", px_maple, anc_maple)

    fb_box, _ = build_box_geometry()
    obj_box = fb_box.to_blender_object()
    obj_box.location = (2.2, 0.0, 0.0)
    px_box, anc_box = rasterize_foliage(fb_box, trunk_data=None, crevice_jump=0.030, is_grass=False)
    meta["box"] = save_sprite("box", px_box, anc_box)

    fb_grass, _ = build_grass_geometry()
    obj_grass = fb_grass.to_blender_object()
    obj_grass.location = (3.4, 0.0, 0.0)
    px_grass, anc_grass = rasterize_foliage(fb_grass, trunk_data=None, crevice_jump=0.020, is_grass=True)
    meta["grass"] = save_sprite("grass", px_grass, anc_grass)

    (OUT_DIR / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT_DIR / "foliage_sample.blend"))
    print("Done! Saved .blend + sprites to", OUT_DIR, flush=True)


if __name__ == "__main__":
    main()
