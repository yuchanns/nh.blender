#!/usr/bin/env python3
"""Procedural 3D Blender Jianxiu character rig + modular swordbox voxel-slice exporter.

Generates:
  - 20 rigged 3D hero poses: jianxiu_idle_1..4 (with subtle blink on frame 4),
    jianxiu_walk_1..8, jianxiu_run_1..8
  - 4 modular strapped mahogany swordbox models: jianxiu_swords_0..3
  - Soluna manifests: sprites.dl + models.dl in asset/char/slices/

Local Blender character coordinate convention:
  +X = character left (East when facing South)
  -Y = character front (South in Blender = +Y in NetHack)
  +Z = up (feet at Z = 0.0, top of hair ~ Z = 1.20)

Run inside Blender:
  /Applications/Blender.app/Contents/MacOS/Blender --background --python-exit-code 1 \
      --python blender/character/build_jianxiu.py
"""

from __future__ import annotations

import math
import os
import sys
import time
from math import cos, pi, sin
from pathlib import Path

import bmesh
import numpy as np
from mathutils import Matrix, Vector

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "common"))
import paths  # noqa: E402
import pngio  # noqa: E402

paths.setup_sys_path()

from voxelize import (  # noqa: E402
    EMI_NONE,
    MAT_CLOTH,
    MAT_METAL,
    MAT_SKIN,
    MAT_WOOD,
    SliceResult,
    save_slice_strip,
    voxelize_mesh,
)

# Shader flags matching clibs/lit/lit.glsl
F_CHAR = 4
F_TILE = 8
F_CUSTOM = 128
HERO_FLAGS = F_CHAR | F_TILE | F_CUSTOM

SCALE_HERO = 64

# Exact locked Jianxiu color palette sampled from asset/char/jianxiu.png
COL_SKIN = (250, 200, 154)
COL_SKIN_SHADE = (232, 174, 130)
COL_HAIR = (111, 77, 62)
COL_HAIR_DARK = (86, 58, 46)
COL_HAIR_HI = (138, 98, 78)
COL_EYE_WHITE = (248, 248, 244)
COL_EYE_IRIS = (36, 152, 102)
COL_EYE_PUPIL = (24, 68, 52)
COL_BROW = (62, 40, 32)
COL_SCARF = (152, 141, 120)
COL_SCARF_DARK = (122, 112, 94)
COL_TUNIC = (222, 156, 48)
COL_TUNIC_HI = (238, 180, 72)
COL_TUNIC_TRIM = (242, 212, 138)
COL_SASH = (108, 66, 45)
COL_SASH_DARK = (82, 48, 32)
COL_PANTS = (150, 139, 116)
COL_BOOT = (124, 76, 52)
COL_BOOT_DARK = (84, 50, 35)
COL_BRACER = (102, 62, 42)
COL_BOX_WOOD = (112, 58, 40)
COL_BOX_DARK = (82, 40, 28)
COL_BOX_BRASS = (212, 166, 76)
COL_RIBBON = (196, 44, 42)
COL_SWORD_1 = (214, 58, 44)   # crimson tassel/wrap
COL_SWORD_2 = (82, 172, 204)  # cerulean jade-steel
COL_SWORD_3 = (228, 182, 74)  # gilded bronze
COL_STEEL = (204, 216, 228)
COL_INK = (46, 30, 26)


class CharMeshBuilder:
    """Clean hierarchical bmesh builder for stylized 3D pixel-art character anatomy."""

    def __init__(self):
        self.verts: list[tuple[float, float, float]] = []
        self.tris: list[tuple[int, int, int]] = []
        self.colors: list[tuple[int, int, int]] = []
        self.mats: list[int] = []
        self.parts: list[int] = []
        self._next_part = 1

    def new_part(self) -> int:
        pid = self._next_part
        self._next_part += 1
        return pid

    def _commit_bm(self, bm, xform: Matrix, rgb: tuple[int, int, int], mat_id: int, pid: int):
        bmesh.ops.transform(bm, matrix=xform, verts=bm.verts)
        bmesh.ops.triangulate(bm, faces=bm.faces[:])
        bm.verts.ensure_lookup_table()
        base = len(self.verts)
        for v in bm.verts:
            self.verts.append((float(v.co.x), float(v.co.y), float(v.co.z)))
        for f in bm.faces:
            if len(f.verts) == 3:
                self.tris.append((base + f.verts[0].index, base + f.verts[1].index, base + f.verts[2].index))
                self.colors.append(rgb)
                self.mats.append(mat_id)
                self.parts.append(pid)
        bm.free()

    def add_box(self, xform: Matrix, sx: float, sy: float, sz: float, rgb, mat_id: int, pid: int | None = None, bevel: float = 0.0):
        pid = pid if pid is not None else self.new_part()
        bm = bmesh.new()
        bmesh.ops.create_cube(bm, size=1.0)
        bmesh.ops.scale(bm, vec=(sx, sy, sz), verts=bm.verts)
        if bevel > 0.0:
            bmesh.ops.bevel(bm, geom=bm.edges[:], offset=bevel, segments=1, affect="EDGES")
        self._commit_bm(bm, xform, rgb, mat_id, pid)

    def add_ellipsoid(self, xform: Matrix, rx: float, ry: float, rz: float, rgb, mat_id: int, pid: int | None = None, subdiv: int = 2):
        pid = pid if pid is not None else self.new_part()
        bm = bmesh.new()
        bmesh.ops.create_icosphere(bm, subdivisions=subdiv, radius=1.0)
        bmesh.ops.scale(bm, vec=(rx, ry, rz), verts=bm.verts)
        self._commit_bm(bm, xform, rgb, mat_id, pid)

    def add_taper_cyl(
        self,
        xform: Matrix,
        r_bot: float,
        r_top: float,
        height: float,
        rgb,
        mat_id: int,
        pid: int | None = None,
        segs: int = 12,
        scale_y: float = 1.0,
    ):
        pid = pid if pid is not None else self.new_part()
        bm = bmesh.new()
        bmesh.ops.create_cone(
            bm,
            cap_ends=True,
            cap_tris=False,
            segments=segs,
            radius1=r_bot,
            radius2=r_top,
            depth=height,
        )
        if scale_y != 1.0:
            bmesh.ops.scale(bm, vec=(1.0, scale_y, 1.0), verts=bm.verts)
        self._commit_bm(bm, xform, rgb, mat_id, pid)


def mat_trs(pos=(0.0, 0.0, 0.0), rx=0.0, ry=0.0, rz=0.0) -> Matrix:
    """Build local transform: T(pos) @ Rz(rz) @ Ry(ry) @ Rx(rx) (radians)."""
    m = Matrix.Translation(Vector(pos))
    if rz:
        m = m @ Matrix.Rotation(rz, 4, "Z")
    if ry:
        m = m @ Matrix.Rotation(ry, 4, "Y")
    if rx:
        m = m @ Matrix.Rotation(rx, 4, "X")
    return m


def build_jianxiu_pose(
    *,
    bob: float = 0.0,
    lean: float = 0.0,        # forward torso pitch (rad, + leans toward -Y front)
    twist: float = 0.0,       # torso yaw (rad)
    head_nod: float = 0.0,
    blink: bool = False,
    l_hip: float = 0.0,       # + swings forward (-Y)
    r_hip: float = 0.0,
    l_knee: float = 0.0,      # + bends backward (+Y)
    r_knee: float = 0.0,
    l_sh: float = 0.0,        # + swings forward (-Y)
    r_sh: float = 0.0,
    l_elb: float = 0.0,       # + bends forward/up
    r_elb: float = 0.0,
    scarf_sway: float = 0.0,
    hair_sway: float = 0.0,
) -> CharMeshBuilder:
    """Assemble stylized 3D Jianxiu hero (~1.20 tiles tall, facing -Y = South)."""
    cb = CharMeshBuilder()

    # Pelvis root sits at z = 0.43 + bob
    pelvis_z = 0.43 + bob
    m_pelvis = mat_trs((0.0, 0.0, pelvis_z), rx=-lean * 0.35, rz=twist * 0.4)

    # --- LEGS (Left = +X, Right = -X; facing -Y so +rx rotates bottom toward +Y backward!) ---
    # Wait: verify Rotation(a, 'X') on downward limb vector (0, 0, -L):
    # Rx(a) * (0, 0, -L) = (0, L*sin(a), -L*cos(a))
    # So to swing foot FORWARD (toward -Y), we need a = -angle!
    # To bend shin BACKWARD (toward +Y), we need a = +knee!
    for side_sign, hip_a, knee_a in ((1.0, l_hip, l_knee), (-1.0, r_hip, r_knee)):
        hip_pos = (side_sign * 0.072, 0.0, -0.02)
        m_thigh = m_pelvis @ mat_trs(hip_pos, rx=-hip_a)
        pid_pants = cb.new_part()
        # Loose stone-taupe trouser thigh (length 0.21)
        cb.add_taper_cyl(m_thigh @ mat_trs((0, 0, -0.095)), 0.064, 0.070, 0.20, COL_PANTS, MAT_CLOTH, pid_pants, segs=10, scale_y=0.95)
        # Knee cuff
        m_knee = m_thigh @ mat_trs((0, 0, -0.19), rx=knee_a)
        pid_boot = cb.new_part()
        # Wrapped chestnut leather boot calf (length 0.19)
        cb.add_taper_cyl(m_knee @ mat_trs((0, 0, -0.095)), 0.056, 0.060, 0.195, COL_BOOT, MAT_CLOTH, pid_boot, segs=10, scale_y=0.98)
        # Boot wrap bands
        cb.add_taper_cyl(m_knee @ mat_trs((0, 0, -0.04)), 0.063, 0.063, 0.024, COL_BOOT_DARK, MAT_CLOTH, cb.new_part(), segs=10)
        cb.add_taper_cyl(m_knee @ mat_trs((0, 0, -0.11)), 0.060, 0.060, 0.022, COL_BOOT_DARK, MAT_CLOTH, cb.new_part(), segs=10)
        # Foot & sole pointing forward (-Y)
        cb.add_box(m_knee @ mat_trs((0, -0.032, -0.195)), 0.105, 0.165, 0.065, COL_BOOT, MAT_CLOTH, pid_boot, bevel=0.015)
        cb.add_box(m_knee @ mat_trs((0, -0.032, -0.222)), 0.110, 0.172, 0.024, COL_BOOT_DARK, MAT_CLOTH, cb.new_part(), bevel=0.005)

    # --- TORSO & GOLDEN-AMBER DAOIST TUNIC ---
    m_torso = m_pelvis @ mat_trs((0.0, 0.0, 0.03), rx=-lean, rz=twist)
    pid_tunic = cb.new_part()
    # Main upper tunic (broad heroic shoulders, slight taper to waist)
    cb.add_taper_cyl(m_torso @ mat_trs((0, 0, 0.14)), 0.135, 0.155, 0.28, COL_TUNIC, MAT_CLOTH, pid_tunic, segs=12, scale_y=0.76)
    # Cross-collar lapel ridge across chest (-Y front)
    cb.add_box(m_torso @ mat_trs((0.015, -0.098, 0.17), ry=0.52), 0.16, 0.038, 0.045, COL_TUNIC_TRIM, MAT_CLOTH, cb.new_part(), bevel=0.008)
    cb.add_box(m_torso @ mat_trs((-0.025, -0.095, 0.19), ry=-0.48), 0.12, 0.032, 0.038, COL_TUNIC_HI, MAT_CLOTH, cb.new_part(), bevel=0.008)
    # Lower tunic skirt/coattails flaring gently over hips
    cb.add_taper_cyl(m_torso @ mat_trs((0, 0, -0.045)), 0.155, 0.138, 0.145, COL_TUNIC, MAT_CLOTH, cb.new_part(), segs=12, scale_y=0.78)
    # Pale-gold bottom tunic hem trim
    cb.add_taper_cyl(m_torso @ mat_trs((0, 0, -0.112)), 0.158, 0.154, 0.025, COL_TUNIC_TRIM, MAT_CLOTH, cb.new_part(), segs=12, scale_y=0.78)

    # Dark leather waist sash + hanging front cloth tab
    pid_sash = cb.new_part()
    cb.add_taper_cyl(m_torso @ mat_trs((0, 0, 0.032)), 0.148, 0.148, 0.068, COL_SASH, MAT_CLOTH, pid_sash, segs=12, scale_y=0.80)
    cb.add_box(m_torso @ mat_trs((0, -0.115, 0.032)), 0.075, 0.034, 0.076, COL_SASH_DARK, MAT_CLOTH, cb.new_part(), bevel=0.008)
    cb.add_box(m_torso @ mat_trs((0, -0.118, -0.065), rx=0.08 + lean * 0.3), 0.052, 0.026, 0.145, COL_SASH, MAT_CLOTH, cb.new_part(), bevel=0.006)
    # Diagonal shoulder chest strap (for swordbox)
    cb.add_box(m_torso @ mat_trs((0.0, -0.095, 0.14), ry=0.62), 0.25, 0.032, 0.036, COL_SASH_DARK, MAT_CLOTH, cb.new_part(), bevel=0.006)

    # --- ARMS & BRACERS ---
    for side_sign, sh_a, elb_a in ((1.0, l_sh, l_elb), (-1.0, r_sh, r_elb)):
        m_sh = m_torso @ mat_trs((side_sign * 0.162, 0.0, 0.235), rx=-sh_a, ry=side_sign * 0.14)
        pid_sleeve = cb.new_part()
        # Rounded shoulder + golden short sleeve
        cb.add_ellipsoid(m_sh @ mat_trs((0, 0, -0.01)), 0.064, 0.060, 0.064, COL_TUNIC, MAT_CLOTH, pid_sleeve, subdiv=2)
        cb.add_taper_cyl(m_sh @ mat_trs((0, 0, -0.075)), 0.066, 0.056, 0.115, COL_TUNIC, MAT_CLOTH, pid_sleeve, segs=10)
        cb.add_taper_cyl(m_sh @ mat_trs((0, 0, -0.130)), 0.069, 0.066, 0.024, COL_TUNIC_TRIM, MAT_CLOTH, cb.new_part(), segs=10)
        # Forearm + leather bracer + hand
        m_elb = m_sh @ mat_trs((0, 0, -0.145), rx=-elb_a)
        cb.add_taper_cyl(m_elb @ mat_trs((0, 0, -0.065)), 0.044, 0.048, 0.12, COL_SKIN, MAT_SKIN, cb.new_part(), segs=10)
        cb.add_taper_cyl(m_elb @ mat_trs((0, 0, -0.078)), 0.052, 0.050, 0.072, COL_BRACER, MAT_CLOTH, cb.new_part(), segs=10)
        cb.add_ellipsoid(m_elb @ mat_trs((0, 0, -0.142)), 0.042, 0.042, 0.046, COL_SKIN, MAT_SKIN, cb.new_part(), subdiv=2)

    # --- STONE-GREY TRAVEL SCARF / COWL ---
    m_neck = m_torso @ mat_trs((0.0, 0.0, 0.285))
    pid_scarf = cb.new_part()
    cb.add_taper_cyl(m_neck @ mat_trs((0, 0, 0.025)), 0.142, 0.128, 0.092, COL_SCARF, MAT_CLOTH, pid_scarf, segs=14, scale_y=0.92)
    cb.add_taper_cyl(m_neck @ mat_trs((0, -0.008, 0.002)), 0.148, 0.138, 0.044, COL_SCARF_DARK, MAT_CLOTH, cb.new_part(), segs=14, scale_y=0.94)
    # Flowing short scarf tail behind neck (+Y back)
    cb.add_box(
        m_neck @ mat_trs((0.03, 0.125, -0.025), rx=0.35 + lean * 0.5 + scarf_sway * 0.25, rz=scarf_sway * 0.3),
        0.075, 0.036, 0.13, COL_SCARF, MAT_CLOTH, cb.new_part(), bevel=0.010,
    )

    # --- HEAD, FACE, EMERALD EYES & LAYERED CHESTNUT HAIR ---
    m_head = m_neck @ mat_trs((0.0, -0.005, 0.225), rx=head_nod + lean * 0.45, rz=-twist * 0.35)
    pid_face = cb.new_part()
    # Clean stylized anime/pixel head (slightly wider cheeks, soft rounded chin)
    cb.add_ellipsoid(m_head @ mat_trs((0, 0, 0.0)), 0.162, 0.152, 0.172, COL_SKIN, MAT_SKIN, pid_face, subdiv=3)
    # Ears peeking softly on sides
    for sgn in (-1.0, 1.0):
        cb.add_ellipsoid(m_head @ mat_trs((sgn * 0.155, 0.01, -0.015)), 0.026, 0.030, 0.042, COL_SKIN_SHADE, MAT_SKIN, pid_face, subdiv=2)

    # Crisp emerald-jade pixel eyes on front face (-Y)!
    eye_y = -0.142
    for sgn in (-1.0, 1.0):
        ex = sgn * 0.062
        if blink:
            # Closed relaxed eyelid line (idle frame 4 blink!)
            cb.add_box(m_head @ mat_trs((ex, eye_y - 0.006, -0.012)), 0.052, 0.024, 0.020, COL_BROW, MAT_SKIN, cb.new_part())
        else:
            # White sclera backing + vibrant emerald iris + dark pupil + crisp upper brow
            cb.add_box(m_head @ mat_trs((ex, eye_y, -0.008)), 0.052, 0.026, 0.066, COL_EYE_WHITE, MAT_SKIN, cb.new_part())
            cb.add_box(m_head @ mat_trs((ex - sgn * 0.006, eye_y - 0.006, -0.012)), 0.036, 0.026, 0.058, COL_EYE_IRIS, MAT_SKIN, cb.new_part())
            cb.add_box(m_head @ mat_trs((ex - sgn * 0.006, eye_y - 0.010, -0.008)), 0.022, 0.024, 0.032, COL_EYE_PUPIL, MAT_SKIN, cb.new_part())
            cb.add_box(m_head @ mat_trs((ex, eye_y - 0.008, 0.036)), 0.058, 0.026, 0.020, COL_BROW, MAT_SKIN, cb.new_part())

    # Full layered chestnut hair cap, sleek parted crown, cheek-framing locks & tied back hair
    pid_hair = cb.new_part()
    # Sleek main hair dome covering top, back (+Y), and sides (leaving bright face & eyes clear)
    cb.add_ellipsoid(m_head @ mat_trs((0, 0.026, 0.032)), 0.178, 0.164, 0.148, COL_HAIR, MAT_CLOTH, pid_hair, subdiv=3)
    # Warm crown highlight
    cb.add_ellipsoid(m_head @ mat_trs((-0.015, -0.01, 0.148)), 0.120, 0.110, 0.045, COL_HAIR_HI, MAT_CLOTH, cb.new_part(), subdiv=2)
    # Subtle natural parted crown tufts (sleek Witchbrook silhouette)
    for tx, ty, tz, rx_a, ry_a, sx, sy, sz in [
        (0.01, 0.04, 0.168, 0.18, 0.10, 0.056, 0.064, 0.044),
        (-0.06, 0.01, 0.158, -0.10, -0.28, 0.052, 0.058, 0.040),
        (0.07, -0.01, 0.152, -0.08, 0.30, 0.048, 0.055, 0.038),
    ]:
        cb.add_ellipsoid(m_head @ mat_trs((tx, ty, tz), rx=rx_a, ry=ry_a), sx, sy, sz, COL_HAIR, MAT_CLOTH, pid_hair, subdiv=2)
    # Parted bangs cleanly above brows (framing forehead without crowding eyes)
    cb.add_box(m_head @ mat_trs((-0.078, -0.132, 0.118), rx=-0.12, ry=-0.28), 0.088, 0.046, 0.082, COL_HAIR, MAT_CLOTH, cb.new_part(), bevel=0.015)
    cb.add_box(m_head @ mat_trs((0.076, -0.128, 0.124), rx=-0.10, ry=0.30), 0.078, 0.044, 0.076, COL_HAIR_HI, MAT_CLOTH, cb.new_part(), bevel=0.015)
    # Cheek-framing side locks (left & right)
    for sgn in (-1.0, 1.0):
        cb.add_box(
            m_head @ mat_trs((sgn * 0.156, -0.048, -0.022), rx=hair_sway * 0.18, ry=sgn * 0.08),
            0.052, 0.074, 0.190, COL_HAIR_DARK, MAT_CLOTH, cb.new_part(), bevel=0.015,
        )
    # Back hair curtain & compact tied warrior bun (+Y)
    cb.add_box(
        m_head @ mat_trs((0.0, 0.148, -0.030), rx=0.12 + hair_sway * 0.22),
        0.23, 0.078, 0.195, COL_HAIR_DARK, MAT_CLOTH, cb.new_part(), bevel=0.020,
    )
    cb.add_ellipsoid(
        m_head @ mat_trs((0.0, 0.195, 0.055), rx=0.20 + hair_sway * 0.25),
        0.062, 0.056, 0.062, COL_HAIR, MAT_CLOTH, cb.new_part(), subdiv=2,
    )
    # Small crimson hair-tie ribbon at back bun
    cb.add_taper_cyl(m_head @ mat_trs((0.0, 0.182, 0.055), rx=pi * 0.5), 0.042, 0.042, 0.024, COL_RIBBON, MAT_CLOTH, cb.new_part(), segs=10)

    # Plant lowest boot firmly at z = 0 (allowing subtle airborne lift only when bob > 0.03)
    if cb.verts:
        min_z = min(v[2] for v in cb.verts)
        target_min_z = max(0.0, bob - 0.032)
        dz = target_min_z - min_z
        if abs(dz) > 1e-4:
            cb.verts = [(vx, vy, vz + dz) for (vx, vy, vz) in cb.verts]

    return cb


def build_swordbox(swords: int) -> CharMeshBuilder:
    """Build modular back-strapped mahogany swordbox with 0..3 Daoist swords."""
    cb = CharMeshBuilder()
    # Positioned snugly behind hero's back (+Y = +0.165), tilted ~13 deg diagonally like ref!
    m_box = mat_trs((0.02, 0.165, 0.62), rx=-0.04, ry=0.22)
    pid_wood = cb.new_part()
    # Main carved mahogany rectangular scabbard chest (0.20 wide x 0.11 deep x 0.72 tall)
    cb.add_box(m_box, 0.205, 0.105, 0.70, COL_BOX_WOOD, MAT_WOOD, pid_wood, bevel=0.012)
    # Vertical wood-slat ribs on back face
    for sx in (-0.065, 0.0, 0.065):
        cb.add_box(m_box @ mat_trs((sx, 0.052, 0.0)), 0.024, 0.018, 0.66, COL_BOX_DARK, MAT_WOOD, cb.new_part())
    # Top & bottom brass fittings
    cb.add_box(m_box @ mat_trs((0, 0, 0.34)), 0.220, 0.118, 0.042, COL_BOX_BRASS, MAT_METAL, cb.new_part(), bevel=0.006)
    cb.add_box(m_box @ mat_trs((0, 0, -0.34)), 0.220, 0.118, 0.042, COL_BOX_BRASS, MAT_METAL, cb.new_part(), bevel=0.006)
    # Center iron/leather band + signature crimson ribbon tie near upper third
    cb.add_box(m_box @ mat_trs((0, 0, -0.03)), 0.218, 0.118, 0.038, COL_SASH_DARK, MAT_CLOTH, cb.new_part())
    cb.add_box(m_box @ mat_trs((0, 0, 0.21)), 0.222, 0.122, 0.044, COL_RIBBON, MAT_CLOTH, cb.new_part())
    # Crimson ribbon knot tail fluttering off upper side
    cb.add_box(m_box @ mat_trs((0.125, 0.02, 0.17), ry=-0.35), 0.036, 0.024, 0.115, COL_RIBBON, MAT_CLOTH, cb.new_part(), bevel=0.005)

    # 1..3 protruding sword hilts (crossguard, wrapped grip, pommel)
    sword_specs = [
        (-0.058, 0.37, COL_SWORD_1, COL_BOX_BRASS, 0.19),
        (0.000, 0.40, COL_SWORD_2, COL_STEEL, 0.21),
        (0.058, 0.37, COL_SWORD_3, COL_BOX_BRASS, 0.19),
    ]
    for si in range(min(swords, 3)):
        sx, z_base, grip_col, guard_col, h_len = sword_specs[si]
        m_sw = m_box @ mat_trs((sx, 0.0, z_base))
        # Blade neck emerging from box
        cb.add_box(m_sw @ mat_trs((0, 0, 0.015)), 0.036, 0.016, 0.045, COL_STEEL, MAT_METAL, cb.new_part())
        # Crossguard
        cb.add_box(m_sw @ mat_trs((0, 0, 0.045)), 0.088, 0.036, 0.026, guard_col, MAT_METAL, cb.new_part(), bevel=0.005)
        # Wrapped grip
        cb.add_taper_cyl(m_sw @ mat_trs((0, 0, 0.045 + h_len * 0.45)), 0.022, 0.020, h_len * 0.78, grip_col, MAT_CLOTH, cb.new_part(), segs=8)
        # Pommel
        cb.add_ellipsoid(m_sw @ mat_trs((0, 0, 0.045 + h_len * 0.90)), 0.030, 0.026, 0.028, guard_col, MAT_METAL, cb.new_part(), subdiv=2)

    return cb


def slice_char_builder(name: str, cb: CharMeshBuilder, scale: int = SCALE_HERO) -> SliceResult:
    verts = np.asarray(cb.verts, dtype=np.float64)
    tris = np.asarray(cb.tris, dtype=np.int32)
    rgb_arr = np.asarray(cb.colors, dtype=np.float32)
    mat_arr = np.asarray(cb.mats, dtype=np.uint8)
    part_arr = np.asarray(cb.parts, dtype=np.int32)
    ink_vec = np.array(COL_INK, dtype=np.float32)

    def sample_fn(pts: np.ndarray, faces_occ: np.ndarray, geo_nrm: np.ndarray):
        M = len(faces_occ)
        return (
            rgb_arr[faces_occ].copy(),
            mat_arr[faces_occ].copy(),
            np.zeros(M, dtype=np.uint8),
            geo_nrm.copy(),
            part_arr[faces_occ].copy(),
            np.broadcast_to(ink_vec, (M, 3)).copy(),
        )

    return voxelize_mesh(
        name,
        verts,
        tris,
        scale,
        sample_fn,
        z_min_clip=-0.02,
        shell_radius=0.68,
        joint_darken=1.0,
        crevice_ink_blend=0.24,
        solid_fill_xy=True,
    )


def main():
    t0 = time.time()
    out_dir = Path(os.environ.get("NH_CHAR_OUT", str(paths.default_asset_root() / "char" / "slices")))
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Exporting 3D Jianxiu character slices -> {out_dir}", flush=True)

    results: list[SliceResult] = []

    def add(name: str, cb: CharMeshBuilder):
        res = slice_char_builder(name, cb, SCALE_HERO)
        save_slice_strip(out_dir, res)
        area = res.width * 2 * res.height * res.layers
        print(
            f"  [char] {name:20s} {res.width:2d}x{res.height:2d}x{res.layers:2d} "
            f"anchor=({res.ox:4.1f},{res.oy:4.1f}) z0={res.z0:2d} "
            f"occ={res.occ_voxels:5d} area={area/1e6:.3f}Mpx",
            flush=True,
        )
        results.append(res)

    # 1. Idle (4 frames — breathing + subtle arm relax + natural blink on frame 4!)
    idle_params = [
        dict(bob=0.000, l_sh=0.03, r_sh=-0.03, l_elb=0.14, r_elb=0.14, scarf_sway=0.0, blink=False),
        dict(bob=0.014, l_sh=0.05, r_sh=-0.01, l_elb=0.18, r_elb=0.16, scarf_sway=0.18, blink=False),
        dict(bob=0.022, l_sh=0.02, r_sh=0.02, l_elb=0.16, r_elb=0.18, scarf_sway=0.08, blink=False),
        dict(bob=0.008, l_sh=-0.01, r_sh=-0.04, l_elb=0.14, r_elb=0.14, scarf_sway=-0.12, blink=True),
    ]
    for fi, kw in enumerate(idle_params, 1):
        add(f"jianxiu_idle_{fi}", build_jianxiu_pose(**kw))

    # 2. Walk (8 frames — smooth 2-step cycle matching hero.lua ACTIONS.walk)
    for fi in range(8):
        ph = fi * (2.0 * pi / 8.0)
        s = sin(ph)
        c = cos(ph)
        bob = abs(s) * 0.028
        l_hip = s * 0.48
        r_hip = -s * 0.48
        l_knee = max(0.0, -c) * 0.52 + max(0.0, -s) * 0.22
        r_knee = max(0.0, c) * 0.52 + max(0.0, s) * 0.22
        l_sh = -s * 0.42
        r_sh = s * 0.42
        l_elb = 0.24 + max(0.0, -s) * 0.28
        r_elb = 0.24 + max(0.0, s) * 0.28
        add(
            f"jianxiu_walk_{fi + 1}",
            build_jianxiu_pose(
                bob=bob,
                lean=0.08,
                twist=-s * 0.12,
                head_nod=-0.04,
                l_hip=l_hip,
                r_hip=r_hip,
                l_knee=l_knee,
                r_knee=r_knee,
                l_sh=l_sh,
                r_sh=r_sh,
                l_elb=l_elb,
                r_elb=r_elb,
                scarf_sway=c * 0.35,
                hair_sway=abs(s) * 0.25,
            ),
        )

    # 3. Run (8 frames — dynamic forward-leaning Wuxia sprint matching hero.lua ACTIONS.run)
    for fi in range(8):
        ph = fi * (2.0 * pi / 8.0)
        s = sin(ph)
        c = cos(ph)
        bob = abs(s) * 0.052 + 0.010
        l_hip = s * 0.78 + 0.08
        r_hip = -s * 0.78 + 0.08
        l_knee = max(0.0, -c) * 0.92 + max(0.0, -s) * 0.45 + 0.12
        r_knee = max(0.0, c) * 0.92 + max(0.0, s) * 0.45 + 0.12
        l_sh = -s * 0.72
        r_sh = s * 0.72
        l_elb = 0.65 + max(0.0, -s) * 0.45
        r_elb = 0.65 + max(0.0, s) * 0.45
        add(
            f"jianxiu_run_{fi + 1}",
            build_jianxiu_pose(
                bob=bob,
                lean=0.22,
                twist=-s * 0.20,
                head_nod=-0.10,
                l_hip=l_hip,
                r_hip=r_hip,
                l_knee=l_knee,
                r_knee=r_knee,
                l_sh=l_sh,
                r_sh=r_sh,
                l_elb=l_elb,
                r_elb=r_elb,
                scarf_sway=0.55 + c * 0.40,
                hair_sway=0.45 + abs(s) * 0.35,
            ),
        )

    # 4. Modular strapped mahogany swordbox (0..3 swords)
    for sw in range(4):
        add(f"jianxiu_swords_{sw}", build_swordbox(sw))

    # Emit sprites.dl & models.dl
    sprites_dl = []
    models_dl = ["models :"]
    total_px = 0
    total_bytes = 0
    for res in results:
        total_px += res.width * 2 * res.height * res.layers
        total_bytes += (out_dir / f"{res.name}.png").stat().st_size
        sprites_dl.extend([
            "---",
            f"name : {res.name}",
            f"filename : {res.name}.png",
            f"number : {res.layers}",
            f"size : {res.width * 2}x{res.height}",
            f"x : {int(round(res.ox * 2))}",
            f"y : {int(round(res.oy))}",
        ])
        models_dl.extend([
            "\t---",
            f"\tname : {res.name}",
            f"\tscale : {res.scale}",
            f"\tlayers : {res.layers}",
            f"\tw : {res.width}",
            f"\th : {res.height}",
            f"\tox : {res.ox:.4f}",
            f"\toy : {res.oy:.4f}",
            f"\tz : {res.z0}",
            f"\tflags : {HERO_FLAGS}",
            f"\tfp_x : {res.footprint[0]}",
            f"\tfp_y : {res.footprint[1]}",
        ])

    (out_dir / "sprites.dl").write_text("\n".join(sprites_dl) + "\n")
    (out_dir / "models.dl").write_text("\n".join(models_dl) + "\n")

    dt = time.time() - t0
    print(
        f"\nDONE in {dt:.1f}s: {len(results)} char slice models, "
        f"raw_area={total_px/1e6:.2f} Mpx, disk={total_bytes/1024:.1f} KiB",
        flush=True,
    )


if __name__ == "__main__":
    main()
