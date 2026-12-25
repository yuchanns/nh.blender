#!/usr/bin/env python3
"""Build all Phase 1 seamless high-density world voxel slice strips + top-down ground atlas.

Run inside Blender:
  /Applications/Blender.app/Contents/MacOS/Blender --background --python-exit-code 1 \
      --python blender/slicer/build_world.py
"""

from __future__ import annotations

import math
import os
import sys
import time
from functools import partial
from math import pi
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from mathutils import Vector

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "common"))
import paths  # noqa: E402
import pngio  # noqa: E402

paths.setup_sys_path()

import build_all_foliage_blender as baf  # noqa: E402
import build_foliage_blender as bfb  # noqa: E402
import build_rocks_blender as brb  # noqa: E402
import render_v8 as rv8  # noqa: E402
import scenery  # noqa: E402
import surfaces_v8 as sv8  # noqa: E402
import xian2_build as kit  # noqa: E402
import xian2_land as land  # noqa: E402
from render import color, fx, rp  # noqa: E402
from scenery import d  # noqa: E402
from voxelize import (  # noqa: E402
    EMI_FLAME,
    EMI_NONE,
    EMI_PANE,
    EMI_STONE_LAMP,
    MAT_CLOTH,
    MAT_EARTH,
    MAT_LEAF,
    MAT_METAL,
    MAT_PETAL,
    MAT_PLASTER,
    MAT_ROOF,
    MAT_STONE,
    MAT_WATER,
    MAT_WOOD,
    SliceResult,
    save_slice_strip,
    voxelize_mesh,
)

# Shader flags matching clibs/lit/lit.glsl
F_GATE = 1
F_TREE = 2
F_CHAR = 4
F_TILE = 8
F_LOW_PLANT = 16
F_FLOOR = 32
F_STAIR_GVEG = 64
F_CUSTOM = 128
F_WIND = 8192

# Hard per-category maximum slice-layer budgets (enforced per model on final trimmed `layers`).
CATEGORY_MAX_LAYERS = {
    "flora": 4,
    "rock": 16,
    "tree": 24,
    "arch": 32,
}

# Decoupled horizontal voxel density (`scale`) and vertical slice density (`z_scale`) per tile,
# applied directly to the unmodified 51f115d Blender models, materials, and ground atlas:
#   arch  (<=32): scale_xy=42; z_scale=15 for tall timber facades/corners,
#                 z_scale=20 for plaster facades/corners, doors, walls, stairs & props.
#   rock  (<=16): scale_xy=36; z_scale=23 for all boulders & garden_rock.
#   tree  (<=24): scale_xy=26..30; z_scale=7.5..11.0 (slab-clamped canopy, full-slab trunks).
#   flora (<=4):  scale_xy=26..36; z_scale=7.5..20.0 (slab-clamped leaves, full-slab stems/petals).
SCALE_ARCH_XY, SCALE_ARCH_Z, SCALE_ARCH_TALL_Z = 42, 20, 15
SCALE_ROCK_XY, SCALE_ROCK_Z = 36, 23
TREE_SPEC = {
    "maple": (26, 7.5, 0.64, 0.28),
    "pine": (26, 8.5, 0.64, 0.28),
    "pine_small": (26, 10.0, 0.64, 0.28),
    "ginkgo": (28, 11.0, 0.62, 0.28),
    "bamboo": (30, 10.0, 0.58, 0.28),
}
FLORA_SPEC = {
    "box": (26, 7.5, 0.60, 0.30),
    "jade": (26, 8.0, 0.60, 0.32),
    "flowers_white": (36, 12.0, 0.56, 0.30),
    "flowers_pink": (36, 12.0, 0.56, 0.30),
    "flowers_red": (36, 12.0, 0.56, 0.30),
    "flowers_lily": (36, 10.5, 0.56, 0.30),
    "grass": (36, 15.0, 0.56, 0.35),
    "grass_small": (36, 20.0, 0.56, 0.35),
    "fern": (36, 20.0, 0.58, 0.35),
    "herb": (36, 20.0, 0.58, 0.35),
}

GROUND_TILE_PX = 128
GROUND_PAD = 4
GROUND_CELL = GROUND_TILE_PX + GROUND_PAD * 2


def mat_id_from_arch(mat_name: str, kind_name: str) -> int:
    if mat_name in ("water", "spray", "foam"):
        return MAT_WATER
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
    if mat_name in ("fern", "moss", "leaf", "fir", "shadow") or kind_name == "lotus":
        return MAT_LEAF
    if mat_name in ("paver", "silhouette") or kind_name in ("earth", "trail"):
        return MAT_EARTH
    return MAT_STONE


def emi_kind_from_arch(mat_name: str, kind_name: str) -> int:
    if mat_name == "pane":
        return EMI_PANE
    if kind_name in ("lightbox", "flame") or mat_name in ("fire", "hot", "ember"):
        return EMI_FLAME
    if mat_name == "paper" and kind_name == "stone_lamp":
        return EMI_STONE_LAMP
    if mat_name == "paper":
        return EMI_FLAME
    return EMI_NONE


def triangulate_geo(geo: rv8.Geometry):
    """Convert Geometry quad/ngon faces to triangle array + per-triangle part index."""
    tris = []
    tri_parts = []
    for fi, face in enumerate(geo.faces):
        part = geo.parts[fi]
        v0 = face[0]
        for k in range(1, len(face) - 1):
            tris.append((v0, face[k], face[k + 1]))
            tri_parts.append(part)
    return (
        np.asarray(geo.vertices, dtype=np.float64),
        np.asarray(tris, dtype=np.int32),
        np.asarray(tri_parts, dtype=np.int32),
    )


def slice_architecture(
    name: str,
    builder,
    *,
    scale: int = SCALE_ARCH_XY,
    z_scale: int = SCALE_ARCH_Z,
    variant: int = 0,
    z_min_clip: float | None = 0.0,
    z_max_clip: float | None = None,
    connect_sides: str = "",
    solid_fill_xy: bool = True,
    flags: int = F_TILE,
) -> tuple[SliceResult, int]:
    geo = rv8.Geometry(variant)
    with patch.object(d, "mesh", geo.mesh):
        builder(geo)

    verts, tris, tri_parts = triangulate_geo(geo)
    mat_idx_arr, kind_arr, owner_arr = map(np.asarray, zip(*geo.tags))
    mat_names = np.array(list(rp.INDEX))
    group_arr = np.asarray(geo.groups)

    part_mat_id = np.array(
        [mat_id_from_arch(str(mat_names[m]), str(k)) for m, k in zip(mat_idx_arr, kind_arr)],
        dtype=np.uint8,
    )
    part_emi = np.array(
        [emi_kind_from_arch(str(mat_names[m]), str(k)) for m, k in zip(mat_idx_arr, kind_arr)],
        dtype=np.uint8,
    )

    def sample_fn(pts: np.ndarray, faces_occ: np.ndarray, geo_nrm: np.ndarray):
        parts = tri_parts[faces_occ]
        p_ns = SimpleNamespace(
            pos=pts,
            mat=mat_idx_arr[parts],
            kind=kind_arr[parts],
            group=group_arr[parts],
            material=mat_names[mat_idx_arr[parts]],
            variant=variant,
        )
        rgb = sv8.pigment(p_ns).astype(np.float32)
        mat_id = part_mat_id[parts]
        emi = part_emi[parts]
        # Give warm glowing paper lanterns rich warm lantern albedo too
        lb = kind_arr[parts] == "lightbox"
        if lb.any():
            rgb[lb] = np.array([152.0, 56.0, 26.0], dtype=np.float32)
        fl = kind_arr[parts] == "flame"
        if fl.any():
            rgb[fl] = np.array([255.0, 178.0, 48.0], dtype=np.float32)
        wt = mat_id == MAT_WATER
        if wt.any():
            rgb[wt] = np.array([48.0, 192.0, 204.0], dtype=np.float32)
        return rgb, mat_id, emi, geo_nrm, parts, None

    res = voxelize_mesh(
        name,
        verts,
        tris,
        scale,
        sample_fn,
        z_scale=z_scale,
        z_min_clip=z_min_clip,
        z_max_clip=z_max_clip,
        connect_sides=connect_sides,
        solid_fill_xy=solid_fill_xy,
        shell_radius=0.68,
        joint_darken=0.78,
    )
    return res, flags


def extract_tree_trunk_and_leaves(kind: str):
    """Extract BOTH the 3D Blender trunk Geometry AND the 3D LeafBuilder without 2D rasterizing."""
    captured_geo = []

    def fake_raster(geo, phase):
        captured_geo.append(geo)
        return SimpleNamespace(anchor=(0, 0))

    def fake_decorate(p, tile):
        return None

    with (
        patch.object(bfb, "raster", fake_raster),
        patch.object(bfb, "decorate", fake_decorate),
        patch.object(baf, "raster", fake_raster),
        patch.object(baf, "decorate", fake_decorate),
    ):
        if kind == "maple":
            fb, _ = bfb.build_maple_geometry()
        elif kind == "pine":
            fb, _ = baf.build_pine_geometry(0)
        elif kind == "pine_small":
            fb, _ = baf.build_pine_geometry(1)
        elif kind == "ginkgo":
            fb, _ = baf.build_ginkgo_geometry()
        else:
            raise ValueError(kind)

    assert len(captured_geo) == 1, f"Expected 1 trunk geo for {kind}, got {len(captured_geo)}"
    return captured_geo[0], fb


def slice_foliage(
    name: str,
    fb,
    *,
    trunk_geo: rv8.Geometry | None = None,
    scale: int = 36,
    z_scale: float = 15.0,
    shell_radius: float = 0.60,
    center_band: float | None = 0.28,
    full_slab_boughs: tuple[int, ...] = (),
    flags: int = F_TILE | F_LOW_PLANT | F_CUSTOM | F_WIND,
) -> tuple[SliceResult, int]:
    """Slice a LeafBuilder (plus optional 3D gnarled tree trunk Geometry) into voxels."""
    leaf_verts = np.asarray(fb.vertices, dtype=np.float64)
    leaf_tris = np.asarray(fb.faces, dtype=np.int32)
    n_leaf_tris = len(leaf_tris)

    leaf_rgb = np.asarray(fb.colors, dtype=np.float32)
    leaf_ink = np.asarray(fb.inks, dtype=np.float32)
    leaf_bough = np.asarray(fb.bough_ids, dtype=np.int32)
    leaf_part = np.asarray(fb.part_ids, dtype=np.int32)
    leaf_kinds = np.asarray(fb.kinds)
    leaf_mat = np.full(n_leaf_tris, MAT_LEAF, dtype=np.uint8)
    for fi, k in enumerate(leaf_kinds):
        ks = str(k)
        if ks in ("twig", "stem", "trunk", "cane", "node"):
            leaf_mat[fi] = MAT_WOOD
        elif ks in ("petal", "flower", "blossom", "center"):
            leaf_mat[fi] = MAT_PETAL

    has_custom_nrm = np.zeros(n_leaf_tris, dtype=bool)
    custom_nrm = np.zeros((n_leaf_tris, 3), dtype=np.float32)
    for fi, cn in enumerate(fb.normals):
        if cn is not None:
            has_custom_nrm[fi] = True
            custom_nrm[fi] = (float(cn[0]), float(cn[1]), float(cn[2]))

    full_slab = np.isin(leaf_kinds, ["core", "petal", "flower", "blossom", "center", "stem", "twig", "trunk", "cane", "node"])
    if full_slab_boughs:
        full_slab |= np.isin(leaf_bough, full_slab_boughs)
    if trunk_geo is not None and len(trunk_geo.faces) > 0:
        t_verts, t_tris, t_parts = triangulate_geo(trunk_geo)
        t_offset = len(leaf_verts)
        verts = np.concatenate([leaf_verts, t_verts], axis=0)
        tris = np.concatenate([leaf_tris, t_tris + t_offset], axis=0)
        full_slab = np.concatenate([full_slab, np.ones(len(t_tris), dtype=bool)], axis=0)
        t_mat_idx, t_kind_arr, _ = map(np.asarray, zip(*trunk_geo.tags))
        t_mat_names = np.array(list(rp.INDEX))
        t_group_arr = np.asarray(trunk_geo.groups)
        trunk_ink = np.array([56.0, 26.0, 28.0], dtype=np.float32)
    else:
        verts = leaf_verts
        tris = leaf_tris
        t_parts = None

    def sample_fn(pts: np.ndarray, faces_occ: np.ndarray, geo_nrm: np.ndarray):
        M = len(faces_occ)
        rgb = np.zeros((M, 3), dtype=np.float32)
        mat_id = np.full(M, MAT_LEAF, dtype=np.uint8)
        emi = np.zeros(M, dtype=np.uint8)
        nrm = geo_nrm.copy()
        part_id = np.zeros(M, dtype=np.int32)
        ink_out = np.zeros((M, 3), dtype=np.float32)

        is_leaf = faces_occ < n_leaf_tris
        if is_leaf.any():
            lf = faces_occ[is_leaf]
            rgb[is_leaf] = leaf_rgb[lf]
            mat_id[is_leaf] = leaf_mat[lf]
            use_c = has_custom_nrm[lf]
            if use_c.any():
                idx_l = np.where(is_leaf)[0][use_c]
                nrm[idx_l] = custom_nrm[lf[use_c]]
            # Use bough_id (or part_id for small plants) for painterly cluster separation
            use_b = leaf_bough[lf] > 0
            part_id[is_leaf] = np.where(use_b, leaf_bough[lf], leaf_part[lf])
            ink_out[is_leaf] = leaf_ink[lf]

        is_trunk = ~is_leaf
        if is_trunk.any() and t_parts is not None:
            tf = faces_occ[is_trunk] - n_leaf_tris
            tp = t_parts[tf]
            p_ns = SimpleNamespace(
                pos=pts[is_trunk],
                mat=t_mat_idx[tp],
                kind=t_kind_arr[tp],
                group=t_group_arr[tp],
                material=t_mat_names[t_mat_idx[tp]],
                variant=0,
            )
            rgb[is_trunk] = sv8.pigment(p_ns).astype(np.float32)
            mat_id[is_trunk] = MAT_WOOD
            part_id[is_trunk] = 10000 + tp
            ink_out[is_trunk] = trunk_ink

        return rgb, mat_id, emi, nrm, part_id, ink_out

    res = voxelize_mesh(
        name,
        verts,
        tris,
        scale,
        sample_fn,
        z_scale=z_scale,
        z_min_clip=0.0,
        shell_radius=shell_radius,
        joint_darken=1.0,
        crevice_ink_blend=0.26,
        solid_fill_xy=False,
        center_band=center_band,
        full_slab_faces=full_slab,
    )
    return res, flags


def slice_rock(
    name: str,
    *,
    scale: int = SCALE_ROCK_XY,
    z_scale: int = SCALE_ROCK_Z,
) -> tuple[SliceResult, int]:
    rb, z0 = brb.build_rock_spec(name)
    verts = np.asarray(rb.vertices, dtype=np.float64)
    tris = np.asarray(rb.faces, dtype=np.int32)
    rgb_arr = np.asarray(rb.colors, dtype=np.float32)
    ink_arr = np.asarray(rb.inks, dtype=np.float32)
    part_arr = np.asarray(rb.part_ids, dtype=np.int32)
    kind_arr = np.asarray(rb.kinds)
    mat_arr = np.where(kind_arr == "moss", MAT_LEAF, MAT_STONE).astype(np.uint8)
    nrm_arr = np.array([(float(n.x), float(n.y), float(n.z)) for n in rb.normals], dtype=np.float32)

    def sample_fn(pts: np.ndarray, faces_occ: np.ndarray, geo_nrm: np.ndarray):
        return (
            rgb_arr[faces_occ].copy(),
            mat_arr[faces_occ],
            np.zeros(len(faces_occ), dtype=np.uint8),
            nrm_arr[faces_occ].copy(),
            part_arr[faces_occ],
            ink_arr[faces_occ].copy(),
        )

    res = voxelize_mesh(
        name,
        verts,
        tris,
        scale,
        sample_fn,
        z_scale=z_scale,
        z_min_clip=z0,
        shell_radius=0.68,
        joint_darken=1.0,
        crevice_ink_blend=0.30,
        solid_fill_xy=True,
    )
    return res, F_TILE | F_CUSTOM


def _periodic_value_noise(u: np.ndarray, v: np.ndarray, period_x: int, period_y: int, seed: int) -> np.ndarray:
    """Smooth tileable 2D value noise periodic on [0, 1)^2 -> zero seams across tiles."""
    x = (u % 1.0) * period_x
    y = (v % 1.0) * period_y
    x0 = np.floor(x).astype(np.int64) % period_x
    y0 = np.floor(y).astype(np.int64) % period_y
    x1 = (x0 + 1) % period_x
    y1 = (y0 + 1) % period_y
    fx = x - np.floor(x)
    fy = y - np.floor(y)
    fx = fx * fx * (3.0 - 2.0 * fx)
    fy = fy * fy * (3.0 - 2.0 * fy)

    def h(ix, iy):
        n = (ix * 374761393 + iy * 668265263 + seed * 1442695041) & 0xFFFFFFFF
        n = ((n ^ (n >> 13)) * 1274126177) & 0xFFFFFFFF
        return ((n ^ (n >> 16)) & 0xFFFF).astype(np.float32) / 65535.0

    a = h(x0, y0) * (1.0 - fx) + h(x1, y0) * fx
    b = h(x0, y1) * (1.0 - fx) + h(x1, y1) * fx
    return a * (1.0 - fy) + b * fy


def render_topdown_corridor(variant: int, size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Render seamless top-down stepping-stone corridor tile directly from render_v8.corridor."""
    geo = rv8.Geometry(variant)
    with patch.object(d, "mesh", geo.mesh):
        rv8.corridor(geo)

    verts, tris, tri_parts = triangulate_geo(geo)
    mat_idx_arr, kind_arr, _ = map(np.asarray, zip(*geo.tags))
    mat_names = np.array(list(rp.INDEX))

    from mathutils.bvhtree import BVHTree

    bvh = BVHTree.FromPolygons([tuple(p) for p in verts], [tuple(t) for t in tris])
    down = Vector((0.0, 0.0, -1.0))

    # Build seamless periodic beaten earth base first
    yy, xx = np.mgrid[:size, :size]
    u = (xx + 0.5) / size
    v = (yy + 0.5) / size
    n_lo = _periodic_value_noise(u, v, 4, 4, 290 + variant)
    n_hi = _periodic_value_noise(u, v, 12, 12, 310 + variant)
    n_mix = 0.64 * n_lo + 0.36 * n_hi
    trail_pal = np.array([color(c) for c in "986c4c af8057 c49663 cfa670".split()], dtype=np.float32)
    rgb = trail_pal[np.digitize(n_mix, [0.31, 0.45, 0.66])]
    mat_id = np.full((size, size), MAT_EARTH, dtype=np.uint8)
    nrm = np.zeros((size, size, 3), dtype=np.float32)
    nrm[..., 2] = 1.0
    # Subtle earth micro-relief normal
    nrm[..., 0] = (n_hi - 0.5) * 0.14
    nrm[..., 1] = (_periodic_value_noise(u + 0.25, v + 0.25, 12, 12, 330 + variant) - 0.5) * 0.14

    # Project Blender stepping stones (z > 0.002) onto top-down grid
    stone_mask = np.zeros((size, size), dtype=bool)
    stone_part = np.full((size, size), -1, dtype=np.int32)
    for row in range(size):
        wy = (row + 0.5) / size - 0.5  # Blender Y (-0.5..+0.5)
        for col in range(size):
            wx = (col + 0.5) / size - 0.5
            loc, fn, fi, _ = bvh.ray_cast(Vector((wx, wy, 1.0)), down)
            if fi is not None and loc.z > 0.002:
                part = int(tri_parts[fi])
                mname = str(mat_names[mat_idx_arr[part]])
                base_c = sv8.PIGMENTS[mat_idx_arr[part]].copy()
                # Subtle granite speckle
                sp = _periodic_value_noise(
                    np.array([u[row, col]]), np.array([v[row, col]]), 8, 8, 410 + part
                )[0]
                if sp > 0.70:
                    base_c *= np.array([0.945, 0.957, 0.972], dtype=np.float32)
                rgb[row, col] = base_c
                mat_id[row, col] = MAT_STONE
                nrm[row, col] = (fn.x, -fn.y, abs(fn.z))
                stone_mask[row, col] = True
                stone_part[row, col] = part

    # Crisp dark bevel outline around stepping stones
    edge = np.zeros((size, size), dtype=bool)
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        nb = np.roll(stone_mask, (dy, dx), axis=(0, 1))
        edge |= stone_mask & (~nb)
    rgb[edge] *= 0.68
    nlen = np.linalg.norm(nrm, axis=-1, keepdims=True)
    nrm = nrm / np.maximum(nlen, 1e-6)
    return rgb, mat_id, nrm


def build_ground_atlas(out_dir: Path) -> list[str]:
    """Generate 11 seamless tileable 128x128 top-down ground tiles with 4px wrapped borders.

    Layout: 11 tiles arranged horizontally. Each tile has TWO adjacent (GROUND_CELL x GROUND_CELL)
    squares: left = (R, G, B, mat_id), right = (enc(nx), enc(ny), enc(nz), 255).
    """
    S = GROUND_TILE_PX
    P = GROUND_PAD
    C = GROUND_CELL
    yy, xx = np.mgrid[:S, :S]
    u = (xx + 0.5) / S
    v = (yy + 0.5) / S

    tiles_data: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []

    def make_flat_nrm(nx_arr, ny_arr):
        nrm = np.stack([nx_arr, ny_arr, np.ones_like(nx_arr)], axis=-1).astype(np.float32)
        nrm /= np.maximum(np.linalg.norm(nrm, axis=-1, keepdims=True), 1e-6)
        return nrm

    # 1-2. floor_stone_0, floor_stone_1 (dressed flagstone with subtle N/W bevel seam)
    for vi, base_name in enumerate(("slate2", "blue")):
        base_c = sv8.PIGMENTS[rp.INDEX[base_name]].astype(np.float32)
        rgb = np.broadcast_to(base_c, (S, S, 3)).copy()
        n1 = _periodic_value_noise(u, v, 6, 6, 101 + vi * 17)
        n2 = _periodic_value_noise(u, v, 14, 14, 121 + vi * 17)
        rgb[n1 > 0.70] *= np.array([0.94, 0.955, 0.975], dtype=np.float32)
        rgb[n2 < 0.22] *= np.array([1.03, 1.03, 1.04], dtype=np.float32)
        # Subtle mortar seam on N (row 0..1) and W (col 0..1) only -> clean grid without double-width lines
        seam = (yy <= 1) | (xx <= 1)
        rgb[seam] *= 0.76
        nx = np.where(xx == 2, 0.22, np.where(xx == S - 1, -0.18, (n2 - 0.5) * 0.08))
        ny = np.where(yy == 2, -0.22, np.where(yy == S - 1, 0.18, (n1 - 0.5) * 0.08))
        tiles_data.append((f"floor_stone_{vi}", rgb, np.full((S, S), MAT_STONE, np.uint8), make_flat_nrm(nx, ny)))

    # 3. floor_earth (warm packed earth, 100% periodic seamless)
    ne1 = _periodic_value_noise(u, v, 4, 4, 201)
    ne2 = _periodic_value_noise(u, v, 12, 12, 209)
    epal = np.array([color(c) for c in "bf8558 c9905e d49960 d99f68".split()], dtype=np.float32)
    rgb_e = epal[np.digitize(0.64 * ne1 + 0.36 * ne2, [0.31, 0.45, 0.66])]
    tiles_data.append((
        "floor_earth",
        rgb_e,
        np.full((S, S), MAT_EARTH, np.uint8),
        make_flat_nrm((ne2 - 0.5) * 0.12, (ne1 - 0.5) * 0.12),
    ))

    # 4. floor_timber (3 horizontal E-W planks with rich wood grain & subtle seams)
    rgb_t = np.zeros((S, S, 3), dtype=np.float32)
    plank_mats = ("honey", "sand", "ochre")
    band_h = S / 3.0
    for pi_idx, pm in enumerate(plank_mats):
        r0 = int(round(pi_idx * band_h))
        r1 = int(round((pi_idx + 1) * band_h))
        rgb_t[r0:r1, :] = sv8.PIGMENTS[rp.INDEX[pm]]
    grain = _periodic_value_noise(u, v, 3, 24, 251)
    rgb_t[grain > 0.72] *= np.array([0.93, 0.88, 0.88], dtype=np.float32)
    rgb_t[grain < 0.20] *= np.array([1.03, 1.02, 1.00], dtype=np.float32)
    plank_seam = np.zeros((S, S), dtype=bool)
    for pi_idx in range(3):
        ry = int(round(pi_idx * band_h))
        plank_seam[ry : min(S, ry + 2), :] = True
    # Staggered vertical plank end joints
    plank_seam[0 : int(round(band_h)), 28:30] = True
    plank_seam[int(round(band_h)) : int(round(2 * band_h)), 88:90] = True
    plank_seam[int(round(2 * band_h)) : S, 54:56] = True
    rgb_t[plank_seam] *= 0.72
    tiles_data.append((
        "floor_timber",
        rgb_t,
        np.full((S, S), MAT_WOOD, np.uint8),
        make_flat_nrm((grain - 0.5) * 0.06, np.where(plank_seam, -0.20, 0.0)),
    ))

    # 5-8. corridor_0..3 (beaten trail + Blender stepping stones)
    for vi in range(4):
        rgb_c, mat_c, nrm_c = render_topdown_corridor(vi, S)
        tiles_data.append((f"corridor_{vi}", rgb_c, mat_c, nrm_c))

    # 9-11. rock_soil, rock_moss, rock_crag (100% periodic seamless mountain ground for 4-corner blending!)
    # Soil (0): warm mountain loam
    ns1 = _periodic_value_noise(u, v, 4, 4, 501)
    ns2 = _periodic_value_noise(u, v, 14, 14, 509)
    soil_pal = np.array([color(c) for c in "9c6c4a ad7952 ba845b c48e65".split()], dtype=np.float32)
    rgb_s = soil_pal[np.digitize(0.60 * ns1 + 0.40 * ns2, [0.28, 0.50, 0.74])]
    tiles_data.append((
        "rock_soil",
        rgb_s,
        np.full((S, S), MAT_EARTH, np.uint8),
        make_flat_nrm((ns2 - 0.5) * 0.16, (ns1 - 0.5) * 0.16),
    ))

    # Moss (1): lush mountain moss-turf
    nm1 = _periodic_value_noise(u, v, 5, 5, 601)
    nm2 = _periodic_value_noise(u, v, 16, 16, 613)
    moss_pal = np.array([color(c) for c in "5d7434 6b8038 728638 7f9440".split()], dtype=np.float32)
    rgb_m = moss_pal[np.digitize(0.55 * nm1 + 0.45 * nm2, [0.28, 0.52, 0.76])]
    tiles_data.append((
        "rock_moss",
        rgb_m,
        np.full((S, S), MAT_LEAF, np.uint8),
        make_flat_nrm((nm2 - 0.5) * 0.22, (nm1 - 0.5) * 0.22),
    ))

    # Crag (2): cool mossy mountain slate ground
    nc1 = _periodic_value_noise(u, v, 5, 5, 701)
    nc2 = _periodic_value_noise(u, v, 14, 14, 719)
    crag_pal = np.array([color(c) for c in "54656e 63737c 657e3c 71808a".split()], dtype=np.float32)
    rgb_r = crag_pal[np.digitize(0.55 * nc1 + 0.45 * nc2, [0.30, 0.56, 0.74])]
    tiles_data.append((
        "rock_crag",
        rgb_r,
        np.full((S, S), MAT_STONE, np.uint8),
        make_flat_nrm((nc2 - 0.5) * 0.24, (nc1 - 0.5) * 0.24),
    ))

    # Pack into single seamless ground.png: width = len(tiles_data) * C * 2, height = C
    n_tiles = len(tiles_data)
    atlas = np.zeros((C, n_tiles * C * 2, 4), dtype=np.uint8)
    names = []
    for idx, (tname, rgb, mat_id, nrm) in enumerate(tiles_data):
        names.append(tname)
        alb_u8 = np.zeros((S, S, 4), dtype=np.uint8)
        alb_u8[..., 0:3] = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
        alb_u8[..., 3] = mat_id

        nrm_u8 = np.zeros((S, S, 4), dtype=np.uint8)
        nrm_u8[..., 0:3] = np.clip(np.rint((nrm + 1.0) * 127.5), 0, 255).astype(np.uint8)
        v_in = (alb_u8[..., 0:3].astype(np.float32) / 255.0).max(axis=-1)
        ref_v = np.full((S, S), 0.66, dtype=np.float32)
        for mid in range(1, 12):
            m_all = mat_id == mid
            if not m_all.any():
                continue
            m_hi = m_all & (v_in >= 0.30)
            ref_v[m_all] = float(np.median(v_in[m_hi if m_hi.any() else m_all]))
        nrm_u8[..., 3] = np.clip(np.rint(ref_v * 255.0), 13, 255).astype(np.uint8)

        # Periodic wrap padding of P pixels on all 4 sides -> ZERO edge bleed!
        alb_pad = np.pad(alb_u8, ((P, P), (P, P), (0, 0)), mode="wrap")
        nrm_pad = np.pad(nrm_u8, ((P, P), (P, P), (0, 0)), mode="wrap")

        x0 = idx * C * 2
        atlas[:, x0 : x0 + C] = alb_pad
        atlas[:, x0 + C : x0 + C * 2] = nrm_pad

    pngio.write_png(out_dir / "ground.png", atlas, compress_level=6)
    return names


def main():
    t0 = time.time()
    out_dir = Path(os.environ.get("NH_WORLD_OUT", str(paths.default_asset_root() / "world" / "slices")))
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Exporting seamless world voxel slices -> {out_dir}", flush=True)

    # Set up camera / shared Blender RNG context once
    scenery.camera(0, 0, 10)

    results: list[tuple[SliceResult, int]] = []

    def add(pair: tuple[SliceResult, int], category: str):
        res, fl = pair
        cap = CATEGORY_MAX_LAYERS[category]
        if res.layers > cap:
            raise AssertionError(
                f"Model '{res.name}' ({category}) exceeded layer cap: {res.layers} > {cap}"
            )
        if res.width * 2 > 4095 or res.height > 4095:
            raise AssertionError(
                f"Model '{res.name}' slice size exceeds 12-bit packing: {res.width * 2}x{res.height}"
            )
        aspect_q = int(round((res.scale / float(res.z_scale)) * 32.0))
        if aspect_q < 1 or aspect_q > 255:
            raise AssertionError(
                f"Model '{res.name}' aspect out of Q3.5 range: {res.scale}/{res.z_scale}"
            )
        save_slice_strip(out_dir, res)
        px_area = res.width * 2 * res.height * res.layers
        z_lo = res.z0 / float(res.z_scale)
        z_hi = (res.z0 + res.layers) / float(res.z_scale)
        print(
            f"  [slice] {res.name:18s} cat={category:5s} cap={cap:2d} "
            f"xy={res.scale:2d} z={res.z_scale:4g} "
            f"{res.width:3d}x{res.height:3d}x{res.layers:2d} "
            f"anchor=({res.ox:4.1f},{res.oy:4.1f}) z0={res.z0:3d} "
            f"wz=[{z_lo:+.2f},{z_hi:+.2f}] fp=({res.footprint[0]:.2f},{res.footprint[1]:.2f}) "
            f"occ={res.occ_voxels:6d} area={px_area/1e6:.3f}Mpx",
            flush=True,
        )
        results.append((res, fl))

    # 1. Canonical deduplicated walls (4 models replace 11!)
    add(slice_architecture("wall_straight", partial(rv8.joint, orientation="EW"), connect_sides="EW"), "arch")
    add(slice_architecture("wall_corner", partial(rv8.joint, orientation="ES"), connect_sides="ES"), "arch")
    add(slice_architecture("wall_t", partial(rv8.joint, orientation="SEW"), connect_sides="ESW"), "arch")
    add(slice_architecture("wall_cross", partial(rv8.joint, orientation="NESW"), connect_sides="NESW"), "arch")

    # 2. Canonical deduplicated doors (4 models replace 8!)
    for kind in ("doorway", "open_door", "closed_door", "broken_door"):
        add(slice_architecture(kind, partial(rv8.gate, kind=kind, axis="EW"), connect_sides="EW", flags=F_TILE | F_GATE), "arch")

    # 3. Canonical deduplicated room facades, corners, rails, hanging lamps (6 models replace 10!)
    add(slice_architecture("facade_timber", partial(rv8.facade, axis="EW", timber=True), z_scale=SCALE_ARCH_TALL_Z, connect_sides="EW"), "arch")
    add(slice_architecture("facade_plaster", partial(rv8.facade, axis="EW", timber=False), connect_sides="EW"), "arch")
    add(slice_architecture("corner_timber", lambda g: rv8.corner(g, True), z_scale=SCALE_ARCH_TALL_Z, connect_sides="ES"), "arch")
    add(slice_architecture("corner_plaster", lambda g: rv8.corner(g, False), connect_sides="ES"), "arch")
    add(slice_architecture("rail", partial(rv8.rail, axis="EW"), connect_sides="EW"), "arch")
    add(slice_architecture("paper_lamp", partial(rv8.lamp, axis="EW")), "arch")

    # 4. Stairs, fountain (complete with lotus), props & ground accents
    add(slice_architecture("stairs_up", lambda g: scenery.stairs(g, True), z_min_clip=0.0, flags=F_TILE | F_STAIR_GVEG), "arch")
    add(slice_architecture("stairs_down", rv8.descent, z_min_clip=-0.46, flags=F_TILE | F_STAIR_GVEG), "arch")
    add(slice_architecture("fountain", scenery.spring, z_min_clip=0.0), "arch")
    add(slice_architecture("apothecary", rv8.cabinet), "arch")
    add(slice_architecture("candle", rv8.candle), "arch")
    add(slice_architecture("stone_lamp", lambda g: land.lantern(g, 0, 0, 0, 0.78)), "arch")
    add(slice_architecture("crate", lambda g: scenery.prop(g, 0)), "arch")
    add(slice_architecture("basket", lambda g: scenery.prop(g, 2)), "arch")
    for mat, sz in (("jade", 1.21), ("clay", 2.22), ("ivory", 1.0), ("lime", 1.26)):
        add(slice_architecture(f"jar_{mat}", partial(kit.jar, x=0, y=0, z=0, mat=mat, scale=sz)), "arch")
    add(slice_architecture("flagstone", scenery.cracked, z_min_clip=0.0, flags=F_TILE | F_FLOOR), "arch")
    add(slice_architecture("gravel", partial(rv8.accents, name="gravel"), flags=F_TILE | F_STAIR_GVEG), "arch")
    add(slice_architecture("litter", partial(rv8.accents, name="litter"), flags=F_TILE | F_STAIR_GVEG), "arch")

    # 5. Canonical deduplicated rocks & boulders (4 models replace 8!)
    for rname in ("boulder_large", "boulder_medium", "boulder_small", "garden_rock"):
        add(slice_rock(rname, scale=SCALE_ROCK_XY, z_scale=SCALE_ROCK_Z), "rock")

    # 6. Trees with full 3D gnarled trunks + sculpted 3D leaf canopies (4 models)
    for tname in ("maple", "pine", "pine_small", "ginkgo"):
        trunk_geo, fb = extract_tree_trunk_and_leaves(tname)
        s_xy, s_z, s_rad, c_band = TREE_SPEC[tname]
        add(
            slice_foliage(
                tname,
                fb,
                trunk_geo=trunk_geo,
                scale=s_xy,
                z_scale=s_z,
                shell_radius=s_rad,
                center_band=c_band,
                flags=F_TILE | F_TREE | F_CUSTOM | F_WIND,
            ),
            "tree",
        )

    # 7. Bamboo & shrubs & ground flora (11 models)
    fb_bamboo, _ = baf.build_bamboo_geometry()
    s_xy, s_z, s_rad, c_band = TREE_SPEC["bamboo"]
    add(
        slice_foliage(
            "bamboo",
            fb_bamboo,
            scale=s_xy,
            z_scale=s_z,
            shell_radius=s_rad,
            center_band=c_band,
            flags=F_TILE | F_LOW_PLANT | F_CUSTOM | F_WIND,
        ),
        "tree",
    )

    for sname, builder in (("box", bfb.build_box_geometry), ("jade", baf.build_jade_geometry)):
        fb, _ = builder()
        s_xy, s_z, s_rad, c_band = FLORA_SPEC[sname]
        add(
            slice_foliage(
                sname,
                fb,
                scale=s_xy,
                z_scale=s_z,
                shell_radius=s_rad,
                center_band=c_band,
                flags=F_TILE | F_LOW_PLANT | F_CUSTOM | F_WIND,
            ),
            "flora",
        )

    for gname, builder in (
        ("grass", bfb.build_grass_geometry),
        ("grass_small", baf.build_grass_small_geometry),
        ("fern", baf.build_fern_geometry),
        ("herb", baf.build_herb_geometry),
        ("flowers_white", partial(baf.build_flower_geometry, "white")),
        ("flowers_pink", partial(baf.build_flower_geometry, "pink")),
        ("flowers_red", partial(baf.build_flower_geometry, "red")),
        ("flowers_lily", partial(baf.build_flower_geometry, "lily")),
    ):
        fb, _ = builder()
        s_xy, s_z, s_rad, c_band = FLORA_SPEC[gname]
        fs_boughs = (2,) if gname.startswith("flowers_") else ()
        add(
            slice_foliage(
                gname,
                fb,
                scale=s_xy,
                z_scale=s_z,
                shell_radius=s_rad,
                center_band=c_band,
                full_slab_boughs=fs_boughs,
                flags=F_TILE | F_LOW_PLANT | F_STAIR_GVEG | F_CUSTOM | F_WIND,
            ),
            "flora",
        )

    # 8. Seamless top-down ground atlas (11 tiles, 128x128 + 4px wrapped border)
    ground_names = build_ground_atlas(out_dir)

    # 9. Emit world sprites.dl + models.dl
    sprites_dl = [
        "---",
        "name : ground",
        "filename : ground.png",
    ]
    models_dl = [
        f"ground_tile : {GROUND_TILE_PX}",
        f"ground_pad : {GROUND_PAD}",
        "ground_tiles :",
    ]
    for gn in ground_names:
        models_dl.append(f"\t{gn}")
    models_dl.append("models :")

    total_px = 0
    total_bytes = (out_dir / "ground.png").stat().st_size
    for res, fl in results:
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
            f"\tz_scale : {res.z_scale:g}",
            f"\tlayers : {res.layers}",
            f"\tw : {res.width}",
            f"\th : {res.height}",
            f"\tox : {res.ox:.4f}",
            f"\toy : {res.oy:.4f}",
            f"\tz : {res.z0}",
            f"\tflags : {fl}",
            f"\tfp_x : {res.footprint[0]}",
            f"\tfp_y : {res.footprint[1]}",
        ])

    (out_dir / "sprites.dl").write_text("\n".join(sprites_dl) + "\n")
    (out_dir / "models.dl").write_text("\n".join(models_dl) + "\n")

    dt = time.time() - t0
    print(
        f"\nDONE in {dt:.1f}s: {len(results)} slice models + {len(ground_names)} ground tiles, "
        f"total_slice_area={total_px/1e6:.2f} Mpx (3072^2={3072*3072/1e6:.2f} Mpx/page), "
        f"disk={total_bytes/1024:.1f} KiB",
        flush=True,
    )


if __name__ == "__main__":
    main()
