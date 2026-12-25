#!/usr/bin/env python3
"""Build all Phase 1 seamless high-density world voxel slice strips + top-down ground atlas.

Run inside Blender:
  /Applications/Blender.app/Contents/MacOS/Blender --background --python-exit-code 1 \
      --python blender/slicer/build_world.py
"""

from __future__ import annotations

import os
import sys
import time
from functools import partial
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
import textures as tex  # noqa: E402
import xian2_build as kit  # noqa: E402
import xian2_land as land  # noqa: E402
from render import rp  # noqa: E402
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

# Decoupled horizontal voxel density (`scale`) and vertical slice density (`z_scale`) per tile.
# Ratios (`scale / z_scale`) stay <= 3.47 across all 48 models while every connected architecture
# family shares an exact Z grid and every model strictly satisfies its hard category layer cap:
#   arch  (<=32): scale_xy=42; z_scale=15 for tall timber facades/corners (29..31L),
#                 z_scale=20 for plaster facades/corners, doors, walls, stairs & props (1..32L).
#   rock  (<=16): scale_xy=36; z_scale=23 for all boulders & garden_rock (6..16L).
#   tree  (<=24): scale_xy=26 (maple/pine/pine_small), 28 (ginkgo), 30 (bamboo);
#                 z_scale=7.5 (maple 24L), 8.5 (pine 24L), 10 (pine_small 24L, bamboo 23L), 11 (ginkgo 22L).
#   flora (<=4):  scale_xy=26 (box/jade shrubs), 36 (flowers/grass/fern/herb);
#                 z_scale=7.5 (box 4L), 8 (jade 4L), 10.5 (flowers_lily 4L), 12 (flowers 4L),
#                 15 (grass 4L), 20 (grass_small/fern/herb 3..4L).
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
        m_names = mat_names[mat_idx_arr[parts]]
        k_names = kind_arr[parts]
        p_ns = SimpleNamespace(
            pos=pts,
            mat=mat_idx_arr[parts],
            kind=k_names,
            group=group_arr[parts],
            material=m_names,
            variant=variant,
        )
        rgb = sv8.pigment(p_ns).astype(np.float32)
        rgb, out_nrm = tex.apply_architecture_textures(pts, geo_nrm, rgb, m_names, k_names, mip=2)
        mat_id = part_mat_id[parts]
        emi = part_emi[parts]
        # Give warm glowing paper lanterns rich warm lantern albedo too
        lb = k_names == "lightbox"
        if lb.any():
            rgb[lb] = np.array([152.0, 56.0, 26.0], dtype=np.float32)
        fl = k_names == "flame"
        if fl.any():
            rgb[fl] = np.array([255.0, 178.0, 48.0], dtype=np.float32)
        wt = mat_id == MAT_WATER
        if wt.any():
            rgb[wt] = np.array([48.0, 192.0, 204.0], dtype=np.float32)
            out_nrm[wt] = geo_nrm[wt]
        return rgb, mat_id, emi, out_nrm, parts, None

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
        joint_darken=0.82,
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
            t_rgb = sv8.pigment(p_ns).astype(np.float32)
            t_rgb, t_nrm = tex.apply_bark_textures(pts[is_trunk], nrm[is_trunk], t_rgb, mip=2)
            rgb[is_trunk] = t_rgb
            nrm[is_trunk] = t_nrm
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
        base_rgb = rgb_arr[faces_occ].copy()
        base_nrm = nrm_arr[faces_occ].copy()
        out_rgb, out_nrm = tex.apply_rock_textures(pts, base_nrm, base_rgb, kind_arr[faces_occ], mip=2)
        return (
            out_rgb,
            mat_arr[faces_occ],
            np.zeros(len(faces_occ), dtype=np.uint8),
            out_nrm,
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
        crevice_ink_blend=0.24,
        solid_fill_xy=True,
    )
    return res, F_TILE | F_CUSTOM


def render_topdown_corridor(variant: int, size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Render seamless top-down stepping-stone corridor tile using real PBR earth & flagstone textures."""
    geo = rv8.Geometry(variant)
    with patch.object(d, "mesh", geo.mesh):
        rv8.corridor(geo)

    verts, tris, tri_parts = triangulate_geo(geo)
    mat_idx_arr, kind_arr, _ = map(np.asarray, zip(*geo.tags))

    from mathutils.bvhtree import BVHTree

    bvh = BVHTree.FromPolygons([tuple(p) for p in verts], [tuple(t) for t in tris])
    down = Vector((0.0, 0.0, -1.0))

    # Seamless PBR compacted earthen path base (shifted slightly per variant while keeping periodic wrap!)
    shifts = ((0.0, 0.0), (0.37, 0.21), (0.63, 0.54), (0.19, 0.78))
    rgb, nrm = tex.ground_tile_from_texture(
        "ground_earth",
        size,
        tint=(0.98, 0.94, 0.89),
        shift=shifts[variant % 4],
        bump=0.90,
    )
    stone_tex, stone_nrm = tex.ground_tile_from_texture(
        "ground_flagstone",
        size,
        tint=(0.90, 0.92, 0.95),
        shift=shifts[(variant + 2) % 4],
        bump=1.10,
    )
    mat_id = np.full((size, size), MAT_EARTH, dtype=np.uint8)

    # Project Blender stepping stones (z > 0.002) onto top-down grid
    stone_mask = np.zeros((size, size), dtype=bool)
    for row in range(size):
        wy = (row + 0.5) / size - 0.5  # Blender Y (-0.5..+0.5)
        for col in range(size):
            wx = (col + 0.5) / size - 0.5
            loc, fn, fi, _ = bvh.ray_cast(Vector((wx, wy, 1.0)), down)
            if fi is not None and loc.z > 0.002:
                part = int(tri_parts[fi])
                sw = sv8.PIGMENTS[mat_idx_arr[part]].astype(np.float32)
                st_mean = tex.bank().get("ground_flagstone").mean_rgb
                # Blend authentic flagstone texture with subtle per-slab swatch variety
                st_c = 0.78 * stone_tex[row, col] + 0.22 * np.clip(stone_tex[row, col] / np.maximum(st_mean, 12.0) * sw, 0.0, 255.0)
                rgb[row, col] = st_c
                mat_id[row, col] = MAT_STONE
                # Combine Blender slab bevel normal with fine chiseled stone micro-normal
                bn = np.array([fn.x, -fn.y, abs(fn.z)], dtype=np.float32)
                nrm[row, col] = bn * 0.65 + stone_nrm[row, col] * 0.35
                stone_mask[row, col] = True

    # Soft soil ambient occlusion just outside stepping stones + crisp bevel along stone edge
    edge_in = np.zeros((size, size), dtype=bool)
    edge_out = np.zeros((size, size), dtype=bool)
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        nb = np.roll(stone_mask, (dy, dx), axis=(0, 1))
        edge_in |= stone_mask & (~nb)
        edge_out |= (~stone_mask) & nb
    rgb[edge_in] *= 0.74
    rgb[edge_out] *= 0.84
    nlen = np.linalg.norm(nrm, axis=-1, keepdims=True)
    nrm = nrm / np.maximum(nlen, 1e-6)
    return rgb, mat_id, nrm


def build_ground_atlas(out_dir: Path) -> list[str]:
    """Generate 11 seamless tileable 128x128 top-down ground tiles from real PBR textures with 4px wrapped borders.

    Layout: 11 tiles arranged horizontally. Each tile has TWO adjacent (GROUND_CELL x GROUND_CELL)
    squares: left = (R, G, B, mat_id), right = (enc(nx), enc(ny), enc(nz), 255).
    """
    S = GROUND_TILE_PX
    P = GROUND_PAD
    C = GROUND_CELL

    tiles_data: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []

    # 1-2. floor_stone_0, floor_stone_1 (Chinese courtyard bluestone flagstones — calm warm-grey so boulders & roofs separate cleanly)
    rgb_s0, nrm_s0 = tex.ground_tile_from_texture("ground_flagstone", S, tint=(1.04, 1.05, 1.05), shift=(0.0, 0.0), bump=0.45, contrast=0.72)
    tiles_data.append(("floor_stone_0", rgb_s0, np.full((S, S), MAT_STONE, np.uint8), nrm_s0))
    rgb_s1, nrm_s1 = tex.ground_tile_from_texture("ground_flagstone", S, tint=(1.08, 1.06, 1.01), shift=(0.5, 0.5), bump=0.45, contrast=0.72)
    tiles_data.append(("floor_stone_1", rgb_s1, np.full((S, S), MAT_STONE, np.uint8), nrm_s1))

    # 3. floor_earth (warm compacted courtyard soil)
    rgb_e, nrm_e = tex.ground_tile_from_texture("ground_earth", S, tint=(1.08, 1.01, 0.92), bump=0.95)
    tiles_data.append(("floor_earth", rgb_e, np.full((S, S), MAT_EARTH, np.uint8), nrm_e))

    # 4. floor_timber (3 horizontal E-W planks using rotated stylized timber grain + crisp plank grooves)
    rgb_w, nrm_w = tex.ground_tile_from_texture("timber_wood", S, rot90=1, bump=0.85)
    w_mean = tex.bank().get("timber_wood").mean_rgb
    rgb_t = np.zeros((S, S, 3), dtype=np.float32)
    nrm_t = np.zeros((S, S, 3), dtype=np.float32)
    plank_mats = ("honey", "sand", "ochre")
    band_h = S / 3.0
    for pi_idx, pm in enumerate(plank_mats):
        r0 = int(round(pi_idx * band_h))
        r1 = int(round((pi_idx + 1) * band_h))
        sw = sv8.PIGMENTS[rp.INDEX[pm]].astype(np.float32)
        shifted_rgb = np.roll(rgb_w[r0:r1, :], pi_idx * 41, axis=1)
        rgb_t[r0:r1, :] = np.clip(shifted_rgb / np.maximum(w_mean[None, None, :], 12.0) * sw[None, None, :], 0.0, 255.0)
        nrm_t[r0:r1, :] = np.roll(nrm_w[r0:r1, :], pi_idx * 41, axis=1)
    plank_seam = np.zeros((S, S), dtype=bool)
    for pi_idx in range(3):
        ry = int(round(pi_idx * band_h))
        plank_seam[ry : min(S, ry + 2), :] = True
        nrm_t[ry, :, 1] = -0.32
        if ry + 1 < S:
            nrm_t[ry + 1, :, 1] = 0.32
    for r0_j, r1_j, cx in (
        (0, int(round(band_h)), 28),
        (int(round(band_h)), int(round(2 * band_h)), 88),
        (int(round(2 * band_h)), S, 54),
    ):
        plank_seam[r0_j:r1_j, cx : cx + 2] = True
        nrm_t[r0_j:r1_j, cx, 0] = 0.32
        nrm_t[r0_j:r1_j, cx + 1, 0] = -0.32
    rgb_t[plank_seam] *= 0.68
    nrm_t /= np.maximum(np.linalg.norm(nrm_t, axis=-1, keepdims=True), 1e-6)
    tiles_data.append(("floor_timber", rgb_t, np.full((S, S), MAT_WOOD, np.uint8), nrm_t))

    # 5-8. corridor_0..3 (textured earthen garden path + Blender 3D flagstone stepping stones)
    for vi in range(4):
        rgb_c, mat_c, nrm_c = render_topdown_corridor(vi, S)
        tiles_data.append((f"corridor_{vi}", rgb_c, mat_c, nrm_c))

    # 9-11. rock_soil, rock_moss, rock_crag (seamless mountain & garden terrain for 4-corner blending)
    rgb_soil, nrm_soil = tex.ground_tile_from_texture("ground_earth", S, tint=(0.94, 0.85, 0.76), shift=(0.25, 0.35), bump=1.05)
    tiles_data.append(("rock_soil", rgb_soil, np.full((S, S), MAT_EARTH, np.uint8), nrm_soil))

    rgb_moss, nrm_moss = tex.ground_tile_from_texture("ground_moss", S, tint=(1.12, 1.15, 1.04), bump=0.65, contrast=0.85)
    tiles_data.append(("rock_moss", rgb_moss, np.full((S, S), MAT_LEAF, np.uint8), nrm_moss))

    # Calm darker slate-moss crag ground so sunlit sculpted boulders pop cleanly in figure-ground separation
    rgb_crag, nrm_crag = tex.ground_tile_from_texture("ground_crag", S, tint=(0.76, 0.83, 0.86), bump=0.42, contrast=0.58)
    tiles_data.append(("rock_crag", rgb_crag, np.full((S, S), MAT_STONE, np.uint8), nrm_crag))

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
        add(
            slice_foliage(
                gname,
                fb,
                scale=s_xy,
                z_scale=s_z,
                shell_radius=s_rad,
                center_band=c_band,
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
