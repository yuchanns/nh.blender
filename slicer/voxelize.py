"""Reusable watertight high-density horizontal voxel slicer for Blender meshes.

Exports 1-row Soluna slice strips where each voxel occupies 2 horizontal pixels:
  even x: (R, G, B, mat_id | (emi_kind << 4))
  odd  x: (enc(nx), enc(-ny), enc(nz), occ_alpha)
Matching clibs/lit/lit.glsl slice_vs / slice_fs and soluna.load_sprites().
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

import pngio

# Material IDs matching clibs/lit/lit.glsl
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

# Emission kind IDs packed into alb.a >> 4
EMI_NONE = 0
EMI_PANE = 1       # warm glowing window / rice-paper lattice
EMI_FLAME = 2      # bright candle / paper lantern core
EMI_STONE_LAMP = 3 # soft garden stone lantern glow


@dataclass
class SliceResult:
    name: str
    scale: int         # horizontal voxels per world tile (scale_xy)
    z_scale: float     # vertical slices per world tile (scale_z)
    width: int         # voxel columns (PNG strip cell width = 2 * width)
    height: int        # voxel rows
    layers: int        # number of Z slices
    ox: float          # anchor X in voxel space (origin -> ox)
    oy: float          # anchor Y in voxel space (origin -> oy)
    z0: int            # base Z index (world z = (z0 + layer + 0.5) / z_scale)
    footprint: tuple[float, float]
    strip_rgba: np.ndarray  # (height, width * 2 * layers, 4) uint8
    occ_voxels: int


def extend_connecting_sides(
    vertices: np.ndarray,
    connect_sides: str,
    pad: float,
    lo_thresh: float = 0.492,
    hi_thresh: float = 0.508,
) -> np.ndarray:
    """Extend flush +-0.5 boundary vertices on connecting tile edges outward by `pad` so adjacent
    walls/doors/facades/rails overlap cleanly across tile seams without distorting overhanging posts."""
    if not connect_sides or pad <= 0.0:
        return vertices
    v = vertices.copy()
    if "E" in connect_sides:
        m = (v[:, 0] >= lo_thresh) & (v[:, 0] <= hi_thresh)
        v[m, 0] += pad
    if "W" in connect_sides:
        m = (v[:, 0] <= -lo_thresh) & (v[:, 0] >= -hi_thresh)
        v[m, 0] -= pad
    if "N" in connect_sides:
        m = (v[:, 1] >= lo_thresh) & (v[:, 1] <= hi_thresh)
        v[m, 1] += pad
    if "S" in connect_sides:
        m = (v[:, 1] <= -lo_thresh) & (v[:, 1] >= -hi_thresh)
        v[m, 1] -= pad
    return v


def voxelize_mesh(
    name: str,
    vertices: np.ndarray,
    faces: np.ndarray,
    scale: int,
    sample_fn: Callable[[np.ndarray, np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]],
    *,
    z_scale: float | None = None,
    z_min_clip: float | None = None,
    z_max_clip: float | None = None,
    connect_sides: str = "",
    overlap_voxels: float = 1.4,
    shell_radius: float = 0.66,
    joint_darken: float = 0.78,
    crevice_ink_blend: float = 0.0,
    solid_fill_xy: bool = False,
    center_band: float | None = None,
    full_slab_faces: np.ndarray | None = None,
) -> SliceResult:
    """Slice a triangle mesh into horizontal layers at `scale` XY voxels and `z_scale` Z layers per tile.

    When `z_scale < scale`, each Z slab is sub-sampled at `ceil(scale / z_scale)` vertical heights
    clamped strictly to the current slab `[slab_lo, slab_hi]` so thin horizontal eaves, window sills,
    and muntins are captured without leaking across adjacent layer boundaries. For organic foliage,
    `center_band` restricts leaf faces to the central fraction of each slab while `full_slab_faces`
    (trunks, stems, blossoms) keep full-slab capture so canopies stay rounded rather than barrel-extruded.

    sample_fn(pts_world, face_indices, geo_normals) returns:
      rgb: (M, 3) float32 in 0..255
      mat_id: (M,) uint8 (1..11)
      emi_kind: (M,) uint8 (0..3)
      nrm_bl: (M, 3) float32 unit normals in Blender space (+X East, +Y North, +Z Up)
      part_id: (M,) int32 part/bough ID for subtle 3D crease darkening
      ink_rgb: optional (M, 3) float32 ink color for foliage crevice blending (or None)
    """
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int32)
    assert len(verts) > 0 and len(tris) > 0, f"Empty mesh: {name}"

    zs = float(z_scale) if z_scale is not None else float(scale)
    hx = 1.0 / float(scale)
    hz = 1.0 / zs
    if connect_sides:
        verts = extend_connecting_sides(verts, connect_sides, overlap_voxels * hx)

    # Footprint before padding (for tree_site clearance / culling)
    fp_x = float(np.max(np.abs(verts[:, 0])) * 2.0)
    fp_y = float(np.max(np.abs(verts[:, 1])) * 2.0)

    vmin = verts.min(axis=0)
    vmax = verts.max(axis=0)
    z_lo = max(float(vmin[2]), z_min_clip) if z_min_clip is not None else float(vmin[2])
    z_hi = min(float(vmax[2]), z_max_clip) if z_max_clip is not None else float(vmax[2])
    if z_hi <= z_lo:
        z_hi = z_lo + hz

    ix0 = min(0, math.floor(float(vmin[0]) * scale) - 1)
    ix1 = max(1, math.ceil(float(vmax[0]) * scale) + 1)
    iy0 = min(0, math.floor(float(vmin[1]) * scale) - 1)
    iy1 = max(1, math.ceil(float(vmax[1]) * scale) + 1)
    iz0 = math.floor(z_lo * zs)
    iz1 = math.ceil(z_hi * zs)

    W = max(1, ix1 - ix0)
    H = max(1, iy1 - iy0)
    N = max(1, iz1 - iz0)

    # Build candidate voxel mask from per-triangle AABBs
    tv = verts[tris]  # (Nf, 3, 3)
    tmin = tv.min(axis=1)
    tmax = tv.max(axis=1)
    cx0 = np.clip(np.floor(tmin[:, 0] * scale).astype(np.int32) - ix0 - 1, 0, W - 1)
    cx1 = np.clip(np.ceil(tmax[:, 0] * scale).astype(np.int32) - ix0 + 1, 0, W)
    cy0 = np.clip(np.floor(tmin[:, 1] * scale).astype(np.int32) - iy0 - 1, 0, H - 1)
    cy1 = np.clip(np.ceil(tmax[:, 1] * scale).astype(np.int32) - iy0 + 1, 0, H)
    z_pad = 0 if zs < float(scale) else 1
    cz0 = np.clip(np.floor(tmin[:, 2] * zs).astype(np.int32) - iz0 - z_pad, 0, N - 1)
    cz1 = np.clip(np.floor(tmax[:, 2] * zs).astype(np.int32) - iz0 + 1 + z_pad, 0, N)

    cand = np.zeros((N, H, W), dtype=bool)
    for fi in range(len(tris)):
        a0, a1 = int(cz0[fi]), int(cz1[fi])
        b0, b1 = int(cy0[fi]), int(cy1[fi])
        c0, c1 = int(cx0[fi]), int(cx1[fi])
        if a1 > a0 and b1 > b0 and c1 > c0:
            cand[a0:a1, b0:b1, c0:c1] = True

    bvh = BVHTree.FromPolygons([tuple(p) for p in verts], [tuple(t) for t in tris])
    sub_n = max(1, int(math.ceil(hz / hx)))
    sub_dz = [((sub_n - 0.5 - s) / sub_n - 0.5) * hz for s in range(sub_n)]
    max_d = shell_radius * max(hx, hz / sub_n)
    tie_eps = 0.15 * hx
    slab_eps = 1e-5
    cb_half = (center_band * hz) if center_band is not None else None
    fsf = full_slab_faces

    cz_idx, cy_idx, cx_idx = np.where(cand)
    n_cand = len(cz_idx)

    occ = np.zeros((N, H, W), dtype=bool)
    hit_face = np.full((N, H, W), -1, dtype=np.int32)
    hit_pt = np.zeros((N, H, W, 3), dtype=np.float32)
    hit_nrm = np.zeros((N, H, W, 3), dtype=np.float32)

    if n_cand > 0:
        wx_arr = (cx_idx.astype(np.float64) + ix0 + 0.5) * hx
        wy_arr = (cy_idx.astype(np.float64) + iy0 + 0.5) * hx
        wz_arr = (cz_idx.astype(np.float64) + iz0 + 0.5) * hz
        find_nearest = bvh.find_nearest

        out_k = []
        out_y = []
        out_x = []
        out_f = []
        out_p = []
        out_n = []
        if sub_n == 1:
            for idx in range(n_cand):
                pt = Vector((wx_arr[idx], wy_arr[idx], wz_arr[idx]))
                loc, nrm, fi, dist = find_nearest(pt, max_d)
                if fi is not None:
                    out_k.append(int(cz_idx[idx]))
                    out_y.append(int(cy_idx[idx]))
                    out_x.append(int(cx_idx[idx]))
                    out_f.append(fi)
                    out_p.append((loc.x, loc.y, loc.z))
                    out_n.append((nrm.x, nrm.y, nrm.z))
        elif cb_half is None:
            for idx in range(n_cand):
                wx = wx_arr[idx]
                wy = wy_arr[idx]
                wz0 = wz_arr[idx]
                slab_lo = wz0 - 0.5 * hz - slab_eps
                slab_hi = wz0 + 0.5 * hz + slab_eps
                best_fi = None
                best_dist = 1e9
                best_loc = None
                best_nrm = None
                for dz in sub_dz:
                    loc, nrm, fi, dist = find_nearest(Vector((wx, wy, wz0 + dz)), max_d)
                    if fi is not None and slab_lo <= loc.z <= slab_hi and dist < best_dist - tie_eps:
                        best_fi = fi
                        best_dist = dist
                        best_loc = loc
                        best_nrm = nrm
                if best_fi is not None:
                    out_k.append(int(cz_idx[idx]))
                    out_y.append(int(cy_idx[idx]))
                    out_x.append(int(cx_idx[idx]))
                    out_f.append(best_fi)
                    out_p.append((best_loc.x, best_loc.y, best_loc.z))
                    out_n.append((best_nrm.x, best_nrm.y, best_nrm.z))
        else:
            for idx in range(n_cand):
                wx = wx_arr[idx]
                wy = wy_arr[idx]
                wz0 = wz_arr[idx]
                slab_lo = wz0 - 0.5 * hz - slab_eps
                slab_hi = wz0 + 0.5 * hz + slab_eps
                best_fi = None
                best_score = 1e9
                best_loc = None
                best_nrm = None
                for dz in sub_dz:
                    loc, nrm, fi, dist = find_nearest(Vector((wx, wy, wz0 + dz)), max_d)
                    if fi is None or not (slab_lo <= loc.z <= slab_hi):
                        continue
                    is_full = (fsf is not None) and bool(fsf[fi])
                    dz_c = abs(loc.z - wz0)
                    if not is_full and dz_c > cb_half:
                        continue
                    score = dist + (0.0 if is_full else 0.35 * dz_c)
                    if score < best_score - tie_eps:
                        best_fi = fi
                        best_score = score
                        best_loc = loc
                        best_nrm = nrm
                if best_fi is not None:
                    out_k.append(int(cz_idx[idx]))
                    out_y.append(int(cy_idx[idx]))
                    out_x.append(int(cx_idx[idx]))
                    out_f.append(best_fi)
                    out_p.append((best_loc.x, best_loc.y, best_loc.z))
                    out_n.append((best_nrm.x, best_nrm.y, best_nrm.z))

        if out_f:
            ok = np.asarray(out_k, dtype=np.int32)
            oy_i = np.asarray(out_y, dtype=np.int32)
            ox_i = np.asarray(out_x, dtype=np.int32)
            occ[ok, oy_i, ox_i] = True
            hit_face[ok, oy_i, ox_i] = np.asarray(out_f, dtype=np.int32)
            hit_pt[ok, oy_i, ox_i] = np.asarray(out_p, dtype=np.float32)
            hit_nrm[ok, oy_i, ox_i] = np.asarray(out_n, dtype=np.float32)

    # Optional 1-pass enclosed interior fill on each XY slice (for solid flat roofs/floors)
    if solid_fill_xy and occ.any():
        # Seal isolated 1-voxel pinholes on horizontal surfaces
        for k in range(N):
            sl = occ[k]
            if not sl.any():
                continue
            nb = (
                np.roll(sl, 1, 0).astype(np.int8)
                + np.roll(sl, -1, 0).astype(np.int8)
                + np.roll(sl, 1, 1).astype(np.int8)
                + np.roll(sl, -1, 1).astype(np.int8)
            )
            holes = (~sl) & (nb == 4)
            holes[0, :] = holes[-1, :] = holes[:, 0] = holes[:, -1] = False
            if holes.any():
                hole_y, hole_x = np.where(holes)
                occ[k, hole_y, hole_x] = True
                hit_face[k, hole_y, hole_x] = hit_face[k, hole_y - 1, hole_x]
                hit_pt[k, hole_y, hole_x] = hit_pt[k, hole_y - 1, hole_x]
                hit_nrm[k, hole_y, hole_x] = hit_nrm[k, hole_y - 1, hole_x]

    if not occ.any():
        # Fallback: mark single center voxel so empty edge case never crashes
        occ[0, H // 2, W // 2] = True
        hit_face[0, H // 2, W // 2] = 0
        hit_pt[0, H // 2, W // 2] = verts[tris[0, 0]]
        hit_nrm[0, H // 2, W // 2] = (0.0, 0.0, 1.0)

    # Tightly trim empty outer X, Y, Z margins, but never trim past origin (0, 0)
    # because Soluna spritebundle.lua interprets negative x/y anchors as fractional ratios!
    kz = np.where(occ.any(axis=(1, 2)))[0]
    ky = np.where(occ.any(axis=(0, 2)))[0]
    kx = np.where(occ.any(axis=(0, 1)))[0]
    z_a, z_b = int(kz[0]), int(kz[-1]) + 1
    y_a, y_b = min(int(ky[0]), max(0, -iy0)), int(ky[-1]) + 1
    x_a, x_b = min(int(kx[0]), max(0, -ix0)), int(kx[-1]) + 1

    occ = occ[z_a:z_b, y_a:y_b, x_a:x_b]
    hit_face = hit_face[z_a:z_b, y_a:y_b, x_a:x_b]
    hit_pt = hit_pt[z_a:z_b, y_a:y_b, x_a:x_b]
    hit_nrm = hit_nrm[z_a:z_b, y_a:y_b, x_a:x_b]

    ix0 += x_a
    iy0 += y_a
    iz0 += z_a
    N, H, W = occ.shape
    ox = float(-ix0)
    oy = float(-iy0)

    # Sample material, color, emission, normal, part_id at all occupied voxels
    ok, oy_i, ox_i = np.where(occ)
    pts_occ = hit_pt[ok, oy_i, ox_i]
    faces_occ = hit_face[ok, oy_i, ox_i]
    nrms_occ = hit_nrm[ok, oy_i, ox_i]

    rgb_occ, mat_occ, emi_occ, nrm_out, part_occ, ink_occ = sample_fn(pts_occ, faces_occ, nrms_occ)

    rgb_grid = np.zeros((N, H, W, 3), dtype=np.float32)
    mat_grid = np.zeros((N, H, W), dtype=np.uint8)
    emi_grid = np.zeros((N, H, W), dtype=np.uint8)
    nrm_grid = np.zeros((N, H, W, 3), dtype=np.float32)
    part_grid = np.full((N, H, W), -1, dtype=np.int32)
    ink_grid = np.zeros((N, H, W, 3), dtype=np.float32) if ink_occ is not None else None

    rgb_grid[ok, oy_i, ox_i] = rgb_occ
    mat_grid[ok, oy_i, ox_i] = mat_occ
    emi_grid[ok, oy_i, ox_i] = emi_occ
    nrm_grid[ok, oy_i, ox_i] = nrm_out
    part_grid[ok, oy_i, ox_i] = part_occ
    if ink_grid is not None:
        ink_grid[ok, oy_i, ox_i] = ink_occ

    # Subtle 3D part-boundary / crevice shading (NEVER on connecting seam boundaries!)
    if (joint_darken < 0.999 or crevice_ink_blend > 0.0) and occ.any():
        seam = np.zeros((N, H, W), dtype=bool)
        if connect_sides:
            # Suppress seam darkening within 3 voxels of connecting tile boundary
            wx_g = (np.arange(W, dtype=np.float32) + ix0 + 0.5) * hx
            wy_g = (np.arange(H, dtype=np.float32) + iy0 + 0.5) * hx
            seam_x = np.zeros(W, dtype=bool)
            seam_y = np.zeros(H, dtype=bool)
            if "E" in connect_sides:
                seam_x |= wx_g >= 0.46
            if "W" in connect_sides:
                seam_x |= wx_g <= -0.46
            if "N" in connect_sides:
                seam_y |= wy_g >= 0.46
            if "S" in connect_sides:
                seam_y |= wy_g <= -0.46
            seam |= seam_x[None, None, :] | seam_y[None, :, None]

        diff_part = np.zeros((N, H, W), dtype=bool)
        occ_above = np.roll(occ, -1, axis=0)
        occ_above[-1, :, :] = False
        for ax, sh in ((1, 1), (1, -1), (2, 1), (2, -1), (0, 1)):
            nb_occ = np.roll(occ, sh, axis=ax)
            nb_part = np.roll(part_grid, sh, axis=ax)
            # Clear wrapped boundary slice
            if ax == 0:
                nb_occ[0, :, :] = False
                if zs < float(scale) and crevice_ink_blend == 0.0:
                    # Do not let a different part underneath darken a 1-layer exposed top cap (e.g. roof ridge)
                    nb_occ &= occ_above
            elif ax == 1:
                if sh > 0:
                    nb_occ[:, 0, :] = False
                else:
                    nb_occ[:, -1, :] = False
            else:
                if sh > 0:
                    nb_occ[:, :, 0] = False
                else:
                    nb_occ[:, :, -1] = False
            diff_part |= occ & nb_occ & (part_grid != nb_part) & (part_grid > nb_part)

        # Do not darken emissive or water voxels
        diff_part &= (~seam) & (emi_grid == 0) & (mat_grid != MAT_WATER)
        if crevice_ink_blend > 0.0 and ink_grid is not None:
            rgb_grid[diff_part] = (
                rgb_grid[diff_part] * (1.0 - crevice_ink_blend)
                + ink_grid[diff_part] * crevice_ink_blend
            )
        elif joint_darken < 0.999:
            rgb_grid[diff_part] *= joint_darken

    # Normalize output normals and flip Y for nh.soluna world (+Y South = -Y Blender)
    nlen = np.linalg.norm(nrm_grid, axis=-1, keepdims=True)
    nrm_unit = np.where(nlen > 1e-6, nrm_grid / np.maximum(nlen, 1e-6), np.array([0.0, 0.0, 1.0], dtype=np.float32))
    nrm_unit[..., 1] *= -1.0

    # Compute per-material median HSV value (ref_v) for odd.a (matching lit.glsl & pack_stage_occ.py).
    # Always >= 13/255 (~0.051 > 0.01) on occupied voxels so odd.a doubles cleanly as occupancy + ref_v.
    v_in = (np.clip(np.rint(rgb_grid), 0, 255).astype(np.float32) / 255.0).max(axis=-1)
    ref_v = np.full((N, H, W), 0.66, dtype=np.float32)
    for mid in range(1, 12):
        m_all = occ & (mat_grid == mid)
        if not m_all.any():
            continue
        m_hi = m_all & (v_in >= 0.30)
        ref_v[m_all] = float(np.median(v_in[m_hi if m_hi.any() else m_all]))
    ref_u8 = np.clip(np.rint(ref_v * 255.0), 13, 255).astype(np.uint8)

    # Pack into 1-row Soluna slice strip: (H, N * W * 2, 4) uint8
    strip = np.zeros((H, N * W * 2, 4), dtype=np.uint8)
    rgb_u8 = np.clip(np.rint(rgb_grid), 0, 255).astype(np.uint8)
    nrm_u8 = np.clip(np.rint((nrm_unit + 1.0) * 127.5), 0, 255).astype(np.uint8)
    alb_a = np.maximum(1, (mat_grid & 15) | ((emi_grid & 15) << 4)).astype(np.uint8)

    for k in range(N):
        sl_occ = occ[k]
        x0 = k * W * 2
        if not sl_occ.any():
            # Invisible 2x1 sentinel so stbrp/spritebundle never trims slice to 0x0
            # (alpha=1 -> 1/255 = 0.0039 < 0.01, rejected by slice_fs occupancy test)
            strip[0, x0, 3] = 1
            strip[0, x0 + 1, 3] = 1
            continue
        ys, xs = np.where(sl_occ)
        even_x = x0 + xs * 2
        odd_x = even_x + 1
        strip[ys, even_x, 0:3] = rgb_u8[k, ys, xs]
        strip[ys, even_x, 3] = alb_a[k, ys, xs]
        strip[ys, odd_x, 0:3] = nrm_u8[k, ys, xs]
        strip[ys, odd_x, 3] = ref_u8[k, ys, xs]

    return SliceResult(
        name=name,
        scale=scale,
        z_scale=zs,
        width=W,
        height=H,
        layers=N,
        ox=ox,
        oy=oy,
        z0=iz0,
        footprint=(round(fp_x, 4), round(fp_y, 4)),
        strip_rgba=strip,
        occ_voxels=int(occ.sum()),
    )


def save_slice_strip(out_dir: Path, res: SliceResult) -> Path:
    p = out_dir / f"{res.name}.png"
    pngio.write_png(p, res.strip_rgba, compress_level=6)
    return p
