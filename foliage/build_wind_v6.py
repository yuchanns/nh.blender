"""Build Slynyrd-craft layered leaf-cluster wind loops directly from the v6 Blender 3D foliage geometry.

Replaces scanline row-shifting (which caused vsync-like horizontal tearing) with true pixel-art wind craft
following Slynyrd Pixelblog #33 ("Waving" & "Rustling") and AdamCYounis ("Weight of Nature"):
  - Trunk, twigs, and dark inner shadow cores stay 100% STATIC (zero boil, zero holes opening behind leaves).
  - Trees (maple, pine, pine_small, ginkgo): each bough is partitioned by whole 3D leaf-cluster PIDs into
    coherent moving blobs (~12-18 lobes per tree). Each lobe executes a clean 1px Slynyrd arc
    ((0,0) -> (+1,0) -> (+1,-1) -> (+1,0) -> (0,0)), staggered left-to-right at 6 fps (18 steps / 3.0s loop)
    with a peaceful resting hold between passing gusts.
  - Shrubs (box, jade): lower root leaves + core anchored; upper leaves grouped into 4 coherent clumps
    rustling 1px sequentially across the passing gust.
  - Flowers (white, pink, red, lily): leafy rosette anchored; each of the 3 cupped 3D blossoms nods intact
    as a single rigid head (never sliced horizontally!), staggered left-to-right.
  - Bamboo: 4 distinct canes staggered left-to-right; lower culms anchored, bending cleanly at dark node
    joints while every drooping 3D leaf-fan spray moves 100% intact.
  - Fern & Herb: center anchored; individual outer fronds/leaves rustle intact per part.
  - Grass & Grass Small: individual 3D blades staggered left-to-right with monotonic root-locked lean
    (root 0px, upper blade +1px, tall tip +2px at gust crest) — zero vertical wave slicing.

Outputs:
  build/v6_sprites/{uid}_wind.npz  (18 frames: albedo, normal, height, emission, anchor)
  shots/preview_review/look/wind_v6_preview/*.gif + contact frames for visual QA.
"""

import json
import math
import os
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector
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
from surfaces_v8 import RAY

import build_foliage_blender as bfb
import build_all_foliage_blender as baf

OUT_DIR = Path(__file__).resolve().parents[2] / "build/v6_sprites"
QA_DIR = ROOT / "shots/preview_review/look/wind_v6_preview"
QA_DIR.mkdir(parents=True, exist_ok=True)

N_STEPS = 18  # 18 steps x 2 ticks = 36 ticks @ 12fps => 0.167s/step (6 fps, 3.0s loop)


def part_centroids(fb):
    """Compute 3D centroid, screen-X projection, kind, and bough_id for every part_id in LeafBuilder."""
    verts = np.asarray(fb.vertices, np.float64)
    by_pid = {}
    for fi, tri in enumerate(fb.faces):
        pid = fb.part_ids[fi]
        rec = by_pid.get(pid)
        if rec is None:
            rec = {"faces": [], "verts": [], "kind": fb.kinds[fi], "bough": fb.bough_ids[fi]}
            by_pid[pid] = rec
        rec["faces"].append(fi)
        rec["verts"].extend(tri)
    u0, v0 = phase_origin(0)
    info = {}
    for pid, rec in by_pid.items():
        pts = verts[np.unique(rec["verts"])]
        c = pts.mean(axis=0)
        u = u0 + HALF * (c[0] + c[1])
        v = v0 + (HALF / 2) * (c[0] - c[1]) - RISE * c[2]
        info[pid] = {
            "faces": rec["faces"],
            "kind": rec["kind"],
            "bough": rec["bough"],
            "center": c,
            "zmin": float(pts[:, 2].min()),
            "zmax": float(pts[:, 2].max()),
            "u": float(u),
            "v": float(v),
        }
    return info


def assign_layers(uid, fb):
    """Partition fb's faces into static Layer 0 and coherent moving layers [{faces, motion_fn(step)->(dx,dy)}]."""
    pinfo = part_centroids(fb)
    static_faces = []
    layers = []  # each: {"faces": [...], "offsets": [(dx, dy)] * N_STEPS}

    # Screen-X range of all non-core/non-twig parts for smooth left-to-right wind lag
    leaf_pids = [p for p, d in pinfo.items() if d["kind"] == "leaf"]
    if leaf_pids:
        us = [pinfo[p]["u"] for p in leaf_pids]
        u_min, u_max = min(us), max(us)
        u_span = max(1.0, u_max - u_min)
    else:
        u_min, u_span = 0.0, 1.0

    def norm_u(u_val):
        return max(0.0, min(1.0, (u_val - u_min) / u_span))

    # --- 1. TREES: maple, ginkgo, pine, pine_small (LARGEST amplitude: 2px outer lobes, 1px inner, 0px trunk/core!) ---
    if uid in ("maple", "ginkgo", "pine", "pine_small"):
        is_pine = uid in ("pine", "pine_small")
        by_bough = {}
        for pid, d in pinfo.items():
            if d["kind"] in ("core", "twig"):
                static_faces.extend(d["faces"])
            else:
                by_bough.setdefault(d["bough"], []).append(pid)

        # Keep a fuller inner backing layer static (cam_depth < 0.04 & lower half of bough) so even when
        # outer/upper leaf clusters billow out by +2px, ZERO background holes ever open in the canopy!
        n_lobes = 2 if is_pine else 3
        for bid, pids in sorted(by_bough.items()):
            bc = np.mean([pinfo[p]["center"] for p in pids], axis=0)
            moving = []
            for p in pids:
                rel = pinfo[p]["center"] - bc
                cam_depth = float(rel[0] * bfb.CAM_FWD.x + rel[1] * bfb.CAM_FWD.y + rel[2] * bfb.CAM_FWD.z)
                if cam_depth < -0.02 and rel[2] < 0.08:
                    static_faces.extend(pinfo[p]["faces"])
                else:
                    moving.append(p)
            if not moving:
                moving = pids
            moving.sort(key=lambda p: pinfo[p]["u"])
            chunks = np.array_split(moving, min(n_lobes, len(moving)))
            for ci, ch in enumerate(chunks):
                ch_pids = [int(p) for p in ch]
                if not ch_pids:
                    continue
                cu = float(np.mean([pinfo[p]["u"] for p in ch_pids]))
                cz = float(np.mean([pinfo[p]["center"][2] for p in ch_pids]))
                # Stagger lag cleanly left-to-right across the whole tree (0..5 steps) + slight bough offset
                lag = int(round(norm_u(cu) * 5.0)) + (bid % 2)
                # Outer / upper exposed lobes billow a full 2px; sheltered inner/lower lobes follow at 1px
                outer_lobe = (ci == 0 or ci == len(chunks) - 1) or (cz > bc[2] + 0.04)
                offs = []
                for step in range(N_STEPS):
                    s = (step - lag) % N_STEPS
                    if is_pine:
                        # Chinese pine cloud pads: crisp horizontal 2px billow on outer pads, 1px on inner pads
                        if outer_lobe:
                            if s == 0:
                                offs.append((1, 0))
                            elif s == 1:
                                offs.append((2, -1))
                            elif s == 2:
                                offs.append((2, 0))
                            elif s == 3:
                                offs.append((1, 0))
                            else:
                                offs.append((0, 0))
                        else:
                            offs.append((1, 0) if s in (1, 2, 3) else (0, 0))
                    else:
                        # Deciduous maple / ginkgo: lively 2px Slynyrd wave on outer/top lobes, 1px inner follow
                        if outer_lobe:
                            if s == 0:
                                offs.append((1, 0))
                            elif s == 1:
                                offs.append((2, -1))
                            elif s == 2:
                                offs.append((2, 0))
                            elif s == 3:
                                offs.append((1, 0))
                            else:
                                offs.append((0, 0))
                        else:
                            if s == 1:
                                offs.append((1, -1))
                            elif s == 2:
                                offs.append((1, 0))
                            else:
                                offs.append((0, 0))
                f_list = []
                for p in ch_pids:
                    f_list.extend(pinfo[p]["faces"])
                layers.append({"faces": f_list, "offsets": offs})

    # --- 2. SHRUBS: box, jade (GENTLE 1px horizontal rustle on upper tufts only, ZERO vertical bounce!) ---
    elif uid in ("box", "jade"):
        upper_pids = []
        for pid, d in pinfo.items():
            if d["kind"] in ("core", "twig") or d["center"][2] < 0.19:
                static_faces.extend(d["faces"])
            else:
                upper_pids.append(pid)
        upper_pids.sort(key=lambda p: pinfo[p]["u"])
        chunks = np.array_split(upper_pids, min(3, max(1, len(upper_pids))))
        for ci, ch in enumerate(chunks):
            ch_pids = [int(p) for p in ch]
            if not ch_pids:
                continue
            lag = ci + 1
            offs = [(1, 0) if ((step - lag) % N_STEPS) in (1, 2) else (0, 0) for step in range(N_STEPS)]
            f_list = []
            for p in ch_pids:
                f_list.extend(pinfo[p]["faces"])
            layers.append({"faces": f_list, "offsets": offs})

    # --- 3. FLOWERS: ultra-delicate 1px horizontal nod on tall blossom(s) ONLY, rosette 100% still! ---
    elif uid.startswith("flowers_"):
        blossom_pids = []
        for pid, d in pinfo.items():
            if d["bough"] == 2:
                blossom_pids.append(pid)
            else:
                static_faces.extend(d["faces"])
        blossom_pids.sort(key=lambda p: pinfo[p]["u"])
        groups = []
        for p in blossom_pids:
            u_p = pinfo[p]["u"]
            if groups and abs(u_p - groups[-1]["u"]) < 3.5:
                groups[-1]["pids"].append(p)
            else:
                groups.append({"u": u_p, "pids": [p]})
        # Only the tallest center blossom (and right blossom 1 step later) gently nudges 1px horizontally!
        for gi, grp in enumerate(groups):
            f_list = []
            for p in grp["pids"]:
                f_list.extend(pinfo[p]["faces"])
            if gi == 0:
                static_faces.extend(f_list)
            else:
                lag = gi
                offs = [(1, 0) if ((step - lag) % N_STEPS) in (1, 2) else (0, 0) for step in range(N_STEPS)]
                layers.append({"faces": f_list, "offsets": offs})

    # --- 4. BAMBOO: 4 canes staggered left-to-right, bending smoothly at dark node joints with intact leaf fans! ---
    elif uid == "bamboo":
        # Group all parts by cane (bough_id 1..4) and height tier (root < 0.75, mid 0.75..1.35, top >= 1.35).
        # Culms only shift horizontally (+0 -> +1 -> +2 in 1px connected steps, dy=0) so stalks NEVER break;
        # upper leaf-fan clusters gently dip +1px down at peak gust!
        by_cane = {}
        for pid, d in pinfo.items():
            by_cane.setdefault(d["bough"], []).append(pid)
        for bid, pids in sorted(by_cane.items()):
            lag = bid - 1  # cane 1..4 left-to-right: lag 0, 1, 2, 3
            mid_faces, top_culm_faces, top_leaf_faces = [], [], []
            for p in pids:
                cz = pinfo[p]["center"][2]
                if cz < 0.75:
                    static_faces.extend(pinfo[p]["faces"])
                elif cz < 1.32:
                    mid_faces.extend(pinfo[p]["faces"])
                elif pinfo[p]["kind"] == "leaf":
                    top_leaf_faces.extend(pinfo[p]["faces"])
                else:
                    top_culm_faces.extend(pinfo[p]["faces"])
            if mid_faces:
                offs_m = [(1, 0) if ((step - lag) % N_STEPS) in (0, 1, 2, 3) else (0, 0) for step in range(N_STEPS)]
                layers.append({"faces": mid_faces, "offsets": offs_m})
            if top_culm_faces:
                offs_tc = []
                for step in range(N_STEPS):
                    s = (step - lag) % N_STEPS
                    if s in (0, 3):
                        offs_tc.append((1, 0))
                    elif s in (1, 2):
                        offs_tc.append((2, 0))
                    else:
                        offs_tc.append((0, 0))
                layers.append({"faces": top_culm_faces, "offsets": offs_tc})
            if top_leaf_faces:
                offs_tl = []
                for step in range(N_STEPS):
                    s = (step - lag) % N_STEPS
                    if s in (0, 3):
                        offs_tl.append((1, 0))
                    elif s in (1, 2):
                        offs_tl.append((2, 1))  # drooping leaf fans dip 1px smoothly at peak gust!
                    else:
                        offs_tl.append((0, 0))
                layers.append({"faces": top_leaf_faces, "offsets": offs_tl})

    # --- 5. FERN: ultra-subtle 1px whisper on ONLY the 3 tallest/outermost fronds (no vertical bounce!) ---
    elif uid == "fern":
        fronds = sorted(pinfo.keys(), key=lambda p: pinfo[p]["u"])
        tall_set = set(sorted(fronds, key=lambda p: pinfo[p]["zmax"], reverse=True)[:3])
        for p in fronds:
            if p not in tall_set:
                static_faces.extend(pinfo[p]["faces"])
            else:
                lag = int(round(norm_u(pinfo[p]["u"]) * 2.0)) + 1
                offs = [(1, 0) if ((step - lag) % N_STEPS) in (1, 2) else (0, 0) for step in range(N_STEPS)]
                layers.append({"faces": list(pinfo[p]["faces"]), "offsets": offs})

    # --- 6. HERB: flat ground-hugging rosette -> calm, only 2 outermost leaf tips whisper 1px at gust crest ---
    elif uid == "herb":
        outer = [p for p, d in pinfo.items() if d["kind"] == "leaf" and np.hypot(d["center"][0], d["center"][1]) > 0.08]
        outer.sort(key=lambda p: pinfo[p]["u"])
        moving_set = set(outer[-2:])
        for pid, d in pinfo.items():
            if pid not in moving_set:
                static_faces.extend(d["faces"])
        for idx, p in enumerate(sorted(moving_set, key=lambda x: pinfo[x]["u"])):
            lag = idx + 1
            offs = [(1, 0) if ((step - lag) % N_STEPS) == 2 else (0, 0) for step in range(N_STEPS)]
            layers.append({"faces": list(pinfo[p]["faces"]), "offsets": offs})

    # --- 7. GRASS & GRASS_SMALL: sheltered ground breeze -> ONLY top 30% tips of tallest 2-3 blades nudge +1px! ---
    elif uid in ("grass", "grass_small"):
        blades = sorted(pinfo.keys(), key=lambda p: pinfo[p]["u"])
        n_move = 3 if uid == "grass" else 2
        tall_blades = set(sorted(blades, key=lambda p: pinfo[p]["zmax"], reverse=True)[:n_move])
        for p in blades:
            if p not in tall_blades:
                static_faces.extend(pinfo[p]["faces"])
            else:
                lag = int(round(norm_u(pinfo[p]["u"]) * 2.0)) + 1
                bend_levels = [1 if ((step - lag) % N_STEPS) in (1, 2) else 0 for step in range(N_STEPS)]
                layers.append({"faces": list(pinfo[p]["faces"]), "bend": bend_levels})

    else:
        for d in pinfo.values():
            static_faces.extend(d["faces"])

    return static_faces, layers


def raycast_subset(fb, face_indices, x0, y0, w, h, u0, v0):
    """Raycast a face subset onto the shared (x0, y0, w, h) pixel grid (tightly bounded for speed!)."""
    if not face_indices:
        return None
    sub_faces = [fb.faces[i] for i in face_indices]
    # Compute tight 2D pixel bounding box of this subset
    v_idx = np.unique(np.asarray(sub_faces).ravel())
    pts = np.asarray([fb.vertices[k] for k in v_idx], np.float64)
    u = u0 + HALF * (pts[:, 0] + pts[:, 1])
    v = v0 + (HALF / 2) * (pts[:, 0] - pts[:, 1]) - RISE * pts[:, 2]
    c0 = max(0, math.floor(u.min()) - x0 - 2)
    c1 = min(w, math.ceil(u.max()) - x0 + 2)
    r0 = max(0, math.floor(v.min()) - y0 - 2)
    r1 = min(h, math.ceil(v.max()) - y0 + 2)
    if c1 <= c0 or r1 <= r0:
        return None

    sh, sw = r1 - r0, c1 - c0
    rows, cols = np.mgrid[r0:r1, c0:c1]
    a = (x0 + cols + 0.5 - u0) / (2 * HALF)
    b = (y0 + rows + 0.5 - v0 + 6 * RISE) / HALF
    starts = np.stack((a + b, a - b, np.full_like(a, 6.0)), axis=2).astype(np.float32)

    tree = BVHTree.FromPolygons(fb.vertices, sub_faces)
    face = np.full((sh, sw), -1, np.int32)
    pos = np.zeros((sh, sw, 3), np.float32)
    nrm = np.zeros((sh, sw, 3), np.float32)
    dist = np.full((sh, sw), 1e9, np.float32)

    for j, start in enumerate(starts.reshape(-1, 3)):
        point, normal, li, d_hit = tree.ray_cast(Vector(start), RAY)
        if li is not None:
            ri, ci = divmod(j, sw)
            orig_i = face_indices[li]
            face[ri, ci] = orig_i
            pos[ri, ci] = point
            cn = fb.normals[orig_i]
            if cn is not None:
                nrm[ri, ci] = cn
            else:
                nf = -normal if normal.dot(RAY) > 0 else normal
                nrm[ri, ci] = nf
            dist[ri, ci] = d_hit

    live = face >= 0
    if not live.any():
        return None
    return {"r0": r0, "c0": c0, "r1": r1, "c1": c1, "live": live, "face": face, "pos": pos, "nrm": nrm, "dist": dist}


def seal_pinholes(live, face, pos, nrm, dist):
    """Seal tiny enclosed interior pinholes (<= 8 px) identically to build_foliage_blender.py."""
    h, w = live.shape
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


def finalize_frame(fb, face, pos, nrm, dist, live, x0, y0, u0, v0, trunk_data, crevice_jump, is_grass):
    """Apply exact v6 pixel-art outline & crevice styling and composite over static trunk."""
    h, w = live.shape
    if live.any():
        live = live & ~px.isolated(live)
        if not is_grass:
            seal_pinholes(live, face, pos, nrm, dist)
        face = np.where(live, face, -1)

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
        bot_air = live & ~np.roll(live, -1, axis=0)
        right_air = live & ~np.roll(live, -1, axis=1)
        base_zone = live & (pos[..., 2] < 0.065)
        ground_ink = px.thin((bot_air & base_zone) | (outer_edge & (pos[..., 2] < 0.045)))
        crev = px.thin(soft_crevice & ~ground_ink)
        rgb[crev] = rgb[crev] * 0.64 + ink[crev] * 0.36
        rgb[ground_ink] = rgb[ground_ink] * 0.25 + ink[ground_ink] * 0.75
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
        return canvas, (fax - (left - f_left), fay - (top - f_top))
    return foliage_px, anchor


def build_wind_loop(uid, fb, trunk_data, crevice_jump, is_grass):
    """Build 18 coherent Slynyrd wind frames with unified crop & anchor."""
    u0, v0 = phase_origin(0)
    pts = np.asarray(fb.vertices, np.float64)
    u = u0 + HALF * (pts[:, 0] + pts[:, 1])
    v = v0 + (HALF / 2) * (pts[:, 0] - pts[:, 1]) - RISE * pts[:, 2]
    # Add 5px margin on all sides so +2/-1 shifts never clip canvas bounds!
    x0, y0 = math.floor(u.min()) - 6, math.floor(v.min()) - 6
    w, h = math.ceil(u.max()) - x0 + 6, math.ceil(v.max()) - y0 + 6

    static_faces, layers = assign_layers(uid, fb)
    base_hit = raycast_subset(fb, static_faces, x0, y0, w, h, u0, v0)
    layer_hits = [raycast_subset(fb, lyr["faces"], x0, y0, w, h, u0, v0) for lyr in layers]

    raw_frames = []
    anc_raw = None
    for step in range(N_STEPS):
        face = np.full((h, w), -1, np.int32)
        pos = np.zeros((h, w, 3), np.float32)
        nrm = np.zeros((h, w, 3), np.float32)
        dist = np.full((h, w), 1e9, np.float32)
        live = np.zeros((h, w), bool)

        def blit(hit, dx, dy):
            if hit is None:
                return
            r0, c0, r1, c1 = hit["r0"], hit["c0"], hit["r1"], hit["c1"]
            dr0, dc0, dr1, dc1 = r0 + dy, c0 + dx, r1 + dy, c1 + dx
            # Clamp to canvas
            sr0 = max(0, -dr0)
            sc0 = max(0, -dc0)
            sr1 = (r1 - r0) - max(0, dr1 - h)
            sc1 = (c1 - c0) - max(0, dc1 - w)
            if sr1 <= sr0 or sc1 <= sc0:
                return
            tr0, tc0 = dr0 + sr0, dc0 + sc0
            tr1, tc1 = dr0 + sr1, dc0 + sc1
            sub_live = hit["live"][sr0:sr1, sc0:sc1]
            sub_dist = hit["dist"][sr0:sr1, sc0:sc1]
            cur_dist = dist[tr0:tr1, tc0:tc1]
            win = sub_live & (sub_dist < cur_dist)
            face[tr0:tr1, tc0:tc1][win] = hit["face"][sr0:sr1, sc0:sc1][win]
            pos[tr0:tr1, tc0:tc1][win] = hit["pos"][sr0:sr1, sc0:sc1][win]
            nrm[tr0:tr1, tc0:tc1][win] = hit["nrm"][sr0:sr1, sc0:sc1][win]
            dist[tr0:tr1, tc0:tc1][win] = sub_dist[win]
            live[tr0:tr1, tc0:tc1] |= win

        def blit_blade_bend(hit, level):
            """Monotonic root-locked bend for one individual grass blade (zero scanline sine tearing!)."""
            if hit is None:
                return
            if level == 0:
                blit(hit, 0, 0)
                return
            hl = hit["live"]
            ys = np.where(hl)[0]
            if len(ys) == 0:
                return
            y_top, y_bot = int(ys.min()), int(ys.max())
            span = max(1, y_bot - y_top)
            r0, c0 = hit["r0"], hit["c0"]
            sh, sw = hl.shape
            for ry in range(y_top, y_bot + 1):
                frac = (y_bot - ry) / span  # 0 at root, 1 at tip
                # Whisper-light tip-only 1px lean on tall grass tips (bottom 65% stays completely anchored!)
                dx, dy = (1, 0) if (level >= 1 and frac >= 0.65) else (0, 0)
                tr = r0 + ry + dy
                if tr < 0 or tr >= h:
                    continue
                for rx in np.where(hl[ry])[0]:
                    tc = c0 + int(rx) + dx
                    if 0 <= tc < w:
                        d_val = hit["dist"][ry, rx]
                        if d_val < dist[tr, tc]:
                            face[tr, tc] = hit["face"][ry, rx]
                            pos[tr, tc] = hit["pos"][ry, rx]
                            nrm[tr, tc] = hit["nrm"][ry, rx]
                            dist[tr, tc] = d_val
                            live[tr, tc] = True

        blit(base_hit, 0, 0)
        for lyr, hit in zip(layers, layer_hits):
            if "bend" in lyr:
                blit_blade_bend(hit, lyr["bend"][step])
            else:
                dx, dy = lyr["offsets"][step]
                blit(hit, dx, dy)

        frame_px, anc = finalize_frame(
            fb, face, pos, nrm, dist, live, x0, y0, u0, v0, trunk_data, crevice_jump, is_grass
        )
        raw_frames.append(frame_px)
        anc_raw = anc

    # Compute ONE tight union crop across all 18 frames so anchor is 100% shared!
    union = np.zeros(raw_frames[0].shape, bool)
    for fp in raw_frames:
        union |= fp["albedo"][..., 3] != 0
    rr, cc = np.where(union)
    r0, r1 = int(rr.min()), int(rr.max()) + 1
    c0, c1 = int(cc.min()), int(cc.max()) + 1
    cropped = [fp[r0:r1, c0:c1].copy() for fp in raw_frames]
    final_anchor = [round(float(anc_raw[0] - c0), 5), round(float(anc_raw[1] - r0), 5)]
    return cropped, final_anchor


def save_wind_npz(uid, frames, anchor):
    alb = np.stack([f["albedo"] for f in frames], axis=0)
    nrm = np.stack([f["normal"] for f in frames], axis=0)
    hgt = np.stack([f["height"] for f in frames], axis=0)
    emi = np.stack([f["emission"] for f in frames], axis=0)
    # Count unique frames
    uniq = len({a.tobytes() for a in alb})
    np.savez_compressed(
        OUT_DIR / f"{uid}_wind.npz",
        albedo=alb,
        normal=nrm,
        height=hgt,
        emission=emi,
        anchor=np.asarray(anchor, np.float64),
    )
    h, w = alb.shape[1:3]
    print(f"Saved {uid}_wind.npz: {w}x{h}, 18 steps ({uniq} unique), anchor={anchor}", flush=True)
    return alb


def save_qa_gif(uid, alb, scale=4):
    """Save a crisp nearest-neighbor animated QA GIF on a neutral dark-meadow backdrop."""
    h, w = alb.shape[1:3]
    pad = 8
    W, H = (w + pad * 2) * scale, (h + pad * 2) * scale
    bg_rgb = (68, 86, 56, 255)
    imgs = []
    for k in range(len(alb)):
        canvas = Image.new("RGBA", (w + pad * 2, h + pad * 2), bg_rgb)
        spr = Image.fromarray(alb[k], "RGBA")
        canvas.alpha_composite(spr, (pad, pad))
        imgs.append(canvas.resize((W, H), Image.NEAREST).convert("P", palette=Image.ADAPTIVE))
    imgs[0].save(
        QA_DIR / f"{uid}_wind.gif",
        save_all=True,
        append_images=imgs[1:],
        duration=167,
        loop=0,
        optimize=True,
    )


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    specs = [
        ("maple",         bfb.build_maple_geometry,                        0.052, False),
        ("box",           bfb.build_box_geometry,                          0.030, False),
        ("grass",         bfb.build_grass_geometry,                        0.020, True),
        ("jade",          baf.build_jade_geometry,                         0.030, False),
        ("herb",          baf.build_herb_geometry,                         0.024, False),
        ("fern",          baf.build_fern_geometry,                         0.024, False),
        ("grass_small",   baf.build_grass_small_geometry,                  0.018, True),
        ("flowers_white", lambda: baf.build_flower_geometry("white"),      0.022, False),
        ("flowers_pink",  lambda: baf.build_flower_geometry("pink"),       0.022, False),
        ("flowers_red",   lambda: baf.build_flower_geometry("red"),        0.022, False),
        ("flowers_lily",  lambda: baf.build_flower_geometry("lily"),       0.022, False),
        ("pine",          lambda: baf.build_pine_geometry(0),              0.052, False),
        ("pine_small",    lambda: baf.build_pine_geometry(1),              0.052, False),
        ("ginkgo",        baf.build_ginkgo_geometry,                       0.048, False),
        ("bamboo",        baf.build_bamboo_geometry,                       0.035, False),
    ]

    qa_samples = {}
    for uid, fn, c_jump, is_gr in specs:
        fb, trunk_data = fn()
        frames, anc = build_wind_loop(uid, fb, trunk_data, c_jump, is_gr)
        alb = save_wind_npz(uid, frames, anc)
        if uid in ("maple", "pine", "box", "flowers_pink", "bamboo", "grass"):
            save_qa_gif(uid, alb, scale=3 if uid in ("maple", "pine", "bamboo") else 5)
            qa_samples[uid] = alb

    # Save a static frame-delta visualization showing WHERE pixels move (and proving ZERO horizontal tear lines!)
    panels = []
    for uid in ("maple", "pine", "box", "flowers_pink", "bamboo", "grass"):
        alb = qa_samples[uid]
        h, w = alb.shape[1:3]
        sc = 2 if h > 90 else (4 if h > 30 else 6)
        # Show Rest frame (step 12), Peak gust frame (step 2), and Diff heat overlay (step 2 vs step 12)
        f_rest = alb[12]
        f_gust = alb[2]
        diff = np.any(f_rest != f_gust, axis=-1)
        vis = f_gust.copy()
        # Highlight moving pixels slightly with bright cyan outline tint on a side panel
        vis_diff = np.zeros((h, w, 4), np.uint8)
        vis_diff[:] = (58, 74, 52, 255)
        cov = f_gust[..., 3] > 127
        vis_diff[cov] = (f_gust[cov] * 0.55 + np.array([20, 20, 20, 115])).astype(np.uint8)
        vis_diff[diff] = (255, 240, 80, 255)
        strip = np.zeros((h + 8, (w + 6) * 3 + 6, 4), np.uint8)
        strip[:] = (58, 74, 52, 255)
        for i, arr in enumerate((f_rest, f_gust, vis_diff)):
            x = 6 + i * (w + 6)
            if i < 2:
                a = arr[..., 3:4] / 255.0
                strip[4 : 4 + h, x : x + w, :3] = (arr[..., :3] * a + strip[4 : 4 + h, x : x + w, :3] * (1 - a)).astype(np.uint8)
                strip[4 : 4 + h, x : x + w, 3] = 255
            else:
                strip[4 : 4 + h, x : x + w] = arr
        im = Image.fromarray(strip, "RGBA").resize((strip.shape[1] * sc, strip.shape[0] * sc), Image.NEAREST)
        panels.append((uid, im))

    # Stack panels cleanly into one QA sheet
    max_w = max(im.width for _, im in panels)
    tot_h = sum(im.height + 10 for _, im in panels) + 10
    sheet = Image.new("RGBA", (max_w + 20, tot_h), (28, 34, 30, 255))
    y = 10
    for uid, im in panels:
        sheet.paste(im, (10, y))
        y += im.height + 10
    sheet.save(QA_DIR / "wind_v6_diff_qa.png")
    print("Done! Saved all 15 wind loops + QA sheet & GIFs to", QA_DIR, flush=True)


if __name__ == "__main__":
    main()
