"""Build chiseled, layered 2D pixel-art Chinese garden boulders & rocks in Blender.

Replaces smooth monotone 7-sided cylinders (land.crag) + puffy moss pancakes with:
- Composite angular fractured rock clusters (main crag + smaller wedged foot rocks),
- Sharp flat-shaded faceted strata planes & inset fracture seams,
- Sculpted leafy moss tufts (reusing our LeafBuilder teardrop leaves) tucked into crevices,
- Exact xian8 native pixel-center BVHTree raycast with crisp 1px top-ridge highlights,
  broken dark fissure cracks, and 1px dark slate pixel outlines.
"""

import json
import math
import os
import random
import sys
from math import cos, pi, sin, sqrt, tau
from pathlib import Path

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
from surfaces_v8 import RAY
import build_foliage_blender as bfb

OUT_DIR = Path(__file__).resolve().parents[2] / "build/v6_sprites"
CAM_FWD = bfb.CAM_FWD
CAM_RIGHT = bfb.CAM_RIGHT


class RockBuilder:
    def __init__(self, name):
        self.name = name
        self.vertices = []
        self.faces = []
        self.part_ids = []
        self.kinds = []     # 'rock', 'moss'
        self.colors = []
        self.inks = []
        self.normals = []   # flat geometric normal per face
        self._next_part = 1

    def new_part(self):
        pid = self._next_part
        self._next_part += 1
        return pid

    def add_chiseled_block(self, center, rx, ry, rz, seed, rgb_palette, ink, tilt_x=0.0, tilt_y=0.0, squash_top=0.58):
        """Sculpt an angular, fractured flat-shaded granite rock chunk using plane cuts & stepped ledges."""
        rng = random.Random(seed)
        pid = self.new_part()
        bm = bmesh.new()
        bmesh.ops.create_icosphere(bm, subdivisions=2, radius=1.0)

        # Deterministic angular fracture planes (Voronoi-like chisel slicing!)
        # Gives flat chiseled rock facets & sharp ridges instead of smooth rounded cylinders!
        planes = []
        # Top tilted slab plane (creates crisp flat-ish sunlit upper ledge!)
        planes.append((Vector((rng.uniform(-0.28, 0.08), rng.uniform(-0.15, 0.22), 1.0)).normalized(), squash_top))
        # 5-7 angled side fracture planes around the perimeter
        n_sides = rng.randint(6, 8)
        a0 = rng.uniform(0, tau)
        for i in range(n_sides):
            ang = a0 + (i + rng.uniform(-0.22, 0.22)) * (tau / n_sides)
            nz = rng.uniform(0.18, 0.62)
            pn = Vector((cos(ang), sin(ang), nz)).normalized()
            dist = rng.uniform(0.68, 0.88)
            planes.append((pn, dist))
        # Lower undercut bevel planes for natural grounded rock contour
        for i in range(4):
            ang = a0 + i * pi * 0.5 + 0.4
            pn = Vector((cos(ang), sin(ang), -0.35)).normalized()
            planes.append((pn, rng.uniform(0.76, 0.92)))

        # Sculpt vertices by clipping cleanly against chisel planes + subtle terraced ledge step
        for v in bm.verts:
            p = v.co.copy()
            for pn, pd in planes:
                d_val = p.dot(pn)
                if d_val > pd:
                    p -= pn * (d_val - pd)
            # Subtle stratified horizontal rock step halfway up
            if 0.15 < p.z < 0.48:
                p.x *= 0.94
                p.y *= 0.94
            # Flatten bottom neatly at z = 0
            p.z = max(-0.08, (p.z + 0.65) * 0.68)
            # Apply scale + slight geological tilt
            q = Vector((p.x * rx, p.y * ry, p.z * rz))
            q = Matrix.Rotation(tilt_x, 3, "X") @ Matrix.Rotation(tilt_y, 3, "Y") @ q
            v.co = Vector(center) + q

        bm.faces.ensure_lookup_table()
        for f in bm.faces:
            pts = [v.co.copy() for v in f.verts]
            # True flat polygon normal (NEVER smooth!)
            fn = f.normal.copy()
            if fn.length < 1e-6:
                continue
            fn.normalize()
            # Subtle per-plane stone tonal variation (breaks monotony, matches 2D pixel rock facets!)
            tone = rng.choice(rgb_palette)
            base = len(self.vertices)
            for pt in pts:
                self.vertices.append((float(pt.x), float(pt.y), float(pt.z)))
            for i in range(1, len(pts) - 1):
                self.faces.append((base, base + i, base + i + 1))
                self.part_ids.append(pid)
                self.kinds.append("rock")
                self.colors.append(tone)
                self.inks.append(ink)
                self.normals.append(fn)
        bm.free()

    def add_moss_tuft(self, center, rx, ry, rz, count, seed):
        """Add sculpted leafy pixel-art moss leaves (NOT a smooth green pancake!) hugging rock top/crevice."""
        rng = random.Random(seed)
        lb = bfb.LeafBuilder("moss_tmp")
        moss_ink = (25, 54, 41)
        swatches = [(86, 124, 54), (104, 140, 56), (72, 108, 50), (114, 146, 58)]
        dirs = bfb.fibonacci_hemisphere(count, z_min=0.05, z_max=0.96)
        cx, cy, cz = center
        for dvec in dirs:
            jvec = (dvec + Vector((rng.uniform(-0.12, 0.12), rng.uniform(-0.12, 0.12), rng.uniform(-0.06, 0.06)))).normalized()
            lx = cx + jvec.x * rx * rng.uniform(0.75, 1.02)
            ly = cy + jvec.y * ry * rng.uniform(0.75, 1.02)
            lz = cz + jvec.z * rz * rng.uniform(0.70, 1.00)
            surf_n = Vector((jvec.x / max(rx, 0.05), jvec.y / max(ry, 0.05), jvec.z / max(rz, 0.05))).normalized()
            leaf_up = (surf_n * 0.65 + Vector((0, 0, 0.35))).normalized()
            tip_dir = Vector((jvec.x, jvec.y, -0.25)).normalized()
            rot = bfb.basis_from_up_and_dir(leaf_up, tip_dir)
            pid = lb.new_part()
            lb.add_sculpted_teardrop_leaf(
                (lx, ly, lz), rot,
                length=0.115 * rng.uniform(0.85, 1.15),
                width=0.082 * rng.uniform(0.85, 1.15),
                thickness=0.028,
                pid=pid, rgb=rng.choice(swatches), ink=moss_ink,
                macro_nrm=surf_n, macro_weight=0.45,
            )
        # Merge into RockBuilder
        base_v = len(self.vertices)
        self.vertices.extend(lb.vertices)
        pid_off = self._next_part
        self._next_part += lb._next_part
        for fi, (a, b, c) in enumerate(lb.faces):
            self.faces.append((base_v + a, base_v + b, base_v + c))
            self.part_ids.append(pid_off + lb.part_ids[fi])
            self.kinds.append("moss")
            self.colors.append(lb.colors[fi])
            self.inks.append(lb.inks[fi])
            self.normals.append(lb.normals[fi])


def build_rock_spec(name):
    rb = RockBuilder(name)
    # Cool Chinese granite / mountain slate palette (matches user_ref_bridge & user_ref_terrace!)
    ink = (36, 42, 58)  # #242a3a deep slate contour & crack ink
    stone_pal = [
        (134, 146, 158),  # light cool slate
        (120, 132, 146),  # balanced granite
        (144, 154, 164),  # crisp chalk-grey facet
        (110, 122, 136),  # deeper slate plane
    ]

    # Note: in l0.txt, boulder_* are placed at z=0.0 with local height anchored at SOIL=-0.46,
    # whereas garden_rock is placed at z=-0.46 with local height anchored at z=0.0!
    z0 = -0.46 if name.startswith("boulder_") else 0.0

    if name == "boulder_large":
        # ~40x40 px rugged multi-block crag + stepped side shoulder + wedged foot rock!
        rb.add_chiseled_block((0.00, 0.00, z0), 0.44, 0.39, 0.64, 4101, stone_pal, ink, tilt_x=0.08, tilt_y=-0.10, squash_top=0.62)
        rb.add_chiseled_block((-0.24, -0.07, z0), 0.27, 0.24, 0.38, 4102, stone_pal, ink, tilt_x=-0.06, tilt_y=0.12, squash_top=0.65)
        rb.add_chiseled_block((0.22, -0.16, z0), 0.23, 0.20, 0.27, 4103, stone_pal, ink, tilt_x=0.05, tilt_y=-0.08, squash_top=0.66)
        rb.add_moss_tuft((-0.18, -0.02, z0 + 0.30), 0.16, 0.14, 0.07, 11, 4104)
    elif name == "boulder_medium":
        # ~30x26 px angular granite boulder + side step
        rb.add_chiseled_block((0.00, 0.00, z0), 0.34, 0.30, 0.40, 4201, stone_pal, ink, tilt_x=-0.05, tilt_y=0.09, squash_top=0.64)
        rb.add_chiseled_block((0.19, -0.10, z0), 0.19, 0.17, 0.22, 4202, stone_pal, ink, tilt_x=0.08, tilt_y=-0.06, squash_top=0.68)
        rb.add_moss_tuft((0.06, 0.05, z0 + 0.30), 0.13, 0.11, 0.06, 9, 4203)
    elif name == "boulder_small":
        # ~26x17 px low angular cluster of 2 wedged stones
        rb.add_chiseled_block((-0.04, 0.00, z0), 0.24, 0.21, 0.23, 4301, stone_pal, ink, tilt_x=0.06, tilt_y=-0.08, squash_top=0.66)
        rb.add_chiseled_block((0.16, -0.07, z0), 0.14, 0.12, 0.14, 4302, stone_pal, ink, tilt_x=-0.05, tilt_y=0.08, squash_top=0.70)
    elif name == "garden_rock":
        # ~42x48 px sculpted tall Chinese garden stone with stepped angular tiers + crevice moss!
        rb.add_chiseled_block((0.00, 0.00, z0), 0.42, 0.37, 0.78, 4401, stone_pal, ink, tilt_x=-0.06, tilt_y=0.12, squash_top=0.60)
        rb.add_chiseled_block((-0.22, 0.04, z0 + 0.06), 0.26, 0.23, 0.48, 4402, stone_pal, ink, tilt_x=0.08, tilt_y=-0.10, squash_top=0.64)
        rb.add_chiseled_block((0.20, -0.12, z0), 0.22, 0.19, 0.32, 4403, stone_pal, ink, tilt_x=-0.04, tilt_y=0.06, squash_top=0.66)
        rb.add_moss_tuft((-0.02, 0.02, z0 + 0.58), 0.18, 0.15, 0.08, 12, 4404)
    return rb, z0


def rasterize_rock(rb, z_floor=0.0):
    u0, v0 = phase_origin(0)
    pts = np.array(rb.vertices, dtype=np.float64)
    x, y, z = pts.T
    u = u0 + HALF * (x + y)
    v = v0 + (HALF / 2) * (x - y) - RISE * z
    x0, y0 = math.floor(u.min()) - 4, math.floor(v.min()) - 4
    w, h = math.ceil(u.max()) - x0 + 4, math.ceil(v.max()) - y0 + 4

    rows, cols = np.mgrid[:h, :w]
    a = (x0 + cols + 0.5 - u0) / (2 * HALF)
    b = (y0 + rows + 0.5 - v0 + 6 * RISE) / HALF
    starts = np.stack((a + b, a - b, np.full_like(a, 6.0)), axis=2).astype(np.float32)

    tree = BVHTree.FromPolygons(rb.vertices, rb.faces)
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
            nrm[r_i, c_i] = rb.normals[i]
            dist[r_i, c_i] = d_hit

    live = face >= 0
    if live.any():
        live &= ~px.isolated(live)
        face[~live] = -1

    part_arr = np.asarray(rb.part_ids, np.int32)
    kind_arr = np.asarray(rb.kinds)
    col_arr = np.asarray(rb.colors, np.float32)
    ink_arr = np.asarray(rb.inks, np.float32)

    pid = np.where(live, part_arr[np.maximum(face, 0)], -1)
    knd = np.where(live, kind_arr[np.maximum(face, 0)], "")
    rgb = np.zeros((h, w, 3), np.float32)
    ink = np.zeros((h, w, 3), np.float32)
    rgb[live] = col_arr[face[live]]
    ink[live] = ink_arr[face[live]]

    # Subtle hand-crafted pixel rock grain/pocking along chiseled planes (breaks flat plastic grey!)
    is_rock = live & (knd == "rock")
    if is_rock.any():
        # Deterministic 2D pixel rock strata flecks (cohesive 2px horizontal chisel marks, never noisy TV static!)
        rx_i = np.floor(pos[..., 0] * 14.0).astype(int)
        ry_i = np.floor(pos[..., 1] * 14.0).astype(int)
        rz_i = np.floor(pos[..., 2] * 18.0).astype(int)
        hsh = ((rx_i * 73856093) ^ (ry_i * 19349663) ^ (rz_i * 83492791)) & 15
        rgb[is_rock & (hsh == 0)] *= 0.84
        rgb[is_rock & (hsh == 1)] *= 1.08

    # Crisp 2D pixel-art rock strokes:
    # 1) 1px dark outer contour
    # 2) Dark internal fracture seam between overlapping sub-rocks (pid != nb_pid)
    # 3) Crisp 1px bright chiseled ridge highlight where an upper flat plane meets a steeper vertical plane!
    # 4) Crisp 1px dark undercut crease where a steep facet drops beneath a top ledge!
    outer_edge = np.zeros((h, w), bool)
    seam_crack = np.zeros((h, w), bool)
    ridge_hi = np.zeros((h, w), bool)
    crease_dark = np.zeros((h, w), bool)

    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        nb_live = np.roll(live, (dy, dx), axis=(0, 1))
        nb_pid = np.roll(pid, (dy, dx), axis=(0, 1))
        nb_knd = np.roll(knd, (dy, dx), axis=(0, 1))
        nb_dist = np.roll(dist, (dy, dx), axis=(0, 1))
        nb_n = np.roll(nrm, (dy, dx), axis=(0, 1))

        outer_edge |= live & ~nb_live

        # Sub-block overlap seam (crisp rock fissure crack!)
        diff_p = live & nb_live & (pid != nb_pid)
        if (dy, dx) in ((1, 0), (0, 1)):
            seam_crack |= diff_p & ((dist - nb_dist) > 0.025)
            seam_crack |= live & nb_live & (knd == "rock") & (nb_knd == "moss")

        # Sharp angular rock facet edge inside the SAME rock block (dot(n, nb_n) < 0.72):
        # Upper sun-facing plane next to lower steeper plane -> crisp 1px bright chiseled rock ridge!
        same_rock = is_rock & nb_live & (nb_knd == "rock") & (pid == nb_pid)
        ndot = (nrm * nb_n).sum(-1)
        if (dy, dx) in ((-1, 0), (0, -1)):  # neighbor is BELOW or RIGHT of current pixel
            ridge_hi |= same_rock & (ndot < 0.76) & (nrm[..., 2] > 0.55) & (nb_n[..., 2] < 0.45)
        if (dy, dx) in ((1, 0), (0, 1)):    # neighbor is ABOVE or LEFT of current pixel
            crease_dark |= same_rock & (ndot < 0.58) & (nrm[..., 2] < 0.35) & (nb_n[..., 2] > 0.60)

    out_line = px.thin(outer_edge) & ~px.isolated(outer_edge)
    seam_line = px.thin(seam_crack & ~out_line)
    crease_line = px.thin(crease_dark & ~out_line & ~seam_line)
    ridge_line = px.thin(ridge_hi & ~out_line & ~seam_line)

    # Apply crisp 2D pixel rock accents!
    rgb[ridge_line] = np.clip(rgb[ridge_line] * 1.24 + 14.0, 0, 255)
    rgb[crease_line] = rgb[crease_line] * 0.62 + ink[crease_line] * 0.38
    rgb[seam_line] = rgb[seam_line] * 0.35 + ink[seam_line] * 0.65
    rgb[out_line] = ink[out_line]

    # Convert Blender normal (Y-north) -> xian8 grid normal (Y-south)
    n_grid = nrm.copy()
    n_grid[..., 1] *= -1
    z_out = np.maximum(z_floor + 0.005, pos[..., 2])

    res = np.zeros((h, w), PIXEL)
    res[live] = encode(rgb[live], n_grid[live], z_out[live])
    repair(res)
    anchor = (u0 - x0, v0 - y0)

    cov = res["albedo"][..., 3] != 0
    rr, cc = np.where(cov)
    r0, r1 = int(rr.min()), int(rr.max()) + 1
    c0, c1 = int(cc.min()), int(cc.max()) + 1
    cropped = res[r0:r1, c0:c1].copy()
    final_anchor = [round(float(anchor[0] - c0), 5), round(float(anchor[1] - r0), 5)]
    return cropped, final_anchor


def mirror_sprite(pixels, anchor):
    """Mirror across screen-X (same convention as bake.py `_m` boulder variants: swap grid X and Y normals)."""
    h, w = pixels.shape
    mp = pixels[:, ::-1].copy()
    # Mirroring screen X swaps grid X and grid Y (since u = HALF*(x - y) -> -u swaps x <-> y!)
    # Wait: u = HALF*(x - y), flipping u -> -u maps (x, y) -> (y, x), so grid normal (nx, ny, nz) -> (ny, nx, nz)!
    # Check: (1, 0, 0) -> (0, 1, 0), (-1, 0, 0) -> (0, -1, 0). Exact match to bake.py line 14!
    n = mp["normal"].copy()
    mp["normal"][..., 0] = n[..., 1]
    mp["normal"][..., 1] = n[..., 0]
    m_anchor = [round(float(w - anchor[0]), 5), anchor[1]]
    return mp, m_anchor


def save_sprite(name, pixels, anchor):
    Image.fromarray(np.ascontiguousarray(pixels["albedo"])).save(OUT_DIR / f"{name}_albedo.png")
    Image.fromarray(np.ascontiguousarray(pixels["normal"])).save(OUT_DIR / f"{name}_normal.png")
    Image.fromarray(np.ascontiguousarray(pixels["height"])).save(OUT_DIR / f"{name}_height.png")
    Image.fromarray(np.ascontiguousarray(pixels["emission"])).save(OUT_DIR / f"{name}_emission.png")
    h, w = pixels.shape
    print(f"Saved {name}: {w}x{h}, anchor={anchor}", flush=True)
    return {"size": [w, h], "anchor": anchor}


def main():
    meta_path = OUT_DIR / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    for name in ("boulder_large", "boulder_medium", "boulder_small", "garden_rock"):
        rb, z0 = build_rock_spec(name)
        px_arr, anc = rasterize_rock(rb, z_floor=z0)
        meta[name] = save_sprite(name, px_arr, anc)
        m_arr, m_anc = mirror_sprite(px_arr, anc)
        meta[name + "_m"] = save_sprite(name + "_m", m_arr, m_anc)
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print("Done saving chiseled Blender rock samples!", flush=True)


if __name__ == "__main__":
    main()
