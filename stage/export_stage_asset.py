#!/usr/bin/env python3
"""Export eye-level Blender mountain-gate stage directly into nh.soluna's native
2x2 packed G-buffer PNG + Soluna .dl manifest for real-time clibs/lit/lit.glsl lighting.
"""
import math
import os
import sys
from pathlib import Path

import numpy as np
from mathutils.bvhtree import BVHTree

SCRATCH = Path(__file__).resolve().parents[1] / "out" / "stage_scratch"
ROOT = Path(__file__).resolve().parents[1]
OUT_STAGE = ROOT / "repos/nh.soluna/asset/stage"
OUT_STAGE.mkdir(parents=True, exist_ok=True)

sys.dont_write_bytecode = True
sys.path.insert(0, str(SCRATCH))
if os.environ.get("XIAN8_PACKAGES"):
    sys.path.append(os.environ["XIAN8_PACKAGES"])

import build_stage_blender as bsb
try:
    from PIL import Image
except ImportError:
    Image = None
from scenery import box
from unittest.mock import patch


def build_extended_architecture():
    """Reuse bsb.build_architecture and extend descending stone steps/walls deep enough
    for 800x640 (covers 16:9 desktop, 9:16 mobile portrait, and 20:9 mobile landscape cleanly)."""
    geo, lights = bsb.build_architecture()
    with patch.object(bsb.d, "mesh", geo.mesh):
        with geo.assembly("stairs_down"):
            for si in range(13, 18):
                sy = -1.58 - si * 0.34
                sz = -0.15 - si * 0.17
                box("rock", 0.0, sy, sz - 0.25, 4.92, 0.36, 0.42)
                for bi in range(5):
                    bx = -1.96 + bi * 0.98
                    box("slate" if (si + bi) % 2 == 0 else "slate2", bx, sy, sz, 0.96, 0.33, 0.14)
                    box("edge", bx, sy - 0.12, sz + 0.055, 0.96, 0.09, 0.045)
            for side in (-1, 1):
                for si in range(12, 17):
                    sy = -1.55 - si * 0.35
                    sz = -0.06 - si * 0.16
                    box("slate", side * 2.58, sy, sz - 0.32, 0.28, 0.37, 0.78)
                    box("edge", side * 2.58, sy, sz + 0.08, 0.32, 0.37, 0.065)
                wall_cx = side * 4.45
                box("rock", wall_cx, -1.55, -3.55, 3.50, 0.44, 2.20)
                for rj in range(12, 18):
                    bz = -0.22 - rj * 0.24
                    for bk in range(5):
                        bx = side * (3.08 + bk * 0.74) + (0.20 * side if rj % 2 else 0.0)
                        box("slate" if (rj + bk) % 2 else "blue", bx, -1.78, bz, 0.71, 0.14, 0.21)
    return geo, lights


def main():
    W, H = 800, 640
    SCALE_PX = 76.0
    ORIGIN_U, ORIGIN_V = 400.0, 326.0
    Z_BIAS = 1.70
    ROLE_STRIDE = 1.72
    HORIZON_V = 256

    print("Building extended eye-level mountain-gate architecture...", flush=True)
    arch_geo, lights = build_extended_architecture()
    arch_tree = BVHTree.FromPolygons(arch_geo.vertices, arch_geo.faces)
    print(f"Arch: {len(arch_geo.vertices)} verts, {len(arch_geo.faces)} faces", flush=True)

    print("Building v6 Blender foliage & chiseled rocks...", flush=True)
    props = bsb.build_v6_props()
    props_tree = BVHTree.FromPolygons(props["vertices"], props["faces"])
    print(f"Props: {len(props['vertices'])} verts, {len(props['faces'])} faces", flush=True)

    npz_path = bsb.render_camera(
        "mountain_gate_master",
        W,
        H,
        scale_px=SCALE_PX,
        origin_uv=(ORIGIN_U, ORIGIN_V),
        arch_geo=arch_geo,
        arch_tree=arch_tree,
        props=props,
        props_tree=props_tree,
        lights=lights,
    )

    g = np.load(npz_path, allow_pickle=True)
    alb = g["albedo"]       # (H, W, 4) uint8
    nrm = g["normal"]       # (H, W, 3) float32
    pos = g["pos"]          # (H, W, 3) float32
    mat = g["mat_id"]       # (H, W) uint8
    emi = g["emission"]     # (H, W, 3) uint8
    fl = g["flags"]         # (H, W) uint8: bit0=floor, bit1=tree, bit2=low_plant, bit3=custom_leaf, bit4=custom_rock

    cov = alb[..., 3] > 127
    z_world = pos[..., 2]
    z_min = float(z_world[cov].min())
    z_max = float(z_world[cov].max())
    print(f"Covered pixels: {int(cov.sum())}/{W*H}; world z range: [{z_min:.3f}, {z_max:.3f}]; biased: [{z_min+Z_BIAS:.3f}, {z_max+Z_BIAS:.3f}]")

    # Compute per-material median ref_v (exact match to bake.py & lit.glsl!)
    alb_f = alb[..., :3].astype(np.float32) / 255.0
    v_in = alb_f.max(axis=-1)
    ref_v = np.full((H, W), 0.66, np.float32)
    for mid in range(1, 12):
        m_px = cov & (mat == mid) & (v_in >= 0.30)
        if m_px.any():
            ref_v[cov & (mat == mid)] = float(np.median(v_in[m_px]))

    # Pack 2x2 RGBA sheet (1600 x 1280) matching clibs/lit/lit.glsl surface() + F_STAGE!
    #   TL (0..W,   0..H):   Albedo RGB + coverage Alpha (0 or 255)
    #   TR (W..2W,  0..H):   Normal RGB (n*0.5+0.5) + ref_v Alpha
    #   BL (0..W,   H..2H):  16-bit height (z + Z_BIAS) in R,G; (mat_id | A_flags) in B; 255 in A
    #   BR (W..2W,  H..2H):  Emission RGB + (248 | E_flags) in A
    sheet = np.zeros((H * 2, W * 2, 4), np.uint8)

    # TL: Albedo
    sheet[0:H, 0:W, :] = alb

    # TR: Normal + ref_v
    nrm_u8 = np.clip(np.rint((nrm * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
    ref_u8 = np.clip(np.rint(ref_v * 255.0), 13, 255).astype(np.uint8)
    tr = np.zeros((H, W, 4), np.uint8)
    tr[cov, :3] = nrm_u8[cov]
    tr[cov, 3] = ref_u8[cov]
    tr[~cov, :3] = (128, 128, 255)
    tr[~cov, 3] = 168
    sheet[0:H, W:2 * W, :] = tr

    # BL: 16-bit height + mat_id/A_flags
    # A_TREE=32, A_LOW_PLANT=64, A_FLOOR=128
    z_i = np.clip(np.rint((z_world + Z_BIAS) * 8192.0 + 32768.0), 0, 65535).astype(np.int32)
    a_flags = np.zeros((H, W), np.uint8)
    a_flags[(fl & 1) != 0] |= 128   # A_FLOOR
    a_flags[(fl & 2) != 0] |= 32    # A_TREE
    a_flags[(fl & 4) != 0] |= 64    # A_LOW_PLANT
    bl = np.zeros((H, W, 4), np.uint8)
    bl[cov, 0] = ((z_i[cov] >> 8) & 255).astype(np.uint8)
    bl[cov, 1] = (z_i[cov] & 255).astype(np.uint8)
    bl[cov, 2] = (mat[cov] & 15) | a_flags[cov]
    bl[:, :, 3] = 255
    sheet[H:2 * H, 0:W, :] = bl

    # BR: Emission + E_flags (E_CUSTOM=2 packed into low bits of alpha with 248 base)
    e_flags = np.zeros((H, W), np.uint8)
    e_flags[(fl & (8 | 16)) != 0] |= 2  # E_CUSTOM for v6 foliage & chiseled rocks
    br = np.zeros((H, W, 4), np.uint8)
    br[cov, :3] = emi[cov]
    br[:, :, 3] = 248 | e_flags
    sheet[H:2 * H, W:2 * W, :] = br

    png_path = OUT_STAGE / "mountain_gate.png"
    Image.fromarray(sheet, "RGBA").save(png_path, optimize=True)
    print(f"Wrote {png_path} ({png_path.stat().st_size / 1024:.1f} KiB, {W*2}x{H*2})")

    # Compute screen-space light coordinates for lit.glsl Pass 8 LAMP!
    cos_p = math.cos(math.radians(bsb.PITCH_DEG))
    sin_p = math.sin(math.radians(bsb.PITCH_DEG))
    dl_lines = [
        "id : mountain_gate",
        "file : asset/stage/mountain_gate.png",
        f"w : {W}",
        f"h : {H}",
        f"origin_u : {ORIGIN_U:.1f}",
        f"origin_v : {ORIGIN_V:.1f}",
        f"scale_px : {SCALE_PX:.1f}",
        f"pitch_deg : {bsb.PITCH_DEG:.1f}",
        f"z_bias : {Z_BIAS:.2f}",
        f"horizon_v : {HORIZON_V}",
        f"role_stride : {ROLE_STRIDE:.2f}",
        "hero_y : -0.25",
        "hero_z : 0.015",
        "flank_y : 0.50",
        "flank_z : 0.0",
        "lights :",
    ]
    kind_map = {"paper_lamp": 1, "stone_lamp": 2, "window": 3}
    for L in lights:
        lx, ly, lz = L["pos"]
        eu = ORIGIN_U + lx * SCALE_PX
        ev = ORIGIN_V - (lz * cos_p + ly * sin_p) * SCALE_PX
        # Ground-centered pool projection directly beneath the emitter so stone terrace & walls catch warm light!
        gv = ORIGIN_V - (max(0.0, lz * 0.45) * cos_p + ly * sin_p) * SCALE_PX
        rx = L["radius"] * SCALE_PX * 0.88
        ry = rx * 0.72
        k = kind_map.get(L["kind"], 1)
        r, g_c, b_c = L["color"]
        dl_lines.append("\t---")
        dl_lines.append(f"\tkind : {k}")
        dl_lines.append(f"\tu : {eu:.1f}")
        dl_lines.append(f"\tv : {gv:.1f}")
        dl_lines.append(f"\trx : {rx:.1f}")
        dl_lines.append(f"\try : {ry:.1f}")
        dl_lines.append(f"\tz : {Z_BIAS + max(0.0, lz * 0.45):.3f}")
        dl_lines.append(f"\teu : {eu:.1f}")
        dl_lines.append(f"\tev : {ev:.1f}")
        dl_lines.append(f"\tez : {Z_BIAS + lz:.3f}")
        dl_lines.append(f"\tinten : {L['strength']:.2f}")
        dl_lines.append(f"\tcol : {{ {r:.2f} {g_c:.2f} {b_c:.2f} }}")

    dl_path = OUT_STAGE / "mountain_gate.dl"
    dl_path.write_text("\n".join(dl_lines) + "\n", encoding="utf-8")
    print(f"Wrote {dl_path}")

    stages_dl = OUT_STAGE / "stages.dl"
    stages_dl.write_text(
        "# Extensible character-creation stage registry (Phase 1 uses mountain_gate for all roles;\n"
        "# add per-role overrides under 'roles :' using NetHack 3-letter role filecodes later).\n"
        "default : mountain_gate\n"
        "stages :\n"
        "\tmountain_gate : asset/stage/mountain_gate.dl\n"
        "roles :\n",
        encoding="utf-8",
    )
    print(f"Wrote {stages_dl}")


if __name__ == "__main__":
    main()
