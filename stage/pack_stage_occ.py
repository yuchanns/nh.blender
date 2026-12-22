#!/usr/bin/env python3
"""Pack gbuf_mountain_gate_master.npz into nh.soluna's native 2x2 RGBA stage G-buffer PNG
with exact 3D camera-depth z_occ, exact 3D cast_sh (BL.a), and exact Contact/Eave AO (BR.a high nibble)."""
import math
from pathlib import Path

import numpy as np
try:
    from PIL import Image
except ImportError:
    Image = None

SCRATCH = Path(__file__).resolve().parents[1] / "out" / "stage_scratch"
OUT_STAGE = Path(__file__).resolve().parents[2] / "asset" / "stage"

MAT_WOOD, MAT_STONE, MAT_ROOF, MAT_PLASTER = 1, 2, 3, 4


def main():
    g = np.load(SCRATCH / "blender_stage/gbuf_mountain_gate_master.npz", allow_pickle=True)
    alb = g["albedo"]           # (H, W, 4) uint8
    nrm = g["normal"]           # (H, W, 3) float32
    pos = g["pos"]              # (H, W, 3) float32
    dist = g["dist"]            # (H, W) float32
    mat = g["mat_id"]           # (H, W) uint8
    emi = g["emission"]         # (H, W, 3) uint8
    fl = g["flags"]             # (H, W) uint8
    scale_px = float(g["scale_px"])
    origin_uv = tuple(float(v) for v in g["origin_uv"])
    pitch = float(g["pitch"])
    lights = eval(str(g["lights_json"][0]))

    H, W = mat.shape
    cos_p, sin_p = math.cos(pitch), math.sin(pitch)
    cov = alb[..., 3] > 127
    z_map = np.where(cov, pos[..., 2], -10.0).astype(np.float32)

    is_floor = (fl & 1) != 0
    is_tree = (fl & 2) != 0
    is_low = (fl & 4) != 0
    is_cust = (fl & (8 | 16)) != 0

    # 1) Exact 3D screen-space sun cast shadow (using standard afternoon sun (-0.52, -0.23, 0.82))
    sun = np.array([-0.52, -0.23, 0.82], np.float32)
    sun /= np.linalg.norm(sun)
    ray_du = (sun[0] / sun[2]) * scale_px
    ray_dv = -(cos_p + (sun[1] / sun[2]) * sin_p) * scale_px

    cast_sh = np.zeros((H, W), np.float32)
    rec_y, rec_x = np.where(cov & ~is_tree)
    if len(rec_y):
        z0 = z_map[rec_y, rec_x]
        fl0 = is_floor[rec_y, rec_x]
        sh_acc = np.zeros(len(rec_y), np.float32)
        dz = 0.045
        for step_i in range(52):
            if dz > 2.35:
                break
            qx = np.rint(rec_x + ray_du * dz).astype(np.int32)
            qy = np.rint(rec_y + ray_dv * dz).astype(np.int32)
            inb = (qx >= 0) & (qx < W) & (qy >= 0) & (qy < H)
            if not inb.any():
                break
            idx = np.where(inb)[0]
            qxi, qyi = qx[idx], qy[idx]
            qcov = cov[qyi, qxi]
            if qcov.any():
                zq = z_map[qyi, qxi]
                ray_z = z0[idx] + dz
                q_tr = is_tree[qyi, qxi]
                q_lw = is_low[qyi, qxi]
                q_rf = mat[qyi, qxi] == MAT_ROOF
                hit_tr = qcov & q_tr & (zq >= ray_z - 0.03) & (zq <= ray_z + 0.42) & (zq > z0[idx] + 0.14)
                hit_lw = qcov & q_lw & fl0[idx] & (dz <= 0.65) & (zq >= ray_z - 0.02) & (zq <= ray_z + 0.12)
                thick = np.where(q_rf & (ray_z >= 0.30), 0.65, 0.22)
                allow = fl0[idx] | (q_rf & (zq > z0[idx] + 0.18)) | ((dz >= 0.22) & (zq > z0[idx] + 0.18))
                hit_so = qcov & ~q_tr & ~q_lw & allow & (zq > z0[idx] + 0.035) & (zq >= ray_z - 0.02) & (zq <= ray_z + thick)
                s_val = np.where(hit_so, 1.0, np.where(hit_tr, 0.88, np.where(hit_lw, 0.78, 0.0)))
                sh_acc[idx] = np.maximum(sh_acc[idx], s_val)
            dz += 0.038 if step_i < 24 else 0.068
        cast_sh[rec_y, rec_x] = sh_acc

    # 2) Grounded Contact AO on floors/steps + under-eave AO on pavilion walls
    ao = np.zeros((H, W), np.float32)
    for (dx, dy), wt in [((0, -1), 0.54), ((-1, 0), 0.42), ((1, 0), 0.30), ((0, 1), 0.22), ((-1, -1), 0.38), ((1, -1), 0.28)]:
        q_cov = np.roll(cov, (-dy, -dx), axis=(0, 1))
        q_z = np.roll(z_map, (-dy, -dx), axis=(0, 1))
        q_tr = np.roll(is_tree, (-dy, -dx), axis=(0, 1))
        valid = cov & is_floor & q_cov & ~q_tr & ((q_z - z_map) > 0.09)
        ao = np.where(valid, np.maximum(ao, wt), ao)

    is_wall = cov & ~is_floor & ~is_tree & ((mat == MAT_WOOD) | (mat == MAT_PLASTER) | (mat == MAT_STONE))
    for dy in range(1, 7):
        q_roof = np.roll(mat == MAT_ROOF, dy, axis=0)
        q_z = np.roll(z_map, dy, axis=0)
        w_eave = 0.78 if dy <= 2 else (0.50 if dy <= 4 else 0.28)
        ao = np.where(is_wall & q_roof & (q_z > z_map + 0.04), np.maximum(ao, w_eave), ao)

    is_emi = emi.astype(np.float32).sum(axis=-1) > 20.0
    cast_sh[is_emi] = 0.0
    ao[is_emi] = 0.0

    # 3) Per-material median ref_v
    v_in = (alb[..., :3].astype(np.float32) / 255.0).max(axis=-1)
    ref_v = np.full((H, W), 0.66, np.float32)
    for mid in range(1, 12):
        m_px = cov & (mat == mid) & (v_in >= 0.30)
        if m_px.any():
            ref_v[cov & (mat == mid)] = float(np.median(v_in[m_px]))

    # 4) Exact camera-facing 3D occlusion depth: z_occ = (18.0 - dist) * 0.25 in [0.23, 2.41]
    z_occ = np.where(cov, (18.0 - dist) * 0.25, 0.0).astype(np.float32)
    z_i = np.clip(np.rint(z_occ * 8192.0 + 32768.0), 0, 65535).astype(np.int32)

    sheet = np.zeros((H * 2, W * 2, 4), np.uint8)
    # TL: Albedo + coverage alpha
    sheet[0:H, 0:W, :] = alb

    # TR: Normal RGB + ref_v alpha
    nrm_u8 = np.clip(np.rint((nrm * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
    ref_u8 = np.clip(np.rint(ref_v * 255.0), 13, 255).astype(np.uint8)
    tr = np.zeros((H, W, 4), np.uint8)
    tr[cov, :3] = nrm_u8[cov]
    tr[cov, 3] = ref_u8[cov]
    tr[~cov, :3] = (128, 128, 255)
    tr[~cov, 3] = 168
    sheet[0:H, W:2 * W, :] = tr

    # BL: 16-bit z_occ (R,G), mat_id|A_flags (B), static cast_sh 0..255 (A)
    a_flags = np.zeros((H, W), np.uint8)
    a_flags[is_floor] |= 128
    a_flags[is_tree] |= 32
    a_flags[is_low] |= 64
    bl = np.zeros((H, W, 4), np.uint8)
    bl[cov, 0] = ((z_i[cov] >> 8) & 255).astype(np.uint8)
    bl[cov, 1] = (z_i[cov] & 255).astype(np.uint8)
    bl[cov, 2] = (mat[cov] & 15) | a_flags[cov]
    bl[cov, 3] = np.clip(np.rint(cast_sh[cov] * 255.0), 0, 255).astype(np.uint8)
    sheet[H:2 * H, 0:W, :] = bl

    # BR: Emission RGB + (ao_4bit << 4) | E_flags in A
    ao_4 = np.clip(np.rint(ao * 15.0), 0, 15).astype(np.uint8)
    e_flags = np.zeros((H, W), np.uint8)
    e_flags[is_cust] |= 2  # E_CUSTOM
    br = np.zeros((H, W, 4), np.uint8)
    br[cov, :3] = emi[cov]
    br[cov, 3] = (ao_4[cov] << 4) | e_flags[cov]
    sheet[H:2 * H, W:2 * W, :] = br

    png_path = OUT_STAGE / "mountain_gate.png"
    Image.fromarray(sheet, "RGBA").save(png_path, optimize=True)
    print(f"Repacked {png_path} ({png_path.stat().st_size / 1024:.1f} KiB), z_occ=[{z_occ[cov].min():.3f}, {z_occ[cov].max():.3f}]")

    # Write stage .dl with exact z_occ emitter depths for LAMP pass!
    dl_lines = [
        "id : mountain_gate",
        "file : asset/stage/mountain_gate.png",
        f"w : {W}",
        f"h : {H}",
        f"origin_u : {origin_uv[0]:.1f}",
        f"origin_v : {origin_uv[1]:.1f}",
        f"scale_px : {scale_px:.1f}",
        f"pitch_deg : {math.degrees(pitch):.1f}",
        "d_start : 14.0",
        "occ_ref : 18.0",
        "occ_scale : 0.25",
        "horizon_v : 256",
        "role_stride : 1.72",
        "hero_y : -0.25",
        "hero_z : 0.015",
        "flank_y : 0.50",
        "flank_z : 0.0",
        "lights :",
    ]
    kind_map = {"paper_lamp": 1, "stone_lamp": 2, "window": 3}
    for L in lights:
        lx, ly, lz = L["pos"]
        eu = origin_uv[0] + lx * scale_px
        ev = origin_uv[1] - (lz * cos_p + ly * sin_p) * scale_px
        gv = origin_uv[1] - (max(0.0, lz * 0.45) * cos_p + ly * sin_p) * scale_px
        rx = L["radius"] * scale_px * 0.88
        ry = rx * 0.72
        # Camera-depth z_occ at emitter (used by LAMP pass z-falloff!)
        d_emit = 14.0 + ly * cos_p - lz * sin_p
        ez_occ = (18.0 - d_emit) * 0.25
        k = kind_map.get(L["kind"], 1)
        r, gc, b = L["color"]
        dl_lines.append("\t---")
        dl_lines.append(f"\tkind : {k}")
        dl_lines.append(f"\tu : {eu:.1f}")
        dl_lines.append(f"\tv : {gv:.1f}")
        dl_lines.append(f"\trx : {rx:.1f}")
        dl_lines.append(f"\try : {ry:.1f}")
        dl_lines.append(f"\tz : {ez_occ:.3f}")
        dl_lines.append(f"\teu : {eu:.1f}")
        dl_lines.append(f"\tev : {ev:.1f}")
        dl_lines.append(f"\tez : {ez_occ:.3f}")
        dl_lines.append(f"\tinten : {L['strength']:.2f}")
        dl_lines.append(f"\tcol : {{ {r:.2f} {gc:.2f} {b:.2f} }}")

    (OUT_STAGE / "mountain_gate.dl").write_text("\n".join(dl_lines) + "\n", encoding="utf-8")
    print("Updated mountain_gate.dl")


if __name__ == "__main__":
    main()
