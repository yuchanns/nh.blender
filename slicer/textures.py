"""Stylized PBR texture bank and surface-aligned UV + normal sampler for 3D voxel slicing.

Loads seamless 512x512 albedo textures from blender/textures/, builds anti-aliased mip pyramids
and periodic Scharr height-gradient normal maps on load, and samples albedo + tangent-space
perturbed normals onto Blender 3D geometry parts (architecture, rocks, tree bark, ground tiles).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

import pngio

TEX_DIR = Path(__file__).resolve().parents[1] / "textures"


def _downsample_2x(arr: np.ndarray) -> np.ndarray:
    """Clean 2x2 box-filter downsample for power-of-two textures."""
    h, w = arr.shape[:2]
    h2, w2 = h // 2, w // 2
    if arr.ndim == 3:
        return arr[: h2 * 2, : w2 * 2].reshape(h2, 2, w2, 2, arr.shape[2]).mean(axis=(1, 3))
    return arr[: h2 * 2, : w2 * 2].reshape(h2, 2, w2, 2).mean(axis=(1, 3))


def _scharr_grad(luma: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Periodic Scharr gradient (dL/du, dL/dv) normalized to roughly [-1, 1]."""
    # X derivative: [-3, 0, +3; -10, 0, +10; -3, 0, +3] / 32
    xm1 = np.roll(luma, 1, axis=1)
    xp1 = np.roll(luma, -1, axis=1)
    gx_row = xp1 - xm1
    gx = (3.0 * np.roll(gx_row, 1, axis=0) + 10.0 * gx_row + 3.0 * np.roll(gx_row, -1, axis=0)) / 32.0

    ym1 = np.roll(luma, 1, axis=0)
    yp1 = np.roll(luma, -1, axis=0)
    gy_col = yp1 - ym1
    gy = (3.0 * np.roll(gy_col, 1, axis=1) + 10.0 * gy_col + 3.0 * np.roll(gy_col, -1, axis=1)) / 32.0
    return gx.astype(np.float32), gy.astype(np.float32)


class TexMap:
    """Seamless RGB texture with mip pyramid and matching periodic Scharr bump gradients."""

    def __init__(self, rgb_u8: np.ndarray):
        base = rgb_u8.astype(np.float32)
        self.mean_rgb = base.mean(axis=(0, 1)).astype(np.float32)
        self.mips_rgb: list[np.ndarray] = [base]
        self.mips_gx: list[np.ndarray] = []
        self.mips_gy: list[np.ndarray] = []

        cur = base
        for _ in range(4):  # 512, 256, 128, 64, 32
            luma = (0.299 * cur[..., 0] + 0.587 * cur[..., 1] + 0.114 * cur[..., 2]) / 255.0
            gx, gy = _scharr_grad(luma)
            self.mips_gx.append(gx)
            self.mips_gy.append(gy)
            if cur.shape[0] <= 32:
                break
            cur = _downsample_2x(cur)
            self.mips_rgb.append(cur)
        if len(self.mips_gx) < len(self.mips_rgb):
            luma = (0.299 * cur[..., 0] + 0.587 * cur[..., 1] + 0.114 * cur[..., 2]) / 255.0
            gx, gy = _scharr_grad(luma)
            self.mips_gx.append(gx)
            self.mips_gy.append(gy)

    def sample(
        self, u: np.ndarray, v: np.ndarray, mip: int = 2
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Bilinear periodic wrap sample returning (rgb[M,3], gx[M], gy[M])."""
        lvl = min(max(mip, 0), len(self.mips_rgb) - 1)
        img = self.mips_rgb[lvl]
        gx_im = self.mips_gx[lvl]
        gy_im = self.mips_gy[lvl]
        h, w, _ = img.shape

        fx = (np.mod(u, 1.0) * w) - 0.5
        fy = (np.mod(v, 1.0) * h) - 0.5
        x0 = np.floor(fx).astype(np.int32) % w
        y0 = np.floor(fy).astype(np.int32) % h
        x1 = (x0 + 1) % w
        y1 = (y0 + 1) % h
        tx = (fx - np.floor(fx)).astype(np.float32)
        ty = (fy - np.floor(fy)).astype(np.float32)

        w00 = (1.0 - tx) * (1.0 - ty)
        w10 = tx * (1.0 - ty)
        w01 = (1.0 - tx) * ty
        w11 = tx * ty

        rgb = (
            img[y0, x0] * w00[..., None]
            + img[y0, x1] * w10[..., None]
            + img[y1, x0] * w01[..., None]
            + img[y1, x1] * w11[..., None]
        )
        gx = gx_im[y0, x0] * w00 + gx_im[y0, x1] * w10 + gx_im[y1, x0] * w01 + gx_im[y1, x1] * w11
        gy = gy_im[y0, x0] * w00 + gy_im[y0, x1] * w10 + gy_im[y1, x0] * w01 + gy_im[y1, x1] * w11
        return rgb, gx, gy

    def mip_rgb(self, size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return exact (rgb, gx, gy) array matching `size x size`."""
        for img, gx, gy in zip(self.mips_rgb, self.mips_gx, self.mips_gy):
            if img.shape[0] == size and img.shape[1] == size:
                return img.copy(), gx.copy(), gy.copy()
        yy, xx = np.mgrid[:size, :size]
        u = (xx + 0.5) / size
        v = (yy + 0.5) / size
        rgb, gx, gy = self.sample(u, v, mip=1)
        return rgb, gx, gy


class TextureBank:
    def __init__(self, tex_dir: Path = TEX_DIR):
        self.tex_dir = tex_dir
        self._cache: dict[str, TexMap] = {}

    def get(self, name: str) -> TexMap:
        tm = self._cache.get(name)
        if tm is None:
            arr = pngio.read_png(self.tex_dir / f"{name}.png")
            if arr.ndim == 3 and arr.shape[2] == 4:
                arr = arr[..., :3]
            tm = TexMap(arr)
            self._cache[name] = tm
        return tm


_BANK: TextureBank | None = None


def bank() -> TextureBank:
    global _BANK
    if _BANK is None:
        _BANK = TextureBank()
    return _BANK


def _perturb_normal(
    nrm: np.ndarray,
    u_dir: np.ndarray,
    v_dir: np.ndarray,
    gx: np.ndarray,
    gy: np.ndarray,
    strength: float,
) -> np.ndarray:
    """Perturb geometric unit normal by projecting world-space height gradient
    (gx * u_dir + gy * v_dir) onto the tangent plane orthogonal to `nrm`."""
    if strength <= 0.0 or len(nrm) == 0:
        return nrm
    g_world = gx[..., None] * u_dir + gy[..., None] * v_dir
    g_tan = g_world - np.sum(g_world * nrm, axis=-1, keepdims=True) * nrm
    out = nrm - strength * g_tan
    out /= np.maximum(np.linalg.norm(out, axis=-1, keepdims=True), 1e-6)
    return out


def _box_uv(pts: np.ndarray, nrm: np.ndarray, su: float, sv: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Axis-aligned box projection (seamless for integer su/sv across 1.0-tile borders).

    Returns (u, v, t_hint, b_hint) where t_hint and b_hint point along increasing u and v in world space.
    """
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    ax, ay, az = np.abs(nrm[:, 0]), np.abs(nrm[:, 1]), np.abs(nrm[:, 2])
    is_top = az >= np.maximum(ax, ay)
    is_ew = (~is_top) & (ay >= ax)  # facing N/S -> runs along X

    u = np.where(is_top, (x + 0.5) * su, np.where(is_ew, (x + 0.5) * su, (y + 0.5) * su))
    # Flip v downward for wall textures so image top aligns with +Z (dv/dz < 0 -> b_hint = -Z)
    v = np.where(is_top, (y + 0.5) * sv, (1.0 - z) * sv)

    t_hint = np.zeros_like(nrm)
    t_hint[is_top] = (1.0, 0.0, 0.0)
    t_hint[is_ew] = (1.0, 0.0, 0.0)
    t_hint[~is_top & ~is_ew] = (0.0, 1.0, 0.0)

    b_hint = np.zeros_like(nrm)
    b_hint[is_top] = (0.0, 1.0, 0.0)
    b_hint[~is_top] = (0.0, 0.0, -1.0)
    return u, v, t_hint, b_hint


def _tint_detail(tex_rgb: np.ndarray, tex_mean: np.ndarray, target_rgb: np.ndarray, contrast: float = 1.0) -> np.ndarray:
    """Transfer stylized texture variation onto a target pigment swatch without shifting hue."""
    ratio = tex_rgb / np.maximum(tex_mean[None, :], 12.0)
    if contrast != 1.0:
        ratio = 1.0 + (ratio - 1.0) * contrast
    return np.clip(target_rgb * ratio, 0.0, 255.0)


def apply_architecture_textures(
    pts: np.ndarray,
    nrm: np.ndarray,
    base_rgb: np.ndarray,
    mat_names: np.ndarray,
    kinds: np.ndarray,
    *,
    mip: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Map stylized PBR textures + normal perturbation onto architectural 3D geometry parts.

    Preserves 《更始道》's Jiangnan palette while giving every roof tile, lime plaster wall,
    bluestone masonry plinth, timber beam/column, and rice-paper window rich hand-painted material detail.
    """
    tb = bank()
    rgb = base_rgb.copy()
    out_nrm = nrm.copy()
    M = len(pts)
    if M == 0:
        return rgb, out_nrm

    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]

    # 1. Roof tiles (basalt pan tiles + deep barrel tiles + ridge mortar caps)
    # Keep clean Jiangnan indigo-slate hue & parallel barrel-rib direction distinct from stone/floor,
    # with subdued micro-contrast and gentle bump so 4-step sun lighting never speckles at 1x.
    m_roof = ((kinds == "roof") & np.isin(mat_names, ("basalt", "deep"))) | np.isin(mat_names, ("basalt", "deep"))
    if m_roof.any():
        tm = tb.get("roof_slate")
        rp_pts = pts[m_roof]
        rp_nrm = nrm[m_roof]
        ew_roof = np.abs(rp_nrm[:, 1]) >= np.abs(rp_nrm[:, 0]) * 0.95
        u = np.where(ew_roof, rp_pts[:, 0] + 0.5, rp_pts[:, 1] + 0.5)
        v = np.where(ew_roof, rp_pts[:, 1] * 1.45 + 0.5, rp_pts[:, 0] * 1.45 + 0.5)
        t_hint = np.zeros_like(rp_nrm)
        t_hint[ew_roof] = (1.0, 0.0, 0.0)
        t_hint[~ew_roof] = (0.0, 1.0, 0.0)
        b_hint = np.zeros_like(rp_nrm)
        b_hint[ew_roof] = (0.0, 1.0, 0.0)
        b_hint[~ew_roof] = (1.0, 0.0, 0.0)
        trgb, gx, gy = tm.sample(u, v, mip=min(mip + 1, 3))
        # Soften pale weathered tile outliers so roof reads as cohesive swept tile rows
        trgb_soft = tm.mean_rgb[None, :] + (trgb - tm.mean_rgb[None, :]) * 0.45
        is_deep = mat_names[m_roof] == "deep"
        # Deep indigo-blue pan troughs vs crisp raised slate-blue barrel ribs
        target_roof = np.where(
            is_deep[:, None],
            np.array([72.0, 88.0, 114.0], np.float32),
            np.array([46.0, 58.0, 82.0], np.float32),
        )
        rgb[m_roof] = _tint_detail(trgb_soft, tm.mean_rgb, target_roof, contrast=0.85)
        out_nrm[m_roof] = _perturb_normal(rp_nrm, t_hint, b_hint, gx, gy, strength=0.32)

    # 2. Lime plaster walls (ivory) — aged warm Jiangnan stucco + subtle rising-damp base & eave shadow
    m_plaster = mat_names == "ivory"
    if m_plaster.any():
        tm = tb.get("plaster_wall")
        u, v, t_hint, b_hint = _box_uv(pts[m_plaster], nrm[m_plaster], su=1.0, sv=1.0)
        trgb, gx, gy = tm.sample(u, v, mip=mip)
        # Enhance subtle plaster trowel & hairline crack readability on voxel grid
        trgb = tm.mean_rgb[None, :] + (trgb - tm.mean_rgb[None, :]) * 1.85
        # Gentle vertical architectural weathering: damp ochre-moss foot above plinth + eave overhang tone
        pz = pts[m_plaster, 2]
        foot = np.clip((0.44 - pz) / 0.16, 0.0, 1.0)
        eave = np.clip((pz - 0.86) / 0.14, 0.0, 1.0) * (pz < 1.08)
        trgb *= (1.0 - foot[:, None] * np.array([0.13, 0.10, 0.15], np.float32))
        trgb *= (1.0 - eave[:, None] * np.array([0.09, 0.09, 0.08], np.float32))
        rgb[m_plaster] = np.clip(trgb, 0.0, 255.0)
        out_nrm[m_plaster] = _perturb_normal(nrm[m_plaster], t_hint, b_hint, gx, gy, strength=1.35)

    # 3. Dressed bluestone masonry (slate, slate2, rock, blue, mortar, edge)
    m_stone = (~m_roof) & np.isin(mat_names, ("slate", "slate2", "rock", "blue", "mortar", "edge", "lime"))
    if m_stone.any():
        tm_wall = tb.get("stone_ashlar")
        tm_cap = tb.get("ground_flagstone")
        sp = pts[m_stone]
        sn = nrm[m_stone]
        is_top = np.abs(sn[:, 2]) >= np.maximum(np.abs(sn[:, 0]), np.abs(sn[:, 1]))
        u, v, t_hint, b_hint = _box_uv(sp, sn, su=1.0, sv=1.0)
        trgb_w, gx_w, gy_w = tm_wall.sample(u, v, mip=mip)
        # Horizontal coping/ledges use dressed flagstone slabs instead of vertical brick courses
        trgb_c, gx_c, gy_c = tm_cap.sample(u * 0.5, v * 0.5, mip=mip)
        trgb = np.where(is_top[:, None], trgb_c, trgb_w)
        gx = np.where(is_top, gx_c * 0.65, gx_w)
        gy = np.where(is_top, gy_c * 0.65, gy_w)
        tm_mean = np.where(is_top[:, None], tm_cap.mean_rgb[None, :], tm_wall.mean_rgb[None, :])
        m_sub = mat_names[m_stone]
        sw = base_rgb[m_stone]
        ratio = trgb / np.maximum(tm_mean, 12.0)
        tinted = np.clip(sw * (1.0 + (ratio - 1.0) * 1.15), 0.0, 255.0)
        is_cap = np.isin(m_sub, ("mortar", "edge", "lime"))
        blend_w = np.where(is_cap[:, None], 0.50, 0.76).astype(np.float32)
        rgb[m_stone] = np.clip(trgb * blend_w + tinted * (1.0 - blend_w), 0.0, 255.0)
        out_nrm[m_stone] = _perturb_normal(sn, t_hint, b_hint, gx, gy, strength=0.65)

    # 4. Architectural timber (wood, nut, oak, lightwood, honey, sand, ochre)
    m_wood = (~m_roof) & np.isin(mat_names, ("wood", "nut", "oak", "lightwood", "honey", "sand", "ochre"))
    if m_wood.any():
        tm = tb.get("timber_wood")
        wp = pts[m_wood]
        wn = nrm[m_wood]
        u, v, t_hint, b_hint = _box_uv(wp, wn, su=2.0, sv=1.0)
        # Top/bottom horizontal faces & horizontal beams near roof eaves get horizontal grain
        is_horiz = (np.abs(wn[:, 2]) > 0.65) | (wp[:, 2] > 0.94) | ((wp[:, 2] > 0.28) & (wp[:, 2] < 0.45) & (kinds[m_wood] == "wall"))
        u_rot = np.where(is_horiz, v * 1.5, u)
        v_rot = np.where(is_horiz, u * 0.5, v)
        t_eff = np.where(is_horiz[:, None], b_hint, t_hint)
        b_eff = np.where(is_horiz[:, None], t_hint, b_hint)
        trgb, gx, gy = tm.sample(u_rot, v_rot, mip=mip)
        rgb[m_wood] = _tint_detail(trgb, tm.mean_rgb, base_rgb[m_wood], contrast=1.25)
        out_nrm[m_wood] = _perturb_normal(wn, t_eff, b_eff, gx, gy, strength=1.05)

    # 5. Rice-paper window panes (subtle organic parchment weave + warm center glow gradient)
    m_pane = mat_names == "pane"
    if m_pane.any():
        tm = tb.get("plaster_wall")
        u, v, t_hint, b_hint = _box_uv(pts[m_pane], nrm[m_pane], su=2.0, sv=2.0)
        trgb, gx, gy = tm.sample(u, v, mip=mip)
        rgb[m_pane] = _tint_detail(trgb, tm.mean_rgb, base_rgb[m_pane], contrast=0.75)
        out_nrm[m_pane] = _perturb_normal(nrm[m_pane], t_hint, b_hint, gx, gy, strength=0.35)

    return rgb, out_nrm


def apply_rock_textures(
    pts: np.ndarray,
    nrm: np.ndarray,
    base_rgb: np.ndarray,
    kinds: np.ndarray,
    *,
    mip: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Triplanar-project chiseled mountain limestone/slate texture onto 3D boulders & garden rocks."""
    tb = bank()
    rgb = base_rgb.copy()
    out_nrm = nrm.copy()
    if len(pts) == 0:
        return rgb, out_nrm

    m_rock = kinds != "moss"
    if m_rock.any():
        tm = tb.get("ground_crag")
        rp = pts[m_rock]
        rn = nrm[m_rock]
        # Triplanar weights from surface normal; sample softer mip & calm bump so sculpted rock facets read cleanly at 1x
        w = np.power(np.abs(rn), 3.0)
        w /= np.maximum(w.sum(axis=-1, keepdims=True), 1e-6)
        s = 1.10
        rmip = min(mip + 1, 3)
        c_xy, gx_xy, gy_xy = tm.sample(rp[:, 0] * s, rp[:, 1] * s, mip=rmip)
        c_xz, gx_xz, gy_xz = tm.sample(rp[:, 0] * s, (1.0 - rp[:, 2]) * s, mip=rmip)
        c_yz, gx_yz, gy_yz = tm.sample(rp[:, 1] * s, (1.0 - rp[:, 2]) * s, mip=rmip)
        trgb = c_yz * w[:, 0:1] + c_xz * w[:, 1:2] + c_xy * w[:, 2:3]
        # Preserve broad chiseled granite planes (base_rgb) with restrained stone texture variation (zero salt-and-pepper)
        tinted = _tint_detail(trgb, tm.mean_rgb, base_rgb[m_rock], contrast=0.52)
        rgb[m_rock] = np.clip(0.22 * trgb + 0.78 * tinted, 0.0, 255.0)
        # Accumulate explicit world-space height gradient across all 3 triplanar projections (dv/dz = -1 on xz/yz)
        g_world = np.stack([
            w[:, 1] * gx_xz + w[:, 2] * gx_xy,
            w[:, 0] * gx_yz + w[:, 2] * gy_xy,
            -(w[:, 0] * gy_yz + w[:, 1] * gy_xz),
        ], axis=-1).astype(np.float32)
        g_tan = g_world - np.sum(g_world * rn, axis=-1, keepdims=True) * rn
        rn_out = rn - 0.30 * g_tan
        rn_out /= np.maximum(np.linalg.norm(rn_out, axis=-1, keepdims=True), 1e-6)
        out_nrm[m_rock] = rn_out

    m_moss = kinds == "moss"
    if m_moss.any():
        tm = tb.get("ground_moss")
        mp = pts[m_moss]
        trgb, gx, gy = tm.sample(mp[:, 0] * 1.5, mp[:, 1] * 1.5, mip=mip)
        rgb[m_moss] = _tint_detail(trgb, tm.mean_rgb, base_rgb[m_moss], contrast=0.85)
    return rgb, out_nrm


def apply_bark_textures(
    pts: np.ndarray,
    nrm: np.ndarray,
    base_rgb: np.ndarray,
    *,
    mip: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Cylindrical vertical bark projection onto 3D gnarled tree trunks."""
    if len(pts) == 0:
        return base_rgb, nrm
    tm = bank().get("bark_wood")
    ang = np.arctan2(pts[:, 1], pts[:, 0]) / (2.0 * np.pi) + 0.5
    u = ang * 2.0 + pts[:, 2] * 0.15
    v = (1.0 - pts[:, 2]) * 0.85
    trgb, gx, gy = tm.sample(u, v, mip=mip)
    # Mix real bark albedo with tree's warm brown/reddish trunk tone
    rgb = np.clip(0.68 * trgb + 0.32 * _tint_detail(trgb, tm.mean_rgb, base_rgb, contrast=1.15), 0.0, 255.0)
    # Increasing u follows grad(atan2(y,x)/pi + 0.15*z) || (-y, x, 0.15*pi*r^2); increasing v runs along -Z
    r2 = pts[:, 0] * pts[:, 0] + pts[:, 1] * pts[:, 1]
    u_dir = np.stack([-pts[:, 1], pts[:, 0], 0.15 * np.pi * r2], axis=-1).astype(np.float32)
    u_len = np.linalg.norm(u_dir, axis=-1, keepdims=True)
    u_dir = np.where(u_len > 1e-6, u_dir / np.maximum(u_len, 1e-6), np.array([1.0, 0.0, 0.0], np.float32))
    v_dir = np.broadcast_to(np.array([0.0, 0.0, -1.0], np.float32), nrm.shape)
    out_nrm = _perturb_normal(nrm, u_dir, v_dir, gx, gy, strength=1.40)
    return rgb, out_nrm


def ground_tile_from_texture(
    name: str,
    size: int,
    *,
    tint: tuple[float, float, float] = (1.0, 1.0, 1.0),
    shift: tuple[float, float] = (0.0, 0.0),
    rot90: int = 0,
    bump: float = 0.85,
    contrast: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample a seamless `size x size` ground tile (rgb, world_nrm) from the PBR texture bank."""
    tm = bank().get(name)
    rgb, gx, gy = tm.mip_rgb(size)
    if contrast != 1.0:
        m = rgb.mean(axis=(0, 1), keepdims=True)
        rgb = m + (rgb - m) * contrast
    if rot90 % 4 != 0:
        k = rot90 % 4
        rgb = np.rot90(rgb, k)
        # Recompute gradient cleanly after rotation so normal axes stay aligned with (X=col, Y=row)
        luma = (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]) / 255.0
        gx, gy = _scharr_grad(luma)
    if shift != (0.0, 0.0):
        sx = int(round(shift[0] * size)) % size
        sy = int(round(shift[1] * size)) % size
        rgb = np.roll(np.roll(rgb, sy, axis=0), sx, axis=1)
        gx = np.roll(np.roll(gx, sy, axis=0), sx, axis=1)
        gy = np.roll(np.roll(gy, sy, axis=0), sx, axis=1)
    rgb = np.clip(rgb * np.array(tint, dtype=np.float32)[None, None, :], 0.0, 255.0)
    # Ground normal in nh.soluna world space: lit.glsl:344-345 samples ix from (uv.x+0.5)
    # and iy from (0.5-uv.y), so +col is +X and +row is -Y => n = normalize(-dh/dX, -dh/dY, 1) = (-gx, +gy, 1).
    nrm = np.stack([-gx * bump, gy * bump, np.ones_like(gx)], axis=-1).astype(np.float32)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=-1, keepdims=True), 1e-6)
    return rgb, nrm
