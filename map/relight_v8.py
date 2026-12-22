"""Atlas-only reference compositor and world-space height-field relighter."""

import subprocess
import sys

import numpy as np
from PIL import Image

from atlas_v8 import OUT, PIXEL, REVIEW, SEED, H, N, W, coverage, load, sampling
from level_v8 import Layout, level
from verify_v6 import CROPS, HEIGHT

RES = 32
PAD = 16
SIDE = 112 * RES
ROWS = 50 * RES


def field_index(x, y):
    return ((y + PAD) * RES).astype(np.int32) * SIDE + ((x + PAD) * RES).astype(
        np.int32
    )


class Scene:
    def __init__(self, meta, atlas, whole=False):
        self.meta, self.atlas = meta, atlas
        self.whole = whole
        self.layout = Layout(meta, level(whole), whole)
        self.scale, self.zero = meta["height_scale"], meta["height_zero"]
        proj = meta["projection"]
        self.mat = np.array([proj[k] for k in ("east", "south", "up")])
        self.inv = np.linalg.inv(self.mat[:2])
        self.slope = (-self.mat[2] @ self.inv).astype(np.float32)
        self.origin = np.array([W / 2, H / 2]) - np.array(proj["center"]) @ self.mat[:2]
        self.sun = np.asarray(meta["sun"]["direction"], np.float32)
        self.w, self.h = W, H
        self.mist = []
        self.gates = []
        self.dynamic = []
        entries = []
        for i, (uid, x, y, z, tick) in enumerate(self.layout.items):
            m = meta["modules"][uid]
            sample = sampling(m, int(x + y) % 4)
            pos = self.origin + np.array([x, y, z]) @ self.mat - sample["anchor"]
            left, top = np.rint(pos).astype(int)
            if "phases" in m:
                assert max(abs(pos - [left, top])) < 1e-5, (uid, pos)
            entries.append((i, m, sample["rects"], left, top, z, tick))
        if whole:
            # The canvas encloses even the overhangs at the far corners.
            lo = np.min([(x, y) for _, _, _, x, y, _, _ in entries], axis=0) - 12
            hi = (
                np.max(
                    [(x + r[0][2], y + r[0][3]) for _, _, r, x, y, _, _ in entries],
                    axis=0,
                )
                + 12
            )
            self.w, self.h = map(int, hi - lo)
            self.origin -= lo
        else:
            lo = (0, 0)
        shape = (self.h, self.w)
        self.static = np.zeros(shape, PIXEL)
        self.static_z = np.full(shape, -np.inf, np.float32)
        self.static_rank = np.full(shape, -1, np.int32)
        self.static_field = np.full(SIDE * ROWS, -10, np.float32)
        for i, m, rects, x, y, z, tick in entries:
            entry = (i, rects, x - lo[0], y - lo[1], z, tick)
            if m.get("terrain", "").endswith("door") or m.get("terrain") == "doorway":
                self.gates.append(i)
            if m.get("prop") == "mist":
                self.mist.append((m, entry))
            elif len(rects) > 1:
                self.dynamic.append(entry)
            else:
                self.place(
                    entry,
                    0,
                    self.static,
                    self.static_z,
                    self.static_rank,
                    self.static_field,
                )

    def xy(self, row, col, z):
        du = col + 0.5 - self.origin[0]
        dv = row + 0.5 - self.origin[1]
        x = du * self.inv[0, 0] + dv * self.inv[1, 0] + z * self.slope[0]
        y = du * self.inv[0, 1] + dv * self.inv[1, 1] + z * self.slope[1]
        return x.astype(np.float32), y.astype(np.float32)

    def place(self, entry, index, out, depth, rank, field):
        order, rects, left, top, z0, tick = entry
        x, y, w, h = rects[(index + tick) % len(rects)]
        pixels = self.atlas[y : y + h, x : x + w]
        r, c = np.where(coverage(pixels))
        z = (
            pixels["height"][r, c].astype(np.float32) - self.zero
        ) * self.scale + np.float32(z0)
        row, col = r + top, c + left
        if field is not None:
            # Include hidden and offscreen samples before camera depth testing.
            wx, wy = self.xy(row, col, z)
            at = field_index(wx, wy)
            assert (at >= 0).all() and (at < field.size).all()
            np.maximum.at(field, at, z)
        valid = (row >= 0) & (row < self.h) & (col >= 0) & (col < self.w)
        row, col, z = row[valid], col[valid], z[valid]
        front = (z > depth[row, col]) | (
            (z == depth[row, col]) & (order > rank[row, col])
        )
        dest = row[front], col[front]
        out[dest] = pixels[r[valid][front], c[valid][front]]
        depth[dest] = z[front]
        rank[dest] = order

    def assemble(self, index, shadows=True):
        out, z, rank = self.static.copy(), self.static_z.copy(), self.static_rank.copy()
        field = self.static_field.copy() if shadows else None
        for entry in self.dynamic:
            self.place(entry, index, out, z, rank, field)
        if not self.whole:
            assert np.isfinite(z).all(), np.isneginf(z).sum()
        if shadows:
            a = field.reshape(ROWS, SIDE)
            # Bridge sub-bin sampling gaps at grazing angles.
            field = a.copy()
            for axis in (0, 1):
                for d in (-1, 1):
                    np.maximum(field, np.roll(a, d, axis), out=field)
            field = field.ravel()
        self.gate = np.isin(rank, self.gates)
        self.rank = rank
        return out, z, field

    def haze(self, rgb, index):
        for m, (_, rects, left, top, _, _) in self.mist:
            x, y, w, h = rects[index % N]
            sprite = self.atlas["albedo"][y : y + h, x : x + w]
            r, c = np.where(sprite[..., 3])
            valid = (
                (r + top >= 0)
                & (r + top < self.h)
                & (c + left >= 0)
                & (c + left < self.w)
            )
            r, c = r[valid], c[valid]
            at = r + top, c + left
            tint = sprite[r, c, :3].astype(np.float32)
            opacity = np.zeros(256, np.float32)
            for red, value in m["opacity_by_red"].items():
                opacity[int(red)] = value
            amount = opacity[sprite[r, c, 0], None]
            amount[self.gate[at]] = 0
            rgb[at] = np.rint(rgb[at] * (1 - amount) + tint * amount)
        return rgb

    def illuminate(self, index, out, z, field):
        result = np.zeros((*z.shape, 3), np.uint8)
        self.shade = np.zeros(z.shape, bool)
        sun = self.meta["sun"]
        max_height = field.max()
        for start in range(0, self.h, 144):
            r, c = np.where(coverage(out[start : start + 144]))
            if not len(r):
                continue
            r += start
            surface = out[r, c]
            high = z[r, c]
            xy = np.column_stack(self.xy(r, c, high))
            n = surface["normal"].astype(np.float32) / 127.5 - 1
            n /= np.linalg.norm(n, axis=1, keepdims=True)
            base = surface["albedo"][:, :3].astype(np.float32)
            cosine = np.maximum(0, (n * self.sun).sum(axis=1))
            mask = cosine > 0.01
            shade = np.zeros_like(mask)
            shade[mask] = sun_shadows(field, xy[mask], high[mask], self.sun, max_height)
            self.shade[r, c] = shade
            strength = cosine * np.where(shade, 0.151, 1).astype(np.float32)
            light = np.asarray(sun["ambient"], np.float32) + strength[
                :, None
            ] * np.array(sun["color"], np.float32)
            light[shade] *= [0.81, 0.86, 0.94]
            rgb = base * light + [6, 6, 10]
            for source in self.layout.lights:
                pos = np.array(source["position"], np.float32)
                radius = source["radius"]
                area = (np.abs(xy[:, 0] - pos[0]) < radius * 2.3) & (
                    np.abs(xy[:, 1] - pos[1]) < radius * 2.3
                )
                if not area.any():
                    continue
                d = pos - np.column_stack((xy[area], high[area]))
                distance = np.maximum(np.linalg.norm(d, axis=1), 0.001)
                nl = np.maximum(0, np.sum(n[area] * d, axis=1) / distance)
                shadow = point_shadows(field, xy[area], high[area], d)
                att = np.maximum(0, 1 - (distance / (radius * 2.3)) ** 2) ** 2 / (
                    1 + (distance / radius) ** 2
                )
                flux = (
                    source["strength"]
                    * source["gains"][index % N]
                    * att
                    * nl
                    * (1 - 0.88 * shadow)
                )
                rgb[area] += (base[area] * 0.52 + 49) * flux[:, None] * source["color"]
            rgb += surface["emission"]
            # Preserve contrast in the brightest illuminated leaves and windows.
            rgb = np.minimum(rgb, 220) + 38 * (
                1 - np.exp(-np.maximum(0, rgb - 220) / 38)
            )
            result[r, c] = np.rint(np.clip(rgb, 0, 255)).astype(np.uint8)
        return result


def sun_shadows(field, xy, z, direction, ceiling=None):
    dx, dy, dz = direction / np.max(np.abs(direction[:2]))
    x, y = ((xy + PAD) * RES).T
    hit = np.zeros(len(z), bool)
    if ceiling is None:
        ceiling = field.max()
    steps = int(np.ceil((ceiling - z.min(initial=0)) * RES / dz))
    for i in range(2, steps + 1):
        index = (x + i * dx).astype(np.int32) + SIDE * (y + i * dy).astype(np.int32)
        hit |= field[index] > z + i * (dz / RES) + 0.035
    return hit


def point_shadows(field, xy, z, delta):
    steps = np.maximum(1, np.max(np.abs(delta[:, :2]), axis=1) * RES)
    vx, vy, vz = (delta / steps[:, None]).T
    x, y = xy.T
    hit = np.zeros(len(z), bool)
    for i in range(2, int(steps.max(initial=0)) + 1):
        at = field_index(x + i * vx, y + i * vy)
        hit |= (steps - i > 4) & (field[at] > z + i * vz + 0.055)
    return hit


def master(array):
    h, w = array.shape[:2]
    return Image.fromarray(array).resize((w * 2, h * 2), Image.Resampling.NEAREST)


def still(scene, out, rgb, folder):
    suffix = f"_seed{SEED}" if scene.whole else ""
    albedo = scene.haze(out["albedo"][..., :3].copy(), 0)
    for name, frame in (("reassembly", albedo), ("relight", rgb)):
        frame[~coverage(out)] = [17, 26, 39]
        master(frame).save(folder / f"xian8_{name}{suffix}.png")


def comparison(relit):
    strips = []
    for source in (Image.open(OUT / "xian7_lit.png").convert("RGB"), relit):
        strips.append(
            np.hstack(
                [
                    np.asarray(
                        source.crop((x, y, x + w, y + h)).resize(
                            (w * HEIGHT // h, HEIGHT), Image.Resampling.NEAREST
                        )
                    )
                    for x, y, w, h in CROPS
                ]
            )
        )
    return Image.fromarray(np.vstack(strips))


def render(folder, preview):
    meta, atlas = load(folder)
    scene = Scene(meta, atlas)
    if not preview or "--sheet" in sys.argv:
        from sheet_v8 import draw_sheet

        image = draw_sheet(scene.meta, scene.atlas)
        image.save(folder / "xian8_atlas_sheet.png")
        print("Sheet", image.size, flush=True)
        del image
    if not preview or "--whole" in sys.argv:
        other = Scene(meta, atlas, whole=True)
        out, z, field = other.assemble(0)
        rgb = other.illuminate(0, out, z, field)
        still(other, out, rgb, folder)
        print(
            "Whole map",
            SEED,
            other.w,
            other.h,
            len(other.layout.lights),
            "lights",
            flush=True,
        )
        del other, out, z, field, rgb
    movie = None
    if not preview:
        movie = subprocess.Popen(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                "1600x900",
                "-r",
                "12",
                "-i",
                "-",
                "-an",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                "16",
                "-preset",
                "slow",
                "-movflags",
                "+faststart",
                str(folder / "xian8_relight_loop.mp4"),
            ],
            stdin=subprocess.PIPE,
        )
    try:
        for i in [0] if preview else range(N + 1):
            out, z, field = scene.assemble(i)
            rgb = scene.haze(scene.illuminate(i, out, z, field), i)
            if i == 0:
                first = rgb.copy()
                still(scene, out, rgb, folder)
                comparison(master(rgb)).save(folder / "xian8_relight_compare.png")
                print(
                    "World Z",
                    z.min(),
                    z.max(),
                    "shadowed",
                    scene.shade.sum(),
                    flush=True,
                )
            if i == N:
                assert np.array_equal(rgb, first)
                break
            if movie:
                movie.stdin.write(master(rgb).tobytes())
            if i in (6, 16, 26, 35):
                master(rgb).save(REVIEW / f"frame{i}.png")
            if i % 6 == 0:
                print("Frame", i, flush=True)
    finally:
        if movie:
            movie.stdin.close()
            assert movie.wait() == 0


if __name__ == "__main__":
    preview = "--preview" in sys.argv
    render(REVIEW if preview else OUT, preview)
