"""Validate raw foliage, animation, nearest-neighbor stills and both H.264 streams."""

import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from verify import OUT, check_level, verify_movie
from verify_v4 import pixels

CROPS = ((1080, 460, 260, 240), (740, 700, 200, 200))
HEIGHT = 480
WIDTH = sum(w * HEIGHT // h for _, _, w, h in CROPS)


def compare(stage):
    # Match the supplied comparison's 520 + 480 columns without resampling
    # the JPEG. Both rows come from lossless, full-resolution masters.
    args = ["magick"]
    for src in (OUT / "xian5_lit.png", stage / "xian6_lit.png"):
        args.append("(")
        for x, y, w, h in CROPS:
            args.extend(
                ["(", src, "-crop", f"{w}x{h}+{x}+{y}", "+repage", "-sample", f"x{HEIGHT}", ")"]
            )
        args.extend(["+append", ")"])
    subprocess.run(
        [*args, "-append", "-strip", "-depth", "8", stage / "xian6_compare.png"], check=True
    )


def check_media(stage):
    for name in ("base", "lit"):
        raw = pixels(stage / f"xian6_{name}.png", 1600, 900)
        for i in range(0, len(raw), 9600):
            row = raw[i : i + 4800]
            assert row == raw[i + 4800 : i + 9600]
            assert all(row[j::6] == row[j + 3 :: 6] for j in range(3))
    tags = pixels(stage / "xian6_mat_1x.png", 800, 450, "gray")
    old = pixels(OUT / "xian5_mat_1x.png", 800, 450, "gray")
    assert set(tags) == set(range(5))
    assert old == tags
    print("2x masters. All water, spray, fire and mist IDs unchanged.")
    assert WIDTH <= 1600
    sheet = pixels(stage / "xian6_compare.png", WIDTH, HEIGHT * 2)
    for row, src in enumerate((pixels(OUT / "xian5_lit.png", 1600, 900), raw)):
        left = 0
        for x, y, w, h in CROPS:
            size = w * HEIGHT // h
            indices = [3 * ((2 * i + 1) * w // (2 * size)) for i in range(size)]
            for j in range(HEIGHT):
                sy = y + (2 * j + 1) * h // (2 * HEIGHT)
                offset = (sy * 1600 + x) * 3
                start = ((row * HEIGHT + j) * WIDTH + left) * 3
                expected = b"".join(src[offset + i : offset + i + 3] for i in indices)
                assert sheet[start : start + size * 3] == expected, (row, x, j)
            left += size
    print("Both comparison rows match all four nearest-neighbor crops")
    for label in ("loop", "zoom"):
        verify_movie(stage / f"xian6_fx_{label}.mp4")


def encode(scene, mat, stage):
    import numpy as np

    from movies import encoder
    from render import fx, px, rp

    b = scene.b
    c = scene.clumps
    outline, crease = b.lines[:2]
    assert not mat[outline | crease].any()
    assert not mat[c.fill | c.edge].any()
    assert np.all(outline[c.edge])
    assert (c.ink != 0).any(axis=1).all()
    assert set(np.unique(mat)) == set(range(5))
    frozen = scene.static & ~scene.mist.mask
    seen = np.zeros_like(frozen)
    steps = []

    def check_colors(rgb, tones):
        assert np.array_equal(rgb[c.loc], c.ramps[c.index, tones])
        assert np.array_equal(rgb[c.edge], c.ink)
        assert not c.neighbors.isolated(tones).any()
        assert (tones >= 1).all() and (tones <= c.last[c.index]).all()

    check_colors(scene.base, scene.base_tones)
    with encoder(stage / "xian6_fx_loop.mp4") as full, encoder(stage / "xian6_fx_zoom.mp4") as zoom:
        for i in range(fx.N + 1):
            frame = scene.frame(i)
            check_colors(frame, scene.tones)
            assert np.array_equal(frame[outline], scene.base[outline]), i
            assert not px.blocks(outline).any() and not px.isolated(outline).any(), i
            assert not px.isolated(b.plate.owner < 0).any(), i
            if i == 0:
                first = previous = frame.copy()
            else:
                changed = (frame != first).any(axis=2)
                assert not (changed & (frozen | outline)).any(), i
                seen |= changed
                steps.append(np.bincount(mat[(frame != previous).any(axis=2)], minlength=5))
            if i == fx.N:
                assert np.array_equal(frame, first), "Raw RGB seam mismatch"
                break
            previous = frame
            detail = frame[50:275, 400:800]
            full.stdin.write(fx.upscale(frame, 2).tobytes())
            zoom.stdin.write(fx.upscale(detail, 4).tobytes())
    assert full.returncode == zoom.returncode == 0
    assert np.min(steps, axis=0).all()
    for owner, (loc, _) in b.lights.items():
        assert seen[(b.plate.owner == owner) & (mat == fx.FIRE)].any()
        assert seen[loc].any()
    assert (seen & c.fill & scene.receiver).any()
    assert not (seen & c.fill & ~scene.receiver).any()
    print("RGB frame 36 equals 0. Frozen", frozen.sum(), "changed", (seen & frozen).sum())
    print("Stable contours, no blocks, singletons or off-ramp foliage.")
    print("Flickering foliage pixels", (seen & c.fill).sum(), "min steps", np.min(steps, axis=0))
    rp.d.png(stage / "xian6_lit.png", fx.upscale(first, 2))
    rp.d.png(stage / "xian6_base.png", fx.upscale(scene.base, 2))
    rp.d.png(stage / "xian6_mat_1x.png", mat[..., None])


def publish(scene, mat):
    with TemporaryDirectory(prefix="xian6_") as folder:
        stage = Path(folder)
        encode(scene, mat, stage)
        compare(stage)
        check_media(stage)
        files = list(stage.glob("xian6_*"))
        assert len(files) == 6
        for path in files:
            shutil.copyfile(path, OUT / path.name)


if __name__ == "__main__":
    check_level()
    check_media(OUT)
