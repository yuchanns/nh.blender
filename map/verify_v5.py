"""Encode and verify v5 without overwriting any earlier generation."""

import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from verify import OUT, check_level, verify_movie
from verify_v4 import pixels

# Coordinates are in the native 800 x 450 grid.
LEFT, TOP = 400, 50
CROP = (800, 0, 800, 600)


def compare(stage):
    x, y, w, h = CROP
    args = ["magick"]
    for image in (OUT / "xian4_lit.png", stage / "xian5_lit.png"):
        args.extend(["(", image, "-crop", f"{w}x{h}+{x}+{y}", "+repage", ")"])
    subprocess.run(
        [*args, "+append", "-strip", "-depth", "8", stage / "xian5_compare.png"], check=True
    )


def check_media(stage):
    for name in ("base", "lit"):
        raw = pixels(stage / f"xian5_{name}.png", 1600, 900)
        assert len(raw) == 1600 * 900 * 3
        for i in range(0, len(raw), 9600):
            row = raw[i : i + 4800]
            assert row == raw[i + 4800 : i + 9600]
            assert all(row[j::6] == row[j + 3 :: 6] for j in range(3))
    tags = pixels(stage / "xian5_mat_1x.png", 800, 450, "gray")
    assert set(tags) == set(range(5))
    assert tags == pixels(OUT / "xian4_mat_1x.png", 800, 450, "gray")
    old = pixels(OUT / "xian4_lit.png", 1600, 900)
    x, y, w, h = CROP
    assert 2 * w <= 1600
    sheet = pixels(stage / "xian5_compare.png", 2 * w, h)
    for row in range(h):
        i = ((y + row) * 1600 + x) * 3
        j = row * w * 6
        assert sheet[j : j + 6 * w] == old[i : i + 3 * w] + raw[i : i + 3 * w]
    print("Both 2x stills, identical v4 FX tags, exact paired crops", flush=True)
    for label in ("loop", "zoom"):
        verify_movie(stage / f"xian5_fx_{label}.mp4")


def encode(scene, mist, mat, stage):
    import numpy as np

    from movies import encoder
    from render import fx, px, rp

    b = scene.b
    p = b.plate
    outline, crease = b.lines[:2]
    frozen = scene.static & ~mist.mask
    base = b.base.copy()
    mist.draw(base, 0)
    assert not mat[outline | crease].any()
    assert set(np.unique(mat)) == set(range(5))
    seen = np.zeros_like(frozen)
    plants = p.owner < 0
    leaf_light = p.plant & scene.receiver & ~mist.mask
    assert leaf_light.any()
    steps = []
    with (
        encoder(stage / "xian5_fx_loop.mp4") as full,
        encoder(stage / "xian5_fx_zoom.mp4") as zoom,
    ):
        for i in range(fx.N + 1):
            frame = scene.frame(i)
            mist.draw(frame, i / fx.N)
            assert np.array_equal(frame[outline], base[outline]), i
            assert not px.blocks(outline).any() and not px.isolated(outline).any(), i
            assert not px.isolated(plants).any(), i
            if i == 0:
                first = previous = frame.copy()
            else:
                changed = (frame != first).any(axis=2)
                assert not np.any(changed & (frozen | outline)), i
                seen |= changed
                delta = (frame != previous).any(axis=2)
                steps.append(np.bincount(mat[delta], minlength=5))
            if i == fx.N:
                assert np.array_equal(frame, first), "Raw RGB seam mismatch"
                break
            previous = frame
            detail = frame[TOP : TOP + 225, LEFT : LEFT + 400]
            full.stdin.write(fx.upscale(frame, 2).tobytes())
            zoom.stdin.write(fx.upscale(detail, 4).tobytes())
    assert full.returncode == zoom.returncode == 0
    assert np.min(steps, axis=0).all()
    for owner, (loc, _) in b.lights.items():
        assert seen[(p.owner == owner) & (mat == fx.FIRE)].any()
        assert seen[loc].any()
    assert (seen & leaf_light & p.lamp_leaves).any()
    assert not (seen & p.plant & ~leaf_light & ~mist.mask).any()
    print("Frame 36 equals 0. Static, ink and plant coverage stable. No blocks or orphans.")
    print(
        "Flickering foliage pixels", (seen & leaf_light).sum(), "min steps", np.min(steps, axis=0)
    )
    rp.d.png(stage / "xian5_lit.png", fx.upscale(first, 2))
    rp.d.png(stage / "xian5_base.png", fx.upscale(base, 2))
    rp.d.png(stage / "xian5_mat_1x.png", mat[..., None])


def publish(scene, mist, mat):
    with TemporaryDirectory(prefix="xian5_") as folder:
        stage = Path(folder)
        encode(scene, mist, mat, stage)
        compare(stage)
        check_media(stage)
        files = list(stage.glob("xian5_*"))
        assert len(files) == 6
        for path in files:
            shutil.copyfile(path, OUT / path.name)


if __name__ == "__main__":
    check_level()
    check_media(OUT)
