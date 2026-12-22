"""Validate raw foliage, animation, nearest-neighbor stills and both H.264 streams."""

import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from verify import OUT, check_level, verify_movie
from verify_v4 import pixels
from verify_v6 import CROPS, HEIGHT, WIDTH


def compare(stage):
    # Read both rows directly from the lossless full-size masters.
    args = ["magick"]
    for src in (OUT / "xian6_lit.png", stage / "xian7_lit.png"):
        args.append("(")
        for x, y, w, h in CROPS:
            args.extend(
                ["(", src, "-crop", f"{w}x{h}+{x}+{y}", "+repage", "-sample", f"x{HEIGHT}", ")"]
            )
        args.extend(["+append", ")"])
    subprocess.run(
        [*args, "-append", "-strip", "-depth", "8", stage / "xian7_compare.png"], check=True
    )


def check_media(stage):
    for name in ("base", "lit"):
        raw = pixels(stage / f"xian7_{name}.png", 1600, 900)
        for i in range(0, len(raw), 9600):
            row = raw[i : i + 4800]
            assert row == raw[i + 4800 : i + 9600]
            assert all(row[j::6] == row[j + 3 :: 6] for j in range(3))
    tags = pixels(stage / "xian7_mat_1x.png", 800, 450, "gray")
    old = pixels(OUT / "xian6_mat_1x.png", 800, 450, "gray")
    assert set(tags) == set(range(6))
    assert old == tags.replace(b"\x05", b"\x00")
    print("2x masters. Sway pixels", tags.count(bytes([5])), "All original FX IDs unchanged.")
    assert WIDTH <= 1600
    sheet = pixels(stage / "xian7_compare.png", WIDTH, HEIGHT * 2)
    for row, src in enumerate((pixels(OUT / "xian6_lit.png", 1600, 900), raw)):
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
        verify_movie(stage / f"xian7_fx_{label}.mp4")


def encode(scene, stage):
    import numpy as np

    from movies import encoder
    from render import fx, px, rp
    from vegetation_v7 import border, orphan, pinholes

    p = scene.b.plate
    plants = p.plants
    wind = p.wind
    lamp = p.lighting
    still = (scene.tags == 0) & ~scene.receiver
    shaded = np.zeros_like(still)
    covered = np.zeros_like(still)
    seen = np.zeros_like(still)
    slow = wind.slow[plants.ids]
    roots = wind.weight == 0
    assert slow.any() and roots.any()
    motion = []
    steps = []
    bands = []
    assert scene.tags.dtype == np.uint8 and set(np.unique(scene.tags)) == set(range(5))

    with (
        encoder(stage / "xian7_fx_loop.mp4") as full,
        encoder(stage / "xian7_fx_zoom.mp4") as zoom,
    ):
        for i in range(fx.N + 1):
            rgb = scene.frame(i)
            s = scene.layer
            assert rgb.shape == (450, 800, 3) and rgb.dtype == np.uint8
            assert not px.blocks(s.ink).any() and not px.isolated(s.ink).any(), i
            assert not px.isolated(s.edge).any() and not px.isolated(s.body).any(), i
            assert np.array_equal(s.outer, border(s.body)) and s.ink[s.outer].all(), i
            assert not orphan(s.ids, s.fill).any() and not px.isolated(~s.body)[plants.safe].any()
            assert not pinholes(s.body, s.outer, plants.safe).any(), i
            assert not (s.edge & s.fill).any()
            assert not scene.tags[s.edge | s.fill].any()
            assert not scene.offset[roots].any()
            assert abs(scene.offset).max() <= 2 and abs(scene.offset[slow]).max() <= 1
            assert not px.isolated(scene.shadow).any()
            assert not (scene.shadow & ~p.shadows.open).any()
            assert len(s.overlap[0]) and (s.lip[s.overlap] == -1).all()
            fork = np.s_[355:366, 398:417]
            visible = s.ids[fork][s.fill[fork]]
            assert not np.isin(plants.species[visible], ["fern", "grass", "herb"]).any(), i
            canopy = s.fill | s.edge
            covered |= canopy
            motion.append(scene.offset.copy())
            bands.append(lamp.bands(fx.flicker(i / fx.N)))
            if i == 0:
                first = previous = rgb.copy()
                initial_plant = canopy
                initial_shadow = scene.shadow
                assert np.array_equal(scene.mat == 5, scene.sway)
                print("Material counts", np.bincount(scene.mat.ravel()), flush=True)
            else:
                changed = (rgb != first).any(axis=2)
                shadow_delta = scene.shadow ^ initial_shadow
                static = still & ~(initial_plant | canopy | shadow_delta)
                assert not (changed & static).any(), (i, (changed & static).sum())
                shaded |= shadow_delta
                seen |= changed
                steps.append(np.bincount(scene.mat[(rgb != previous).any(axis=2)], minlength=6))
            if i == fx.N:
                assert np.array_equal(first, rgb), "Raw RGB loop mismatch"
                assert np.array_equal(motion[0], motion[i])
                assert np.array_equal(initial_shadow, scene.shadow)
                assert np.array_equal(initial_plant, canopy)
                break
            previous = rgb
            full.stdin.write(fx.upscale(rgb, 2).tobytes())
            zoom.stdin.write(fx.upscale(rgb[270:450, 234:554], 5).tobytes())

    assert full.returncode == zoom.returncode == 0
    frames = np.array(motion)
    assert np.abs(np.diff(frames, axis=0)).max() <= 1
    assert np.ptp(frames[:, slow], axis=0).max() == 2
    assert np.ptp(frames[:, ~slow], axis=0).max() == 4
    peak = np.ptp(frames, axis=0)
    groups = plants.species[plants.ids]
    for kind in ("bamboo", "grass", "fern", "pink", "maple", "pine", "ginkgo", "box", "jade"):
        assert peak[groups == kind].any(), kind
    for owner, (loc, _) in scene.b.lights.items():
        assert seen[(p.owner == owner) & (scene.mat == fx.FIRE)].any() and seen[loc].any()
    assert np.min(steps, axis=0).all()
    assert np.ptp(bands, axis=0)[lamp.reacts].any()
    frozen = still & ~covered & ~shaded
    assert not seen[frozen].any()
    assert seen[shaded & still & ~covered].any()
    print("Raw frame 36 = 0. Frozen", frozen.sum(), "changed", seen[frozen].sum())
    print("No ink blocks, broken outer rings, pinholes or isolated leaf/ink pixels")
    print("Peak step 1 px. Moving shadows", shaded.sum(), "min steps", np.min(steps, axis=0))
    rp.d.png(stage / "xian7_lit.png", fx.upscale(first, 2))
    rp.d.png(stage / "xian7_base.png", fx.upscale(scene.base, 2))
    rp.d.png(stage / "xian7_mat_1x.png", scene.mat[..., None])


def publish(scene):
    with TemporaryDirectory(prefix="xian7_") as folder:
        stage = Path(folder)
        encode(scene, stage)
        compare(stage)
        check_media(stage)
        files = list(stage.glob("xian7_*"))
        assert len(files) == 6
        for path in files:
            shutil.copyfile(path, OUT / path.name)


if __name__ == "__main__":
    check_level()
    check_media(OUT)
