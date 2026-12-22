"""Encode only the 36 unique frames. Frame 36 is a verification sample."""

import subprocess
from pathlib import Path

import numpy as np
import render_fx as fx
import render_pixel as rp

from verify import verify_movie

STAGE = Path(__file__).resolve().parent / "build" / "output"
STAGE.mkdir(exist_ok=True)


def encoder(path):
    return subprocess.Popen(
        [
            fx.FFMPEG,
            "-hide_banner",
            "-loglevel",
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
            str(path),
        ],
        stdin=subprocess.PIPE,
    )


def clips(scene, mist, mat):
    b = scene.b
    frozen = scene.static & ~mist.mask
    outline = b.lines[0]
    base = b.base.copy()
    mist.draw(base, 0)
    assert not np.any(mat[outline | b.lines[1]])
    assert set(np.unique(mat)) == {0, 1, 2, 3, 4}
    changed = np.zeros_like(frozen)
    differences = []
    steps = []
    previous = None
    paths = [STAGE / f"xian3_fx_{label}.mp4" for label in ("loop", "zoom")]
    with encoder(paths[0]) as full, encoder(paths[1]) as zoom:
        for i in range(fx.N + 1):
            frame = scene.frame(i)
            mist.draw(frame, i / fx.N)
            assert np.array_equal(frame[outline], base[outline])
            if previous is None:
                first = frame.copy()
            else:
                change = (frame != first).any(axis=-1)
                assert not np.any(change & frozen)
                assert not np.any(change & outline)
                changed |= change
                delta = abs(frame.astype(np.int16) - previous)
                steps.append(np.bincount(mat[delta.any(axis=2)], minlength=5))
                differences.append([delta[mat == k].mean() for k in range(5)])
            if i == fx.N:
                assert np.array_equal(first, frame), "Loop mismatch"
                break
            previous = frame
            close = np.hstack((frame[60:285, 32:232], frame[140:365, 498:698]))
            full.stdin.write(fx.upscale(frame, 2).tobytes())
            zoom.stdin.write(fx.upscale(close, 4).tobytes())
    assert not full.returncode and not zoom.returncode
    assert np.min(steps, axis=0).all()
    for owner, (loc, _) in b.lights.items():
        assert changed[(b.plate.owner == owner) & (mat == fx.FIRE)].any()
        assert changed[loc].any()
    print(
        "Frame 36 equals 0. Static",
        frozen.sum(),
        "changed",
        (changed & frozen).sum(),
        "changed ink",
        (changed & outline).sum(),
        flush=True,
    )
    print("Changed by tag", np.bincount(mat[changed]), "minimum step", np.min(steps, axis=0))
    print(
        "Mean RGB step",
        np.round(np.mean(differences, axis=0), 3),
        "wrap",
        np.round(differences[-1], 3),
    )
    for path in paths:
        verify_movie(path)
    rp.d.png(STAGE / "xian3_lit.png", fx.upscale(first, 2))
    rp.d.png(STAGE / "xian3_base.png", fx.upscale(base, 2))
    rp.d.png(STAGE / "xian3_mat_1x.png", mat[..., None])
    (STAGE / "xian3_chunk.txt").write_bytes((STAGE.parent / "chunk.txt").read_bytes())
