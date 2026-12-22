"""Keep the map, camera, shading, animation and non-botanical RNG streams intact."""

import json
import shutil
import sys
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from mathutils import Vector

ROOT = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))

import render
import scenery
import verify
from render import OUT, anim, px, rp
from vegetation_v4 import albedo, paint

REVIEW = Path("/private/tmp/xian4_review")


def cells():
    data = json.loads((ROOT / "level1.json").read_text())
    assert data["seed"] == 2452
    return {
        (c["x"] - render.X0, c["y"] - render.Y0): c
        for c in data["cells"]
        if render.X0 <= c["x"] < render.X0 + render.W and render.Y0 <= c["y"] < render.Y0 + render.H
    }


class Grove(scenery.Mountain):
    def terraces(self):
        # A continuous soil layer below the walkable surface exposes the taller
        # granite outcrops. Never span a doorway or the stairwell.
        rng = Random(729)

        def height(x, y):
            return (
                -0.39
                + 0.09 * np.sin(2.35 * x + y)
                + 0.115 * np.cos(1.75 * y - x)
                - 0.27 * np.clip(y - 11.8, 0, 1)
            )

        with self.assembly("cliffs"):
            for y in range(-6, 21):
                for x in range(-6, 25):
                    cell = self.cells.get((x, y), {})
                    if cell.get("terrain", "stone") != "stone" or "object_glyph" in cell:
                        continue
                    corners = [
                        (u, -v, height(u, v))
                        for u, v in [
                            (x - 0.5, y - 0.5),
                            (x - 0.5, y + 0.5),
                            (x + 0.5, y + 0.5),
                            (x + 0.5, y - 0.5),
                        ]
                    ]
                    rp.d.mesh("silhouette", corners, [(0, 1, 2), (0, 2, 3)])
                    if rng.random() < 0.38:
                        for j in range(rng.randrange(2, 6)):
                            radius = rng.uniform(0.11, 0.33)
                            a, b = x + rng.uniform(-0.28, 0.28), y + rng.uniform(-0.28, 0.28)
                            rp.d.blob(
                                "rock",
                                a,
                                -b,
                                height(a, b) - 0.014,
                                radius,
                                radius * 0.83,
                                radius * rng.uniform(0.61, 1.23),
                                level=1,
                            )

    def ginkgo(self):
        with self.assembly("ginkgo"), rp.d.grid(-2.28, 6.91, -0.41, np.pi / 4, 0.9):
            rp.d.pipe(
                "wood",
                [(0, 0, 0), (-0.07, 0, 0.54), (0.02, 0, 1.19), (-0.11, 0, 1.89)],
                [0.115, 0.099, 0.069, 0.027],
            )
            for dx, z, radius in [
                (-0.43, 1.03, 0.33),
                (0.41, 1.2, 0.34),
                (-0.28, 1.56, 0.32),
                (0.23, 1.69, 0.29),
                (-0.08, 1.97, 0.3),
                (0.04, 1.29, 0.25),
            ]:
                pos = (dx, -0.15 if abs(dx) < 0.07 else 0.02, z)
                rp.d.pipe(
                    "wood", [(0, 0, z - 0.59), (dx * 0.73, 0, z - 0.27), pos], [0.055, 0.045, 0.017]
                )
                self.crowns.append(("ginkgo", tuple(rp.d.frame @ Vector(pos)), radius * 0.98))

    def build(self, view):
        self.crowns = []
        original = scenery.land.foliage

        def crown(x, y, z, w, b, h, *args):
            if self.kind in ("pine", "maple"):
                frame = rp.d.frame
                pos = tuple(frame @ Vector((x, y, z)))
                self.crowns.append((self.kind, pos, w * frame.to_scale().x))
            original(x, y, z, w, b, h, *args)

        woodland = scenery.woodland

        def forest(g, tiles):
            woodland(g, tiles)
            self.terraces()
            self.ginkgo()

        with (
            patch.object(scenery.land, "foliage", crown),
            patch.object(scenery, "woodland", forest),
        ):
            super().build(view)

    def mesh(self, mat, *args, **kwargs):
        # Consume every original builder's random draws, even for superseded leaves.
        if self.kind in ("bamboo", "canopy") or (self.kind == "garden" and mat != "rock"):
            return
        start = len(self.faces)
        super().mesh(mat, *args, **kwargs)
        if self.kind in ("pine", "maple") and mat != "wood":
            # The low-frequency crown volumes still cast shadows on the scene.
            del self.faces[start:]
            del self.parts[start:]


def publish(scene, mist, mat):
    import movies

    # Run the original frame checks, encoders and zoom cut in isolation. Only
    # publish the five media files once the raw loop and both streams pass.
    with TemporaryDirectory(prefix="xian4_") as tmp:
        stage = Path(tmp) / "output"
        stage.mkdir()
        shutil.copyfile(OUT / "xian3_chunk.txt", stage.parent / "chunk.txt")
        with patch.object(movies, "STAGE", stage):
            movies.clips(scene, mist, mat)
        for suffix in ("lit.png", "base.png", "mat_1x.png", "fx_loop.mp4", "fx_zoom.mp4"):
            shutil.copyfile(stage / f"xian3_{suffix}", OUT / f"xian4_{suffix}")


def main():
    verify.check_level()
    grove = Grove(cells())
    with (
        patch.object(render, "crop", return_value=grove.cells),
        patch.object(render, "Mountain", return_value=grove),
        patch.object(px, "albedo", albedo),
        patch.object(px, "ink", lambda base, lines: base),
    ):
        baked = render.bake()

    paint(baked, grove.crowns)
    outline, crease = baked.lines[:2]
    assert not px.blocks(outline).any() and not px.isolated(outline).any()
    scene = anim.Animation(baked)
    mist = render.Mist(baked)
    mat = baked.mat.copy()
    mat[mist.mask] = 4
    assert not mat[outline | crease].any()
    print(
        "Final ink, 2x2, isolated",
        outline.sum(),
        px.blocks(outline).sum(),
        px.isolated(outline).sum(),
    )
    print("Tag counts", np.bincount(mat.ravel()), flush=True)
    if "--preview" in sys.argv:
        frame = scene.frame(0)
        mist.draw(frame, 0)
        rp.d.png(REVIEW / "xian4_preview.png", frame)
    else:
        publish(scene, mist, mat)


if __name__ == "__main__":
    main()
