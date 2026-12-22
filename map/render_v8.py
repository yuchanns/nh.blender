"""Build each template at the origin in a clean Blender geometry batch."""

import os
import sys
from functools import partial
from math import pi
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
if os.environ.get("XIAN8_PACKAGES"):
    sys.path.append(os.environ["XIAN8_PACKAGES"])

import render
import scenery
from atlas_v8 import DOORS, JOINTS, OUT, REVIEW, SOIL, Library
from effects_v8 import animate, mist
from plants_v8 import export_plants
from render import rp
from render_v5 import KEY
from scenery import at, box, cyl, d, grid, kit, land
from surfaces_v8 import decorate, raster


class Geometry(kit.Hillside):
    def __init__(self, variant=0):
        # The inherited collector obtains mutable lists from d.batches.
        d.batches.clear()
        super().__init__()
        self.variant = variant
        self.crowns = []
        for i, rng in enumerate(
            (d.rng, scenery.rng, kit.rng, kit.old.rng, land.rng, rp.FOLIAGE)
        ):
            rng.seed(739 + 41 * i + variant * 311)

    def mesh(self, mat, *args, **kwargs):
        if self.kind in ("maple", "pine") and mat != "wood":
            return
        super().mesh(mat, *args, **kwargs)


def export(lib, uid, builder, *, variant=0, aligned=False, **props):
    geo = Geometry(variant)
    with patch.object(d, "mesh", geo.mesh):
        builder(geo)
    terrain = "terrain" in props
    samples = []
    for phase in range(4 if terrain or aligned else 1):
        p = raster(geo, phase)
        pixels = decorate(p, terrain or aligned)
        if geo.lights or uid == "fountain":
            poses = animate(p, pixels, uid, geo, props)
        else:
            poses = pixels[None]
        samples.append((p.anchor, poses))
    if not terrain:
        props["footprint"] = (
            (2 * np.max(abs(np.asarray(geo.vertices)[:, :2]), axis=0)).round(4).tolist()
        )
    lib.add(uid, samples, **props)


def floor(g, material):
    with g.assembly("floor"):
        box("rock", 0, 0, -0.41, 1, 1, 0.67)
        if material == "earth":
            with g.assembly("earth"):
                box("paver", 0, 0, -0.04, 1, 1, 0.08)
        elif material == "timber":
            for i, mat in enumerate(("honey", "sand", "ochre")):
                box(mat, 0, (i - 1) / 3, -0.04, 1, 1 / 3, 0.08)
        else:
            box(("slate2", "blue")[g.variant], 0, 0, -0.04, 1, 1, 0.08)


def corridor(g):
    # The path continues to all four edges. Pavers stay inside the cell.
    with g.assembly("floor"):
        box("rock", 0, 0, -0.435, 1, 1, 0.62)
        box("slate", 0, 0, -0.104, 1, 1, 0.049)
        with g.assembly("trail"):
            box("paver", 0, 0, -0.04, 1, 1, 0.08)
        with at(0, 0, 0, pi / 2 * (g.variant % 2) + scenery.rng.uniform(-0.09, 0.09)):
            for sign in (-1, 1):
                a = scenery.rng.uniform(-0.055, 0.055)
                w = scenery.rng.uniform(0.22, 0.315)
                with at(a, sign * 0.182, 0, 0.047 * sign):
                    d.prism(
                        scenery.rng.choice(("slate2", "edge", "paver", "lime")),
                        [
                            (-w + 0.058, -0.151),
                            (w - 0.048, -0.151),
                            (w, -0.052),
                            (w - 0.016, 0.119),
                            (w - 0.091, 0.15),
                            (-w + 0.023, 0.154),
                            (-w, 0.047),
                        ],
                        0,
                        0.018,
                    )


def stone(g):
    with g.assembly("cliffs"):
        box("silhouette", 0, 0, SOIL - 0.14, 1, 1, 0.28)
        if g.variant:
            for x, y, w, h in [
                [],
                [(-0.19, -0.09, 0.185, 0.23), (0.12, -0.18, 0.14, 0.138)],
                [(0.008, 0.06, 0.337, 0.313), (-0.224, -0.258, 0.124, 0.18)],
                [(-0.024, -0.03, 0.355, 0.56), (0.247, 0.19, 0.16, 0.284)],
            ][g.variant]:
                land.crag(x, y, SOIL - 0.06, w, w * 0.87, h)


def joint(g, orientation):
    # Every arm has the same four courses at its socket, including T and X.
    with g.assembly("wall"):
        box("rock", 0, 0, -0.41, 1, 1, 0.67)
        box("mortar", 0, 0, -0.04, 1, 1, 0.08)
        for mat, z, width, h in [
            ("slate", 0.018, 0.738, 0.088),
            ("rock", 0.093, 0.387, 0.127),
            ("slate2", 0.197, 0.153, 0.207),
            ("mortar", 0.31, 0.115, 0.077),
        ]:
            for axis, sides in enumerate(("EW", "NS")):
                lo = -0.5 if sides[1 - axis] in orientation else -width / 2
                hi = 0.5 if sides[axis] in orientation else width / 2
                if not set(sides).intersection(orientation):
                    continue
                with at(0, 0, 0, -axis * pi / 2):
                    box(mat, (lo + hi) / 2, 0, z, hi - lo, width, h)
        box("slate", 0, 0, 0.245, 0.165, 0.165, 0.34)
        box("edge", 0, 0, 0.419, 0.199, 0.199, 0.058)


def facade(g, axis, timber):
    # One straight bay. No curl between adjacent bays and no global run length.
    with grid(0, 0, angle=pi / 2 if axis == "NS" else 0):
        if timber:
            with at(-0.5, 0, 0, scale=0.85):
                kit.wall(g, 1 / 0.85, [0, 1 / 0.85], [(0.5 / 0.85, 0.77)])
                with g.assembly("wall"):
                    box("wood", 0.5 / 0.85, -0.10, 0.33, 1 / 0.85, 0.27, 0.49)
            kit.tiles(g, 1, 1.576, 0.437, 0.24, 1 / 6, 0)
        else:
            with g.assembly("wall"):
                box("ivory", 0, 0, 0.51, 1, 0.242, 0.973)
                box("slate", 0, 0, 0.158, 1, 0.299, 0.31)
                box("mortar", 0, 0, 0.292, 1, 0.322, 0.067)
                for x in (-0.5, 0.5):
                    box("nut", x, 0, 0.542, 0.09, 0.266, 0.911)
                box("wood", 0, 0, 1.007, 1, 0.312, 0.116)
            kit.tiles(g, 1, 1.092, 0.277, 0.136, 1 / 7, 0)


def corner(g, timber):
    # Closed return on the rear L joint. The two bays meet at the post.
    with g.assembly("wall"):
        for axis in (0, 1):
            with at(0, 0, 0, -axis * pi / 2):
                if timber:
                    with at(0, 0, 0, scale=0.85):
                        kit.wall(g, 0.5 / 0.85, [0, 0.5 / 0.85], [])
                else:
                    box("ivory", 0.25, 0, 0.51, 0.5, 0.242, 0.973)
                    box("slate", 0.25, 0, 0.158, 0.5, 0.299, 0.31)
                    box("mortar", 0.25, 0, 0.292, 0.5, 0.322, 0.067)
                    box("wood", 0.25, 0, 1.007, 0.5, 0.312, 0.116)
                with at(0.25, 0, 0):
                    if timber:
                        kit.tiles(g, 0.5, 1.576, 0.437, 0.24, 1 / 6, 0)
                    else:
                        kit.tiles(g, 0.5, 1.092, 0.277, 0.136, 1 / 7, 0)
        h = 1.816 if timber else 1.228
        box("wood", 0, 0, h / 2, 0.29, 0.29, h)
        cyl("deep", 0, 0, h + 0.034, 0.147, 0.109, 8)
        d.blob("mortar", 0, 0, h + 0.127, 0.092, level=2)


def rail(g, axis):
    with (
        grid(
            -0.5 if axis == "EW" else 0,
            0.5 if axis == "NS" else 0,
            angle=pi / 2 if axis == "NS" else 0,
        ),
        g.assembly("wall"),
    ):
        box("wood", 0.5, 0, 0.238, 1, 0.19, 0.227)
        box("oak", 0.5, 0, 0.361, 1, 0.135, 0.056)
        box("wood", 0.5, 0, 0.26, 0.19, 0.19, 0.36)
        box("oak", 0.5, 0, 0.427, 0.215, 0.215, 0.058)


def gate(g, kind, axis):
    # Set the top of v7's sill slab flush with the common ground plane.
    with at(0, 0, -0.002):
        scenery.gate(g, 0, 0, {"terrain": kind, "orientation": axis})


def descent(g):
    # A closed rim hides the edge of the stairwell even against a low stone bank.
    with g.assembly("stairs_down"):
        box("rock", 0, 0, -0.574, 1, 1, 0.32)
        for side in (-1, 1):
            box("slate", 0, side * 0.445, -0.218, 1, 0.11, 0.436)
            box("slate", side * 0.48, 0, -0.218, 0.04, 1, 0.436)
    scenery.stairs(g, False)


def spring(g, lotus):
    def collect(*args, **kwargs):
        if (g.kind == "lotus") == lotus:
            g.mesh(*args, **kwargs)

    with patch.object(d, "mesh", collect):
        scenery.spring(g)


def candle(g):
    with g.assembly("candles"):
        cyl("iron", 0, 0, 0.019, 0.145, 0.055)
        cyl("red", 0, 0, 0.126, 0.064, 0.188)
    kit.wick(g, 0, 0, 0.218, 0.249, 0.743, 0.86)


def cabinet(g):
    with grid(-2.212 * 0.836, -0.229 * 0.836, scale=0.836):
        kit.apothecary(g)


def lamp(g, axis):
    with grid(0, 0, scale=0.817 if axis == "NS" else 1):
        kit.lantern(g, 0, 0, pi / 2 if axis == "NS" else 0)


def accents(g, name):
    with g.assembly("garden"):
        if name == "garden_rock":
            land.crag(0, 0, -0.13, 0.429, 0.392, 0.632)
            rp.moss(0, 0, 0.49, 0.24, 0.21, 0.092)
        elif name == "gravel":
            for x, y, r in ((0, 0, 0.083), (0.12, 0.07, 0.045), (-0.07, 0.096, 0.054)):
                d.blob("rock", x, y, 0.012, r, r * 0.93, r * 0.77, level=1)
        else:
            for j, (x, y) in enumerate(
                ((0, 0), (0.085, 0.073), (-0.131, 0.043), (0.018, -0.078))
            ):
                with at(x, y, 0.009, j * 1.87):
                    d.blob("wine" if j % 2 else "red", 0, 0, 0, 0.056, 0.031, 0.011)


def main():
    scenery.camera(0, 0, render.VIEW[2])
    lib = Library()
    for material, n in (("stone", 2), ("earth", 1), ("timber", 1)):
        for v in range(n):
            export(
                lib,
                f"floor_{material}" + (f"_{v}" if n > 1 else ""),
                partial(floor, material=material),
                terrain="room_lit",
                room_material=material,
                variant=v,
            )
    for v in range(4):
        export(lib, f"stone_{v}", stone, terrain="stone", variant=v)
        export(lib, f"corridor_{v}", corridor, terrain="corridor", variant=v)
    for orient, name in JOINTS.items():
        export(
            lib,
            name,
            partial(joint, orientation=orient),
            terrain="wall",
            orientation=orient,
            joint=name,
        )
    for axis in ("NS", "EW"):
        for kind in DOORS:
            export(
                lib,
                f"{kind}_{axis.lower()}",
                partial(gate, kind=kind, axis=axis),
                terrain=kind,
                orientation=axis,
            )
        for style in ("timber", "plaster"):
            export(
                lib,
                f"facade_{style}_{axis.lower()}",
                partial(facade, axis=axis, timber=style == "timber"),
                aligned=True,
                mount=axis,
            )
        export(
            lib,
            f"rail_{axis.lower()}",
            partial(rail, axis=axis),
            aligned=True,
            mount=axis,
        )
        export(
            lib,
            f"paper_lamp_{axis.lower()}",
            partial(lamp, axis=axis),
            prop="paper_lamp",
            mount=axis,
        )
    export(lib, "corner_timber", lambda g: corner(g, True), aligned=True, mount="ES")
    export(lib, "corner_plaster", lambda g: corner(g, False), aligned=True, mount="ES")
    export(lib, "stairs_down", descent, terrain="stairs_down")
    export(
        lib,
        "stairs_up",
        lambda g: scenery.stairs(g, True),
        terrain="stairs_up",
        prop="steps",
        underlay="room_lit",
    )
    export(lib, "lotus", lambda g: spring(g, True), aligned=True)
    export(
        lib,
        "fountain",
        lambda g: spring(g, False),
        attachment="lotus",
        terrain="fountain",
        prop="basin",
        underlay="room_lit",
    )
    export(lib, "crate", lambda g: scenery.prop(g, 0))
    export(lib, "basket", lambda g: scenery.prop(g, 2))
    export(lib, "flagstone", scenery.cracked)
    export(lib, "apothecary", cabinet)
    export(lib, "candle", candle)
    export(lib, "stone_lamp", lambda g: land.lantern(g, 0, 0, 0, 0.78))
    for mat, size in (("jade", 1.21), ("clay", 2.22), ("ivory", 1.0), ("lime", 1.26)):
        export(lib, "jar_" + mat, partial(kit.jar, x=0, y=0, z=0, mat=mat, scale=size))
    for name in ("garden_rock", "gravel", "litter"):
        export(lib, name, partial(accents, name=name))
    print("Architecture", len(lib.modules), flush=True)
    export_plants(lib, Geometry)
    mist(lib)
    lib.save(REVIEW if "--preview" in sys.argv else OUT, (KEY * [1, -1, 1]).tolist())


if __name__ == "__main__":
    main()
