"""Light an uncovered plate and native plant layers, then compose them in depth."""

import sys
from copy import copy
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))

import render
import verify
from render import anim, color, fx, mix, px, rp
from render_v4 import cells
from render_v5 import KEY, contact, lamp, sky_cover
from render_v6 import Clumps, Neighbors, fog_layer
from vegetation_v5 import Grove, albedo
from vegetation_v7 import PALETTES, Plants
from wind_v7 import Shadows, Wind

REVIEW = Path("/private/tmp/xian7_review")


class Lighting:
    """Keep the v6 ramp and response attached to each original spray."""

    def __init__(self, plants, geo):
        p, base, active, self.at = plants.samples()
        self.names = plants.species[active]
        self.blades = plants.groups[active] == "bamboo"
        p.ao = p.occlusion() * contact(p)
        nl = rp.dot(p.n, KEY)
        sun = p.visibility(KEY, 5.82, p.live)
        bare = copy(p)
        bare.tree = geo.shadow
        self.index = plants.ids
        Clumps.daylight(self, p, nl, sun, sky_cover(p, bare))
        for pos in geo.springs:
            flux = lamp(p, base, pos, 0.661, 0.39, (0.106, 0.847, 1))
            self.light += flux[self.at][:, 1] / 150
        self.lamps = []
        for center, radius, strength in geo.lights.values():
            flux = lamp(p, base, center, radius, strength, (1, 0.506, 0.152))[self.at][:, 0]
            self.lamps.append(np.where(flux > 1, flux / 54, 0))
        self.active = active
        self.blade_tips = np.isin(plants.species, ["grass", "fern", "herb"]) & (
            plants.centers[:, 1] >= 315
        )
        self.labels, self.species = plants.labels, plants.species_index
        self.palettes = np.array(
            [
                PALETTES[name][[0, 1, 2, 3, -1]]
                if name in PALETTES
                else np.zeros((5, 3), np.uint8)
                for name in self.labels
            ]
        )
        self.last = np.array([len(PALETTES.get(k, ())) - 1 for k in plants.species])
        self.reacts = np.zeros(len(self.last), bool)
        self.reacts[active] = np.any(np.asarray(self.lamps) > 0, axis=0)

    def bands(self, power):
        main = np.full(len(self.last), 2, np.int8)
        if power is not None:
            exposure = self.light + power[: len(self.lamps)] @ self.lamps
            main[self.active] = np.digitize(exposure, [0.38, 0.78]) + 1
        return np.minimum(main, self.last - 1)

    def paint(self, frame, s, power=None):
        ids = s.ids[s.fill]
        lip = s.lip[s.fill]
        tone = np.minimum(self.bands(power)[ids] + lip, self.last[ids])
        tone[lip < 0] = 1
        tips = self.blade_tips[ids] & (lip > 0)
        tone[tips] = np.minimum(tone[tips] + 1, self.last[ids][tips])
        connected = Neighbors(s.fill, ids)
        connected.clean(tone)
        assert not connected.isolated(tone).any()
        assert (tone >= 1).all() and (tone <= self.last[ids]).all()
        frame[s.fill] = self.palettes[self.species[ids], tone]
        strokes = Neighbors(s.edge)
        ink = strokes.clean(self.species[s.edge_ids])
        assert not strokes.isolated(ink).any()
        frame[s.edge] = self.palettes[ink, 0]
        assert (frame[s.edge] != 0).any(axis=1).all()


def ground(p, base):
    # The original stone facets remain. Suppress high-frequency moss and
    # gravel values on the near bank only, using broad patches of turf.
    near = p.is_kind("cliffs garden") & (p.rows >= 315)
    soil = near & p.is_mat("silhouette")
    rock = near & p.is_mat("rock deep")
    x, y = p.pos[..., 0], p.pos[..., 1]
    field = fx.noise(x * 1.16 + y * 0.24, y * 1.32, 31)
    turf = (soil | (rock & (p.n[..., 2] > 0.82))) & (field > 0.41)
    earth = soil & ~turf
    stone = rock & ~turf
    base[earth] = color("ad7952")
    base[turf] = color("728638")
    slope = rp.dot(p.n[stone], KEY)
    base[stone] = np.array([color(c) for c in ("384059", "67717c", "a7a59a")])[
        np.digitize(slope, [0.14, 0.71])
    ]
    return turf, earth, stone


def daylight(p, base, mat, lines, geo):
    p.fog = fog_layer(p, base, mat, lines)
    lines[0][p.fog.mask] = lines[1][p.fog.mask] = False
    turf, earth, stone = ground(p, base)
    p.plants = plants = Plants(p, base, lines, mat)
    plants.populate(geo)
    p.wind = Wind(plants)
    p.lighting = Lighting(plants, geo)
    p.ao = p.occlusion() * contact(p)
    assert np.isfinite(p.depth).all() and np.isfinite(p.pos).all()
    assert np.allclose(np.linalg.norm(p.n, axis=2), 1, atol=0.0001)
    assert 0 <= p.ao.min() < p.ao.max() <= 1.0001
    bare = copy(p)
    bare.tree = geo.shadow
    nl = rp.dot(p.n, KEY)
    active = p.live & (nl > 0)
    sun = bare.visibility(KEY, 5.82, active)
    p.shadows = Shadows(geo, p, plants, p.wind, sun, active)
    cast = p.shadows.rest
    hits = {
        k: int((cast & p.is_kind(k)).sum()) for k in ("cliffs", "floor", "trail", "wall", "roof")
    }
    print("Plant shadows", hits, flush=True)
    assert all(hits.values())
    canopy = sky_cover(p, bare)
    floor = p.is_kind("floor earth")
    pane = p.is_mat("pane")
    glow = rp.d.blur(pane[..., None] * np.array([255.0, 193.0, 87.0]), 5) * 0.185
    pit = p.is_kind("stairs_down cave")
    black = p.is_kind("cave") & p.is_mat("black")
    flat = p.is_mat("pane spray foam fire hot ember")
    cliff = p.is_kind("cliffs")
    springs = sum(lamp(p, base, pos, 0.661, 0.39, (0.106, 0.847, 1)) for pos in geo.springs)
    responses = {}
    for owner, (center, radius, power) in geo.lights.items():
        u, v = p.project(center)
        r2 = (p.cols - u) ** 2 + (p.rows - v) ** 2
        response = lamp(p, base, center, radius, power, (1, 0.506, 0.152))
        response += np.exp(-r2[..., None] / (12.1 * radius) ** 2) * [53, 23, 4]
        valid = (r2 < 51**2) & (mat == 0) & ~lines[0] & ~lines[1]
        loc = np.where(valid & (response.max(axis=2) > 0.68))
        responses[owner] = loc, response[loc]

    def illuminate(shade):
        direct = sun & ~shade
        strength = (0.151 + 0.849 * direct) * np.maximum(0, nl)
        ambient = [0.773, 0.782, 0.891] + strength[..., None] * [0.473, 0.43, 0.286]
        rgb = (base * ambient + [6, 6, 10]) * (0.681 + 0.319 * p.ao[..., None])
        rgb[floor & ~direct] *= [0.845, 0.898, 0.957]
        rgb[shade & ~floor] *= [0.74, 0.826, 0.94]
        rgb *= 1 - canopy[..., None] * [0.38, 0.28, 0.15]
        rgb += glow
        rgb[pit] = mix(rgb[pit], color("0d1126"), -1.99 * p.pos[pit, 2])
        rgb[black] = color("101328")
        rgb += springs
        rgb[flat] = base[flat]
        rgb[cliff] *= [0.704, 0.776, 0.807]
        # A shadow may switch a patch between two tones, never stipple it.
        light = direct & (nl > 0.27) & (canopy < 0.75)
        light &= ~px.isolated(light)
        light |= px.isolated(~light)
        for area, dark, lit in ((turf, "3c5331", "677b39"), (earth, "744936", "a3724a")):
            rgb[area] = np.where(light[area, None], color(lit), color(dark))
        rgb[stone] = base[stone] * np.where(
            light[stone, None], [0.94, 0.98, 1], [0.62, 0.69, 0.81]
        )
        for loc, flux in responses.values():
            rgb[loc] += flux
        return np.minimum(rgb, 220) + 38 * (1 - np.exp(-np.maximum(0, rgb - 220) / 38))

    rgb = illuminate(np.zeros_like(sun))
    p.shaded = rp.byte(illuminate(p.shadows.open))
    for loc, flux in responses.values():
        flux *= np.clip((258 - rgb[loc]) / 38, 0, 1)
    return rp.byte(rgb), responses


class Scene(anim.Animation):
    def __init__(self, baked):
        super().__init__(baked)
        p = baked.plate
        self.mist = p.fog
        self.clear = baked.lit.copy()
        self.layers = []
        # Resolve architecture contacts once for the whole loop. Trimming
        # a wall line independently on each frame would make it shimmer
        # even on the uncovered side of a passing leaf.
        ink = baked.lines[0].copy()
        for i in range(fx.N):
            offsets = p.wind.offsets(p.wind.field(i))
            layer = p.plants.compose(offsets)
            ink &= layer.ink | layer.body
            self.layers.append(layer)
        while True:
            previous = ink.copy()
            for layer in self.layers:
                ink &= ~px.isolated((ink & ~layer.body) | layer.edge)
            if np.array_equal(previous, ink):
                break
        baked.lines = (ink, *baked.lines[1:])
        self.tags = baked.mat.copy()
        self.tags[self.mist.mask] = 4

    def frame(self, index):
        b = self.b
        p = b.plate
        field = p.wind.field(index)
        self.offset = p.wind.offsets(field)
        self.shadow = p.shadows.project(field)
        b.lit[:] = self.clear
        b.lit[self.shadow] = p.shaded[self.shadow]
        self.layer = s = self.layers[index] if index < fx.N else p.plants.compose(self.offset)
        s.ink = (b.lines[0] & ~s.body) | s.edge
        self.sway = p.wind.tag(s, p.rows)
        rgb = super().frame(index)
        self.mist.draw(rgb, index / fx.N)
        p.lighting.paint(rgb, s, fx.flicker(index / fx.N))
        if index == 0:
            self.base = px.ink(p.plants.b.base, b.lines)
            self.mist.draw(self.base, 0)
            p.lighting.paint(self.base, s)
            self.mat = self.tags.copy()
            self.mat[self.sway] = 5
        return rgb


def main():
    verify.check_level()
    with (
        patch.object(render, "crop", cells),
        patch.object(render, "Mountain", Grove),
        patch.object(px, "albedo", albedo),
        patch.object(render, "daylight", daylight),
    ):
        scene = Scene(render.bake())
    if "--preview" in sys.argv:
        for i in (0, 5, 10, 16, 22, 28, 33, 36):
            frame = scene.frame(i)
            rp.d.png(REVIEW / f"frame{i}.png", frame)
            s = scene.layer
            print(
                "Preview",
                i,
                "moving region",
                scene.sway.sum(),
                "accents",
                len(s.overlap[0]),
                flush=True,
            )
        rp.d.png(REVIEW / "base.png", scene.base)
    else:
        from verify_v7 import publish

        publish(scene)


if __name__ == "__main__":
    main()
