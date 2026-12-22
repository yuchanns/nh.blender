"""A periodic wind shared by the native plant layers and their sun projections."""

import numpy as np
from mathutils import Vector

from render import fx, px, rp
from render_v5 import KEY
from vegetation_v7 import SHRUBS, TREES


class Wind:
    def __init__(self, plants):
        self.owner = plants.owners
        x, root = np.array(plants.roots).T
        tip = root.astype(float).copy()
        np.minimum.at(tip, self.owner[plants.ids], plants.y)
        self.root = root
        self.height = np.maximum(1, root - tip)
        self.phase = 2 * np.pi * x / 312 + np.random.default_rng(1247).uniform(
            -0.28, 0.28, len(x)
        )
        self.slow = np.isin(plants.groups, TREES)
        self.amplitude = np.select(
            [self.slow, np.isin(plants.groups, SHRUBS), plants.species == "bamboo"],
            [1.0, 1.35, 1.95],
            default=1.85,
        )
        # Anchor the heartwood and innermost pads. Allow the sprays at
        # the silhouette and the exposed shoulders to move as full layers.
        at_rest = plants.compose(np.zeros_like(plants.x))
        exposed = np.unique(at_rest.edge_ids)
        radius = np.array(
            [np.hypot((x - d.x) / d.w, (y - d.y) / d.h) for _, d, x, y, *_ in plants.domains]
        )
        outer = np.isin(np.arange(len(radius)), exposed) | (radius >= 0.50)
        self.amplitude[self.slow & ~outer] = 0
        self.amplitude[self.owner == 0] = 0
        self.weight = self.weights(plants.ids, plants.y)
        self.ids = plants.ids
        assert (self.weight >= 0).all() and (self.weight <= 1).all()

    def weights(self, cid, rows):
        pid = self.owner[cid]
        return np.clip((self.root[pid] - rows) / self.height[pid], 0, 1)

    def field(self, index):
        t = (index % fx.N) * (2 * np.pi / fx.N)
        wave = t - self.phase
        # A leading swell followed by a shorter, weaker return gust.
        rush = 0.79 * np.sin(wave) + 0.26 * np.sin(2 * wave + 0.48) + 0.12 * np.sin(3 * wave - 1)
        held = (index % fx.N // 3 * 3) * (2 * np.pi / fx.N)
        slow = np.sin(held - self.phase - 0.21)
        value = np.where(self.slow, slow[self.owner], rush[self.owner])
        return self.amplitude * np.clip(value, -1, 1)

    def offsets(self, field):
        return np.rint(self.weight * field[self.ids]).astype(np.int8)

    def tag(self, s, rows):
        ids = s.ids.copy()
        ids[s.edge] = s.edge_ids
        w = self.weights(ids, rows)
        return (s.body | s.edge) & (w * self.amplitude[ids] >= 0.5)


class Shadows:
    """Use the caster triangle index and actual ray hit, not the receiver's height."""

    def __init__(self, geo, p, plants, wind, bare_sun, active):
        self.open = active & bare_sun
        mask = self.open & ~p.visibility(KEY, 5.82, self.open)
        mask &= ~px.isolated(mask)
        self.y, self.x = np.where(mask)
        direction = Vector(KEY)
        triangles = len(rp.d.icos[1][1])
        sources = []
        for start in p.pos[mask] + 0.009 * p.n[mask]:
            hit, _, face, _ = p.tree.ray_cast(Vector(start), direction, 5.82)
            index = (face - len(geo.solids)) // triangles
            assert 0 <= index < len(plants.casters)
            sources.append((plants.caster_ids[index], p.project(hit)[1]))
        self.ids, rows = np.array(sources).T
        self.weight = wind.weights(self.ids, rows)
        self.rest = mask
        # Overlaps between casters must never open a bright internal slit.
        padded = np.pad(mask, ((0, 0), (2, 2)))
        self.core = np.logical_and.reduce([padded[:, x : x + rp.W] for x in range(5)])

    def project(self, field):
        x = self.x + np.rint(field[self.ids] * self.weight).astype(int)
        valid = (x >= 0) & (x < rp.W)
        projected = self.core.copy()
        projected[self.y[valid], x[valid]] = True
        projected &= self.open
        projected &= ~px.isolated(projected)
        return projected
