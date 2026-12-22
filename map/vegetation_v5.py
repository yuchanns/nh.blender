"""Rasterize the v4 planting plan into the single-sample world-space plate."""

from contextlib import contextmanager
from dataclasses import dataclass
from math import sqrt
from random import Random

import numpy as np
from mathutils.bvhtree import BVHTree

import vegetation_v4 as v4
from render import fx, px, rp
from render_v4 import Grove as OriginalGrove


class Grove(OriginalGrove):
    def mesh(self, mat, *args, **kwargs):
        # The old low-poly leaves also populated solids, independently of faces.
        # Their builders still run to preserve the sequence of random draws.
        if self.kind in ("pine", "maple") and mat != "wood":
            return
        super().mesh(mat, *args, **kwargs)


@dataclass(frozen=True)
class Dome:
    """A sheared ellipsoid, in native pixels except for camera depth."""

    x: float
    y: float
    w: float
    h: float
    span: float
    depth: float
    tilt: float = 0.0

    def surface(self, x, y):
        u, v = (x - self.x) / self.w, (self.y - y) / self.h
        return sqrt(max(0, 1 - u * u - v * v))


def cast_tree(geo, plate, casters):
    # Build only the secondary-ray mesh. The primary silhouettes stay pixel exact.
    vertices, faces = rp.d.icos[1]
    x, y, w, h, span, depth, tilt = np.array(
        [(c.x, c.y, c.w, c.h, c.span, c.depth, c.tilt) for c in casters]
    ).T
    centers = np.stack([x + 0.5 - rp.W / 2, rp.H / 2 - y - 0.5, -depth * plate.pitch], axis=1)
    radii = np.stack([w, h, span], axis=1)
    local = np.array(vertices) * radii[:, None, :]
    local[:, :, 2] += local[:, :, 1] * tilt[:, None]
    points = plate.origin + (centers[:, None] + local) @ plate.rotation.T / plate.pitch
    starts = len(geo.vertices) + np.arange(len(casters)) * len(vertices)
    triangles = np.array(faces) + starts[:, None, None]
    return BVHTree.FromPolygons(
        geo.vertices + points.reshape(-1, 3).tolist(),
        geo.solids + triangles.reshape(-1, 3).tolist(),
    )


def pigment(ramp, x, y, middle=4):
    # A stable pigment per clump. No row, exposure, normal or sun dependence.
    i = (x * 73 + y * 41 + x * y * 7) % 17
    return ramp[middle + int(i < 4) - int(i >= 12)]


class Plants(v4.Plants):
    def __init__(self, p, base, lines, mat):
        # Only the inherited placement routines need the unlit plate and FX masks.
        super().__init__(px.Bake(p, lines, mat, base, np.empty_like(base), {}))
        self.dome = None
        self.domains = []
        self.casters = []
        self.ids = np.full(p.live.shape, -1, np.int32)
        self.reed = False
        self.stalk_depth = None
        self.shoot = None
        self.blade = None

    @property
    def anchor(self):
        # The inherited bamboo stencil starts below the soil (-0.74) and
        # includes 0.098 of sorting bias. Register the lighting geometry
        # on the -0.39 terrace along the same orthographic rays.
        if self.reed:
            return self.depth + 0.098 - (0.74 - 0.39) / self.p.rotation[2, 2]
        return self.depth

    @contextmanager
    def volume(self, dome):
        previous, self.dome = self.dome, dome
        try:
            yield
        finally:
            self.dome = previous

    def clump(self, name, x, y, w, h, dome=None):
        dome = dome or self.dome or Dome(x, y, w, h, w * 0.62, self.anchor)
        self.domains.append((name, dome, x, y, w, h))

    def put(self, x, y, rgb):
        if self.reed and self.dome is None:
            # Each bamboo cross-section starts at the left side of the culm.
            if self.stalk_depth != self.depth:
                self.stalk_depth = self.depth
                self.stalk_x = x + 1
                section = Dome(x + 1, y, 1.65, 6, 1.6, self.anchor, 0.58)
                self.clump("culm", x + 1, y, 1.65, 6, section)
                self.node = len(self.domains) - 1
                if y % 4 == 0:
                    self.casters.append(Dome(x + 1, y, 1.22, 3.1, 1.25, self.anchor, 0.58))
            ring = x < self.stalk_x - 1 or (
                x == self.stalk_x and np.shares_memory(rgb, v4.REED[1])
            )
            rgb = v4.REED[2 if ring else 4]
            index = self.node
        else:
            index = len(self.domains) - 1
        if not (0 <= x < rp.W and 0 <= y < rp.H and self.allowed[y, x]):
            return
        if self.z[y, x] < self.depth:
            return
        if self.domains[index][0] == "lotus":
            rgb = v4.palette("287957 54933f 7eaa3d")[self.p.part[y, x] % 3]
        self.ids[y, x] = index
        super().put(x, y, rgb)

    def pad(self, x, y, r, kind):
        pine = kind == "pine"
        shrub = kind in ("box", "jade")
        w = r * (0.91 if pine else 0.84) + 2
        h = r * (0.35 if pine else 0.64) + 2
        span = r * (0.72 if shrub else 0.84 if pine else 0.93)
        # Center the volume between the fork and the front spray plane.
        depth = self.depth + (0.19 - r * 0.25 / self.p.pitch if shrub else 0.29 * r / self.p.pitch)
        dome = Dome(x, y, w, h, span, depth, -0.46 if pine else -0.12)
        self.casters.append(Dome(x, y, w * 0.84, h * 0.75, span * 0.86, depth, dome.tilt))
        with self.volume(dome):
            super().pad(x, y, r, kind)

    def spray(self, x, y, radius, height, kind, light):
        d = self.dome
        offset = (d.y - y) * d.tilt + 0.53 * d.span * d.surface(x, y)
        depth = d.depth - offset / self.p.pitch
        self.casters.append(Dome(x, y, radius + 1, height + 0.8, radius * 0.86, depth, d.tilt))
        # Keep the v4 fan spacing and RNG stream, discard all shade indices.
        self.shoot = kind
        super().spray(x, y, radius, height, kind, 0)
        self.shoot = None

    def stamp(self, x, y, shape, ramp, shade=0, flip=False):
        w, h = len(shape[0]) * 0.54, len(shape) * 0.57
        if self.shoot:
            name = self.shoot
            # Only the fringe needs leaf-sized casters. Tuck them inside
            # the visible shell so the outermost tips can still catch light.
            d = self.dome
            shell = d.surface(x, y)
            if shell < 0.76:
                offset = d.tilt * (d.y - y) + 0.64 * d.span * shell
                depth = d.depth - offset / self.p.pitch
                self.casters.append(Dome(x, y, w * 0.83, h * 0.73, w * 0.61, depth, d.tilt))
        elif ramp is v4.STONE:
            name = "gravel"
            self.casters.append(Dome(x, y, w * 0.82, h * 0.74, w * 0.53, self.depth))
        elif ramp is v4.HERB:
            name = "herb"
        else:
            name = "petal"
        self.clump(name, x, y, w, h)
        if name == "petal":
            color = ramp[2]
        else:
            color = pigment(ramp, x, y, 3 if name == "gravel" else 4)
        edge = rp.byte(color * [0.68, 0.71, 0.78])
        for a, b, mark in v4.stencil(shape, flip):
            value = edge if mark == 0 else color
            if name == "petal" and mark in (3, 4):
                value = ramp[mark]
            self.put(x + a, y + b, value)

    def tuft_volume(self, x, y, w, h):
        dome = Dome(x, y - 0.48 * h, w, h * 0.62, w * 0.54, self.depth, 0.28)
        self.casters.append(Dome(x, y - h * 0.3, w * 0.53, h * 0.41, w * 0.37, self.depth))
        return self.volume(dome)

    def tuft(self, x, y, size, bright):
        with self.tuft_volume(x, y, size * 0.8, size):
            super().tuft(x, y, size, 0)

    def fern(self, x, y, h):
        with self.tuft_volume(x, y, h + 1, h):
            super().fern(x, y, h)

    def rosette(self, x, y, h):
        with self.tuft_volume(x, y, h, h):
            super().rosette(x, y, h)

    def flowers(self, x, y, name):
        with self.tuft_volume(x, y, 8, 15 if name == "lily" else 11):
            super().flowers(x, y, name)

    def bamboo(self):
        self.reed = True
        super().bamboo()
        self.reed = False

    def line(self, x, y, u, v, tone):
        if self.blade is not None:
            super().line(x, y, u, v, self.blade)
            return
        if self.reed:
            name, ramp = "twig", v4.REED
        elif np.shares_memory(tone, v4.GRASS):
            name, ramp = "grass", v4.GRASS
        else:
            name, ramp = "fern", v4.HERB
        w, h = 1 + abs(u - x) / 2, 1 + abs(v - y) / 2
        cx, cy = (x + u) / 2, (y + v) / 2
        with self.volume(self.dome or Dome(cx, cy, w, h, 1.2, self.anchor)):
            self.clump(name, cx, cy, w, h)
            super().line(x, y, u, v, pigment(ramp, x, y, 3 if self.reed else 4))

    def lance(self, x, y, dx, dy, ramp, tone, wide):
        cx, cy = x + dx * 0.53, y + dy * 0.51 - abs(dx) * 0.12
        w, h = abs(dx) * 0.56 + wide, abs(dy) * 0.56 + wide
        dome = self.dome or Dome(x, y, 12, 10, 6, self.anchor, -0.18)
        if self.reed:
            self.casters.append(Dome(cx, cy, w * 0.72, h * 0.56, 1.55, self.anchor))
        self.clump("bamboo" if self.reed else "herb", cx, cy, w, h, dome)
        with self.volume(dome):
            self.blade = pigment(ramp, x + dx, y + dy)
            try:
                super().lance(x, y, dx, dy, ramp, tone, wide)
            finally:
                self.blade = None

    def litter(self):
        self.clump("litter", 0, 0, 1, 1)
        super().litter()

    def lotus(self):
        self.clump("lotus", 0, 0, 1, 1)
        super().lotus()

    def outlines(self):
        outline, crease, rim, warm = self.b.lines
        cover = self.mask
        cover &= ~px.isolated(cover)
        cover &= ~px.isolated(self.major & cover)
        crown = self.major & cover
        holes = px.isolated(~crown) & self.crown_space & ~self.trees
        for layer in (self.rgb, self.z, self.warm, self.ids):
            layer[holes] = px.shift(layer, (0, 1))[holes]
        cover[holes] = crown[holes] = True
        cover &= ~px.isolated(cover)
        edge = np.zeros_like(cover)
        warm_leaves = np.zeros_like(cover)
        for d in rp.CARDINAL:
            near = px.shift(crown, d)
            edge |= near & (px.shift(self.z, d) <= self.p.depth + 0.035)
            warm_leaves |= px.shift(self.warm, d)
        edge = px.thin(edge & ~crown & self.crown_space)
        outline[cover] = False
        warm[edge] = warm_leaves[edge]
        ink = np.pad(outline | edge, 1)
        for y, x in zip(*np.where(px.blocks(ink))):
            if not ink[y : y + 2, x : x + 2].all():
                continue
            points = [(y, x), (y, x + 1), (y + 1, x), (y + 1, x + 1)]
            points.sort(key=lambda pt: outline[pt[0] - 1, pt[1] - 1])
            for i, j in points:
                if px.removable(ink, i, j):
                    ink[i, j] = False
                    break
            else:
                ink[y + 1, x + 1] = False
                ink[y + 1, x + 2] = True
        outline[:] = ink[1:-1, 1:-1]
        outline &= ~px.isolated(outline)
        crease[cover | outline] = False
        rim[cover | outline] = False
        assert not self.b.mat[cover | outline].any()
        assert not px.isolated(cover).any() and (self.ids[cover] >= 0).all()

    def transfer(self):
        p, mask = self.p, self.mask
        ids = self.ids[mask]
        names = np.array([item[0] for item in self.domains])[ids]
        params = np.array(
            [
                (d.x, d.y, d.w, d.h, d.span, d.depth, d.tilt, *local)
                for _, d, *local in self.domains
            ],
            np.float32,
        )
        cx, cy, w, h, span, depth, tilt, a, b, rx, ry = params[ids].T
        y, x = np.where(mask)
        u, v = (x - cx) / w, (cy - y) / h
        s, t = (x - a) / rx, (b - y) / ry
        shell = np.sqrt(np.maximum(0, 1 - u * u - v * v))
        bulge = np.sqrt(np.maximum(0, 1 - s * s - t * t))
        # Gradient of the ellipsoid's implicit equation, in camera axes.
        proxy = rp.unit(np.stack([u * span / w, v * span / h - tilt * shell, shell], axis=1))
        local = rp.unit(np.stack([s, t, bulge], axis=1))
        normal = rp.unit((0.69 * proxy + 0.31 * local) @ p.rotation.T + [0, 0, 0.27])
        # A clump sits slightly inside the envelope at its roots. Its own
        # convex cap pushes the tips out, avoiding a flat layer of receivers.
        relief = span * shell * (0.79 + 0.16 * bulge) + tilt * (cy - y) + 1.3 * bulge
        z = depth - relief / p.pitch
        flat = np.isin(names, ["lotus", "litter"]) | (depth == 0)
        normal[flat] = p.n[mask][flat]
        z[flat] = p.depth[mask][flat] - 0.002
        z = np.minimum(z, p.depth[mask] - 0.001)
        p.pos[mask] += (p.depth[mask] - z)[:, None] * p.rotation[:, 2]
        p.depth[mask] = z
        p.packed[mask] = np.rint((normal + 1) * 32767.5).astype(np.uint16)
        p.n[mask] = rp.unit(p.packed[mask].astype(np.float32) / 32767.5 - 1)
        p.part[mask] = ids + p.part.max() + 1
        p.owner[mask] = -ids - 1
        p.kind[mask] = "plant"
        p.group[mask] = names
        p.mat[mask] = rp.INDEX["leaf"]
        for species, material, kind in [
            ("pine", "fir", "plant"),
            ("grass fern", "fern", "plant"),
            ("culm twig", "wood", "stem"),
            ("gravel", "rock", "gravel"),
            ("litter", "wine", "litter"),
            ("petal", "ruby", "plant"),
        ]:
            region = mask & np.isin(p.group, species.split())
            p.mat[region], p.kind[region] = rp.INDEX[material], kind
        p.plant[mask] = p.kind[mask] == "plant"
        p.inside = np.zeros_like(p.depth)
        p.fringe = np.zeros_like(p.depth)
        distance = np.sqrt(u * u + v * v + ((relief - tilt * (cy - y)) / span) ** 2)
        p.inside[mask] = np.where(flat, 0, np.clip(1 - distance, 0, 1))
        p.fringe[mask] = np.where(flat, 0, np.clip((0.6 - shell) * 2, 0, 1))
        self.b.base[mask] = self.rgb[mask]
        print("Planted pixels, volumes", mask.sum(), len(self.casters), flush=True)

    def populate(self, geo):
        self.ground_cover()
        self.shrubs()
        self.bamboo()
        self.gardens()
        self.litter()
        self.lotus()
        self.rng = Random(9531)
        self.branches(geo.crowns)
        self.outlines()
        self.transfer()
        self.p.tree = cast_tree(geo, self.p, self.casters)


def albedo(p, lines):
    base = v4.albedo(p, lines)
    wood = p.is_kind("pine maple ginkgo")
    x, y, z = p.pos[wood].T
    ridge = fx.noise((x + y) * 23 + 0.56 * np.sin(z * 7), z * 3.25, 53)
    base[wood] = v4.palette("663239 934b36 b26943")[np.digitize(ridge, [0.32, 0.69])]
    x, y, z = p.pos[p.plant].T
    flecks = fx.noise(x * 16 + z * 8, y * 14, 21)
    base[p.plant] = v4.HERB[np.digitize(flecks, [0.31, 0.59, 0.81]) + 2]
    return base
