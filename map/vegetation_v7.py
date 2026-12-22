"""Unflattened native sprays, their roots and depth-tested silhouettes."""

from copy import copy
from random import Random

import numpy as np

import vegetation_v4 as v4
import vegetation_v5 as v5
import vegetation_v6 as v6
from render import px, rp
from vegetation_v6 import PALETTES, border, orphan

TREES = ("maple", "pine", "ginkgo")
SHRUBS = ("jade", "box")
CROWNS = TREES + SHRUBS

# The lobes at the foot of each mass interrupt the junction with its neighbor.
# '+' follows a few leaf tips on the lit shoulder, never the entire perimeter.
MAPLE = (
    (
        "......+++.........",
        "...+++++++..++....",
        "..+++xx+++++++....",
        "..++xxxx++xxxx+...",
        ".++++xxxxxxxxx++..",
        "++xx+xxxxxxxxxxx..",
        ".xxxxxxxxxxxxxxxx.",
        "...xxxxxxxxxxxx...",
        ".xxxxxxxxxxxxxxxx.",
        "xxxxxxxxxxxxxxxxxx",
        "..xxxxxxx..xxxxx..",
        "...xxx.xx...xxx...",
        ".......xx.........",
    ),
    (
        "........+++......",
        "....++..++++.....",
        "...++++++++x++...",
        ".+++xx++xxx++++..",
        "+++xxxx+xxxxxxx..",
        ".++xxxxxxxxxxx...",
        "..xxxxxxxxxxxxxx.",
        ".xxxxxxxxxxxxxxxx",
        "...xxxxxxxxxxxxx.",
        "..xxxxx..xxxxxx..",
        "....xx...xxx.xx..",
        "..........xx.....",
    ),
)

FAN = (
    ".......++.........",
    "......+++....++...",
    "...++.++x...+++...",
    "..+++..xx..++xx...",
    ".++xx+.xx.++xx....",
    "....+xxxxx+x..+++.",
    ".++..+xxxxx..+++++",
    "++++xxxxxxx++...xx",
    "xx..++xxxxxx......",
    "...++xxxxxx.xx....",
    "..++x..xxx...xx...",
    "..xx...xxx........",
)
TUFT = (
    ".....++.......",
    ".....++...++..",
    "..+..+x..++...",
    "..++.+x..+x...",
    "..++xxxx+x..++",
    "...+xxxxx..++x",
    "++..xxxxxx+xx.",
    ".+++xxxxxxxx..",
    "...xxxxxxxx...",
    "....xxxxxx....",
)


class Plants(v6.Plants):
    """Record every layer, including samples currently hidden by nearer plants."""

    def __init__(self, p, base, lines, mat):
        super().__init__(p, base, lines, mat)
        self.safe = ~(self.reserved | border(self.reserved))
        self.roots = [(0, 0)]
        self.pid = 0
        self.owners = []
        self.caster_ids = []
        self.fragments = []
        self.in_flowers = False
        self.stem = None
        self.static = False

    def root(self, x, y):
        self.pid = len(self.roots)
        self.roots.append((x, y))

    def clump(self, name, x, y, w, h, *args):
        if self.reed and name == "culm" and self.stem != self.form:
            self.stem = self.form
            self.root(x, y + int(h / 1.2))
        if not (self.reed or self.in_flowers or self.canopy or self.static):
            if name == "gravel":
                self.pid = 0
            elif self.dome is not None:
                self.root(self.dome.x, round(self.dome.y + self.dome.h * 0.48 / 0.62))
            else:
                self.root(x, y + h)
        i = len(self.domains)
        super().clump(name, x, y, w, h, *args)
        self.owners.append(self.pid)
        self.caster_ids.extend([i] * (len(self.casters) - len(self.caster_ids)))

    def put(self, x, y, rgb, lip=0):
        if self.static or self.domains[-1][0] == "gravel":
            super().put(x, y, rgb, lip)
            return
        if 0 <= y < rp.H and 0 <= x < rp.W and self.allowed[y, x]:
            self.fragments.append((y, x, self.depth, len(self.domains) - 1, lip))

    def draw(self, name, x, y, shape, *args, **kwargs):
        if name == "maple":
            shape = MAPLE[v6.MAPLE.index(shape)]
        super().draw(name, x, y, shape, *args, **kwargs)

    def ground_cover(self):
        # Retain the original sites up to the near bank. Below the path,
        # space the accents by their full spread, including the wind margin.
        ground = self.ground
        self.ground = ground & (self.p.rows < 315)
        super().ground_cover()
        self.ground = ground
        rng = self.rng = Random(2731)
        land = ground & (self.p.n[:, :, 2] > 0.53)
        # Break the open wedge between the right-hand branch and the path.
        for x, y, shape, kind in ((416, 337, FAN, "fern"), (335, 433, TUFT, "grass")):
            self.depth = self.p.depth[y, x] - 0.19
            with self.tuft_volume(x, y, 10, len(shape)):
                self.draw(kind, x, y - len(shape) // 2, shape)
        clear = [
            (416, 337),
            (335, 433),
            (59, 406),
            (147, 333),
            (187, 359),
            (246, 353),
            (268, 437),
            (288, 324),
            (447, 422),
            (559, 396),
            (617, 435),
            (355, 439),
        ]
        for y0 in range(316, rp.H, 19):
            for x0 in range(0, rp.W, 25):
                x, y = x0 + rng.randrange(25), y0 + rng.randrange(17)
                if y >= rp.H or x >= rp.W or not land[y, x]:
                    continue
                if any(abs(x - u) < 20 and abs(y - v) < 14 for u, v in clear):
                    continue
                clear.append((x, y))
                self.depth = self.p.depth[y, x] - 0.14
                h = rng.randint(9, 13)
                name, shape, w = rng.choice(
                    [
                        ("grass", TUFT, 14),
                        ("fern", FAN, 20),
                        ("herb", v6.ROSETTE, 16),
                        ("grass", TUFT, 13),
                    ]
                )
                # Leave the opening between the maple forks clear. Just
                # a few luminous fern tips would poke through this gap.
                # Consume the site draws first to keep later roots fixed.
                if 388 <= x <= 426 and 350 <= y <= 379:
                    continue
                with self.tuft_volume(x, y, w / 2, h):
                    self.draw(name, x, y - h // 2, shape, w, h, bool(x % 2))

    def stamp(self, x, y, shape, ramp, shade=0, flip=False):
        if y >= 315 and ramp is v4.HERB:
            return
        super().stamp(x, y, shape, ramp, shade, flip)

    def flowers(self, x, y, name):
        if (x, y) == (454, 416):
            x, y = 447, 422
        self.in_flowers = True
        self.root(x, y)
        super().flowers(x, y, name)
        self.in_flowers = False

    def pad(self, x, y, r, kind):
        if kind in SHRUBS:
            if y >= 315 and x in (17, 26, 233, 266, 305, 423, 532, 464):
                return
            self.root(x, y + round(r * 0.56))
        super().pad(x, y, r, kind)

    def branches(self, crowns):
        # Each pine fork contributes two pads. The last two trees each
        # contribute six. Use the projected foot of the trunk for all pads.
        start = 0
        while start < len(crowns):
            kind = crowns[start][0]
            count = 10 if kind == "pine" else 6
            tree = crowns[start : start + count]
            assert len(tree) == count and all(c[0] == kind for c in tree)
            x, y, _ = np.mean([c[1] for c in tree], axis=0)
            self.root(
                *self.p.project((x, y, {"pine": -0.59, "maple": -0.693, "ginkgo": -0.41}[kind]))
            )
            super().branches(tree)
            start += count

    def populate(self, geo):
        self.ground_cover()
        self.shrubs()
        self.bamboo()
        self.gardens()
        self.rng = Random(9531)
        self.branches(geo.crowns)
        # Only the stationary gravel is baked into the receiving surface.
        self.static = True
        self.pid = 0
        self.mask &= ~px.isolated(self.mask)
        v5.Plants.transfer(self)
        self.mask[:] = False
        self.z = self.p.depth.copy()
        self.litter()
        self.lotus()
        self.small_patches()
        y, x = np.where(self.mask)
        self.fragments.extend(
            zip(y, x, self.p.depth[y, x] - 0.002, self.ids[y, x], self.lip[y, x])
        )
        self.p.tree = v5.cast_tree(geo, self.p, self.casters)
        self.groups = np.array([d[0] for d in self.domains])
        self.species = np.where(np.isin(self.groups, ["culm", "twig"]), "bamboo", self.groups)
        self.owners = np.asarray(self.owners, dtype=np.int32)
        self.labels, self.species_index = np.unique(self.species, return_inverse=True)
        self.forms = np.asarray(self.forms)
        self.centers = np.array([d[2:] for d in self.domains])
        self.caster_ids = np.asarray(self.caster_ids)
        assert len(self.caster_ids) == len(self.casters)
        y, x, z, ids, lip = np.asarray(self.fragments).T
        # The maximum sorted index wins, with later stamps on top for ties.
        order = np.argsort(-z, kind="stable")
        self.y, self.x = y[order].astype(int), x[order].astype(int)
        self.z = z[order]
        self.ids = ids[order].astype(np.int32)
        self.lip = lip[order].astype(np.int8)
        del self.fragments
        self.p.plant[:] = False

    def samples(self):
        # Allocate one distinct G-buffer sample per spray, preferring its
        # nearest actual pixel to the center even on the obscured layers.
        cx, cy = self.centers[self.ids, :2].T
        order = np.argsort((cx - self.x) ** 2 + (cy - self.y) ** 2, kind="stable")
        chosen = {}
        busy = set()
        for i in order:
            cid = self.ids[i]
            point = self.y[i], self.x[i]
            if cid not in chosen and point not in busy:
                chosen[cid] = point
                busy.add(point)
        plate = copy(self.p)
        for attr in (
            "pos",
            "part",
            "packed",
            "n",
            "owner",
            "kind",
            "mat",
            "group",
            "depth",
            "plant",
        ):
            setattr(plate, attr, getattr(plate, attr).copy())
        at = tuple(np.array(list(chosen.values())).T)
        ids = np.array(list(chosen))
        samples = copy(self)
        samples.p = plate
        samples.mask = np.zeros_like(self.safe)
        samples.mask[at] = True
        samples.ids = np.zeros_like(samples.mask, np.int32)
        samples.ids[at] = ids
        samples.b = copy(self.b)
        samples.b.base = self.b.base.copy()
        samples.rgb[at] = [PALETTES[k][2] for k in self.species[ids]]
        v5.Plants.transfer(samples)
        plate.plant = plate.live = samples.mask
        return plate, samples.b.base, ids, at

    def compose(self, offsets):
        x = self.x + offsets
        valid = (x >= 0) & (x < rp.W)
        y, x = self.y[valid], x[valid]
        k = np.flatnonzero(valid)
        visible = self.safe[y, x] & (self.z[k] <= self.p.depth[y, x])
        top = np.full(self.safe.shape, -1, np.int32)
        np.maximum.at(top, (y[visible], x[visible]), k[visible])
        ids = np.where(top >= 0, self.ids[top], -1)
        # A touching edge alone does not imply an overlap. Retain the
        # second clump at the same pixel to distinguish these cases.
        behind = visible & (self.ids[k] != ids[y, x])
        back = np.full_like(top, -1)
        np.maximum.at(back, (y[behind], x[behind]), k[behind])
        under = np.where(back >= 0, self.ids[back], -1)
        return Silhouette(self, ids, self.lip[top], self.z[top], under, self.x[top])


def pinholes(body, outer, safe):
    # Check the negative space *after* outlining. A three-pixel-wide void
    # can leave one bright dot between two otherwise perfect ink strokes.
    # In four-connected air, a pocket of up to three pixels consists of
    # endpoints and at most one elbow or straight link between them.
    air = ~(body | outer)
    degree = sum(px.shift(air, d).astype(np.int8) for d in rp.CARDINAL)
    ends = air & (degree <= 1)
    tips = sum(px.shift(ends, d).astype(np.int8) for d in rp.CARDINAL)
    link = air & (degree == 2) & (tips == 2)
    small = link | (ends & ~border(air & ~(ends | link)))
    return small & safe & ~border(~safe)


def close_slots(ids, lip, depth, safe):
    """Seal pinholes and narrow notches before drawing a protected outer ring."""
    body = ids >= 0
    body &= ~orphan(ids, body)
    for _ in range(32):
        outer = border(body)
        blocks = px.blocks(outer)
        fill = px.isolated(~body) & safe
        if not (blocks.any() or fill.any()):
            gaps = pinholes(body, outer, safe)
            if not gaps.any():
                return body, outer
            # Advance the surrounding fill by one ring. Every new pixel
            # inherits a real clump and band before the next contour pass.
            fill |= outer & border(gaps)
        if blocks.any():
            y, x = np.where(blocks)
            count = sum(px.shift(body, d).astype(np.int8) for d in px.NEIGHBORS)
            count[~safe] = -1
            ys = y + np.array([[0], [0], [1], [1]])
            xs = x + np.array([[0], [1], [0], [1]])
            best = count[ys, xs].argmax(axis=0)
            fill[y + best // 2, x + best % 2] = True
        assert safe[fill].all()
        for d in rp.CARDINAL:
            take = fill & px.shift(body, d)
            for layer in (ids, lip, depth):
                layer[take] = px.shift(layer, d)[take]
            fill[take] = False
            body[take] = True
    raise ValueError("Unresolved silhouette slot")


def join_ink(outside, seam, architecture, body, ids):
    # Remove the less important stroke only at a collision. The plant's
    # exterior is inviolate, even when a gust carries it across a roof line.
    union = np.pad(outside | seam | (architecture & ~body), 1)
    for y, x in zip(*np.where(px.blocks(union))):
        if not union[y : y + 2, x : x + 2].all():
            continue
        choices = [
            (y + a, x + b)
            for a, b in ((0, 0), (1, 0), (0, 1), (1, 1))
            if not outside[y + a - 1, x + b - 1]
        ]
        pt = max(choices, key=lambda p: (px.removable(union, *p), seam[p[0] - 1, p[1] - 1]))
        union[pt] = False
    ink = union[1:-1, 1:-1]
    ink &= ~px.isolated(ink)
    seam &= ink
    lost = orphan(ids, body & ~ink)
    for d in rp.CARDINAL:
        restore = seam & px.shift(lost, d) & (ids == px.shift(ids, d))
        ink[restore] = seam[restore] = False
    ink[seam & px.isolated(outside | seam)] = False
    ink &= ~px.isolated(ink)
    return ink


class Silhouette:
    """Trace the displaced layers on native pixels, before quantizing color."""

    def __init__(self, plants, ids, lip, depth, under, source_x):
        body, outer = close_slots(ids, lip, depth, plants.safe)
        labels, species = plants.labels, plants.species_index
        names = species[ids]
        cane = names == np.searchsorted(labels, "bamboo")
        flower = np.isin(names, np.flatnonzero(np.isin(labels, list(v4.BLOOM))))
        form = plants.forms[ids]
        color_id = np.full_like(ids, -1)
        seam = np.zeros_like(body)
        leaf = plants.groups == "bamboo"
        for d in rp.CARDINAL:
            neighbor = px.shift(ids, d)
            adjacent = px.shift(body, d)
            color_id[outer & adjacent] = neighbor[outer & adjacent]
            split = (names != species[neighbor]) | (cane & (form != px.shift(form, d)))
            split |= flower & (neighbor != ids)
            split |= leaf[ids] & leaf[neighbor] & (neighbor != ids)
            near = px.shift(depth, d)
            front = (near < depth) | ((near == depth) & (neighbor > ids))
            seam |= body & adjacent & front & split

        # A serration belongs to the lower edge of the upper spray. Only
        # accent where the next row really shows a lower, overlapping mass.
        # No ink ever passes through an interior join of the same crown.
        y, x = np.where(body[:-1] & body[1:])
        a, b = ids[y, x], ids[y + 1, x]
        cx, cy, rx, ry = plants.centers[a].T
        lower = plants.centers[b, 1]
        u = source_x[y, x] - cx
        overlap = (under[y, x] == b) & (species[a] == species[b])
        accent = overlap & np.isin(plants.groups[a], CROWNS) & (lower > cy)
        accent &= (y >= cy + ry * 0.18) & (abs(u) < rx * 0.85)
        lobe = (u + 3 * a) % 10
        accent &= lobe < 5
        lip[y[accent], x[accent]] = -1
        # Thicken just the center of a lobe inward. The tip tapers back to
        # its own band instead of forming a constant-width horizontal dash.
        fold = accent & (lobe >= 1) & (lobe < 3) & (y > 0) & (ids[y - 1, x] == a)
        lip[y[fold] - 1, x[fold]] = -1
        seam = px.thin(seam)
        seam &= ~px.isolated(seam)
        ink = join_ink(outer, seam, plants.b.lines[0], body, ids)
        seam &= ink
        color_id[seam] = ids[seam]
        self.fill, self.edge = body & ~ink, outer | seam
        self.outer, self.body, self.ink = outer, body, ink
        self.ids, self.lip = ids, lip
        self.overlap = (y[accent], x[accent])
        self.edge_ids = color_id[self.edge]
        assert not plants.reserved[body | outer].any()
        assert not px.blocks(ink).any() and not px.isolated(ink).any()
        assert ink[outer].all() and not px.isolated(self.edge).any()
        assert not orphan(ids, self.fill).any() and not px.isolated(body).any()
        assert not (px.isolated(~body) & plants.safe).any()
