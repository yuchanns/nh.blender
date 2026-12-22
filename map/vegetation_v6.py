"""Plant in world space, rasterize solid sprays, and retain their visible ownership."""

from functools import lru_cache

import numpy as np

import vegetation_v4 as v4
import vegetation_v5 as v5
from render import px, rp
from vegetation_v5 import Dome

# Index zero is reserved for ink. Stems and blades share the same three greens.
RAMPS = {
    "pine": "0f2b36 133e42 195b51 308264 69ac75",
    "maple": "451728 801f30 b8292a e44228 ff7637",
    "ginkgo": "603029 a95c20 d78820 f5b731 ffe475",
    "box": "193629 304f36 507138 789538 a6b94f",
    "jade": "123333 1c5046 2c7252 4d965e 8abb69",
    "bamboo": "22351b 386132 76a139 bbda5b",
    "grass": "344524 51652b 748735 99aa3d bfca56",
    "herb": "203c2f 375c37 557c35 88a338 bdd353",
    "fern": "193929 305736 467433 76a03a b3ce4a",
    "lotus": "133d3d 1b6850 488d43 8abc48 cce577",
    "pink": "732141 b83866 e85b89 ff9bb6 ffd5c8",
    "red": "722332 b42b2d eb4931 ff803c ffd263",
    "lily": "79351d b4561d f48021 ffb83e ffe876",
    "white": "555731 9d9d58 dad796 fff7c8 fffff4",
    "litter": "702e25 a44125 c86328 e79b3e",
}
PALETTES = {k: v4.palette(v) for k, v in RAMPS.items()}

# '+' marks the raised, sun-facing lip, not an albedo or a baked light value.
PINE = (
    (
        ".......+++.........",
        "....+++++++..++....",
        "..+++xx+++++++xx...",
        ".++++xxxxx++xxxxx..",
        "++xxxxxxxxxxxxxxx++",
        "..xxxxxxxxxxxxxxxx.",
        "....xxxxxx..xxxx...",
    ),
    (
        "..........++.....",
        ".....++..+++++...",
        "..+++++++xxx+++..",
        ".+++xx++xxxxxxx+.",
        "++xxxxxxxxxxxxxxx",
        "...xxxxxxxxxxxx..",
        ".....xxxx..xx....",
    ),
)
MAPLE = (
    (
        ".....+++.........",
        "...++++++..++....",
        "..++++x+++++++...",
        "..++xxx+++xx++...",
        "+++xxxxxx+xxxxx..",
        ".++xxxxxxxxxxxxx.",
        "++xxxxxxxxxxxxxx.",
        ".xxxxxxxxxxxxxxxx",
        ".xxxxxxxxxxxxxx..",
        "xxxxxxxxxxxxxxx..",
        "...xxxxxxxxxxxxx.",
        "...xxx..xxxxxx...",
        ".........xx......",
    ),
    (
        ".......++++.....",
        "....++++++++....",
        "....++xx++++++..",
        ".+++++xxxx++++..",
        "+++xxxxxxxxxxx..",
        ".++xxxxxxxxxxxx.",
        "..xxxxxxxxxxxxxx",
        ".xxxxxxxxxxxxx..",
        "xxxxxxxxxxxxxxx.",
        "..xxxxxxxxxxxx..",
        "....xxx..xxx....",
        ".....xx.........",
    ),
)
ROUND = (
    (
        "....+++....",
        "..++++++...",
        ".+++x+++++.",
        ".++xxxx++x.",
        "++xxxxxxxxx",
        "xxxxxxxxxxx",
        ".xxxxxxxxx.",
        "...xxxxx...",
    ),
    (
        "..+++.....",
        ".+++++.++.",
        "+++x++++++",
        "+xxxxxx+xx",
        "xxxxxxxxxx",
        ".xxxxxxxx.",
        "..xxx.xx..",
    ),
)
GRASS = (
    "...+......",
    "...++..+..",
    ".+.++..+..",
    ".++x+x++.+",
    "..+xxx+x++",
    "++xxxxxxx.",
    "..xxxxxx..",
)
ROSETTE = (
    ".....++......",
    ".....++..++..",
    ".++..+x.++...",
    "..++xxx++x...",
    "...++xxx..+++",
    "++..xxxx+++x.",
    ".+++xxxxxx...",
    "...xxxxxxx++.",
    "..xxx..xxxx..",
)
FERN = (
    ".......++........",
    "....++.++...++...",
    "...+++.+x..++x...",
    "..++x++xx.+xx....",
    ".....+xxx+xx.++..",
    ".++++.xxxxx.++++.",
    "++xx++++xx++...++",
    "x...xx+xxx+.....x",
    "..++xxxxx.xxx....",
    ".++x..xxxx..xx...",
)
FLOWER = ("..++..", "+++++x", "+x++xx", ".xxxxx", "..xx..")
LILY = ("++..++..", ".++.+x++", ".x+++++.", "..xx+x..", "...xx...")
# Fans hang from a shared, arched twig. Each taper spans 3-5 native samples.
FANS = (
    (
        ".....++++.....",
        "..++++xx+++...",
        ".++xxx.xx.++..",
        "+x.xx..xx..xx.",
        "x..xx..xx...xx",
        "...x....x....x",
    ),
    (
        "....+++++...",
        "..+++xx.+++.",
        ".++xx.xx..++",
        "++.xx..xx..x",
        "x.xx....x...",
        "..x.........",
    ),
    (
        "......+++++..",
        "...++++xx.xxx",
        ".+++x..xx...x",
        "xx.xx...xx...",
        "x..x.....x...",
    ),
)


@lru_cache(None)
def raster(shape, w, h, flip):
    # Resample masks on pixel centers. No colors or IDs are interpolated.
    rows = [row.strip() for row in shape]
    sw, sh = len(rows[0]), len(rows)
    assert all(len(row) == sw for row in rows)
    result = []
    for j in range(h):
        row = rows[(2 * j + 1) * sh // (2 * h)]
        for i in range(w):
            c = row[(2 * i + 1) * sw // (2 * w)]
            if c != ".":
                result.append((w - 1 - i if flip else i, j, int(c == "+")))
    return result


class Extent:
    """Keep the v4 random sites and stone placement, using the strokes as bounds."""

    def __init__(self, rng, x, y):
        self.rng = rng
        self.left = self.right = x
        self.top = y

    def line(self, x, y, u, v, color):
        self.left = min(self.left, u)
        self.right = max(self.right, u)
        self.top = min(self.top, v)

    def lance(self, x, y, dx, dy, *args):
        self.line(x, y, x + dx, y + dy, None)


class Plants(v5.Plants):
    def __init__(self, p, base, lines, mat):
        super().__init__(p, base, lines, mat)
        self.lip = np.zeros_like(self.ids, np.int8)
        self.forms = []
        self.form = 0
        # Reserve foreground FX and their dry-side contours before tracing.
        self.reserved = (mat != 0) | p.fog.mask

    def clump(self, *args):
        super().clump(*args)
        self.forms.append(self.form)

    def put(self, x, y, rgb, lip=0):
        if not (0 <= x < rp.W and 0 <= y < rp.H and self.allowed[y, x]):
            return
        if self.z[y, x] < self.depth or self.reserved[y, x]:
            return
        self.ids[y, x] = len(self.domains) - 1
        self.lip[y, x] = lip
        v4.Plants.put(self, x, y, rgb)

    def draw(self, name, x, y, shape, w=None, h=None, flip=False):
        w, h = w or len(shape[0]), h or len(shape)
        x, y = round(x), round(y)
        self.clump(name, x, y, w / 2, h / 2)
        color = PALETTES[name][2]
        for dx, dy, lip in raster(shape, w, h, flip):
            self.put(x + dx - w // 2, y + dy - h // 2, color, lip)

    def pad(self, x, y, r, kind):
        self.form += 1
        super().pad(x, y, r, kind)

    def spray(self, x, y, radius, height, kind, light):
        pine = kind == "pine"
        shapes = PINE if pine else MAPLE if kind == "maple" else ROUND
        w = round(2 * radius + (6 if pine else 5))
        h = round(1.55 * height + (4 if pine else 5))
        d = self.dome
        offset = (d.y - y) * d.tilt + 0.53 * d.span * d.surface(x, y)
        depth = d.depth - offset / self.p.pitch
        self.casters.append(Dome(x, y, w * 0.44, h * 0.45, radius * 0.83, depth, d.tilt))
        self.draw(kind, x, y, self.rng.choice(shapes), w, h)

    def stamp(self, x, y, shape, ramp, shade=0, flip=False):
        if ramp is v4.STONE:
            super().stamp(x, y, shape, ramp, shade, flip)
        elif ramp is v4.HERB:
            self.draw("herb", x, y, ROUND[int(bool(flip))], len(shape[0]), len(shape))
        else:
            self.draw("pink", x, y, FLOWER)

    def tuft(self, x, y, size, bright):
        extent = Extent(self.rng, x, y)
        v4.Plants.tuft(extent, x, y, size, bright)
        w = max(5, extent.right - extent.left + 1)
        h = max(4, y - extent.top)
        with self.tuft_volume(x, y, size * 0.8, size):
            self.draw("grass", x, y - h // 2, GRASS, w, h, x % 2)

    def rosette(self, x, y, h):
        extent = Extent(self.rng, x, y)
        v4.Plants.rosette(extent, x, y, h)
        with self.tuft_volume(x, y, h, h):
            self.draw("herb", x, y - h // 2, ROSETTE, round(h * 1.65), y - extent.top, x % 2)

    def fern(self, x, y, h):
        with self.tuft_volume(x, y, h + 1, h):
            self.draw("fern", x, y - h // 2, FERN, 2 * h, h, x % 2)

    def flowers(self, x, y, name):
        # Keep the foreground blossoms in the opening between two canes.
        if (x, y) == (454, 416):
            x, y = 447, 422
        self.rosette(x, y, 8)
        h = 14 if name == "lily" else 11
        with self.tuft_volume(x, y, 8, h):
            for dx, dy in [(-6, 3), (5, 2), (0, -1)]:
                u, v = x + dx, y - h + dy + self.rng.randint(-1, 1)
                self.clump("herb", (x + u) / 2, (y + v) / 2, 4, h / 2)
                v4.Plants.line(self, x, y, u, v, PALETTES["herb"][2])
                self.draw(name, u, v, LILY if name == "lily" else FLOWER)

    def bamboo(self):
        p = self.p
        self.allowed = self.space | (p.is_kind("wall") & (p.pos[:, :, 2] < 0.45))
        self.reed = True
        stands = [(8.93, 3.74, 0.75), (13.76, 11.31, 0.61), (4.91, 12.82, 0.64)]
        # Stagger the heights, node intervals and branch sides. Leave windows
        # between the canes through which the slope and shadows remain visible.
        stems = [
            (-24, -8, 125, 8),
            (-12, -5, 153, 9),
            (-3, 1, 105, 7),
            (6, 1, 134, 8),
            (15, 6, 115, 7),
            (24, 11, 97, 9),
        ]
        for stand, (a, b, scale) in enumerate(stands):
            x, y = self.project((a, -b, -0.74))
            root = self.depth - 0.098
            for j, (dx, lean, length, step) in enumerate(stems):
                self.form += 1
                h = round(length * scale)
                sign = -1 if j % 2 == 0 else 1
                if stand == 0:
                    h = min(h, 104)
                elif stand == 1:
                    lean -= 3
                elif stand == 2:
                    h = min(h, 80 - j * 4)
                base = root + (j % 3 - 1) * 0.043

                axis = [x + dx + round(lean * (i / h) ** 1.4) for i in range(h)]

                for i in range(h):
                    self.depth = base - i * 0.0115
                    u, v = axis[i], y - i
                    if i % step == 0:
                        mid = i + min(step, h - i) // 2
                        center = axis[mid] + 0.5
                        dome = Dome(
                            center,
                            y - mid,
                            1.6,
                            step * 0.6,
                            1.35,
                            self.anchor - (mid - i) * 0.0115,
                            0.58,
                        )
                        self.casters.append(dome)
                        self.clump("culm", center, y - mid, 1.5, step * 0.6, dome)
                    node = i % step
                    for side in (0, 1):
                        mark = -1 if node == 0 else 1 if node == 1 else 1 - side
                        self.put(u + side, v, PALETTES["bamboo"][2], mark)
                for height, turn in [(0.54 + 0.05 * (j % 3), sign), (0.80, -sign), (1, sign)]:
                    i = round(h * height / step) * step if height < 1 else h - 1
                    u, v = axis[i], y - i
                    self.depth = base - i * 0.0115 - 0.062
                    # Attach a pair of fans to a node rather than scattering
                    # individual blades across the gaps between stalks.
                    reach = turn * (8 + j % 3 if height < 1 else 6)
                    end = u + reach
                    self.form += 1
                    self.clump("twig", u + reach / 2, v - 2, 5, 3)
                    v4.Plants.line(self, u, v, end, v - 4, PALETTES["bamboo"][2])
                    for k, (cx, cy) in enumerate([(end, v - 3), (u - turn * 3, v - 5)]):
                        if k and height < 1:
                            continue
                        self.casters.append(Dome(cx, cy, 5, 2.1, 1.6, self.anchor))
                        self.draw("bamboo", cx, cy, FANS[(j + k + i) % len(FANS)], flip=turn < 0)
        self.reed = False

    def small_patches(self):
        # The remaining 3D moss, basket herbs and lotus pads have many faces
        # per clump. Keep their original depth and normals, grouping by island.
        groups = np.array([item[0] for item in self.domains])[self.ids]
        for name, area in [
            ("herb", self.p.plant & ~self.mask & ~self.reserved),
            ("lotus", self.mask & (groups == "lotus")),
            ("litter", self.mask & (groups == "litter")),
        ]:
            remaining = set(zip(*np.where(area)))
            while remaining:
                points = [remaining.pop()]
                for y, x in points:
                    for a, b in px.NEIGHBORS:
                        pt = y + a, x + b
                        if pt in remaining:
                            remaining.remove(pt)
                            points.append(pt)
                y, x = np.array(points).T
                self.clump(
                    name,
                    x.mean(),
                    y.mean(),
                    np.ptp(x) / 2 + 1,
                    np.ptp(y) / 2 + 1,
                    Dome(0, 0, 1, 1, 1, 0),
                )
                self.ids[y, x] = len(self.domains) - 1
                self.mask[y, x] = True
                self.rgb[y, x] = PALETTES[name][2]
                if name != "litter":
                    self.lip[y, x] = (x - x.mean()) * 0.45 + (y - y.mean()) < -0.13 * np.ptp(y)

    def outlines(self):
        self.small_patches()
        groups = np.array([item[0] for item in self.domains])
        names = np.where(np.isin(groups, ["culm", "twig"]), "bamboo", groups)
        self.species = names
        self.mask &= ~px.isolated(self.mask)
        body = self.mask & (groups[self.ids] != "gravel")
        # Reserve a pixel on the dry side of the waterline for the silhouette.
        safe = ~(self.reserved | border(self.reserved))
        body &= safe
        body &= ~orphan(self.ids, body)
        self.mask &= body | (groups[self.ids] == "gravel")
        self.mask &= ~px.isolated(self.mask)
        body &= self.mask
        self.p.plant[:] = False

        # Close subpixel cracks before tracing. A two-pixel slot between two
        # silhouettes should have one shared stroke, not two parallel strokes.
        for _ in range(32):
            outer = border(body)
            blocks = px.blocks(outer)
            fill = px.isolated(~body)
            if not (blocks.any() or fill.any()):
                break
            y, x = np.where(blocks)
            count = sum(px.shift(body, d).astype(np.int8) for d in px.NEIGHBORS)
            count[~safe] = -1
            ys, xs = y + np.array([[0], [0], [1], [1]]), x + np.array([[0], [1], [0], [1]])
            best = count[ys, xs].argmax(axis=0)
            fill[y + best // 2, x + best % 2] = True
            for d in rp.CARDINAL:
                take = fill & px.shift(body, d)
                for layer in (self.ids, self.z, self.rgb, self.lip):
                    layer[take] = px.shift(layer, d)[take]
                fill[take] = False
                self.mask[take] = True
            body = self.mask & (groups[self.ids] != "gravel")
        assert not px.blocks(outer).any() and not self.reserved[outer | body].any()

        ink, crease, rim, _ = self.b.lines
        ink[body | self.p.fog.mask] = False
        crease[self.p.fog.mask] = False
        # An exterior owns the full contour. Within a crown mark only the
        # underside of the foreground spray, leaving upper joins open.
        owner = self.ids
        form = np.array(self.forms)[owner]
        species = names[owner]
        cane = np.isin(groups[owner], ["culm", "twig", "bamboo"])
        color_id = np.full_like(owner, -1)
        seam = np.zeros_like(body)
        for d in rp.CARDINAL:
            neighbor = px.shift(owner, d)
            adjacent = px.shift(body, d)
            color_id[outer & adjacent] = neighbor[outer & adjacent]
            split = (species != names[neighbor]) | (cane & (form != px.shift(form, d)))
            split |= np.isin(species, list(v4.BLOOM)) & (neighbor != owner)
            split |= np.isin(species, list(v4.RAMPS)) & (form != px.shift(form, d))
            split |= (species == "bamboo") & (groups[neighbor] == "bamboo") & (neighbor != owner)
            front = px.shift(self.z, d) < self.z
            front |= (px.shift(self.z, d) == self.z) & (neighbor > owner)
            shared = body & adjacent & front
            seam |= shared & split
            if d in ((1, 0), (0, 1)):
                seam |= shared & ~split & (neighbor != owner) & np.isin(species, list(v4.RAMPS))
        seam = px.thin(seam)
        seam &= ~px.isolated(seam)
        # Protect the entire outer ring. A collision with a pre-existing
        # architectural line or an interior crease can only trim the latter.
        union = np.pad(outer | ink | seam, 1)
        for y, x in zip(*np.where(px.blocks(union))):
            if not union[y : y + 2, x : x + 2].all():
                continue
            options = [
                (y + a, x + b)
                for a, b in ((0, 0), (1, 0), (0, 1), (1, 1))
                if not outer[y + a - 1, x + b - 1]
            ]
            point = max(
                options, key=lambda pt: (px.removable(union, *pt), seam[pt[0] - 1, pt[1] - 1])
            )
            union[point] = False
        ink[:] = union[1:-1, 1:-1]
        ink &= ~px.isolated(ink)
        seam &= ink
        # If cutting a separator would strand a single sample, retain the
        # fill and omit that separator at the narrowest part of the join.
        for _ in range(4):
            lost = orphan(owner, body & ~ink)
            if not lost.any():
                break
            for d in rp.CARDINAL:
                restore = seam & px.shift(lost, d) & (owner == px.shift(owner, d))
                ink[restore] = seam[restore] = False
            ink &= ~px.isolated(ink)
            seam &= ink
        ink[seam & px.isolated(outer | seam)] = False
        ink &= ~px.isolated(ink)
        seam &= ink
        color_id[seam] = owner[seam]
        self.fill = body & ~ink
        self.edge = color_id >= 0
        self.ink_id = color_id[self.edge]
        crease[body | ink] = rim[body | ink] = False
        assert not px.blocks(ink).any() and not px.isolated(ink).any()
        assert not (outer & ~ink).any() and not orphan(owner, self.fill).any()
        print(
            "Solid foliage, strokes, interior",
            self.fill.sum(),
            self.edge.sum(),
            seam.sum(),
            flush=True,
        )

    def transfer(self):
        super().transfer()
        self.p.plant |= self.fill
        assert not px.isolated(self.edge).any()
        assert not px.isolated(self.p.plant).any()


def border(mask):
    return ~mask & np.logical_or.reduce([px.shift(mask, d) for d in rp.CARDINAL])


def orphan(ids, mask):
    padded = np.pad(np.where(mask, ids, -1), 1, constant_values=-1)
    linked = np.logical_or.reduce([padded == np.roll(padded, d, (0, 1)) for d in rp.CARDINAL])
    return mask & ~linked[1:-1, 1:-1]
