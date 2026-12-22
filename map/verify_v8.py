"""Validate the published data without importing Blender or any scene generator."""

import os
import struct
import sys
from collections import Counter

sys.dont_write_bytecode = True
try:
    import numpy as np
    from PIL import Image
except ImportError:
    # The system interpreter on the render host has neither NumPy nor Pillow.
    os.execvp(
        "uv",
        [
            "uv",
            "run",
            "--offline",
            "--no-project",
            "--python",
            "3.13",
            "--with",
            "numpy",
            "--with",
            "pillow",
            "python",
            *sys.argv,
        ],
    )

from atlas_v8 import (
    DOORS,
    JOINTS,
    OUT,
    PIXEL,
    RISE,
    SEED,
    SIDES,
    SOIL,
    UNIT,
    ZERO,
    H,
    N,
    W,
    coverage,
    frames,
    load,
    project,
    sampling,
)
from relight_v8 import (
    PAD,
    RES,
    ROWS,
    SIDE,
    Scene,
    comparison,
    field_index,
    master,
    point_shadows,
    sun_shadows,
)
from sheet_v8 import WIDTH, layout
from verify import check_level, verify_movie


def neighborhood(mask):
    m = np.pad(mask, 1)
    adjacent = [
        m[j : j + mask.shape[0], i : i + mask.shape[1]]
        for j in range(3)
        for i in range(3)
    ]
    return np.logical_or.reduce(adjacent[:4] + adjacent[5:]), np.logical_and.reduce(
        adjacent[1::2]
    )


def validate_pose(key, f):
    live = coverage(f)
    assert live.any(), key
    around, enclosed = neighborhood(live)
    assert not (live & ~around).any(), ("island", key)
    assert not (enclosed & ~live).any(), ("pinhole", key)
    assert np.array_equal(f["height"] != 0, live), key
    assert np.array_equal(f["normal"].any(axis=2), live), key
    assert not f["emission"][~live].any() and not f["albedo"][~live].any(), key
    normal = f["normal"][live].astype(np.float32) / 127.5 - 1
    assert np.allclose(np.linalg.norm(normal, axis=1), 1, atol=0.007), key


def flat_materials(meta, atlas):
    # Compare the uninked swatches on independent X, Y and Z faces.
    for uid, rgb in [
        ("stairs_up", [167, 177, 168]),
        ("stone_lamp", [167, 177, 168]),
        ("apothecary", [173, 88, 51]),
    ]:
        f = next(frames(atlas, meta["modules"][uid]))
        flat = (f["albedo"][..., :3] == rgb).all(axis=2)
        for axis in range(3):
            assert (flat & (f["normal"][..., axis] >= 254)).sum() > 10, (uid, axis)
    # The exposed bedrock sides share a single solid pigment up to the slab joint.
    for uid, m in meta["modules"].items():
        if m.get("terrain") not in DOORS:
            continue
        f = next(frames(atlas, m))
        z = (f["height"].astype(float) - meta["height_zero"]) * meta["height_scale"]
        at = (z < -0.2) & coverage(f)
        assert (f["albedo"][at, :3] == [116, 129, 138]).all(), uid


def shadow_test():
    # A 1:1 sun should double its shadow reach when the blocker doubles in height.
    field = np.zeros((SIDE, SIDE), np.float32)
    xy = np.array([[0.4, 0], [0.8, 0], [1.2, 0]], np.float32)
    z = np.zeros(len(xy), np.float32)
    for height, expected in [(0.5, [1, 0, 0]), (1.0, [1, 1, 0])]:
        field[:, PAD * RES] = height
        assert np.array_equal(
            sun_shadows(field.ravel(), xy, z, np.array([-1, 0, 1])), expected
        )
    delta = np.array([[-0.8, 0, 0.5], [-1.6, 0, 3.0], [-2.4, 0, 1.0]])
    assert np.array_equal(point_shadows(field.ravel(), xy, z, delta), [1, 0, 1])


def caster_test(meta, atlas):
    # Reproject actual isolated modules into the XY field. A lower receiver
    # must catch a longer shadow in the direction away from the key light.
    sun = np.asarray(meta["sun"]["direction"], np.float32)
    row, col = np.mgrid[-30:30, 0:80]
    points = np.column_stack((col.ravel(), row.ravel())).astype(np.float32) / RES
    field = np.empty(ROWS * SIDE, np.float32)
    for uid in (
        "vwall",
        "hwall",
        "stairs_up",
        "stone_3",
        "garden_rock",
        "facade_timber_ew",
        "facade_plaster_ns",
        "closed_door_ew",
    ):
        m = meta["modules"][uid]
        f = next(frames(atlas, m))
        r, c = np.where(coverage(f))
        normal = f["normal"][r, c].astype(np.float32) / 127.5 - 1
        cosine = normal @ sun
        assert cosine.min() < -0.2 and cosine.max() > 0.65, uid
        height = (f["height"][r, c].astype(float) - ZERO) * UNIT
        u, v = m["anchor"]
        a = (c + 0.5 - u) / 71
        b = (r + 0.5 - v + RISE * height) / 35.5
        field.fill(-10)
        np.maximum.at(field, field_index(b + a, b - a), height)
        z = np.full(len(points), SOIL if uid == "stone_3" else 0, np.float32)
        top = sun_shadows(field, points, z, sun)
        lower = sun_shadows(field, points, z - 0.4, sun)
        assert top.any() and lower.any(), uid
        assert points[lower, 0].max() > points[top, 0].max() + 0.15, uid


def validate_atlas(meta, atlas):
    for k, (bits, mode) in zip(PIXEL.names, [(8, 6), (8, 2), (16, 0), (8, 2)]):
        with (OUT / meta["buffers"][k]).open("rb") as source:
            header = source.read(26)
        assert struct.unpack(">IIBB", header[16:]) == (*meta["size"], bits, mode)
    assert set(np.unique(atlas["albedo"][..., 3])) == {0, 255}
    assert meta["loop_frames"] == 36 and meta["fps"] == 12
    assert meta["projection"]["crop"] == [59, 3, 77, 15]
    assert meta["projection"]["native_size"] == [800, 450]
    assert "placements" not in meta and "lights" not in meta
    modules = meta["modules"]
    lookup = meta["terrain_map"]
    assert set(lookup["wall"]) == set(JOINTS) and len(JOINTS) == 11
    assert set(lookup["room_lit"]) == {"timber", "earth", "stone"}
    assert lookup["room_lit"] == lookup["room_dark"]
    assert all(set(lookup[d]) == {"NS", "EW"} for d in DOORS)
    assert {
        "stairs_up",
        "stairs_down",
        "fountain",
        "stone",
        "corridor",
    } <= lookup.keys()
    mapped = set()
    for kind, group in lookup.items():
        for key, ids in group.items():
            assert 1 <= len(ids) <= 4
            for uid in ids:
                m = modules[uid]
                assert m["terrain"] == ("room_lit" if kind == "room_dark" else kind)
                assert m.get("orientation", m.get("room_material", "default")) == key
                if kind == "wall":
                    assert m["joint"] == JOINTS[key]
                assert m["footprint"] == [1, 1] and set(m["phases"]) == {"1", "2", "3"}
                mapped.add(uid)
        if kind != "wall":
            assert sum(map(len, group.values())) <= 4
    assert mapped == {k for k, m in modules.items() if "terrain" in m}
    props = {m.get("prop") for m in modules.values()}
    assert {
        "crate",
        "jar_clay",
        "jar_jade",
        "jar_ivory",
        "jar_lime",
        "basket",
        "flagstone",
        "candle",
        "paper_lamp",
        "stone_lamp",
        "apothecary",
        "pine",
        "ginkgo",
        "maple",
        "grass",
        "bamboo",
        "fern",
        "jade",
        "box",
        "herb",
        "flowers_lily",
        "flowers_white",
        "flowers_red",
        "flowers_pink",
        "lotus",
        "steps",
        "basin",
        "mist",
        "garden_rock",
        "litter",
        "gravel",
    } <= props
    counts = Counter()
    used = np.zeros(atlas.shape, bool)
    for uid, m in modules.items():
        assert m["height_scale"] == meta["height_scale"] == UNIT
        assert m["height_zero"] == meta["height_zero"] == ZERO
        assert set(m["edges"]) == set(SIDES)
        assert uid == m["id"] and len(m["footprint"]) == 2 and min(m["footprint"]) > 0
        assert m["fps"] == (12 if m["frame_count"] == N else 0)
        assert "cell" not in m
        counts["animated"] += int(m["frame_count"] == N)
        for phase in range(4 if "phases" in m else 1):
            s = sampling(m, phase)
            assert len(s["anchor"]) == 2
            if "phases" in m:
                origin = np.array(project(phase, 0)) - s["anchor"]
                assert np.max(abs(origin - np.rint(origin))) < 1e-5
            poses = list(frames(atlas, s))
            assert len(poses) == m["frame_count"] and len(poses) in (1, N)
            assert len({p.shape for p in poses}) == 1
            checked = set()
            for i, rect in enumerate(s["rects"]):
                if tuple(rect) in checked:
                    continue
                x, y, w, h = rect
                assert 0 < x < x + w < atlas.shape[1] and 0 < y < y + h < atlas.shape[0]
                assert not used[y : y + h, x : x + w].any(), uid
                used[y : y + h, x : x + w] = True
                checked.add(tuple(rect))
                validate_pose((uid, phase, i), poses[i])
                if poses[i]["emission"].any():
                    assert m.get("prop") in {
                        "stone_lamp",
                        "paper_lamp",
                        "candle",
                        "basin",
                    } or uid.startswith(("facade_timber", "corner_timber")), uid
                if uid == "mist":
                    red = poses[i]["albedo"][coverage(poses[i]), 0]
                    assert all(str(r) in m["opacity_by_red"] for r in np.unique(red))
            counts["rects"] += len(checked)
            counts["frames"] += len(poses)
            if len(poses) == 1:
                continue
            assert len(checked) > 1, uid
            changes = {
                k
                for k in PIXEL.names
                if any(not np.array_equal(f[k], poses[0][k]) for f in poses[1:])
            }
            if m.get("prop") == "paper_lamp":
                assert changes == {"emission"}
            elif uid in ("candle", "fountain"):
                assert changes == set(PIXEL.names), uid
            else:
                assert changes == {"albedo", "normal", "height"}, uid
            if "wind" in m.get("animation", []):
                for i, f in enumerate(poses):
                    prior = coverage(poses[i - 1])
                    near, _ = neighborhood(prior)
                    assert not (coverage(f) & ~prior & ~near).any(), (
                        "wind step",
                        uid,
                        i,
                    )
    assert not atlas[~used].view("u1").any()
    flat_materials(meta, atlas)
    print(
        "Atlas",
        meta["size"],
        len(modules),
        "modules",
        dict(counts),
        "binary coverage, aligned channels, uniform pigments",
        flush=True,
    )


def validate_joins(meta, atlas):
    # Independent analytic probes through the floor, exposed bank and rail.
    # Probe both orders of every allowed pair on both axes at all sample phases.
    pairs = sum(
        probe_pairs(meta, atlas, phase, face, opposite)
        for phase in range(4)
        for face, opposite in [("E", "W"), ("S", "N")]
    )
    print("Terrain seam probes", pairs, "ordered pairs and sample phases", flush=True)


def probe_pairs(meta, atlas, phase, face, opposite):
    modules = meta["modules"]
    ids = [uid for uid, m in modules.items() if "terrain" in m]
    pairs = 0
    dx, dy = SIDES[face]
    u, v = project(phase, 0)
    r, c = np.mgrid[-21:53, -56:57]
    row, col = r + round(v), c + round(u)
    a = (col + 0.5 - u) / 71

    def probe(height):
        b = (row + 0.5 - v + RISE * height) / 35.5
        return (b + a) * dx + (b - a) * dy, (b - a) * dx + (b + a) * dy

    def read(uid, step):
        x, y = phase + step * dx, step * dy
        s = sampling(modules[uid], (x + y) % 4)
        f = next(frames(atlas, s))
        left, top = np.rint(np.array(project(x, y)) - s["anchor"]).astype(int)
        h, w = f.shape
        sub = np.zeros(r.shape, PIXEL)
        valid = (row >= top) & (row < top + h) & (col >= left) & (col < left + w)
        sub[valid] = f[row[valid] - top, col[valid] - left]
        if "underlay" in modules[uid]:
            floor = read("floor_timber", step)
            take = floor["height"] > sub["height"]
            sub[take] = floor[take]
        return sub

    front = {uid: read(uid, 0) for uid in ids}
    back = {uid: read(uid, 1) for uid in ids}
    tests = []
    for z, radius, width in [
        (SOIL, 0.19, 0.48),
        (0, 0.038, 0.48),
        (0.3485, 0.07, 0.05),
    ]:
        along, cross = probe(z)
        tests.append((np.abs(along - 0.5) < radius) & (np.abs(cross) < width))
    assert all(t.any() for t in tests)
    for i, p in front.items():
        edge = modules[i]["edges"][face]
        for j, q in back.items():
            other = modules[j]["edges"][opposite]
            if other not in meta["compatible_edges"][edge]:
                continue
            pairs += 1
            key = (phase, face, i, j)
            depths = np.maximum(p["height"], q["height"])
            assert depths[tests[0]].min() >= ZERO + round(SOIL / UNIT), key
            if "bank" not in (edge, other):
                assert depths[tests[1]].min() >= ZERO, key
            if edge == other == "joint":
                assert depths[tests[2]].min() >= ZERO + round(0.3485 / UNIT), key
            # No buried side face, emissive fringe or normal break
            # may enter the top surface of a flat continuous seam.
            smooth = {"room_lit", "corridor"}
            if modules[i]["terrain"] in smooth and modules[j]["terrain"] in smooth:
                pick = tests[1]
                assert (depths[pick] == ZERO).all(), key
                samples = np.where((p["height"] > q["height"])[pick], p[pick], q[pick])
                assert (samples["normal"][:, 2] == 255).all() and not samples[
                    "emission"
                ].any(), key
                assert (samples["albedo"][:, 3] == 255).all(), key
    return pairs


def validate_level(scene):
    l = scene.layout
    modules = scene.meta["modules"]
    total = 0
    for (x, y), uid in l.terrain.items():
        c = l.cells[x, y]
        key = "room_lit" if c["terrain"] == "room_dark" else c["terrain"]
        m = modules[uid]
        assert key == m["terrain"] and c.get("orientation") == m.get("orientation")
        if scene.whole or (0 <= x < 19 and 0 <= y < 13):
            total += 1
        for f, o in (("E", "W"), ("S", "N")):
            dx, dy = SIDES[f]
            neighbor = l.terrain.get((x + dx, y + dy))
            if neighbor:
                assert (
                    modules[neighbor]["edges"][o]
                    in scene.meta["compatible_edges"][m["edges"][f]]
                ), (x, y, uid, neighbor)
    assert total == (1680 if scene.whole else 247)
    if scene.whole:
        assert len(l.rooms) > 0 and len(l.lights) >= len(l.rooms)
    else:
        pos = np.asarray([p["position"] for p in l.lights])
        expected = [
            [13, 5, 0.21],
            [3, 7.326, 1.289],
            [11.266342, 2, 1.087427],
            [6, 11, 0.77805],
        ]
        assert np.allclose(pos, expected, atol=1e-5, rtol=0)
        assert np.allclose(
            scene.sun,
            np.array([-0.755, 0.212, 1.13]) / np.linalg.norm([-0.755, 0.212, 1.13]),
        )
    print(
        "Level",
        l.seed,
        total,
        "terrain cells",
        len(l.lights),
        "point lights",
        flush=True,
    )


def validate_master(scene, out, z, field, index):
    suffix = f"_seed{SEED}" if scene.whole else ""
    live = coverage(out)
    # Test the projected low plane across the full level, including the
    # reserved column. Outside this diamond only overhangs are expected.
    if scene.whole:
        for start in range(0, scene.h, 100):
            r, c = np.mgrid[start : min(start + 100, scene.h), : scene.w]
            wx, wy = scene.xy(r, c, SOIL)
            inside = (wx > -0.5) & (wx < 79.5) & (wy > -0.5) & (wy < 20.5)
            assert live[r[inside], c[inside]].all()
    else:
        assert live.all()
    r, c = np.where(live)
    x, y = scene.xy(r, c, z[r, c])
    u, v = project(x, y, z[r, c])
    delta = scene.origin - project(0, 0)
    assert np.allclose(u + delta[0], c + 0.5, atol=0.001, rtol=0)
    assert np.allclose(v + delta[1], r + 0.5, atol=0.001, rtol=0)
    albedo = scene.haze(out["albedo"][..., :3].copy(), index)
    lit = scene.haze(scene.illuminate(index, out, z, field), index)
    assert 1000 < scene.shade.sum() < live.sum() / 2
    for name, frame in (("reassembly", albedo), ("relight", lit)):
        frame[~live] = [17, 26, 39]
        with Image.open(OUT / f"xian8_{name}{suffix}.png") as image:
            assert image.size == (scene.w * 2, scene.h * 2)
            assert np.array_equal(master(frame), np.asarray(image))
    if not scene.whole:
        sheet = np.asarray(Image.open(OUT / "xian8_relight_compare.png"))
        assert np.array_equal(sheet, comparison(master(lit)))
        old = np.asarray(Image.open(OUT / "xian7_compare.png").convert("RGB"))
        assert np.array_equal(sheet[:480], old[480:])
    print(
        "Reconstruction",
        scene.w,
        scene.h,
        "covered",
        live.sum(),
        "sun shadows",
        scene.shade.sum(),
        flush=True,
    )


def validate_scene(scene):
    validate_level(scene)
    first, previous = None, None
    for i in [0] if scene.whole else range(N + 1):
        out, z, field = scene.assemble(i, shadows=i in (0, N))
        if not scene.whole:
            assert out.shape == (H, W) and coverage(out).all()
        if i in (0, N):
            validate_master(scene, out, z, field, i)
            if i == 0:
                first = out
            else:
                assert np.array_equal(out, first)
        if previous is not None:
            assert not np.array_equal(out, previous)
        previous = out


def validate_sheet(meta):
    with Image.open(OUT / "xian8_atlas_sheet.png") as im:
        assert im.size == (
            WIDTH * 2,
            2 * max(y + h + 42 for _, y, _, h, _ in layout(meta)),
        )
        for y in range(0, im.height, 256):
            block = np.array(im.crop((0, y, im.width, min(y + 256, im.height))))
            assert np.array_equal(block[::2], block[1::2])
            assert np.array_equal(block[:, ::2], block[:, 1::2])


def main():
    check_level()
    meta, atlas = load(OUT)
    validate_atlas(meta, atlas)
    validate_joins(meta, atlas)
    shadow_test()
    caster_test(meta, atlas)
    validate_scene(Scene(meta, atlas))
    validate_scene(Scene(meta, atlas, whole=True))
    validate_sheet(meta)
    verify_movie(OUT / "xian8_relight_loop.mp4")
    print("xian8 checks passed")


if __name__ == "__main__":
    main()
