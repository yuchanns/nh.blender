"""Light the full native plate before the unchanged water, mist and fire passes."""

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
from render import anim, color, mix, px, rp
from render_v4 import cells
from vegetation_v5 import Grove, Plants, albedo

REVIEW = Path("/private/tmp/xian5_review")
KEY = rp.unit(np.array([-0.755, -0.212, 1.13], np.float32))


def contact(p):
    # Only short, above-tangent separations contribute. A foreground branch
    # many cells away must not darken a distant wall in screen space.
    natural = p.plant | p.is_kind("pine maple ginkgo stem gravel") | p.is_mat("rock")
    obscured = np.zeros_like(p.depth)
    for dy, dx in (*rp.CARDINAL, (1, 1), (-1, 1), (1, -1), (-1, -1)):
        horizon = np.zeros_like(p.depth)
        for radius in (1, 3, 6):
            offset = dy * radius, dx * radius
            delta = np.roll(p.pos, offset, axis=(0, 1)) - p.pos
            distance = np.linalg.norm(delta, axis=2)
            other = np.roll(natural, offset, axis=(0, 1))
            valid = (natural | other) & (distance < 0.32)
            valid &= (p.rows - offset[0] >= 0) & (p.rows - offset[0] < rp.H)
            valid &= (p.cols - offset[1] >= 0) & (p.cols - offset[1] < rp.W)
            height = rp.dot(delta, p.n) - 0.003
            angle = height / np.maximum(distance, 0.001)
            horizon = np.maximum(horizon, np.where(valid, angle * (1 - distance / 0.32), 0))
        obscured += horizon
    return np.clip(1 - 0.227 * obscured, 0.42, 1)


def sky_cover(p, bare):
    # Near-field AO misses high branches. Probe the upper hemisphere for
    # the part of the sky that was open before inserting the foliage.
    blocked = np.zeros_like(p.depth)
    for x, y in [
        (0, 0),
        (-0.5, 0.22),
        (-0.8, 0),
        (-0.43, -0.44),
        (-0.96, -0.4),
        (0.56, -0.4),
        (0.4, 0.48),
        (0, 0.73),
    ]:
        direction = rp.unit(np.array([x, y, 1.0], np.float32))
        cosine = rp.dot(p.n, direction)
        active = (cosine > 0.05) & p.live
        hit = ~p.visibility(direction, 3.4, active)
        blocked += cosine * hit * bare.visibility(direction, 3.4, hit)
    return np.round(np.clip(blocked / 5, 0, 1) * 4) / 4


def leaves(p, base, nl, sun):
    mask = p.plant
    up = np.clip(0.5 + 0.5 * p.n[mask, 2], 0, 1)
    core = np.clip(1 - 1.45 * p.inside[mask] - 0.31 * (1 - up), 0.46, 1)
    wrap = np.clip(0.38 + 0.62 * nl[mask], 0, 1)
    incident = wrap * core * (0.13 + 0.87 * sun[mask])
    band = np.digitize(incident, [0.19, 0.46, 0.74])
    light = np.array([0.0, 0.34, 0.68, 1.0])[band]
    sky = [0.43, 0.50, 0.67] + up[:, None] * [0.23, 0.24, 0.19]
    lit = base[mask] * (sky + light[:, None] * [0.66, 0.54, 0.31]) + [4, 5, 9]
    lit *= (core * (0.62 + 0.38 * p.ao[mask]))[:, None]
    # Thin bamboo blades transmit more diffuse skylight in a dense stand.
    thin = p.group[mask] == "bamboo"
    lit[thin] += base[mask][thin] * (0.11 * up[thin, None])
    back = np.clip(-nl[mask] * 2.2, 0, 1) * p.fringe[mask] * sun[mask]
    lit += back[:, None] * [30, 27, 5]
    return lit


def lamp(p, base, center, radius, strength, tint):
    v = np.asarray(center, np.float32) - p.pos
    distance = np.maximum(0.001, np.linalg.norm(v, axis=2))
    direction = v / distance[..., None]
    nl = rp.dot(p.n, direction)
    cosine = np.maximum(0, np.where(p.plant, 0.38 + 0.62 * nl, nl))
    mask = p.live & (distance < radius * 2.3)
    visible = p.visibility(direction, distance - 0.025, mask & (cosine > 0))
    att = np.maximum(0, 1 - (distance / (radius * 2.3)) ** 2) ** 2 / (1 + (distance / radius) ** 2)
    flux = (0.23 + cosine * (0.21 + 0.79 * visible)) * strength * att * (0.6 + 0.4 * p.ao)
    return (base * 0.52 + 49) * flux[..., None] * tint


def daylight(p, base, mat, lines, geo):
    plants = Plants(p, base, lines, mat)
    plants.populate(geo)
    assert np.isfinite(p.depth).all() and np.isfinite(p.pos).all()
    assert np.allclose(np.linalg.norm(p.n, axis=2), 1, atol=0.0001)
    assert not px.blocks(lines[0]).any() and not px.isolated(lines[0]).any()
    p.ao = p.occlusion() * contact(p)
    nl = rp.dot(p.n, KEY)
    active = p.live & ((nl > 0) | p.plant)
    sun = p.visibility(KEY, 5.82, active)
    # A second visibility query isolates only the new botanical shadows.
    bare = copy(p)
    bare.tree = geo.shadow
    cast = bare.visibility(KEY, 5.82, active & ~sun) & ~sun
    # Remove pinpoints in the new cast shadows, preserving existing shadow
    # edges and small openings in the foliage itself.
    pin = px.isolated(cast) & ~p.plant
    sun[pin] = True
    cast[pin] = False
    canopy = sky_cover(p, bare)
    shadow = cast & ~lines[0] & ~lines[1]
    for kind in ("cliffs", "floor", "trail", "wall", "roof", "plant"):
        assert (shadow & p.is_kind(kind)).any(), f"No botanical shadows on {kind}"
    assert (p.plant & sun).any() and (p.plant & ~sun & ~cast).any()
    assert np.isfinite(p.ao).all() and 0 <= p.ao.min() < p.ao.max() <= 1.0001
    print(
        "Caster hits by visible receiver",
        np.unique(p.kind[shadow], return_counts=True),
        flush=True,
    )
    print("Foliage sun / shade", (p.plant & sun).sum(), (p.plant & ~sun).sum(), flush=True)
    strength = (0.151 + 0.849 * sun) * np.maximum(0, nl)
    ambient = [0.773, 0.782, 0.891] + strength[..., None] * [0.473, 0.43, 0.286]
    rgb = (base * ambient + [6, 6, 10]) * (0.681 + 0.319 * p.ao[..., None])
    rgb[p.is_kind("floor earth") & ~sun] *= [0.845, 0.898, 0.957]
    rgb[cast & ~p.plant & ~p.is_kind("floor earth")] *= [0.74, 0.826, 0.94]
    rgb[p.is_kind("stem")] += base[p.is_kind("stem")] * [0.09, 0.14, 0.08]
    rgb[p.plant] = leaves(p, base, nl, sun)
    rgb *= 1 - canopy[..., None] * [0.38, 0.28, 0.15]
    pane = p.is_mat("pane")
    rgb += rp.d.blur(pane[..., None] * np.array([255.0, 193.0, 87.0]), 5) * 0.185
    pit = p.is_kind("stairs_down cave")
    rgb[pit] = mix(rgb[pit], color("0d1126"), -1.99 * p.pos[pit, 2])
    rgb[p.is_kind("cave") & p.is_mat("black")] = color("101328")
    for pos in geo.springs:
        rgb += lamp(p, base, pos, 0.661, 0.39, (0.106, 0.847, 1))
    flat = p.is_mat("pane spray foam fire hot ember")
    rgb[flat] = base[flat]
    rgb[p.is_kind("cliffs")] *= [0.704, 0.776, 0.807]
    responses = {}
    leaf_flux = np.zeros_like(p.depth)
    for owner, (center, radius, power) in geo.lights.items():
        u, v = p.project(center)
        r2 = (p.cols - u) ** 2 + (p.rows - v) ** 2
        response = lamp(p, base, center, radius, power, (1, 0.506, 0.152))
        leaf_flux = np.maximum(leaf_flux, response[..., 0])
        response += np.exp(-r2[..., None] / (12.1 * radius) ** 2) * [53, 23, 4]
        valid = ((r2 < 51**2) | p.plant) & (mat == 0) & ~lines[0] & ~lines[1]
        loc = np.where(valid & (response.max(axis=2) > 0.68))
        responses[owner] = loc, response[loc]
        rgb[loc] += response[loc]
        print("Leaf receivers", owner, p.plant[loc].sum(), flush=True)
    p.lamp_leaves = p.plant & (p.owner < 0) & (leaf_flux > 1) & ~lines[0] & ~lines[1]
    assert p.lamp_leaves.any(), "No nearby leaves receive lamp light before bloom"
    rgb = np.minimum(rgb, 220) + 38 * (1 - np.exp(-np.maximum(0, rgb - 220) / 38))
    for loc, flux in responses.values():
        flux *= np.clip((258 - rgb[loc]) / 38, 0, 1)
    if "--preview" in sys.argv:
        proof = rp.byte(rgb * 0.42)
        proof[shadow & ~p.plant] = [255, 129, 24]
        proof[shadow & p.plant] = [40, 207, 144]
        rp.d.png(REVIEW / "shadow.png", proof)
        rp.d.png(REVIEW / "ao.png", rp.byte(p.ao[..., None] * 255))
    return rp.byte(rgb), responses


def main():
    verify.check_level()
    with (
        patch.object(render, "crop", cells),
        patch.object(render, "Mountain", Grove),
        patch.object(px, "albedo", albedo),
        patch.object(render, "daylight", daylight),
    ):
        baked = render.bake()
    scene = anim.Animation(baked)
    # Legacy animation freezes all plants, including valid lamp receivers.
    for loc, _ in baked.lights.values():
        scene.receiver[loc] = True
    scene.static = (baked.mat == 0) & ~scene.receiver
    mist = render.Mist(baked)
    mat = baked.mat.copy()
    mat[mist.mask] = 4
    print("Material counts", np.bincount(mat.ravel()), flush=True)
    if "--preview" in sys.argv:
        frame = scene.frame(0)
        mist.draw(frame, 0)
        rp.d.png(REVIEW / "preview.png", frame)
        rp.d.png(REVIEW / "base.png", baked.base)
    else:
        from verify_v5 import publish

        publish(scene, mist, mat)


if __name__ == "__main__":
    main()
