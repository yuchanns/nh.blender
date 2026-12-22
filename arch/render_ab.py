"""Render both plates with Blender 5.3 and its bundled NumPy.

taskpolicy -a /Applications/Blender.app/Contents/MacOS/Blender --background --python shots/nh-blender/render_ab.py
"""

from functools import partial
from importlib.util import module_from_spec, spec_from_file_location
from math import radians
from pathlib import Path
from tempfile import TemporaryDirectory

import bpy
import numpy as np
from mathutils import Vector

OUT = Path(__file__).resolve().parent
# Load the seeded builders without invoking their render or export entry points.
spec = spec_from_file_location("dungeon", OUT / "build_dungeon.py")
dungeon = module_from_spec(spec)
spec.loader.exec_module(dungeon)
scene = dungeon.scene
INK = "2c1b24"
BACKDROP = "494465"

# Specify all three display colors independently. Multiplying by a common
# shadow color would desaturate the greens and turn the warm masonry grey.
RAMPS = {
    "sand": "ba7252 d99c5d ffd38f",
    "clay": "975044 c67b4c eaa661",
    "honey": "ac6544 dd9350 f5bc6e",
    "trim": "bc7957 f1b975 ffe3a2",
    "grout": "965343 b67656 ca8c5f",
    "sand_joint": "a3634d b97b4f cc9158",
    "ochre": "a15b48 c88449 e7a555",
    "paver": "ab6349 d7904d eeb76a",
    "slate": "656895 8099bf a2c3e0",
    "slate2": "5d618d 7486b1 95b2d2",
    "blue": "656395 87a4cb b3d3e7",
    "edge": "7a7fa9 a6bbd9 d1ebf1",
    "deep": "56507a 66648e 8294ba",
    "basalt": "393051 4c4265 625575",
    "rock": "4b4166 675a81 85789a",
    "mortar": "53547d 747eaa 91a8c9",
    "lime": "7c86a6 bdd6d3 ebf9dc",
    "ivory": "ba9291 f4d6ac fff6da",
    "wax": "cf886a ffd594 fffad1",
    "black": "35223a 49304a 624556",
    "wood": "592835 8c4431 ad5832",
    "nut": "702d2e a94d2a d57b3a",
    "oak": "914934 cb7239 f5a452",
    "lightwood": "9e573c e4974e ffd488",
    "velvet": "801938 ab1e37 cd3040",
    "wine": "591b35 881535 b32240",
    "red": "99213c de3942 ff7256",
    "paper": "c49071 f4ce93 fff1bc",
    "book": "2e3655 315b86 498daf",
    "jade": "214058 196569 2aa295",
    "moss": "216249 45973f 82c742",
    "leaf": "44803a 84c337 b3df4e",
    "fir": "194d47 257a49 479b44",
    "shadow": "21434c 216349 33894c",
    "fern": "1d654a 339541 6ec24c",
    "sunleaf": "6b9d37 a9d840 dff473",
    "silhouette": "25414a 296052 39835f",
    "bread": "ad5a35 e68e3e ffc264",
    "leather": "723045 ad4b36 dd794b",
    "iron": "39263c 574058 826178",
    "gold": "c56c26 ffbb30 fff08a",
    "brass": "a54d29 e78a30 ffd05b",
    "bronze": "833738 c55e2e ee9d3d",
    "silver": "888baa c6dbef f6ffff",
    "patina": "28566b 319f9a 70d9b8",
    "ember": "ff4a20 ff661b ff7e24",
    "fire": "ff9e14 ffb914 ffd639",
    "hot": "fff779 ffff9d fffff2",
    "star": "ffe478 fff29d fffcd8",
    "water": "0a79a8 069fbf 1acee6",
    "glint": "d4ffff f3ffff ffffff",
    "spray": "47dbe9 73f7fc b5ffff",
    "foam": "9dfbff c9ffff ffffff",
    "brew": "8ddd36 b1f64c e7ff79",
    "spore": "dbff79 eaff9d ffffcd",
    "cap": "43bdac 7df8cb c7ffdb",
    "pane": "71ccdc a0f3e0 dcfff3",
    "sky": "fffdaa fffdd1 fffff2",
    "amethyst": "723090 ac53de e99bff",
    "ruby": "b9214c f03957 ff8983",
    "cordial": "bb204b f73750 ff9182",
    "tonic": "077b9c 15cbcc 80fff3",
    "marine": "12698c 149db5 34ece6",
    "mint": "168668 53d481 afffa2",
    "amber": "c55121 ffa426 ffe55d",
    "glass": "176888 3cbec4 9cf8eb",
    "elixir": "55bd5e 9be755 e7ff90",
    "wisp": "bffda4 ddffbc fbffdb",
    "cliff": " ".join([BACKDROP] * 3),
}


def materials():
    for name, colors in RAMPS.items():
        mat = dungeon.mats[name] = bpy.data.materials.new(name)
        tree = mat.node_tree
        tree.nodes.clear()
        new, link = tree.nodes.new, tree.links.new
        diffuse = new("ShaderNodeBsdfDiffuse")
        diffuse.inputs[0].default_value = (1, 1, 1, 1)
        light = new("ShaderNodeShaderToRGB")
        link(diffuse.outputs[0], light.inputs[0])
        ramp = new("ShaderNodeValToRGB")
        ramp.color_ramp.interpolation = "CONSTANT"
        stops = ramp.color_ramp.elements
        stops[1].position = 0.82
        stops.new(0.39)
        for stop, color in zip(stops, colors.split(), strict=True):
            stop.color = (*dungeon.rgb(color), 1)
        contact = new("ShaderNodeAmbientOcclusion")
        contact.inputs["Distance"].default_value = 0.22
        shade = new("ShaderNodeMath")
        shade.operation = "MULTIPLY"
        link(light.outputs[0], shade.inputs[0])
        link(contact.outputs["AO"], shade.inputs[1])
        link(shade.outputs[0], ramp.inputs[0])
        contact.location = (270, -220)
        shade.location = (490, -220)
        paint = new("ShaderNodeEmission")
        link(ramp.outputs[0], paint.inputs[0])
        output = new("ShaderNodeOutputMaterial")
        link(paint.outputs[0], output.inputs["Surface"])
        for index, node in enumerate((diffuse, light, ramp, paint, output)):
            node.location.x = index * 275


def lighting():
    world = scene.world = bpy.data.worlds.new("Open skylight")
    bg = world.node_tree.nodes["Background"]
    bg.inputs[0].default_value = (0.91, 0.91, 1, 1)
    bg.inputs[1].default_value = 0.21
    # The embedded practicals only lift nearby surfaces into the next band.
    for source in bpy.data.lights:
        source.energy *= 0.35
        source.use_shadow = False
    sun = bpy.data.lights.new("Afternoon", "SUN")
    sun.energy = 3.1
    sun.angle = radians(1.5)
    key = bpy.data.objects.new(sun.name, sun)
    scene.collection.objects.link(key)
    key.rotation_euler = Vector((0.53, 0.56, -1.55)).to_track_quat("-Z", "Y").to_euler()
    fill = bpy.data.lights.new("Bounce", "SUN")
    fill.energy = 1.04
    fill.use_shadow = False
    bounce = bpy.data.objects.new(fill.name, fill)
    scene.collection.objects.link(bounce)
    bounce.rotation_euler = Vector((-1, 0.32, -0.16)).to_track_quat("-Z", "Y").to_euler()
    dungeon.light(2.4, -3.4, 4.4, 42, "ffda9a", 3, (2.4, -2, 0))
    dungeon.light(9.8, -3.4, 4.4, 42, "d1edff", 3, (9.8, -2, 0))
    dungeon.light(5.13, -3.08, 1.05, 32, "ffb748", 0.25)


def hd_ink(layer):
    scene.render.use_freestyle = layer.use_freestyle = True
    fs = layer.freestyle_settings
    fs.crease_angle = radians(130)
    for old in list(fs.linesets):
        fs.linesets.remove(old)
    for collection, width, length in [("Contours", 1.95, 5), ("Interior", 1.8, 8)]:
        lines = fs.linesets.new(collection)
        lines.select_by_collection = True
        lines.collection = bpy.data.collections[collection]
        lines.select_silhouette = lines.select_border = True
        lines.select_crease = collection == "Contours"
        pen = lines.linestyle
        pen.color = dungeon.rgb(INK)
        pen.thickness = width
        pen.alpha = 1 if collection == "Contours" else 0.85
        pen.use_length_min = True
        pen.length_min = length


def pixel_passes(layer, folder):
    scene.render.use_freestyle = layer.use_freestyle = False
    # The builders batch each class independently of the materials shared
    # between floor and wall. Carry those classes into the single-sample pass.
    for obj in scene.objects:
        if obj.type == "MESH":
            groups = {c.name for c in obj.users_collection}
            obj.color = ("FloorSlabs" in groups, "Masonry" in groups, "Architecture" in groups, 1)
    tag = layer.aovs.add()
    tag.name = "Classes"
    for mat in dungeon.mats.values():
        nodes = mat.node_tree.nodes
        info = nodes.new("ShaderNodeObjectInfo")
        output = nodes.new("ShaderNodeOutputAOV")
        output.aov_name = tag.name
        mat.node_tree.links.new(info.outputs["Color"], output.inputs["Color"])
    layer.update_render_passes()
    layer.use_pass_z = layer.use_pass_normal = True
    tree = bpy.data.node_groups.new("Pixel geometry", "CompositorNodeTree")
    scene.compositing_node_group = tree
    tree.interface.new_socket(name="Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    passes = tree.nodes.new("CompositorNodeRLayers").outputs
    tree.links.new(passes["Image"], tree.nodes.new("NodeGroupOutput").inputs[0])
    for name in ("Depth", "Normal", "Classes"):
        out = tree.nodes.new("CompositorNodeOutputFile")
        out.directory = str(folder)
        out.file_name = name
        out.format.media_type = "IMAGE"
        out.format.file_format = "OPEN_EXR"
        out.format.color_depth = "32"
        out.format.color_mode = "RGB"
        out.file_output_items.new("RGBA", name)
        tree.links.new(passes[name], out.inputs[name])


def read_image(path, size):
    img = bpy.data.images.load(str(path), check_existing=False)
    try:
        img.colorspace_settings.name = "Non-Color"
        w, h = img.size
        if (w, h) != size:
            raise ValueError(f"Unexpected {path.name} size: {w} x {h}")
        data = np.empty((h, w, 4), np.float32)
        img.pixels.foreach_get(data.ravel())
        return data[::-1, :, :3].copy()
    finally:
        bpy.data.images.remove(img)


def color_bytes(code):
    return list(bytes.fromhex(code))


def palette_mask(rgb, names):
    codes = [color_bytes(c) for name in names for c in RAMPS[name].split()]
    return np.isin(rgb.astype(np.int32) @ [65536, 256, 1], np.array(codes) @ [65536, 256, 1])


def snap_palette(rgb):
    # Snap only rounding differences in the native EEVEE plate to the swatches.
    colors = np.array([color_bytes(c) for ramp in RAMPS.values() for c in ramp.split()], np.int32)
    raw, ids = np.unique(rgb.reshape(-1, 3), axis=0, return_inverse=True)
    nearest = ((raw[:, None] - colors) ** 2).sum(axis=2).argmin(axis=1)
    return colors[nearest][ids].reshape(rgb.shape).astype(np.uint8)


def clean_joints(rgb, surface):
    # A narrow bevel may cover only every other sample of a 2:1 diagonal.
    # Replace singletons on flat expanses by a neighboring swatch, never
    # mixing RGB or crossing a class boundary.
    for axis in (0, 1):
        before = np.roll(rgb, 1, axis)
        after = np.roll(rgb, -1, axis)
        same = surface & np.roll(surface, 1, axis) & np.roll(surface, -1, axis)
        speck = same & (before == after).all(axis=2)
        rgb[speck] = before[speck]


def pixel_art(rgb, z, normal, classes):
    rgb = snap_palette(rgb)
    floor, wall, architecture = np.moveaxis(classes > 0.5, -1, 0)
    clean_joints(rgb, floor & (normal[:, :, 2] > 0.5))
    clean_joints(rgb, wall)
    clean_joints(rgb, architecture & (normal[:, :, 2] > 0.5))
    light = palette_mask(rgb, dungeon.NO_INK | {"ember", "fire", "wax", "pane", "sky"})
    plant = palette_mask(rgb, {"moss", "leaf", "fir", "fern", "shadow", "sunleaf"})
    stone = palette_mask(rgb, set(dungeon.COLD + dungeon.WARM) | {"edge", "trim", "mortar"})
    glass = palette_mask(
        rgb, {"amethyst", "ruby", "amber", "cordial", "tonic", "marine", "mint", "glass", "elixir"}
    )
    timber = palette_mask(rgb, {"wood", "nut", "oak", "lightwood", "iron", "brass"})
    rug = palette_mask(rgb, {"wine", "velvet"})
    pool = palette_mask(rgb, {"lime", "ivory", "water", "patina"})
    outline = np.zeros_like(z, bool)
    # Follow the horizontal top lip along a single screen row per column.
    # Half-way bevel normals belong to the cap, avoiding alternating gaps.
    top = (normal[:, :, 2] > 0.54) & stone & architecture
    crease = np.roll(top, 1, axis=0) & ~top & stone & (wall | architecture)
    crease &= abs(z - np.roll(z, 1, axis=0)) < 0.12
    # Only the farther pixel gets a mark. A four-connected stencil keeps
    # diagonals thin and lets the tips of small foreground objects survive.
    for axis in (0, 1):
        for offset in (-1, 1):
            neighbor = partial(np.roll, shift=offset, axis=axis)

            step = z - neighbor(z)
            same_plane = (floor & neighbor(floor)) | (wall & neighbor(wall))
            cut = (step > 0.145) & ~same_plane
            cut |= (step > 0.085) & neighbor(architecture) & (wall | floor)
            outline |= cut & ~neighbor(light) & ~(plant & neighbor(plant))
            outline |= neighbor(architecture & stone) & wall & (step > 0.035)
            outline |= neighbor(architecture & stone) & floor & (step > 0.07)
            outline |= (wall | floor | rug) & neighbor(glass | timber | pool) & (step > 0.025)
            outline |= (wall | rug) & neighbor(stone & ~wall & ~floor) & (step > 0.065)
    rgb[crease & ~outline] = color_bytes("664155")
    # Suppress isolated dark dots, keeping all connected diagonal runs.
    connected = np.zeros_like(outline)
    for dy, dx in ((1, 0), (0, 1), (1, 1), (-1, 1)):
        connected |= np.roll(outline, (dy, dx), (0, 1)) | np.roll(outline, (-dy, -dx), (0, 1))
    rgb[outline & connected & ~light] = color_bytes(INK)
    bottle_glints(rgb, glass)
    gold_thread(rgb)
    return rgb


def gold_thread(rgb):
    # Re-stitch the runner's subpixel trim as one logical pixel. Snap the
    # diagonals to 2:1 and mask against visible cloth to respect occlusions.
    cloth = palette_mask(rgb, {"velvet", "wine", "gold", "brass"})
    camera = scene.camera
    x, y, _ = camera.matrix_world.inverted() @ Vector((2.75, -2.8, 0.034 + 0.045 * 0.72))
    pitch = 1600 / (camera.data.ortho_scale * 3)
    h, w = cloth.shape
    cx = round(w / 2 + x * pitch)
    cy = round(h / 2 - y * pitch)
    radius = round(1.74 * 0.72 * 2**0.5 * pitch)
    cols = np.arange(cx - radius, cx + radius)
    dy = (radius - np.abs(cols - cx)) // 2
    for rows in (cy - dy, cy + dy):
        visible = cloth[rows, cols]
        rgb[rows[visible], cols[visible]] = color_bytes("ffd46b")


def bottle_glints(rgb, bottle):
    # Pick one shoulder highlight on each visible bottle body.
    for y, x in zip(*np.where(bottle)):
        if not bottle[y, x]:
            continue
        stack = [(y, x)]
        body = []
        while stack:
            row, col = stack.pop()
            if not bottle[row, col]:
                continue
            body.append((row, col))
            bottle[row, col] = False
            stack.extend(((row - 1, col), (row + 1, col), (row, col - 1), (row, col + 1)))
        if len(body) >= 6:
            center = np.mean(body, axis=0) - (0.5, 0.8)
            mark = np.argmin(np.sum((body - center) ** 2, axis=1))
            rgb[body[mark]] = (255, 255, 218)


def local_glow(rgb, pixel):
    # Blur a source mask only. The color plate and the ink stay on their
    # native grid. Limit the pixel version to two hard rings of light.
    red, green, blue = np.moveaxis(rgb, -1, 0)
    fire = (red > 248) & (green > 62) & (green < 220) & (blue < 46)
    water = (red < 45) & (green > 180) & (blue > 215)
    sources = np.stack((fire, water), axis=2).astype(np.float32)
    halo = dungeon.blur(sources, 2 if pixel else 6)
    gain = np.minimum(halo * [1.7, 0.54], [0.44, 0.18])
    if pixel:
        gain = np.floor(gain * [6, 13] + 0.35) / [6, 13]
    tint = gain @ np.array([[1, 0.47, 0.04], [0.06, 0.85, 1]])
    tint[np.all(rgb == color_bytes(INK), axis=2)] = 0
    return np.rint(rgb + (255 - rgb) * tint).astype(np.uint8)


def render(folder, pixel):
    layer = scene.view_layers[0]
    settings = scene.render
    size = (534, 300) if pixel else (1600, 900)
    settings.resolution_x, settings.resolution_y = size
    settings.resolution_percentage = 100
    settings.dither_intensity = 0
    settings.filter_size = 0.01 if pixel else 1.2
    settings.image_settings.file_format = "PNG"
    settings.image_settings.color_mode = "RGB"
    settings.image_settings.color_depth = "8"
    scene.view_settings.view_transform = "Standard"
    scene.eevee.taa_render_samples = 1 if pixel else 48
    path = folder / ("pixel.png" if pixel else "hd.png")
    settings.filepath = str(path)
    scale = scene.camera.data.ortho_scale
    if pixel:
        # Two display pixels of horizontal overscan, removed after replication.
        scene.camera.data.ortho_scale = scale * 1602 / 1600
        pixel_passes(layer, folder)
    else:
        hd_ink(layer)
    print("Drawing", size, "filter", settings.filter_size, flush=True)
    bpy.ops.render.render(write_still=True)
    scene.camera.data.ortho_scale = scale
    rgb = np.rint(255 * read_image(path, size)).astype(np.uint8)
    if pixel:
        z = read_image(next(folder.glob("*Depth*.exr")), size)[:, :, 0]
        normal = read_image(next(folder.glob("*Normal*.exr")), size)
        if not np.isfinite(z).all() or np.ptp(z) < 1 or np.ptp(normal) < 1:
            raise ValueError("Invalid pixel geometry passes")
        classes = read_image(next(folder.glob("*Classes*.exr")), size)
        if not (classes.max(axis=(0, 1)) > 0.9).all():
            raise ValueError("Missing ink classes")
        rgb = pixel_art(rgb, z, normal, classes)
    rgb = local_glow(rgb, pixel)
    if pixel:
        rgb = rgb.repeat(3, axis=0).repeat(3, axis=1)[:, 1:-1]
    if rgb.shape != (900, 1600, 3):
        raise ValueError("Unexpected output shape")
    return rgb


def main():
    materials()
    dungeon.layout()
    dungeon.vault()
    dungeon.window()
    dungeon.altar()
    dungeon.fountain()
    dungeon.grove()
    dungeon.camera()
    dungeon.flush()
    lighting()
    with TemporaryDirectory(dir=OUT) as tmp:
        a = render(Path(tmp), False)
        dungeon.png(OUT / "ab_A_hd.png", a)
        b = render(Path(tmp), True)
        dungeon.png(OUT / "ab_B_pixel.png", b)
        compare = np.hstack([plate[50:850, 400:1200] for plate in (a, b)])
        dungeon.png(OUT / "ab_compare.png", compare)
    print("A/B complete", flush=True)


if __name__ == "__main__":
    main()
