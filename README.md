# nh.blender

Procedural Blender 3D asset, character, stage, and voxel-slice generators for **Gengshidao (`nh.soluna`)**.

Mounted inside `yuchanns/nh.soluna` as the `blender/` git submodule.

## Layout

- `common/`: Zero-dependency numpy PNG I/O (`pngio.py`) and relative path setup (`paths.py`) so scripts run directly in Blender's bundled Python.
- `arch/`: Procedural Xianxia architecture, dungeon structures, furnishings, props, and surface shaders.
- `map/`: Map geometry builders, materials, surface decorators, and historical atlas builders.
- `foliage/`: Procedural Blender 3D foliage (maple, bamboo, pine, shrubs, grass, flowers), boulders, and wind generators.
- `stage/`: Character-creation mountain-gate stage generator and G-buffer exporter.
- `slicer/`: Seamless high-density voxel slicer and top-down ground texture pipeline exporting directly to `nh.soluna/asset/world/`.
- `character/`: 3D Blender character rigs (Jianxiu + modular swordbox) and 20-pose voxel-slice exporter for 360-degree continuous rotation.

## Running

```bash
blender --background --python-exit-code 1 --python slicer/build_world.py
blender --background --python-exit-code 1 --python character/build_jianxiu.py
```
