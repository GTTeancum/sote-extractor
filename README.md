# SOTE Extractor

Asset extractor for the PC port of **Star Wars: Shadows of the Empire** (1997, LucasArts). Pulls character models, props, level geometry, and textures out of the game's data files and exports them as standard glTF 2.0 (`.glb`) files plus PNG textures.

## What it extracts

- **Characters / props** — Dash Rendar plus ~30 distinct character/prop groups across all DATA files. Each is exported in two variants:
  - `*_posed.glb` — at the level-baked pose
  - `*_rest.glb` — translation-only rest pose (rotations zeroed)
  - LOD variants from secondary DATA files (`lod1`, `lod2`, …)
- **Levels** — one positioned scene `.glb` per DATA file (`DATA##.positioned_textured.glb`) containing the static architecture plus every NPC and prop placed at their world coordinates.
- **Textures** — the full level texture set as PNGs in `dump/decoded/level_textures/`, decoded into the correct format (CI4, CI8, I4, RGBA5551, etc.) per the engine's own dispatcher.

A character manifest (`character_manifest.tsv`) is written alongside the GLBs mapping each output file to its group, role, pose, chunk count, triangle count, and texture set.

## Usage

### GUI (recommended)

Run `SoteExtractor.exe` (Windows). Pick your game folder, tick **Levels** and/or **Characters / props**, click **Run**.

The game folder is the directory containing `Sdata\Shadows.exe` (e.g. the GOG install path). Output GLBs land in `<game>\_extract\dump\decoded\`.

The extractor runs all required steps automatically:

1. **Relocate** — splits the PE-format `Sdata\DATA##.DLL` archives into flat `_extract\dump\relocated\DATA##.img` + `.json` images (re-applies the loader's reloc fixups at the link-time base `0x10000000`)
2. **Decode textures** — writes per-format PNGs to `_extract\dump\decoded\level_textures\`
3. **(Optional) Extract levels** — one positioned `.glb` per DATA file
4. **(Optional) Extract characters / props** — posed + rest variants per character group

You don't need to do any prep — point the GUI at the game install folder and click Run.

### Command line

```bash
# Step 0 — relocate DATA##.DLL into flat images (idempotent)
python build_relocated_image.py

# Decode level textures
python extract_level_textures.py

# Extract one level
python extract_level_positioned.py DATA04

# Extract one specific seg5 root from a DATA file
python extract_chars_v2.py DATA04 713 dash

# Batch-export every character / prop with both poses
python batch_export_chars.py
```

## Pipeline (engine-truthful)

The extractor mirrors the engine's actual rendering decisions, derived from disassembly of `Shadows.exe`:

1. **Texture format dispatch** — `0x49d1a0` jump table at `0x49d508` selects per-format decode routines. The `outer_descriptor[+0x10]` low byte is the format index. Source bytes are linear (no swizzle) per `LoadTextureToSurface` at `0x4a4c40`.

2. **Material binding** — `0x414730` reads `submesh[+0x24]` as a single material entry pointer, then `entry[+0x08]` as the texref pointer, then `texref[+0x08]` as the texture handle. No iteration, no rule-switching. Flag bits in `entry[+0x00]` toggle D3D render-state (mip / Z-bias / cull / blend / wrap), they do not select textures.

3. **Geometry decode** — `chunk[+0x28]` points to a unified dc_struct: `{prim_format=4, vbuf_va, vert_count, 0, 0}` per sub-mesh, followed by 5-dword strip ops. `op=7` = forward triangle, `op=6` = quad (always 2 triangles regardless of the 4th index value), `op=5` = no-op, `op=3` = sub-mesh terminator, `op=4` = next sub-mesh.

4. **Scene graph** — seg5/seg6 nodes carry a column-major 3×4 matrix; seg7/seg8 are transformless group nodes; seg9 leaves contain the chunk pointer arrays. Walking from any non-child node accumulates world transforms down to the leaves.

## Source layout

| File | Purpose |
|---|---|
| `sote_extractor_gui.py` | Tkinter GUI front-end (used as the .exe entry point) |
| `build_relocated_image.py` | Phase 0: turn `DATA##.DLL` into flat in-memory images at base `0x10000000` |
| `extract_level_textures.py` | Texture descriptor parser + per-format decoders |
| `extract_level_positioned.py` | Level scene-graph walker with world-space transforms |
| `extract_chars_v2.py` | Character / prop extractor (single seg5 root → posed + rest GLBs) |
| `batch_export_chars.py` | Batch driver: scans every DATA file, dedups by texture-set jaccard, exports posed + rest |
| `scan_chars.py` | Standalone character/object enumerator (no export, prints candidates) |

## Building the .exe

Requires Python 3.12 + PyInstaller + pefile. From the repo root:

```bash
pip install pyinstaller pefile
python -m PyInstaller --onefile --windowed --name SoteExtractor \
  --hidden-import=build_relocated_image \
  --hidden-import=extract_level_textures \
  --hidden-import=extract_level_positioned \
  --hidden-import=extract_chars_v2 \
  --paths . \
  --clean --noconfirm sote_extractor_gui.py
```

The result is `dist/SoteExtractor.exe` (~12 MB).

## Limitations

- The `posed` GLBs use the level-baked pose. The `rest` GLBs zero local rotations but keep parent-frame translations, so chained limbs splay along world axes — useful as a topology preview, not a clean A-pose.
- Character animations / skeletal weights are not exported. Only the static geometry of each chunk is included.
- The first u32 of each material pool entry encodes D3D render-state flags (mip / blend / cull / wrap) — these are not currently expressed in the GLB material; output uses a basic PBR setup with `MASK` alpha.
- Some characters' `entry[0]` texture is genuinely a multitexture-overlay layer (e.g. detail decals stored in `rgba5551mc`); the engine combined these with another base at draw time. Single-primitive GLB export shows whatever `entry[0]` resolves to, which faithfully matches what the engine binds first.

## Status

Working end-to-end against the GOG re-release (Shadows.exe IB=0x400000, engine data IB=0x10000000). Tested against all 32 DATA files; produces ~107 character variants (posed + rest) and one positioned level GLB per non-empty DATA file.
