"""SOTE PC level-texture extractor.

The level texture pool lives inside Shadows.exe (NOT inside the DATA*.DLL files).

Verified format:

1. Lookup table at Shadows.exe VA 0x4ccc38, indexed by texture_id.
   Each entry is a 32-bit pointer to a texture-descriptor block in
   Shadows.exe `.data`. Range of valid texture_id: 0..~1240.

2. Each texture-descriptor block has the same outer/inner shape that
   already drives the engine's texture-creation dispatcher (0x49d1a0):

   Outer header (28 bytes):
     +0x00  u32 = 0x12          // outer marker
     +0x04  u32 tile_count      // observed values: 1, 2, 3, 4, 7, 9, 10, 11, 14
                                // (NOT a tile count of the array sense; format hint)
     +0x08..0x13                 // 12 bytes (zero in observed pool)

   Inner descriptor (20 bytes), at outer + 0x14:
     +0x14  u32 = 0x10          // inner marker
     +0x18  u32                 // 0
     +0x1c  u32 dims_packed     // (h << 16) | w  (LE u16 pair: w at low, h at high)
     +0x20  u32 ptr_pixels      // PE-relocated pointer to pixel bytes
     +0x24  u32 ptr_palette     // PE-relocated pointer to 16-entry RGBA5551 palette
                                // (or 0 for non-paletted formats - I4/I8/IA)
     +0x28  u32 misc            // observed: 3 (paletted), 1 (non-paletted I-class)

3. Pixel format inferred from (size_to_next_entry - palette_size - header_size):
   - tile_count == 7: CI4 (4-bit palette index, w*h/2 bytes pixels + 32 bytes palette)
   - tile_count == 1 with no palette: I4/I8 (intensity, no palette) - TBD per case
   - other tile_counts may indicate IA4/IA8/RGBA5551/etc. - TBD per case

4. Palette: 16 entries × 2 bytes each = 32 bytes, RGBA5551 little-endian.

This extractor handles tile_count == 7 (CI4 with palette), the dominant
format (~726 of ~1257 valid descriptors).

Output: one PNG per texture in dump/decoded/level_textures/, named
'tex<id>_<w>x<h>_<format>.png'.
"""
from __future__ import annotations
import pefile, struct, zlib
from pathlib import Path

GAME = Path(r'C:\Games\Star Wars Shadows of the Empire')
EXE = GAME / 'Sdata' / 'Shadows.exe'
OUT_DIR = GAME / '_extract' / 'dump' / 'decoded' / 'level_textures'
TABLE_VA = 0x4ccc38   # texture_id lookup table


def n64_rgba5551(p: int) -> tuple[int, int, int, int]:
    r = (p >> 11) & 0x1f
    g = (p >> 6) & 0x1f
    b = (p >> 1) & 0x1f
    a = p & 1
    return (r * 255 // 31, g * 255 // 31, b * 255 // 31, 255 if a else 0)


def write_png(path: Path, w: int, h: int, pixels: list[tuple[int, int, int, int]]) -> None:
    def chunk(name: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(name + data) & 0xffffffff
        return struct.pack('>I', len(data)) + name + data + struct.pack('>I', crc)

    raw = bytearray()
    for y in range(h):
        raw.append(0)
        for x in range(w):
            r, g, b, a = pixels[y * w + x]
            raw += bytes([r, g, b, a])
    sig = b'\x89PNG\r\n\x1a\n'
    ihdr = struct.pack('>IIBBBBB', w, h, 8, 6, 0, 0, 0)
    idat = zlib.compress(bytes(raw), 9)
    path.write_bytes(sig + chunk(b'IHDR', ihdr) + chunk(b'IDAT', idat) + chunk(b'IEND', b''))


def get_descriptor(data: bytes, ib: int, tbl_off: int, tex_id: int) -> dict | None:
    """Decode the descriptor for a given texture_id, or None if invalid."""
    p = struct.unpack_from('<I', data, tbl_off + tex_id * 4)[0]
    if not (0x400000 < p < 0x800000):
        return None
    o = p - ib
    if o + 0x2c > len(data):
        return None
    if struct.unpack_from('<I', data, o)[0] != 0x12:
        return None
    if struct.unpack_from('<I', data, o + 0x14)[0] != 0x10:
        return None

    return dict(
        tex_id=tex_id,
        header_va=p,
        tile_count=struct.unpack_from('<I', data, o + 4)[0],
        dims_packed=struct.unpack_from('<I', data, o + 0x1c)[0],
        pix_va=struct.unpack_from('<I', data, o + 0x20)[0],
        pal_va=struct.unpack_from('<I', data, o + 0x24)[0],
        misc=struct.unpack_from('<I', data, o + 0x28)[0],
    )


def decode_ci4(data, pix_off, palette, w, h):
    out = []
    for i in range(w * h):
        b = data[pix_off + (i // 2)]
        nib = (b >> 4) if (i & 1) == 0 else (b & 0xf)
        out.append(n64_rgba5551(palette[nib]))
    return out


def decode_ci8(data, pix_off, palette, w, h):
    return [n64_rgba5551(palette[data[pix_off + i]]) for i in range(w * h)]


def decode_i4(data, pix_off, w, h):
    out = []
    for i in range(w * h):
        b = data[pix_off + (i // 2)]
        nib = (b >> 4) if (i & 1) == 0 else (b & 0xf)
        v = nib * 17  # 0..15 -> 0..255
        out.append((v, v, v, 255))
    return out


def decode_rgba5551(data, pix_off, w, h):
    vals = struct.unpack_from(f'<{w*h}H', data, pix_off)
    return [n64_rgba5551(v) for v in vals]


def decode_rgba8(data, pix_off, w, h):
    out = []
    for i in range(w * h):
        b = data[pix_off + i*4 : pix_off + i*4 + 4]
        out.append((b[0], b[1], b[2], b[3]))
    return out


def decode_i8(data, pix_off, w, h):
    """Decode I8 greyscale: one byte per pixel, R=G=B=value, A=255."""
    out = []
    for i in range(w * h):
        v = data[pix_off + i]
        out.append((v, v, v, 255))
    return out


def decode_rgba8_opaque(data, pix_off, w, h):
    """Decode RGBA8 base level with alpha forced to 255.

    These textures are used as additive/blend overlays in the original engine.
    For re-use in other games we need solid (opaque) output.
    """
    out = []
    for i in range(w * h):
        b = data[pix_off + i*4 : pix_off + i*4 + 4]
        out.append((b[0], b[1], b[2], 255))
    return out


def extract_all() -> None:
    # Re-derive paths from GAME at call time so GUI monkey-patching of GAME
    # (or EXE/OUT_DIR directly) works regardless of import order.
    exe_path = EXE if EXE.is_absolute() and EXE.exists() else (GAME / 'Sdata' / 'Shadows.exe')
    out_dir = OUT_DIR if OUT_DIR.is_absolute() else (GAME / '_extract' / 'dump' / 'decoded' / 'level_textures')
    if not exe_path.exists():
        raise FileNotFoundError(f'Shadows.exe not found at {exe_path}')

    pe = pefile.PE(str(exe_path), fast_load=True)
    data = bytes(pe.get_memory_mapped_image())
    ib = pe.OPTIONAL_HEADER.ImageBase
    tbl_off = TABLE_VA - ib

    out_dir.mkdir(parents=True, exist_ok=True)

    n_total = 0
    n_decoded = 0
    n_skipped = 0
    formats = {}

    for tex_id in range(2000):
        d = get_descriptor(data, ib, tbl_off, tex_id)
        if not d:
            continue
        n_total += 1

        w = (d['dims_packed'] >> 16) & 0xffff
        h = d['dims_packed'] & 0xffff
        pix_off = d['pix_va'] - ib
        pal_off = d['pal_va'] - ib if d['pal_va'] else 0
        pix_end = (d['pal_va'] - ib) if d['pal_va'] else (d['header_va'] - ib)
        pix_size = pix_end - pix_off
        bpp = pix_size / (w * h) if w * h else 0
        tc = d['tile_count']

        rgba = None
        fmt = None

        if d['pal_va']:
            # Paletted formats
            if abs(bpp - 0.5) < 0.01:
                # CI4: 16-color palette (32 bytes)
                if pal_off + 32 > len(data):
                    n_skipped += 1; continue
                palette = list(struct.unpack_from('<16H', data, pal_off))
                rgba = decode_ci4(data, pix_off, palette, w, h)
                fmt = 'ci4'
            elif abs(bpp - 1.0) < 0.01:
                # CI8: 256-color palette (512 bytes)
                if pal_off + 512 > len(data):
                    n_skipped += 1; continue
                palette = list(struct.unpack_from('<256H', data, pal_off))
                rgba = decode_ci8(data, pix_off, palette, w, h)
                fmt = 'ci8'
        else:
            # Non-paletted formats
            if abs(bpp - 0.5) < 0.01:
                # I4 (4-bit intensity)
                rgba = decode_i4(data, pix_off, w, h)
                fmt = 'i4'
            elif abs(bpp - 2.0) < 0.01:
                # RGBA5551 (16-bit direct)
                if pix_off + w*h*2 > len(data):
                    n_skipped += 1; continue
                rgba = decode_rgba5551(data, pix_off, w, h)
                fmt = 'rgba5551'
            elif abs(bpp - 4.0) < 0.01:
                # RGBA8 (32-bit direct)
                if pix_off + w*h*4 > len(data):
                    n_skipped += 1; continue
                rgba = decode_rgba8(data, pix_off, w, h)
                fmt = 'rgba8'
            else:
                # Mip-chain textures.  The format is encoded in outer header
                # field +0x10 low byte (verified by RE of dispatcher 0x49d1a0
                # and per-format fill routines 0x468530 / 0x466d20 / 0x467c20).
                #
                #   outer[+0x10] & 0xff = 0  -> 0x468530: src is I4 nibbles,
                #                              dest is RGBA4444. (tc=1,3,13)
                #   outer[+0x10] & 0xff = 1  -> 0x466d20: same I4 nibble path
                #                              with dest RGBA4444 (tc=2,4)
                #   outer[+0x10] & 0xff = 5  -> 0x467c20: src is RGBA5551 LE
                #                              16bpp, dest RGBA1555. (tc=1,3,5)
                #
                # Pixel data starts at pix_va; pix_size > L0 because the engine
                # also stores the down-sampled mip pyramid after L0. The PC
                # port stores them linearly (no swizzle) — confirmed by 0x4a4c40
                # which does a row-by-row memcpy.
                # Read the outer header to recover the format selector.
                outer_off = (d['header_va'] - ib)  # outer + 0x14 = inner; header_va already points at outer marker 0x12
                # In get_descriptor the +0x14 marker is verified — header_va IS outer base.
                outer_fmt = struct.unpack_from('<I', data, outer_off + 0x10)[0] & 0xff
                if outer_fmt in (0, 1):
                    # I4 (4-bit greyscale) base level, replicated to RGB, A=255
                    need = (w * h + 1) // 2
                    if pix_off + need > len(data):
                        n_skipped += 1; continue
                    rgba = decode_i4(data, pix_off, w, h)
                    fmt = f'i4mc'
                elif outer_fmt == 5:
                    # RGBA5551 LE base level
                    need = w * h * 2
                    if pix_off + need > len(data):
                        n_skipped += 1; continue
                    rgba = decode_rgba5551(data, pix_off, w, h)
                    fmt = f'rgba5551mc'

        if rgba and fmt:
            out = out_dir / f'tex{tex_id:04d}_{w}x{h}_{fmt}.png'
            write_png(out, w, h, rgba)
            n_decoded += 1
            formats[fmt] = formats.get(fmt, 0) + 1
        else:
            n_skipped += 1
            key = f'tc={tc}_pal={"y" if d["pal_va"] else "n"}_bpp={bpp:.3f}'
            formats[key] = formats.get(key, 0) + 1

    print(f'total descriptors: {n_total}')
    print(f'decoded: {n_decoded}')
    print(f'skipped (other formats): {n_skipped}')
    print(f'output: {out_dir}')
    print(f'\nformat distribution:')
    for k, v in sorted(formats.items(), key=lambda x: -x[1]):
        print(f'  {k}: {v}')


if __name__ == '__main__':
    extract_all()
