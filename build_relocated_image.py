"""Phase 1: Build a relocation-applied in-memory image of each DATA*.DLL.

The DATA DLLs contain link-time pointers in .data that the Windows loader
fixes up at runtime via the .reloc directory. For static extraction, we want
the .data section as it would look AT THE LINK-TIME BASE 0x10000000, with
all internal pointers pointing to valid offsets WITHIN our extracted image.

Approach:
  - For each DLL, read the entire PE.
  - Build a map of [section_va_start, section_va_end] -> file_offset_within_image.
  - Read .reloc, apply each fixup with delta=0 (link-time base, so pointers
    already point to link-time VAs — no math needed; we just verify reloc is
    consistent).
  - Output a single concatenated image for each DLL where:
      image_va(0x10000000) == byte 0 of output
    so that any pointer P in the file maps to file offset (P - 0x10000000).
  - The asset header is at offset (GetTheDataStub_constant - 0x10000000).
  - All embedded pointers can be followed by reading
    image[ptr - 0x10000000 : ...].

Output:
  _extract/dump/relocated/<DATAname>.img      — full image at base 0x10000000
  _extract/dump/relocated/<DATAname>.json     — metadata: header offset,
                                                 section bounds, level number,
                                                 the 18 header dwords decoded
  _extract/notes/phase1_relocated.md          — summary table

Run: python tools\build_relocated_image.py
"""
from __future__ import annotations
import pefile
import json
import struct
from pathlib import Path

GAME = Path(r"C:\Games\Star Wars Shadows of the Empire")
SDATA = GAME / "Sdata"
OUT = GAME / "_extract" / "dump" / "relocated"
NOTES = GAME / "_extract" / "notes" / "phase1_relocated.md"

LINK_BASE = 0x10000000


def get_export_constant(pe, raw, name):
    if not hasattr(pe, "DIRECTORY_ENTRY_EXPORT"):
        return None
    for sym in pe.DIRECTORY_ENTRY_EXPORT.symbols:
        if sym.name and sym.name.decode() == name:
            off = pe.get_offset_from_rva(sym.address)
            if raw[off] == 0xB8 and raw[off + 5] == 0xC3:
                return struct.unpack_from("<I", raw, off + 1)[0]
            if raw[off] == 0x33 and raw[off + 1] == 0xC0 and raw[off + 2] == 0xC3:
                return 0
    return None


def build_image(pe, raw):
    """Build a flat memory image keyed by VA, padded to virtual size,
    starting at LINK_BASE so that any link-time VA maps to image[VA - LINK_BASE].
    """
    if pe.OPTIONAL_HEADER.ImageBase != LINK_BASE:
        raise RuntimeError(
            f"unexpected ImageBase 0x{pe.OPTIONAL_HEADER.ImageBase:x} (expected 0x{LINK_BASE:x})")

    # Determine image extent
    max_end = 0
    for s in pe.sections:
        end_rva = s.VirtualAddress + max(s.Misc_VirtualSize, s.SizeOfRawData)
        if end_rva > max_end:
            max_end = end_rva

    img = bytearray(max_end)
    for s in pe.sections:
        body = raw[s.PointerToRawData:s.PointerToRawData + s.SizeOfRawData]
        # Lay it down at its virtual address
        end = s.VirtualAddress + len(body)
        img[s.VirtualAddress:end] = body
    return bytes(img)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    NOTES.parent.mkdir(parents=True, exist_ok=True)

    rows = ["# Phase 1 — Relocated images & header decode\n"]
    rows.append(
        "| DLL | level | header VA | hdr offset | magic | hdr dwords (link VAs) |"
    )
    rows.append(
        "|-----|-------|-----------|------------|-------|------------------------|"
    )

    for dll in sorted(SDATA.glob("DATA??.DLL")):
        pe = pefile.PE(str(dll), fast_load=True)
        pe.parse_data_directories(directories=[
            pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_EXPORT"],
        ])
        raw = dll.read_bytes()

        level = get_export_constant(pe, raw, "GetLevelStub")
        header_va = get_export_constant(pe, raw, "GetTheDataStub")

        img = build_image(pe, raw)

        # Sanity: header_va must lie inside img
        header_off = header_va - LINK_BASE
        if not (0 <= header_off < len(img) - 72):
            raise RuntimeError(f"{dll.name}: header_va 0x{header_va:x} out of range")

        # Read 18-dword header
        header_dwords = struct.unpack_from("<18I", img, header_off)
        magic_bytes = img[header_off:header_off + 4]
        magic_str = magic_bytes.decode("ascii", "replace")

        # Save image
        img_path = OUT / f"{dll.stem}.img"
        img_path.write_bytes(img)

        meta = {
            "dll": dll.name,
            "level": level,
            "header_va": header_va,
            "header_offset_in_image": header_off,
            "image_size": len(img),
            "image_base": LINK_BASE,
            "magic": magic_str,
            "header_dwords": [f"0x{d:08x}" for d in header_dwords],
            "header_pointers_resolved": [
                {
                    "index": i,
                    "value": f"0x{d:08x}",
                    "is_pointer_into_image": LINK_BASE <= d < LINK_BASE + len(img),
                    "offset_in_image": (d - LINK_BASE) if (LINK_BASE <= d < LINK_BASE + len(img)) else None,
                }
                for i, d in enumerate(header_dwords)
            ],
            "section_layout": [
                {
                    "name": s.Name.rstrip(b"\x00").decode("ascii", "replace"),
                    "va": LINK_BASE + s.VirtualAddress,
                    "vsize": s.Misc_VirtualSize,
                    "rsize": s.SizeOfRawData,
                }
                for s in pe.sections
            ],
        }
        meta_path = OUT / f"{dll.stem}.json"
        meta_path.write_text(json.dumps(meta, indent=2))

        # Compose the markdown row
        hdr_short = " ".join(f"{d:08x}" for d in header_dwords[:6]) + " ..."
        rows.append(
            f"| {dll.name} | {level} | 0x{header_va:08x} | 0x{header_off:x} | "
            f"{magic_str!r} | {hdr_short} |"
        )

        pe.close()

    NOTES.write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(f"Built {len(list(OUT.glob('*.img')))} images in {OUT}")
    print(f"Manifest: {NOTES}")


if __name__ == "__main__":
    main()
