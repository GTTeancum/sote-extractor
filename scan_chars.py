"""Enumerate character-shaped seg5 roots across all DATA files.

Heuristic: a 'character' root has 15-60 chunks, >=200 tris, >=2 textures.
Deduplicates by (chunk_count, tris, tex_set) signature so duplicate Dash
clones don't pollute the output.
"""
import struct, sys, json
from pathlib import Path
GAME = Path(r'C:\Games\Star Wars Shadows of the Empire')
sys.path.insert(0, str(GAME / '_extract' / 'tools'))
from extract_chars_v2 import (_load_scene_tables, _walk_to_flat,
                               get_chunk_material, decode_chunk_unified)
LB = 0x10000000
REL = GAME / '_extract' / 'dump' / 'relocated'

# Dash signature textures (skip these — known Dash)
DASH_TEXS = {101, 116, 218, 222, 224, 225, 226, 557, 616, 617, 618, 619, 620, 1167}

def scan(target):
    img_path = REL / f'{target}.img'
    if not img_path.exists(): return None
    img = img_path.read_bytes()
    hdr = json.loads((REL / f'{target}.json').read_text())
    pts = {p['index']: p for p in hdr['header_pointers_resolved']
           if p['is_pointer_into_image']}
    segs = {i: pts[i]['offset_in_image'] for i in pts}
    if 5 not in segs or 9 not in segs: return []
    by_off = sorted(segs.items(), key=lambda x: x[1])
    seg_end = {idx: (by_off[k+1][1] if k+1 < len(by_off) else len(img))
               for k,(idx,_) in enumerate(by_off)}
    seg9, seg9_end = segs[9], seg_end[9]
    scene, group = _load_scene_tables(img, segs, seg_end)
    seg5_base = segs[5]
    seg5_offs = []
    p = seg5_base
    while p + 72 <= len(img):
        if (struct.unpack_from('<I', img, p)[0] & 0xff) != 0x65: break
        seg5_offs.append(p); p += 72
    out = []
    seen_sigs = set()
    for idx, root in enumerate(seg5_offs):
        try:
            flat = _walk_to_flat(img, root, scene, group, seg9, seg9_end)
        except Exception:
            continue
        n = len(flat)
        if n < 15 or n > 60: continue
        tex_set = set()
        total_tris = 0
        for _, c_off in flat:
            try:
                sm = decode_chunk_unified(img, c_off)
                if sm:
                    total_tris += sum(len(t) for _,_,t in sm)
                tid,_,_ = get_chunk_material(img, c_off)
                if tid: tex_set.add(tid)
            except Exception:
                pass
        if total_tris < 200 or len(tex_set) < 2: continue
        sig = (n, total_tris, tuple(sorted(tex_set)))
        if sig in seen_sigs: continue
        seen_sigs.add(sig)
        is_dash = bool(tex_set & DASH_TEXS) and len(tex_set & DASH_TEXS) >= 4
        out.append((idx, n, total_tris, sorted(tex_set), is_dash))
    return out

if __name__ == '__main__':
    for tnum in range(0, 32):
        target = f'DATA{tnum:02d}'
        print(f'>> {target}', flush=True)
        rows = scan(target)
        if not rows:
            continue
        for idx, n, tris, texs, is_dash in rows:
            tag = ' [DASH-like]' if is_dash else ''
            print(f'  seg5[{idx:>4}]  chunks={n:>2}  tris={tris:>4}  '
                  f'textures({len(texs)}): {texs[:12]}{"..." if len(texs)>12 else ""}{tag}',
                  flush=True)
