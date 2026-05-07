"""Batch-export every distinct character/object candidate from the scan.

Groups roots by their texture-set signature so the same character across
multiple DATA files / LODs gets a stable group id (chr01, chr02, ...).

Output filename pattern:
  DATA{NN}.chr{GG}_v{R}_c{CHUNKS}_t{TRIS}.glb

Where:
  GG = group id (same character across files shares this)
  R  = root index in that DATA file
  CHUNKS = chunk count
  TRIS   = triangle count

Also writes a manifest at _extract/dump/decoded/character_manifest.tsv
mapping every output file to its texture-set fingerprint and notes.
"""
import sys
from pathlib import Path
GAME = Path(r'C:\Games\Star Wars Shadows of the Empire')
sys.path.insert(0, str(GAME / '_extract' / 'tools'))
from extract_chars_v2 import emit_glb
import struct, json
from extract_chars_v2 import (_load_scene_tables, _walk_to_flat,
                               get_chunk_material, decode_chunk_unified)
LB = 0x10000000
REL = GAME / '_extract' / 'dump' / 'relocated'
OUT = GAME / '_extract' / 'dump' / 'decoded'

# Re-derive the catalog by scanning. Same logic as scan_chars.py but emits.
DASH_TEXS = {101, 116, 218, 222, 224, 225, 226, 557, 564, 358, 494, 712,
             616, 617, 618, 619, 620, 1167, 217}

def candidates_for(target):
    img_path = REL / f'{target}.img'
    if not img_path.exists(): return []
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
    seen_local = set()
    for idx, root in enumerate(seg5_offs):
        try:
            flat = _walk_to_flat(img, root, scene, group, seg9, seg9_end)
        except Exception: continue
        n = len(flat)
        if n < 15 or n > 60: continue
        tex_set = set(); total_tris = 0
        for _, c_off in flat:
            try:
                sm = decode_chunk_unified(img, c_off)
                if sm: total_tris += sum(len(t) for _,_,t in sm)
                tid,_,_ = get_chunk_material(img, c_off)
                if tid: tex_set.add(tid)
            except Exception: pass
        if total_tris < 200 or len(tex_set) < 2: continue
        sig = (n, total_tris, tuple(sorted(tex_set)))
        if sig in seen_local: continue
        seen_local.add(sig)
        out.append({'target': target, 'root_idx': idx,
                    'chunks': n, 'tris': total_tris,
                    'tex_set': frozenset(tex_set), 'root_off': root})
    return out

# Collect all candidates from all DATA files
all_candidates = []
for tnum in range(0, 32):
    target = f'DATA{tnum:02d}'
    print(f'>> scanning {target}', flush=True)
    all_candidates.extend(candidates_for(target))

# Group by tex-set signature: any two candidates whose sets share >=50%
# of their textures get the same group id.
def jaccard(a, b):
    if not a or not b: return 0.0
    return len(a & b) / max(1, len(a | b))

groups = []  # list of (canonical_set, [candidate_indices])
for ci, c in enumerate(all_candidates):
    placed = False
    for gi, (cs, members) in enumerate(groups):
        if jaccard(c['tex_set'], cs) >= 0.5:
            members.append(ci)
            # update canonical to union
            groups[gi] = (cs | c['tex_set'], members)
            placed = True
            break
    if not placed:
        groups.append((set(c['tex_set']), [ci]))

# Mark Dash group(s) — already exported separately
def is_dash(cs):
    return len(cs & DASH_TEXS) >= 6

# Sort groups by best-variant tri-count (descending), Dash skipped
ordered = []
for gi, (cs, members) in enumerate(groups):
    if is_dash(cs): continue
    best = max((all_candidates[i]['tris'] for i in members))
    ordered.append((best, gi, cs, members))
ordered.sort(reverse=True)

# Assign chr01, chr02, ... in order
manifest_lines = ['file\tgroup\trole\tpose\tchunks\ttris\tn_textures\ttextures(first 16)']
for rank, (best_tris, gi, cs, members) in enumerate(ordered, start=1):
    grp_id = f'chr{rank:02d}'
    # Sort members by tri count desc
    members_sorted = sorted(members, key=lambda i: -all_candidates[i]['tris'])
    for vi, mi in enumerate(members_sorted):
        c = all_candidates[mi]
        role = 'main' if vi == 0 else f'lod{vi}'
        base_label = f'{grp_id}_{role}_s{c["root_idx"]}_c{c["chunks"]}_t{c["tris"]}'

        # Normal (level-pose) export
        label = base_label
        out_name = f'{c["target"]}.{label}.glb'
        print(f'\n>> exporting {out_name}', flush=True)
        try:
            emit_glb(c['target'], 'seg5', c['root_off'], c['root_idx'], label)
        except Exception as e:
            print(f'  ERROR (posed): {e}', flush=True)
            continue
        texs = sorted(c['tex_set'])[:16]
        manifest_lines.append(
            f'{out_name}\t{grp_id}\t{role}\tposed\t{c["chunks"]}\t{c["tris"]}\t{len(c["tex_set"])}\t{texs}'
        )

        # Rest-pose export (zeroed rotations)
        rest_label = f'{base_label}_rest'
        rest_name = f'{c["target"]}.{rest_label}.glb'
        print(f'>> exporting {rest_name}', flush=True)
        try:
            emit_glb(c['target'], 'seg5', c['root_off'], c['root_idx'],
                     rest_label, rest_pose=True)
            manifest_lines.append(
                f'{rest_name}\t{grp_id}\t{role}\trest\t{c["chunks"]}\t{c["tris"]}\t{len(c["tex_set"])}\t{texs}'
            )
        except Exception as e:
            print(f'  ERROR (rest): {e}', flush=True)

mfp = OUT / 'character_manifest.tsv'
mfp.write_text('\n'.join(manifest_lines), encoding='utf-8')
print(f'\nManifest -> {mfp}')
print(f'Total groups: {len(ordered)}, total exports: {len(manifest_lines)-1}')
