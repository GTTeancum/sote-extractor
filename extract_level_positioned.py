"""Per-level extractor: scene-graph positioned, textured glTF.

Walks the scene graph (seg5 + seg6) recursively, accumulates world transforms,
and emits one glTF node per leaf with its mesh chunks transformed into world
space and material attached.

Verified format:

  Scene-graph node (seg5/seg6, 72 bytes):
    +0x00  u32 tag                 (low byte 0x65 in seg5, 0x64 in seg6)
    +0x04  u32 sentinel = 0xFFFFFFFF
    +0x08  u32 reserved = 0
    +0x0c  u32 count               (# of children)
    +0x10  u32 child_array_va      (-> u32[count])
    +0x14  float[12]               (column-major 3x4 affine; cols 0/1/2 = right/up/fwd basis, col 3 = translation)
    +0x44  u32 pad

  child_array entries point either to:
    - another scene-graph node (seg5/6) - recursive
    - a seg9 entry - LEAF

  Seg9 leaf entry (24 bytes):
    +0x00  u32 tag (low byte 0x64; bswapped tag is 0x643000ff)
    +0x04  u32 sentinel = 0xFFFFFFFF
    +0x08  u32 reserved
    +0x0c  u32 chunk_count
    +0x10  u32 chunk_array_va      (-> u32[chunk_count] of mesh-chunk ptrs)
    +0x14  u32 meta_va             (-> bbox/floats)

  Mesh chunk (seg10, 44 bytes) - already decoded; uses chunk[+0x28] for the
  textured vertex buffer (40-byte vertices: pos + UV + RGBA).

  chunk[+0x24] -> material header -> first TextureRef -> texture_id
  texture_id -> PNG in dump/decoded/level_textures/ (via 0x4ccc38 lookup)
"""
from __future__ import annotations
import json, struct, sys
from pathlib import Path
from collections import Counter

LB = 0x10000000
GAME = Path(r'C:\Games\Star Wars Shadows of the Empire')
REL = GAME / '_extract' / 'dump' / 'relocated'
PNG_DIR = GAME / '_extract' / 'dump' / 'decoded' / 'level_textures'
OUT = GAME / '_extract' / 'dump' / 'decoded'


def in_seg(off, segs, name, fallback=None):
    """Helper: is off within named segment?"""
    s = segs.get(name)
    if s is None: return False
    e = segs.get(f'{name}_end', fallback or len(segs['_img']))
    return s <= off < e


def is_scene_node(img, off, seg5, seg6, seg6_end):
    """True if off looks like a valid scene-graph node entry."""
    if off + 72 > len(img): return False
    tag = struct.unpack_from('<I', img, off)[0]
    low = tag & 0xff
    if seg5 <= off < seg6:
        return low == 0x65
    if seg6 <= off < seg6_end:
        return low == 0x64
    return False


def is_seg9_leaf(img, off, seg9_start, seg9_end):
    if not (seg9_start <= off < seg9_end): return False
    if off + 24 > len(img): return False
    return (img[off] & 0xff) != 0  # any tag byte


def get_texture_id_for_chunk(img, c_off):
    mat_ptr = struct.unpack_from("<I", img, c_off + 0x24)[0]
    if not (LB <= mat_ptr < LB + len(img)):
        return None
    mo = mat_ptr - LB
    if mo + 12 > len(img):
        return None
    ref_ptr = struct.unpack_from("<I", img, mo + 8)[0]
    if not (LB <= ref_ptr < LB + len(img)):
        return None
    ro = ref_ptr - LB
    if ro + 16 > len(img):
        return None
    tid = struct.unpack_from("<I", img, ro + 8)[0]
    return tid if 0 < tid < 5000 else None


def get_chunk_vertices(img, c_off):
    dc_ptr = struct.unpack_from("<I", img, c_off + 0x28)[0]
    if not (LB <= dc_ptr < LB + len(img)):
        return None
    dc_off = dc_ptr - LB
    vbuf_ptr = struct.unpack_from("<I", img, dc_off + 4)[0]
    if not (LB <= vbuf_ptr < LB + len(img)):
        return None
    vbuf_off = vbuf_ptr - LB
    if vbuf_off >= dc_off:
        return None
    span = dc_off - vbuf_off
    if span % 40 != 0:
        return None
    n = span // 40
    if n == 0 or n > 4096:
        return None
    out = []
    for i in range(n):
        v_off = vbuf_off + i * 40
        pos = struct.unpack_from("<3f", img, v_off)
        uv = struct.unpack_from("<2f", img, v_off + 0x10)
        r = img[v_off + 0x18]; g = img[v_off + 0x1c]
        b = img[v_off + 0x20]; a = img[v_off + 0x24]
        out.append((pos, uv, (r, g, b, a)))
    return out


def get_chunk_tris(img, c_off, n_verts):
    counts = struct.unpack_from("<I", img, c_off + 0x18)[0]
    pc = counts & 0xFFFF
    pt = (counts >> 16) & 0xFFFF
    tris = []
    if pt == 3:
        for i in range(pc):
            base = i * 3
            if base + 2 >= n_verts: break
            tris.append((base, base + 1, base + 2))
    elif pt == 4:
        for i in range(pc):
            base = i * 4
            if base + 3 >= n_verts: break
            tris.append((base, base + 1, base + 2))
            tris.append((base, base + 2, base + 3))
    elif pt in (5, 7):
        sc_ptr = struct.unpack_from("<I", img, c_off + 0x1c)[0]
        if not (LB <= sc_ptr < LB + len(img)):
            return tris
        sc_off = sc_ptr - LB
        cumul = 0
        for s in range(pc):
            if sc_off + s * 4 + 4 > len(img): break
            n = struct.unpack_from("<I", img, sc_off + s * 4)[0]
            if n < 3 or n > 0x10000 or cumul + n > n_verts:
                cumul += n; continue
            for j in range(n - 2):
                a, b, c = cumul + j, cumul + j + 1, cumul + j + 2
                tris.append((a, c, b) if (j & 1) else (a, b, c))
            cumul += n
    return tris


def parse_node(img, off):
    """Parse scene-graph node. Returns dict or None."""
    if off + 72 > len(img): return None
    count = struct.unpack_from('<I', img, off + 0xc)[0]
    child_arr_va = struct.unpack_from('<I', img, off + 0x10)[0]
    matrix = struct.unpack_from('<12f', img, off + 0x14)  # column-major 3x4
    return {'off': off, 'count': count, 'child_arr_va': child_arr_va, 'matrix': matrix}


def parse_seg9(img, off):
    """Parse seg9 leaf. Returns dict with chunk_array list."""
    chunk_count = struct.unpack_from('<I', img, off + 0xc)[0]
    chunk_arr_va = struct.unpack_from('<I', img, off + 0x10)[0]
    chunks = []
    if chunk_count > 0 and (LB <= chunk_arr_va < LB + len(img)):
        ca_off = chunk_arr_va - LB
        for i in range(chunk_count):
            if ca_off + i * 4 + 4 > len(img): break
            cp = struct.unpack_from('<I', img, ca_off + i * 4)[0]
            if LB <= cp < LB + len(img):
                chunks.append(cp - LB)
    return {'off': off, 'chunk_offsets': chunks}


def matrix_to_4x4(m12):
    """Convert column-major 3x4 (12 floats) to 4x4 row-major for transform."""
    # m12 is column-major: c0_xyz, c1_xyz, c2_xyz, c3_xyz (translation)
    # Build row-major 4x4 for matrix-vector mult
    c0 = m12[0:3]
    c1 = m12[3:6]
    c2 = m12[6:9]
    c3 = m12[9:12]
    # Row-major 4x4 (last row [0,0,0,1])
    return [
        [c0[0], c1[0], c2[0], c3[0]],
        [c0[1], c1[1], c2[1], c3[1]],
        [c0[2], c1[2], c2[2], c3[2]],
        [0.0,   0.0,   0.0,   1.0  ],
    ]


def mat_mul(a, b):
    """4x4 row-major matrix multiplication."""
    out = [[0.0]*4 for _ in range(4)]
    for i in range(4):
        for j in range(4):
            out[i][j] = sum(a[i][k]*b[k][j] for k in range(4))
    return out


def mat_apply(m, v):
    """Apply 4x4 row-major matrix to (x, y, z) point."""
    x = m[0][0]*v[0] + m[0][1]*v[1] + m[0][2]*v[2] + m[0][3]
    y = m[1][0]*v[0] + m[1][1]*v[1] + m[1][2]*v[2] + m[1][3]
    z = m[2][0]*v[0] + m[2][1]*v[1] + m[2][2]*v[2] + m[2][3]
    return (x, y, z)


def find_png_for_tex_id(tex_id):
    matches = sorted(PNG_DIR.glob(f'tex{tex_id:04d}_*.png'))
    return matches[0] if matches else None


def process(target):
    img_path = REL / f'{target}.img'
    if not img_path.exists():
        print(f'{target}: no image'); return
    img = img_path.read_bytes()
    hdr = json.loads((REL / f'{target}.json').read_text())
    pts = {p['index']: p for p in hdr['header_pointers_resolved'] if p['is_pointer_into_image']}

    # Identify segment ranges (use file-offset order)
    segs = {i: pts[i]['offset_in_image'] for i in pts}
    by_off = sorted(segs.items(), key=lambda x: x[1])
    seg_end = {}
    for k, (idx, off) in enumerate(by_off):
        if k + 1 < len(by_off):
            seg_end[idx] = by_off[k+1][1]
        else:
            seg_end[idx] = len(img)

    seg5, seg5_end = segs[5], seg_end[5]
    seg6, seg6_end = segs[6], seg_end[6]
    seg9, seg9_end = segs[9], seg_end[9]
    seg10 = segs[10]

    print(f'{target}: image 0x{len(img):x} bytes')
    print(f'  seg5 0x{seg5:x}..0x{seg5_end:x}, seg6 0x{seg6:x}..0x{seg6_end:x}')
    print(f'  seg9 0x{seg9:x}..0x{seg9_end:x}, seg10 0x{seg10:x}')

    seg7, seg7_end = segs[7], seg_end[7]
    seg8, seg8_end = segs[8], seg_end[8]

    # Walk all scene nodes (seg5+seg6 with matrix) and group nodes (seg7+seg8 transformless)
    all_nodes = []      # scene nodes (seg5/6) - have matrix
    group_nodes = {}    # off -> {count, child_arr_va} for seg7/seg8 (no matrix)
    referenced_as_child = set()
    for off in range(seg5, seg5_end, 72):
        if not is_scene_node(img, off, seg5, seg6, seg6_end): continue
        n = parse_node(img, off); n['kind'] = 'seg5'
        all_nodes.append(n)
    for off in range(seg6, seg6_end, 72):
        if not is_scene_node(img, off, seg5, seg6, seg6_end): continue
        n = parse_node(img, off); n['kind'] = 'seg6'
        all_nodes.append(n)

    # seg7 entries (stride 20): tag(4) sentinel(4) reserved(4) count(4) child_arr_va(4)
    for off in range(seg7, seg7_end, 20):
        if off + 20 > len(img): break
        tag = struct.unpack_from('<I', img, off)[0]
        if (tag & 0xff) != 0x64: break
        cnt = struct.unpack_from('<I', img, off + 0xc)[0]
        ca = struct.unpack_from('<I', img, off + 0x10)[0]
        group_nodes[off] = {'off': off, 'count': cnt, 'child_arr_va': ca, 'kind': 'seg7'}

    # seg8 entries (stride 24): same layout, with extra dword at +0x14
    for off in range(seg8, seg8_end, 24):
        if off + 24 > len(img): break
        tag = struct.unpack_from('<I', img, off)[0]
        if (tag & 0xff) != 0x65: break
        cnt = struct.unpack_from('<I', img, off + 0xc)[0]
        ca = struct.unpack_from('<I', img, off + 0x10)[0]
        group_nodes[off] = {'off': off, 'count': cnt, 'child_arr_va': ca, 'kind': 'seg8'}

    nodes_by_off = {n['off']: n for n in all_nodes}
    seg9_leaves = {}

    def collect_referenced_children(count, ca_va):
        if count == 0 or ca_va == 0: return
        ca_off = ca_va - LB
        if not (0 <= ca_off < len(img)): return
        for i in range(count):
            if ca_off + i*4 + 4 > len(img): break
            cp = struct.unpack_from('<I', img, ca_off + i*4)[0]
            co = cp - LB
            if not (0 <= co < len(img)): continue
            if co in nodes_by_off or co in group_nodes:
                referenced_as_child.add(co)
            elif seg9 <= co < seg9_end:
                if co not in seg9_leaves:
                    seg9_leaves[co] = parse_seg9(img, co)

    for n in all_nodes:
        collect_referenced_children(n['count'], n['child_arr_va'])
    for g in group_nodes.values():
        collect_referenced_children(g['count'], g['child_arr_va'])

    # Roots = scene nodes (seg5/6) NOT referenced as children of anything else.
    # Group nodes (seg7/8) that aren't referenced become roots too (rare but handled).
    roots = [n for n in all_nodes if n['off'] not in referenced_as_child]
    orphan_groups = [g for g in group_nodes.values() if g['off'] not in referenced_as_child]
    print(f'  scene nodes: {len(all_nodes)} (seg5+seg6); group nodes: {len(group_nodes)} (seg7+seg8)')
    print(f'  {len(roots)} scene-node roots, {len(orphan_groups)} orphan groups; {len(seg9_leaves)} seg9 leaves')

    flat = []  # list of (world_matrix, chunk_offsets)

    def visit_scene_node(node, world_mat):
        local_4x4 = matrix_to_4x4(node['matrix'])
        new_world = mat_mul(world_mat, local_4x4)
        visit_children(node['count'], node['child_arr_va'], new_world)

    def visit_group_node(g, world_mat):
        # No transform - just recurse
        visit_children(g['count'], g['child_arr_va'], world_mat)

    def visit_children(count, ca_va, world_mat):
        if count == 0 or ca_va == 0: return
        ca_off = ca_va - LB
        if not (0 <= ca_off < len(img)): return
        for i in range(count):
            if ca_off + i*4 + 4 > len(img): break
            cp = struct.unpack_from('<I', img, ca_off + i*4)[0]
            co = cp - LB
            if co in nodes_by_off:
                visit_scene_node(nodes_by_off[co], world_mat)
            elif co in group_nodes:
                visit_group_node(group_nodes[co], world_mat)
            elif co in seg9_leaves:
                leaf = seg9_leaves[co]
                if leaf['chunk_offsets']:
                    flat.append((world_mat, leaf['chunk_offsets']))

    identity = [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]]
    for r in roots:
        visit_scene_node(r, identity)
    for g in orphan_groups:
        visit_group_node(g, identity)

    print(f'  {len(flat)} positioned chunk groups')

    # For each positioned group, decode chunks and transform vertices
    # Build a single big glb with one mesh per group
    bin_parts = []
    bv = []
    accessors = []
    materials = []
    images = []
    textures = []
    samplers = [{"wrapS": 10497, "wrapT": 10497, "magFilter": 9729, "minFilter": 9729}]
    meshes = []
    nodes_out = []
    tex_id_to_mat = {}
    used_tex_ids = Counter()

    def add_image_from_png(path):
        png_bytes = path.read_bytes()
        pad = (4 - (len(png_bytes) % 4)) % 4
        bv_idx = len(bv)
        offset = sum(len(p) for p in bin_parts)
        bin_parts.append(png_bytes + b'\x00'*pad)
        bv.append({"buffer": 0, "byteOffset": offset, "byteLength": len(png_bytes)})
        img_idx = len(images)
        images.append({"bufferView": bv_idx, "mimeType": "image/png", "name": path.stem})
        return img_idx

    def get_or_create_material(tex_id):
        if tex_id in tex_id_to_mat:
            return tex_id_to_mat[tex_id]
        png = find_png_for_tex_id(tex_id)
        if not png or not png.exists():
            tex_id_to_mat[tex_id] = None; return None
        img_idx = add_image_from_png(png)
        tex_idx = len(textures)
        textures.append({"sampler": 0, "source": img_idx})
        mat_idx = len(materials)
        materials.append({
            "name": f"tex{tex_id}",
            "pbrMetallicRoughness": {"baseColorTexture": {"index": tex_idx, "texCoord": 0}, "metallicFactor": 0.0, "roughnessFactor": 1.0},
            "alphaMode": "MASK", "alphaCutoff": 0.5, "doubleSided": True,
        })
        tex_id_to_mat[tex_id] = mat_idx
        return mat_idx

    n_chunks_emitted = 0
    n_tex_ids_resolved = 0
    n_tex_ids_unmatched = 0

    for grp_idx, (world_mat, chunk_offs) in enumerate(flat):
        primitives = []
        for c_off in chunk_offs:
            verts = get_chunk_vertices(img, c_off)
            if not verts: continue
            tris = get_chunk_tris(img, c_off, len(verts))
            if not tris: continue
            tex_id = get_texture_id_for_chunk(img, c_off)
            if tex_id is not None: used_tex_ids[tex_id] += 1

            # Apply world matrix to positions
            positions = [mat_apply(world_mat, v[0]) for v in verts]
            uvs = [v[1] for v in verts]
            colors = [v[2] for v in verts]

            pos_b = b"".join(struct.pack("<3f", *p) for p in positions)
            uv_b = b"".join(struct.pack("<2f", *u) for u in uvs)
            col_b = b"".join(struct.pack("<4B", *c) for c in colors)
            while len(col_b) % 4: col_b += b"\x00"
            idx_b = b"".join(struct.pack("<H", i) for tri in tris for i in tri)
            idx_count = len(tris) * 3
            while len(idx_b) % 4: idx_b += b"\x00"

            pos_off = sum(len(p) for p in bin_parts); bin_parts.append(pos_b)
            uv_off = sum(len(p) for p in bin_parts); bin_parts.append(uv_b)
            col_off = sum(len(p) for p in bin_parts); bin_parts.append(col_b)
            idx_off = sum(len(p) for p in bin_parts); bin_parts.append(idx_b)

            bv_pos = len(bv); bv.append({"buffer": 0, "byteOffset": pos_off, "byteLength": len(pos_b), "target": 34962})
            bv_uv = len(bv);  bv.append({"buffer": 0, "byteOffset": uv_off,  "byteLength": len(uv_b),  "target": 34962})
            bv_col = len(bv); bv.append({"buffer": 0, "byteOffset": col_off, "byteLength": len(col_b), "target": 34962})
            bv_idx = len(bv); bv.append({"buffer": 0, "byteOffset": idx_off, "byteLength": idx_count*2, "target": 34963})

            xs, ys, zs = zip(*positions)
            acc_pos = len(accessors); accessors.append({"bufferView": bv_pos, "componentType": 5126, "count": len(verts), "type": "VEC3", "min": [min(xs), min(ys), min(zs)], "max": [max(xs), max(ys), max(zs)]})
            acc_uv = len(accessors);  accessors.append({"bufferView": bv_uv, "componentType": 5126, "count": len(verts), "type": "VEC2"})
            acc_col = len(accessors); accessors.append({"bufferView": bv_col, "componentType": 5121, "count": len(verts), "type": "VEC4", "normalized": True})
            acc_idx = len(accessors); accessors.append({"bufferView": bv_idx, "componentType": 5123, "count": idx_count, "type": "SCALAR"})

            prim = {"attributes": {"POSITION": acc_pos, "TEXCOORD_0": acc_uv, "COLOR_0": acc_col}, "indices": acc_idx, "mode": 4}
            if tex_id is not None:
                mat_idx = get_or_create_material(tex_id)
                if mat_idx is not None:
                    prim["material"] = mat_idx
                    n_tex_ids_resolved += 1
                else:
                    n_tex_ids_unmatched += 1

            primitives.append(prim)
            n_chunks_emitted += 1

        if primitives:
            mesh_idx = len(meshes)
            meshes.append({"name": f"group{grp_idx}", "primitives": primitives})
            nodes_out.append({"name": f"node{grp_idx}", "mesh": mesh_idx})

    # Single root node containing all leaf meshes
    root = {"name": target, "children": list(range(1, 1 + len(nodes_out)))}
    all_nodes_json = [root] + nodes_out

    bin_buf = b"".join(bin_parts)
    while len(bin_buf) % 4: bin_buf += b"\x00"

    gltf = {
        "asset": {"version": "2.0", "generator": "SOTE level extractor (positioned, textured)"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": all_nodes_json,
        "meshes": meshes,
        "accessors": accessors,
        "bufferViews": bv,
        "buffers": [{"byteLength": len(bin_buf)}],
        "samplers": samplers,
    }
    if images:
        gltf["images"] = images
        gltf["textures"] = textures
        gltf["materials"] = materials

    json_str = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    while len(json_str) % 4: json_str += b" "

    out_path = OUT / f'{target}.positioned_textured.glb'
    with open(out_path, "wb") as f:
        total = 12 + 8 + len(json_str) + 8 + len(bin_buf)
        f.write(b"glTF")
        f.write(struct.pack("<II", 2, total))
        f.write(struct.pack("<I", len(json_str))); f.write(b"JSON"); f.write(json_str)
        f.write(struct.pack("<I", len(bin_buf))); f.write(b"BIN\x00"); f.write(bin_buf)

    print(f'  emitted {n_chunks_emitted} chunks ({n_tex_ids_resolved} textured, {n_tex_ids_unmatched} unmatched)')
    print(f'  {len(used_tex_ids)} unique tex_ids used')
    print(f'  wrote {out_path}')


if __name__ == '__main__':
    targets = sys.argv[1:] or ['DATA08']
    for t in targets:
        process(t)
