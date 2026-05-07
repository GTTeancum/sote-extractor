"""V2 character mesh extractor.

The seg10 chunk format has TWO render-data layouts:
- LEGACY (level meshes): chunk +0x1c = sc_ptr (strip counts), +0x20 = idx_ptr,
  +0x28 = dc_ptr. Decoder uses sc_ptr+idx_ptr.
- UNIFIED (chunk[+0x1c]=+0x20=0): only chunk +0x28 = dc_ptr is set. The
  dc_struct contains everything (vbuf + indexed strips inline).

dc_struct layout (verified by side-by-side comparison of level vs char):
  Per sub-mesh:
    +0x00  u32 prim_format = 4
    +0x04  u32 vbuf_ptr (40-byte verts: pos[3]+pad+UV[2]+RGBA, LE)
    +0x08  u32 vert_count (this sub-mesh's vertex count)
    +0x0c  u32 0
    +0x10  u32 0
    +0x14..  strip data, each strip = [7, i0, i1, i2, 2]  (one triangle)
  After this sub-mesh's strips, the next sub-mesh begins (or chunk ends).

Total triangles across all sub-meshes = chunk header pc field.
"""
from __future__ import annotations
import struct, json, sys
from pathlib import Path
GAME = Path(r'C:\Games\Star Wars Shadows of the Empire')
sys.path.insert(0, str(GAME / '_extract' / 'tools'))
from extract_level_positioned import (
    parse_node, parse_seg9, find_png_for_tex_id,
    matrix_to_4x4, mat_mul, mat_apply,
)

LB = 0x10000000
REL = GAME / '_extract' / 'dump' / 'relocated'
OUT = GAME / '_extract' / 'dump' / 'decoded'

def read_u32(img, off): return struct.unpack_from('<I', img, off)[0]

def decode_chunk_unified(img, c_off):
    """Decode a chunk using the unified dc_struct format.

    Strip-data byte-code (each command is 5 dwords):
      op=7, i0, i1, i2, sep=2  -> emit triangle (i0, i1, i2)
      op=6, i0, i1, i2, sep=2  -> emit triangle (i0, i2, i1) (reversed winding)
      op=6, i0, i1, i2, i3     -> emit quad as two reversed tris: (i0,i2,i1)+(i0,i3,i2)
      op=5, a, b, c, d         -> setup/no-op (skip 5 dwords)
      op=3, ...                -> terminator (stop this sub-mesh)
      op=4, ...                -> next sub-mesh header (stop strip, outer loop re-reads)
    Sub-mesh boundary: prim_format=4 (and valid vbuf, vert_count, 0, 0).

    Returns list of (vbuf_off, vert_count, [(i0,i1,i2)]).
    """
    # pt field: 5 = opaque, 4 = alpha-tested/transparent; both use dc_struct format
    dc_ptr = read_u32(img, c_off + 0x28)
    if not (LB <= dc_ptr < LB + len(img)): return None
    dc = dc_ptr - LB

    submeshes = []
    p = dc
    safety = 0
    while p + 20 <= len(img) and safety < 8192:
        prim_format = read_u32(img, p)
        if prim_format != 4: break
        vbuf_va = read_u32(img, p + 4)
        vert_count = read_u32(img, p + 8)
        z1 = read_u32(img, p + 0xc)
        z2 = read_u32(img, p + 0x10)
        if not (LB <= vbuf_va < LB + len(img)): break
        if z1 != 0 or z2 != 0: break
        vbuf_off = vbuf_va - LB
        sub_tris = []
        sp = p + 0x14
        # parse strip ops
        while sp + 20 <= len(img):
            op = read_u32(img, sp)
            a = read_u32(img, sp + 4)
            b = read_u32(img, sp + 8)
            c = read_u32(img, sp + 12)
            d = read_u32(img, sp + 16)
            if op == 7 and d == 2:
                # forward-winding triangle
                if a < vert_count and b < vert_count and c < vert_count:
                    sub_tris.append((a, b, c))
                sp += 20
            elif op == 6:
                # op=6 is ALWAYS a reversed-winding quad with 4 explicit indices
                # (a, b, c, d). The previous "d == 2 means single tri" branch was
                # wrong: d=2 is just a real vertex index that happens to equal 2;
                # it's not a sentinel. Confirmed by chunk29 (shoulder pad tops):
                # only 3/4 expected tris emitted under the old rule.
                if (a < vert_count and b < vert_count and
                        c < vert_count and d < vert_count):
                    sub_tris.append((a, c, b))  # tri 1
                    sub_tris.append((a, d, c))  # tri 2
                sp += 20
            elif op == 5:
                # setup/no-op; skip 5 dwords
                sp += 20
            elif op == 3:
                # terminator — end of this sub-mesh's strip data
                sp += 20
                break
            else:
                # op=4 = next sub-mesh header; any other unknown = stop
                break
            safety += 1
            if safety >= 8192: break
        submeshes.append((vbuf_off, vert_count, sub_tris))
        p = sp
    return submeshes


MATERIAL_RULE = 'entry0'  # engine truth: per RE of 0x414730, each submesh uses
                          # texref at chunk[+0x24][+0x08]. No iteration, no skipping.

def get_submesh_materials(img, c_off, n_submeshes):
    """Return per-sub-mesh [(tex_id, display_w, display_h)] from the pool.

    Per RE: chunk[+0x24] points to a pool of 12-byte entries
    {u32 ?, u32 0, u32 texref_ptr}. The N entries starting there map
    1:1 to the chunk's N sub-meshes (in dc_struct order).
    """
    out = [(None, 0, 0)] * n_submeshes
    mat_ptr = read_u32(img, c_off + 0x24)
    if not (LB <= mat_ptr < LB + len(img)):
        return out
    mat_off = mat_ptr - LB
    for i in range(n_submeshes):
        eo = mat_off + i * 12
        if eo + 12 > len(img):
            break
        ptr = read_u32(img, eo + 8)
        if not (LB <= ptr < LB + len(img)):
            continue
        ref_off = ptr - LB
        if ref_off + 12 > len(img):
            continue
        dw, dh = struct.unpack_from('<HH', img, ref_off)
        tid = read_u32(img, ref_off + 8)
        if 0 < tid < 5000:
            out[i] = (tid, dw, dh)
    return out


def get_chunk_material(img, c_off):
    """Return (tex_id, display_w, display_h) for an entire chunk — ONE per chunk.

    Two selection rules supported via MATERIAL_RULE:
      'skip_overlay': skip rgba8mc/i4/i8mc entries, take first ci4/ci8 in window
      'entry0':       use whatever chunk[+0x24] points to directly
    """
    mat_ptr = read_u32(img, c_off + 0x24)
    if not (LB <= mat_ptr < LB + len(img)):
        return None, 0, 0
    mat_off = mat_ptr - LB

    # 'entry0' rule: take whatever chunk[+0x24] directly points to.
    if MATERIAL_RULE == 'entry0':
        ptr = read_u32(img, mat_off + 8)
        if LB <= ptr < LB + len(img):
            ref_off = ptr - LB
            if ref_off + 12 <= len(img):
                dw, dh = struct.unpack_from('<HH', img, ref_off)
                tid = read_u32(img, ref_off + 8)
                if 0 < tid < 5000:
                    return tid, dw, dh
        return None, 0, 0

    first_result = None
    for entry_idx in range(32):
        entry_off = mat_off + entry_idx * 12
        if entry_off + 12 > len(img):
            break
        ptr = read_u32(img, entry_off + 8)
        if not (LB <= ptr < LB + len(img)):
            break
        ref_off = ptr - LB
        if ref_off + 12 > len(img):
            break
        display_w, display_h = struct.unpack_from('<HH', img, ref_off)
        tid = read_u32(img, ref_off + 8)
        if not (0 < tid < 5000):
            break
        if first_result is None:
            first_result = (tid, display_w, display_h)
        png = find_png_for_tex_id(tid)
        if png is not None:
            n = png.name
            is_overlay = not ('ci8' in n or 'ci4' in n)
        else:
            is_overlay = True  # unknown format → skip
        if not is_overlay:
            return tid, display_w, display_h

    if first_result is not None:
        return first_result
    return None, 0, 0


def get_uv_scale(tex_id, display_w, display_h):
    """Return UV scale factors — always (1.0, 1.0).

    Vertex UVs are in [0,1] normalized range for the actual stored texture.
    All probed UV ranges span approximately [0,1], confirming no additional
    scale transform is applied.  The TextureRef display dimensions are used
    by the engine for texture-stage setup (e.g. LOD, addressing) but are NOT
    applied as a UV multiplier to the vertex coordinates.
    """
    return 1.0, 1.0

def get_chunk_vertices_local(img, vbuf_off, vert_count):
    """Read 40-byte vertices: pos[3]float + pad + UV[2]float + 4 dwords (low byte = RGBA)."""
    out = []
    for i in range(vert_count):
        v_off = vbuf_off + i * 40
        if v_off + 40 > len(img): break
        pos = struct.unpack_from('<3f', img, v_off)
        uv = struct.unpack_from('<2f', img, v_off + 0x10)
        r = img[v_off + 0x18]; g = img[v_off + 0x1c]
        b = img[v_off + 0x20]; a = img[v_off + 0x24]
        out.append((pos, uv, (r, g, b, a)))
    return out

def _load_scene_tables(img, segs, seg_end):
    """Parse scene/group tables from all segments. Returns (scene, group, seg9, seg9_end)."""
    seg5,seg5_end = segs[5],seg_end[5]
    seg6,seg6_end = segs[6],seg_end[6]
    seg7,seg7_end = segs[7],seg_end[7]
    seg8,seg8_end = segs[8],seg_end[8]
    scene = {}
    p = seg5
    while p+72 <= seg5_end:
        if (struct.unpack_from('<I',img,p)[0]&0xff)!=0x65: break
        scene[p] = parse_node(img, p); scene[p]['kind']='seg5'; p+=72
    p = seg6
    while p+72 <= seg6_end:
        if (struct.unpack_from('<I',img,p)[0]&0xff)!=0x64: break
        scene[p] = parse_node(img, p); scene[p]['kind']='seg6'; p+=72
    group = {}
    p = seg7
    while p+20 <= seg7_end:
        if (struct.unpack_from('<I',img,p)[0]&0xff)!=0x64: break
        cnt = struct.unpack_from('<I',img,p+0xc)[0]
        ca = struct.unpack_from('<I',img,p+0x10)[0]
        group[p] = {'count':cnt,'ca':ca,'kind':'seg7'}; p += 20
    p = seg8
    while p+24 <= seg8_end:
        if (struct.unpack_from('<I',img,p)[0]&0xff)!=0x65: break
        cnt = struct.unpack_from('<I',img,p+0xc)[0]
        ca = struct.unpack_from('<I',img,p+0x10)[0]
        group[p] = {'count':cnt,'ca':ca,'kind':'seg8'}; p += 24
    return scene, group


def _walk_to_flat(img, root_offset, scene, group, seg9, seg9_end):
    """Walk tree from root_offset, return list of (world_matrix, c_off)."""
    flat = []
    ident = [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]]

    def walk(off, world):
        if off in scene:
            n = scene[off]
            local = matrix_to_4x4(n['matrix'])
            new_world = mat_mul(world, local)
            if n['count'] and n['child_arr_va']:
                ca = n['child_arr_va'] - LB
                for i in range(n['count']):
                    cp = struct.unpack_from('<I', img, ca + i*4)[0]
                    walk(cp - LB, new_world)
        elif off in group:
            g = group[off]
            if g['count'] and g['ca']:
                ca = g['ca'] - LB
                for i in range(g['count']):
                    cp = struct.unpack_from('<I', img, ca + i*4)[0]
                    walk(cp - LB, world)
        elif seg9 <= off < seg9_end:
            leaf = parse_seg9(img, off)
            for c_off in leaf['chunk_offsets']:
                flat.append((world, c_off))

    walk(root_offset, ident)
    return flat


def _walk_to_flat_rest(img, root_offset, scene, group, seg9, seg9_end):
    """Like _walk_to_flat but accumulates translation-only (zeroed rotation) matrices.

    Each bone's local matrix is stripped to just its translation component.
    The result is a 'rest pose' where all chunks are unfolded along the bone
    chain translations with no rotational pose applied.
    """
    flat = []
    ident = [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]]

    def trans_only(m):
        """Keep translation, zero rotation."""
        return [[1,0,0,m[0][3]],[0,1,0,m[1][3]],[0,0,1,m[2][3]],[0,0,0,1]]

    def walk(off, world):
        if off in scene:
            n = scene[off]
            local_rest = trans_only(matrix_to_4x4(n['matrix']))
            new_world = mat_mul(world, local_rest)
            if n['count'] and n['child_arr_va']:
                ca = n['child_arr_va'] - LB
                for i in range(n['count']):
                    cp = struct.unpack_from('<I', img, ca + i*4)[0]
                    walk(cp - LB, new_world)
        elif off in group:
            g = group[off]
            if g['count'] and g['ca']:
                ca = g['ca'] - LB
                for i in range(g['count']):
                    cp = struct.unpack_from('<I', img, ca + i*4)[0]
                    walk(cp - LB, world)
        elif seg9 <= off < seg9_end:
            leaf = parse_seg9(img, off)
            for c_off in leaf['chunk_offsets']:
                flat.append((world, c_off))

    walk(root_offset, ident)
    return flat


def emit_glb(target, root_kind, root_offsets, root_idxs, label, rest_pose=False, no_pose=False):
    """Walk one or more seg5 subtrees, merge chunk lists (deduplicated), emit glb.

    root_offsets: single int or list of ints (image offsets of seg5 roots)
    root_idxs:    matching index/indices for display only
    rest_pose:    if True, zero all bone rotations (keep translations only)
                  to produce an unfolded base/rest pose
    no_pose:      if True, ignore ALL transforms — emit raw vbuf vertices for
                  every chunk with identity matrix. Chunks will overlap at
                  origin in their local-space form. Diagnostic mode to check
                  whether transforms are collapsing geometry.
    """
    if isinstance(root_offsets, int):
        root_offsets = [root_offsets]
        root_idxs = [root_idxs]

    img = (REL / f'{target}.img').read_bytes()
    hdr = json.loads((REL / f'{target}.json').read_text())
    pts = {p['index']: p for p in hdr['header_pointers_resolved'] if p['is_pointer_into_image']}
    segs = {i: pts[i]['offset_in_image'] for i in pts}
    by_off = sorted(segs.items(), key=lambda x: x[1])
    seg_end = {idx: (by_off[k+1][1] if k+1 < len(by_off) else len(img)) for k,(idx,_) in enumerate(by_off)}
    seg9, seg9_end = segs[9], seg_end[9]

    scene, group = _load_scene_tables(img, segs, seg_end)

    walker = _walk_to_flat_rest if rest_pose else _walk_to_flat

    # Collect chunks from all roots; deduplicate by c_off (keep first world_mat)
    seen_coffs = set()
    flat = []
    for root_offset, root_idx in zip(root_offsets, root_idxs):
        sub = walker(img, root_offset, scene, group, seg9, seg9_end)
        added = 0
        for world, c_off in sub:
            if c_off not in seen_coffs:
                seen_coffs.add(c_off)
                flat.append((world, c_off))
                added += 1
        print(f'  seg5[{root_idx}]: {len(sub)} chunks ({added} new)')
    print(f'  total: {len(flat)} unique chunks')

    # Compute root-inverse to center the character at origin.
    # For the normal (posed) export: invert the root's full rigid matrix so the
    # character is centred at origin in its level-pose orientation.
    # For rest_pose: rotations are already zeroed; root_inv just removes the
    # root translation (pure negative-translation matrix).
    ident = [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]]
    def _mat_inv_rigid(m):
        """Inverse of a rigid-body (rotation+translation) 4x4 matrix."""
        Rt = [[m[j][i] for j in range(3)] for i in range(3)]
        t  = [m[i][3] for i in range(3)]
        nt = [-sum(Rt[i][j]*t[j] for j in range(3)) for i in range(3)]
        r  = [[0.0]*4 for _ in range(4)]
        for i in range(3):
            r[i][:3] = Rt[i]; r[i][3] = nt[i]
        r[3][3] = 1.0
        return r
    primary_root = root_offsets[0]
    if primary_root in scene:
        root_local = matrix_to_4x4(scene[primary_root]['matrix'])
        if rest_pose:
            # Only cancel the root translation, not its rotation
            tx, ty, tz = root_local[0][3], root_local[1][3], root_local[2][3]
            root_inv = [[1,0,0,-tx],[0,1,0,-ty],[0,0,1,-tz],[0,0,0,1]]
        else:
            root_inv = _mat_inv_rigid(root_local)
    else:
        root_inv = ident

    # Build glb
    bin_parts = []; bv = []; accessors = []; meshes = []; nodes_out = []
    materials = []; images_ = []; textures = []
    samplers = [{"wrapS":10497,"wrapT":10497,"magFilter":9729,"minFilter":9729}]
    PNG_DIR = GAME / '_extract' / 'dump' / 'decoded' / 'level_textures'
    tex_id_to_mat = {}
    def add_image_from_png(path):
        pb = path.read_bytes(); pad = (4 - (len(pb) % 4)) % 4
        bv_idx = len(bv); off = sum(len(p) for p in bin_parts)
        bin_parts.append(pb + b'\x00'*pad)
        bv.append({"buffer":0,"byteOffset":off,"byteLength":len(pb)})
        img_idx = len(images_)
        images_.append({"bufferView":bv_idx,"mimeType":"image/png","name":path.stem})
        return img_idx
    def get_or_create_material(tex_id):
        if tex_id in tex_id_to_mat: return tex_id_to_mat[tex_id]
        png = find_png_for_tex_id(tex_id)
        if not png or not png.exists(): tex_id_to_mat[tex_id] = None; return None
        img_idx = add_image_from_png(png); tex_idx = len(textures)
        textures.append({"sampler":0,"source":img_idx})
        mat_idx = len(materials)
        materials.append({"name":f"tex{tex_id}",
            "pbrMetallicRoughness":{"baseColorTexture":{"index":tex_idx,"texCoord":0},
            "metallicFactor":0.0,"roughnessFactor":1.0},
            "alphaMode":"MASK","alphaCutoff":0.5,"doubleSided":True})
        tex_id_to_mat[tex_id] = mat_idx; return mat_idx

    n_chunks_emitted = 0
    n_total_tris = 0
    for grp_idx, (world_mat, c_off) in enumerate(flat):
        submeshes = decode_chunk_unified(img, c_off)
        if not submeshes: continue
        # Resolve ONE material for the whole chunk (all sub-meshes share it)
        tex_id, display_w, display_h = get_chunk_material(img, c_off)
        scale_u, scale_v = get_uv_scale(tex_id, display_w, display_h)
        chunk_mat = get_or_create_material(tex_id) if tex_id is not None else None
        primitives = []
        for sub_idx, (vbuf_off, vert_count, tris) in enumerate(submeshes):
            if not tris or not vert_count: continue
            verts = get_chunk_vertices_local(img, vbuf_off, vert_count)
            if len(verts) != vert_count: continue
            if no_pose:
                # No transform at all — raw local-space vbuf positions.
                # Still apply Z-up→Y-up axis swap so Blender orientation is sane.
                raw_pos = [v[0] for v in verts]
            else:
                rel_mat = mat_mul(root_inv, world_mat)
                raw_pos = [mat_apply(rel_mat, v[0]) for v in verts]
            # Game uses Z-up coordinates; glTF uses Y-up.
            # Standard conversion: (x, y, z)_game → (x, z, -y)_glTF
            # This is a pure rotation (det=+1), so triangle winding is preserved.
            positions = [(x, z, -y) for x, y, z in raw_pos]
            # Scale UVs: vertex UVs are in [0,1] of display space;
            # multiply to get actual texel coords (texture tiles with GL_REPEAT)
            uvs = [(v[1][0] * scale_u, v[1][1] * scale_v) for v in verts]
            colors = [v[2] for v in verts]
            pos_b = b"".join(struct.pack("<3f", *p) for p in positions)
            uv_b = b"".join(struct.pack("<2f", *u) for u in uvs)
            col_b = b"".join(struct.pack("<4B", *c) for c in colors)
            while len(col_b) % 4: col_b += b"\x00"
            idx_b = b"".join(struct.pack("<H", i) for tri in tris for i in tri)
            idx_count = len(tris) * 3
            while len(idx_b) % 4: idx_b += b"\x00"
            po = sum(len(p) for p in bin_parts); bin_parts.append(pos_b)
            uo = sum(len(p) for p in bin_parts); bin_parts.append(uv_b)
            co_ = sum(len(p) for p in bin_parts); bin_parts.append(col_b)
            io = sum(len(p) for p in bin_parts); bin_parts.append(idx_b)
            bv_pos = len(bv); bv.append({"buffer":0,"byteOffset":po,"byteLength":len(pos_b),"target":34962})
            bv_uv = len(bv);  bv.append({"buffer":0,"byteOffset":uo,"byteLength":len(uv_b),"target":34962})
            bv_col = len(bv); bv.append({"buffer":0,"byteOffset":co_,"byteLength":len(col_b),"target":34962})
            bv_idx = len(bv); bv.append({"buffer":0,"byteOffset":io,"byteLength":idx_count*2,"target":34963})
            xs,ys,zs = zip(*positions)
            ap = len(accessors); accessors.append({"bufferView":bv_pos,"componentType":5126,"count":vert_count,"type":"VEC3","min":[min(xs),min(ys),min(zs)],"max":[max(xs),max(ys),max(zs)]})
            au = len(accessors); accessors.append({"bufferView":bv_uv,"componentType":5126,"count":vert_count,"type":"VEC2"})
            ac = len(accessors); accessors.append({"bufferView":bv_col,"componentType":5121,"count":vert_count,"type":"VEC4","normalized":True})
            ai = len(accessors); accessors.append({"bufferView":bv_idx,"componentType":5123,"count":idx_count,"type":"SCALAR"})
            prim = {"attributes":{"POSITION":ap,"TEXCOORD_0":au,"COLOR_0":ac},"indices":ai,"mode":4}
            if chunk_mat is not None: prim["material"] = chunk_mat
            primitives.append(prim)
            n_total_tris += len(tris)
        if primitives:
            mi = len(meshes); meshes.append({"name":f"chunk{grp_idx}","primitives":primitives})
            nodes_out.append({"name":f"chunk{grp_idx}","mesh":mi})
            n_chunks_emitted += 1

    root = {"name":label,"children":list(range(1,1+len(nodes_out)))}
    all_nodes_json = [root]+nodes_out
    bin_buf = b"".join(bin_parts)
    while len(bin_buf) % 4: bin_buf += b"\x00"
    gltf = {"asset":{"version":"2.0","generator":"SOTE char extractor v2 (unified dc)"},
        "scene":0,"scenes":[{"nodes":[0]}],"nodes":all_nodes_json,
        "meshes":meshes,"accessors":accessors,"bufferViews":bv,
        "buffers":[{"byteLength":len(bin_buf)}],"samplers":samplers}
    if images_: gltf["images"] = images_; gltf["textures"] = textures; gltf["materials"] = materials
    js = json.dumps(gltf, separators=(",",":")).encode("utf-8")
    while len(js) % 4: js += b" "
    out_path = OUT / f'{target}.{label}.glb'
    with open(out_path,"wb") as f:
        total = 12+8+len(js)+8+len(bin_buf)
        f.write(b"glTF"); f.write(struct.pack("<II",2,total))
        f.write(struct.pack("<I",len(js))); f.write(b"JSON"); f.write(js)
        f.write(struct.pack("<I",len(bin_buf))); f.write(b"BIN\x00"); f.write(bin_buf)
    print(f'  -> {out_path}  ({n_chunks_emitted} chunks, {n_total_tris} tris)')

if __name__ == '__main__':
    target = sys.argv[1] if len(sys.argv) > 1 else 'DATA04'
    img = (REL / f'{target}.img').read_bytes()
    hdr = json.loads((REL / f'{target}.json').read_text())
    pts = {p['index']: p for p in hdr['header_pointers_resolved'] if p['is_pointer_into_image']}
    segs = {i: pts[i]['offset_in_image'] for i in pts}
    seg5_base = segs[5]
    seg5_offs = []
    p = seg5_base
    while p + 72 <= len(img):
        if (struct.unpack_from('<I', img, p)[0] & 0xff) != 0x65: break
        seg5_offs.append(p); p += 72

    if len(sys.argv) > 2:
        idx = int(sys.argv[2])
        label = sys.argv[3] if len(sys.argv) > 3 else f'seg5_{idx}_v2'
        print(f'{target} seg5[{idx}] -> {label}')
        emit_glb(target, 'seg5', seg5_offs[idx], idx, label)
    else:
        # Dash (Humn) uses three seg5 sub-trees with overlapping chunks:
        #   seg5[713]: main body (40 chunks, ~693 tris) — primary root
        #   seg5[723]: same chunks as 713 (LOD/anim variant, all duplicates)
        #   seg5[730]: same chunks as 713 (LOD/anim variant, all duplicates)
        # The single root seg5[713] captures all confirmed unique Dash geometry.
        print(f'\n{target} Dash posed (seg5[713]) -> dash_v2')
        dash_roots = [713]
        emit_glb(target, 'seg5',
                 [seg5_offs[i] for i in dash_roots], dash_roots, 'dash_v2')

        print(f'\n{target} Dash rest pose (seg5[713], zeroed rotations) -> dash_rest')
        emit_glb(target, 'seg5',
                 [seg5_offs[i] for i in dash_roots], dash_roots, 'dash_rest', rest_pose=True)

        print(f'\n{target} Dash NO-POSE (seg5[713], identity transforms) -> dash_nopose')
        emit_glb(target, 'seg5',
                 [seg5_offs[i] for i in dash_roots], dash_roots, 'dash_nopose', no_pose=True)

        # Variant: use raw chunk[+0x24] entry directly (no overlay-skip)
        import extract_chars_v2 as _self
        _self.MATERIAL_RULE = 'entry0'
        print(f'\n{target} Dash entry0 material rule (seg5[713]) -> dash_entry0')
        emit_glb(target, 'seg5',
                 [seg5_offs[i] for i in dash_roots], dash_roots, 'dash_entry0')
        _self.MATERIAL_RULE = 'skip_overlay'

        print(f'\n{target} Trop0 -> trop0_v2')
        emit_glb(target, 'seg5', seg5_offs[38], 38, 'trop0_v2')
