"""SOTE PC asset extractor — GUI front-end.

Two checkboxes:
  [x] Extract levels      -> all DATA##.positioned_textured.glb
  [x] Extract characters  -> all chrNN_*.glb (posed + rest)

Pipeline:
  1. (always) decode level textures into <game>/_extract/dump/decoded/level_textures
  2. (if levels)     run level positioned extractor for every DATA##.img
  3. (if chars)      run batch character/prop exporter

Designed for PyInstaller --onefile. All extractor logic is imported as modules
so the same code paths run from python and from the frozen .exe.
"""
from __future__ import annotations
import os, sys, threading, queue, traceback
from pathlib import Path

import tkinter as tk
from tkinter import ttk, filedialog, scrolledtext


# ---------------------------------------------------------------------------
# Frozen-bundle awareness
# ---------------------------------------------------------------------------

def _bundle_dir() -> Path:
    """Return the dir containing the running .exe or .py."""
    if getattr(sys, 'frozen', False):
        return Path(sys.executable).parent
    return Path(__file__).resolve().parent


def _default_game_dir() -> Path:
    """Best-effort default for the game install path."""
    here = _bundle_dir()
    # Walk up looking for a 'Sdata' sibling.
    for cand in (here, *here.parents):
        if (cand / 'Sdata' / 'Shadows.exe').exists():
            return cand
        if (cand.parent / 'Sdata' / 'Shadows.exe').exists():
            return cand.parent
    # Fallback to the known install path on the dev machine.
    fallback = Path(r'C:\Games\Star Wars Shadows of the Empire')
    if (fallback / 'Sdata' / 'Shadows.exe').exists():
        return fallback
    return here


# ---------------------------------------------------------------------------
# Worker — runs in a background thread, writes progress to a queue.
# ---------------------------------------------------------------------------

class Worker(threading.Thread):
    def __init__(self, game_dir: Path, do_levels: bool, do_chars: bool,
                 q: queue.Queue):
        super().__init__(daemon=True)
        self.game_dir = game_dir
        self.do_levels = do_levels
        self.do_chars = do_chars
        self.q = q
        self.stop_flag = threading.Event()

    def log(self, msg: str):
        self.q.put(('log', msg))

    def status(self, msg: str):
        self.q.put(('status', msg))

    def done(self, ok: bool, msg: str):
        self.q.put(('done', (ok, msg)))

    def run(self):
        try:
            self._run()
        except Exception:
            self.log('FATAL: ' + traceback.format_exc())
            self.done(False, 'aborted')

    def _ensure_tools_on_path(self):
        tools = self.game_dir / '_extract' / 'tools'
        if str(tools) not in sys.path:
            sys.path.insert(0, str(tools))

    def _run(self):
        self.log(f'Game folder: {self.game_dir}')
        sdata = self.game_dir / 'Sdata'
        if not (sdata / 'Shadows.exe').exists():
            self.log(f'ERROR: Sdata\\Shadows.exe not found under {self.game_dir}')
            self.done(False, 'wrong game folder'); return

        rel = self.game_dir / '_extract' / 'dump' / 'relocated'
        self._ensure_tools_on_path()

        # Step 0 — relocate DATA##.DLL → DATA##.img + .json (always; idempotent)
        self.status('Relocating DATA archives...')
        self.log('\n=== Step 0/3: relocate DATA##.DLL into flat images ===')
        try:
            import build_relocated_image as bri
            bri.GAME = self.game_dir
            bri.SDATA = sdata
            bri.OUT = rel
            bri.NOTES = self.game_dir / '_extract' / 'notes' / 'phase1_relocated.md'
            bri.OUT.mkdir(parents=True, exist_ok=True)
            bri.NOTES.parent.mkdir(parents=True, exist_ok=True)
            bri.main()
        except Exception:
            self.log('ERROR in relocate step:\n' + traceback.format_exc())
            self.done(False, 'relocate step failed'); return
        if self.stop_flag.is_set(): self.done(False, 'cancelled'); return
        if not list(rel.glob('DATA*.img')):
            self.log(f'ERROR: no .img files produced in {rel}')
            self.done(False, 'no DATA archives found'); return

        # Step 1 — textures (always; both pipelines depend on them)
        self.status('Decoding level textures...')
        self.log('\n=== Step 1/3: decode level textures ===')
        try:
            import extract_level_textures as elt
            # Patch every module-level path so they all honor the chosen folder
            elt.GAME = self.game_dir
            elt.EXE = self.game_dir / 'Sdata' / 'Shadows.exe'
            elt.OUT_DIR = self.game_dir / '_extract' / 'dump' / 'decoded' / 'level_textures'
            elt.OUT_DIR.mkdir(parents=True, exist_ok=True)
            elt.extract_all()
        except Exception:
            self.log('ERROR in texture extraction:\n' + traceback.format_exc())
            self.done(False, 'texture step failed'); return
        if self.stop_flag.is_set(): self.done(False, 'cancelled'); return

        # Step 2 — levels
        if self.do_levels:
            self.status('Extracting levels...')
            self.log('\n=== Step 2/3: extract level GLBs ===')
            try:
                import extract_level_positioned as elp
                elp.GAME = self.game_dir
                elp.REL = self.game_dir / '_extract' / 'dump' / 'relocated'
                elp.PNG_DIR = self.game_dir / '_extract' / 'dump' / 'decoded' / 'level_textures'
                elp.OUT = self.game_dir / '_extract' / 'dump' / 'decoded'
                for i in range(32):
                    if self.stop_flag.is_set(): self.done(False, 'cancelled'); return
                    target = f'DATA{i:02d}'
                    img_path = elp.REL / f'{target}.img'
                    if not img_path.exists(): continue
                    self.log(f'  {target}...')
                    elp.process(target)
            except Exception:
                self.log('ERROR in level extraction:\n' + traceback.format_exc())
                self.done(False, 'level step failed'); return
        else:
            self.log('\n=== Step 2/3: skipped (levels not selected) ===')

        # Step 3 — characters / props
        if self.do_chars:
            self.status('Extracting characters / props...')
            self.log('\n=== Step 3/3: extract character / prop GLBs ===')
            try:
                self._run_batch_chars()
            except Exception:
                self.log('ERROR in char extraction:\n' + traceback.format_exc())
                self.done(False, 'char step failed'); return
        else:
            self.log('\n=== Step 3/3: skipped (characters not selected) ===')

        self.status('Done.')
        self.done(True, 'all selected steps complete')

    # --- batch char export, inlined so we control the log path ---
    def _run_batch_chars(self):
        import struct, json
        import extract_chars_v2 as ecv2
        import extract_level_positioned as elp
        from extract_chars_v2 import (_load_scene_tables, _walk_to_flat,
                                       get_chunk_material, decode_chunk_unified,
                                       emit_glb)
        # find_png_for_tex_id lives in extract_level_positioned and uses its
        # own module-level PNG_DIR — patch it here too even if the level step
        # was skipped, since char export still needs PNG lookup.
        elp.GAME = self.game_dir
        elp.REL = self.game_dir / '_extract' / 'dump' / 'relocated'
        elp.PNG_DIR = self.game_dir / '_extract' / 'dump' / 'decoded' / 'level_textures'
        elp.OUT = self.game_dir / '_extract' / 'dump' / 'decoded'
        ecv2.GAME = self.game_dir
        ecv2.REL = self.game_dir / '_extract' / 'dump' / 'relocated'
        ecv2.OUT = self.game_dir / '_extract' / 'dump' / 'decoded'
        rel = ecv2.REL
        LB = ecv2.LB

        DASH_TEXS = {101, 116, 218, 222, 224, 225, 226, 557, 564, 358, 494, 712,
                     616, 617, 618, 619, 620, 1167, 217}

        def candidates_for(target):
            img_path = rel / f'{target}.img'
            if not img_path.exists(): return []
            img = img_path.read_bytes()
            hdr = json.loads((rel / f'{target}.json').read_text())
            pts = {p['index']: p for p in hdr['header_pointers_resolved']
                   if p['is_pointer_into_image']}
            segs = {i: pts[i]['offset_in_image'] for i in pts}
            if 5 not in segs or 9 not in segs: return []
            by_off = sorted(segs.items(), key=lambda x: x[1])
            seg_end = {idx: (by_off[k+1][1] if k+1 < len(by_off) else len(img))
                       for k, (idx, _) in enumerate(by_off)}
            seg9, seg9_end = segs[9], seg_end[9]
            scene, group = _load_scene_tables(img, segs, seg_end)
            seg5_base = segs[5]
            seg5_offs = []
            p = seg5_base
            while p + 72 <= len(img):
                if (struct.unpack_from('<I', img, p)[0] & 0xff) != 0x65: break
                seg5_offs.append(p); p += 72
            out = []
            seen = set()
            for idx, root in enumerate(seg5_offs):
                try:
                    flat = _walk_to_flat(img, root, scene, group, seg9, seg9_end)
                except Exception:
                    continue
                n = len(flat)
                if n < 15 or n > 60: continue
                tex_set = set(); total_tris = 0
                for _, c_off in flat:
                    try:
                        sm = decode_chunk_unified(img, c_off)
                        if sm: total_tris += sum(len(t) for _, _, t in sm)
                        tid, _, _ = get_chunk_material(img, c_off)
                        if tid: tex_set.add(tid)
                    except Exception: pass
                if total_tris < 200 or len(tex_set) < 2: continue
                sig = (n, total_tris, tuple(sorted(tex_set)))
                if sig in seen: continue
                seen.add(sig)
                out.append({'target': target, 'root_idx': idx,
                            'chunks': n, 'tris': total_tris,
                            'tex_set': frozenset(tex_set), 'root_off': root})
            return out

        # Collect candidates from all DATA files
        all_cands = []
        for i in range(32):
            if self.stop_flag.is_set(): return
            target = f'DATA{i:02d}'
            self.log(f'  scanning {target}...')
            all_cands.extend(candidates_for(target))

        # Group by texture-set jaccard >= 0.5
        def jaccard(a, b):
            if not a or not b: return 0.0
            return len(a & b) / max(1, len(a | b))
        groups = []
        for ci, c in enumerate(all_cands):
            placed = False
            for gi, (cs, members) in enumerate(groups):
                if jaccard(c['tex_set'], cs) >= 0.5:
                    members.append(ci)
                    groups[gi] = (cs | c['tex_set'], members)
                    placed = True; break
            if not placed:
                groups.append((set(c['tex_set']), [ci]))

        def is_dash(cs):
            return len(cs & DASH_TEXS) >= 6

        ordered = []
        for gi, (cs, members) in enumerate(groups):
            if is_dash(cs): continue
            best = max(all_cands[i]['tris'] for i in members)
            ordered.append((best, gi, cs, members))
        ordered.sort(reverse=True)

        manifest = ['file\tgroup\trole\tpose\tchunks\ttris\tn_textures\ttextures(first 16)']
        for rank, (_, gi, cs, members) in enumerate(ordered, start=1):
            grp_id = f'chr{rank:02d}'
            members_sorted = sorted(members, key=lambda i: -all_cands[i]['tris'])
            for vi, mi in enumerate(members_sorted):
                if self.stop_flag.is_set(): return
                c = all_cands[mi]
                role = 'main' if vi == 0 else f'lod{vi}'
                base = f'{grp_id}_{role}_s{c["root_idx"]}_c{c["chunks"]}_t{c["tris"]}'
                texs = sorted(c['tex_set'])[:16]
                # posed
                self.log(f'  exporting {c["target"]}.{base}.glb')
                try:
                    emit_glb(c['target'], 'seg5', c['root_off'], c['root_idx'], base)
                    manifest.append(f'{c["target"]}.{base}.glb\t{grp_id}\t{role}\tposed\t{c["chunks"]}\t{c["tris"]}\t{len(c["tex_set"])}\t{texs}')
                except Exception as e:
                    self.log(f'    ERROR (posed): {e}')
                # rest
                rest = f'{base}_rest'
                self.log(f'  exporting {c["target"]}.{rest}.glb')
                try:
                    emit_glb(c['target'], 'seg5', c['root_off'], c['root_idx'],
                             rest, rest_pose=True)
                    manifest.append(f'{c["target"]}.{rest}.glb\t{grp_id}\t{role}\trest\t{c["chunks"]}\t{c["tris"]}\t{len(c["tex_set"])}\t{texs}')
                except Exception as e:
                    self.log(f'    ERROR (rest): {e}')

        mfp = ecv2.OUT / 'character_manifest.tsv'
        mfp.write_text('\n'.join(manifest), encoding='utf-8')
        self.log(f'Manifest -> {mfp}')
        self.log(f'Total groups: {len(ordered)}, total exports: {len(manifest) - 1}')


# ---------------------------------------------------------------------------
# GUI
# ---------------------------------------------------------------------------

class App:
    def __init__(self, root: tk.Tk):
        self.root = root
        root.title('SOTE Asset Extractor')
        root.geometry('760x520')

        frm = ttk.Frame(root, padding=10)
        frm.pack(fill=tk.BOTH, expand=True)

        # Game folder picker
        path_row = ttk.Frame(frm); path_row.pack(fill=tk.X, pady=(0, 6))
        ttk.Label(path_row, text='Game folder:').pack(side=tk.LEFT)
        self.game_var = tk.StringVar(value=str(_default_game_dir()))
        ttk.Entry(path_row, textvariable=self.game_var).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=6)
        ttk.Button(path_row, text='Browse...', command=self._browse).pack(side=tk.LEFT)

        # Checkboxes
        opt = ttk.LabelFrame(frm, text='Extract', padding=8)
        opt.pack(fill=tk.X, pady=6)
        self.levels_var = tk.BooleanVar(value=True)
        self.chars_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(opt, text='Levels (positioned scene GLBs per DATA file)',
                        variable=self.levels_var).pack(anchor=tk.W)
        ttk.Checkbutton(opt, text='Characters / props (posed + rest GLBs)',
                        variable=self.chars_var).pack(anchor=tk.W)

        # Buttons
        btn_row = ttk.Frame(frm); btn_row.pack(fill=tk.X, pady=6)
        self.run_btn = ttk.Button(btn_row, text='Run', command=self._run)
        self.run_btn.pack(side=tk.LEFT)
        self.cancel_btn = ttk.Button(btn_row, text='Cancel', command=self._cancel,
                                     state=tk.DISABLED)
        self.cancel_btn.pack(side=tk.LEFT, padx=6)
        self.status_var = tk.StringVar(value='Idle.')
        ttk.Label(btn_row, textvariable=self.status_var).pack(side=tk.LEFT, padx=12)

        # Log
        self.log = scrolledtext.ScrolledText(frm, height=20, wrap=tk.WORD,
                                             font=('Consolas', 9))
        self.log.pack(fill=tk.BOTH, expand=True, pady=(6, 0))

        self.q = queue.Queue()
        self.worker: Worker | None = None
        self.root.after(100, self._drain)

    # -- UI handlers ---
    def _browse(self):
        d = filedialog.askdirectory(initialdir=self.game_var.get(),
                                    title='Select Star Wars: Shadows of the Empire folder')
        if d: self.game_var.set(d)

    def _run(self):
        if self.worker and self.worker.is_alive(): return
        gd = Path(self.game_var.get())
        if not (gd / 'Sdata' / 'Shadows.exe').exists():
            self._log_msg(f'WARNING: Sdata\\Shadows.exe not found under {gd}\n')
        if not self.levels_var.get() and not self.chars_var.get():
            self._log_msg('Nothing selected.\n')
            return
        self.log.delete('1.0', tk.END)
        self.run_btn.configure(state=tk.DISABLED)
        self.cancel_btn.configure(state=tk.NORMAL)
        self.worker = Worker(gd, self.levels_var.get(), self.chars_var.get(), self.q)
        self.worker.start()

    def _cancel(self):
        if self.worker:
            self.worker.stop_flag.set()
            self.status_var.set('Cancelling...')

    def _log_msg(self, msg: str):
        self.log.insert(tk.END, msg)
        self.log.see(tk.END)

    def _drain(self):
        try:
            while True:
                kind, payload = self.q.get_nowait()
                if kind == 'log':
                    self._log_msg(payload + '\n')
                elif kind == 'status':
                    self.status_var.set(payload)
                elif kind == 'done':
                    ok, msg = payload
                    self.status_var.set('Done.' if ok else f'Stopped: {msg}')
                    self.run_btn.configure(state=tk.NORMAL)
                    self.cancel_btn.configure(state=tk.DISABLED)
        except queue.Empty:
            pass
        self.root.after(100, self._drain)


def main():
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == '__main__':
    main()
