"""train1 Round A: the live builds of one checkpoint -> the live page's sample folders and eval rows.
  <python with numpy> -I -B live_to_samples.py --batch BATCH_DIR --out LIVE_OUT_DIR --mesh MESH.npz --run-dir LIVE/train/<run>
        --step N [--tree TREE] [--model 'this run'] [--fake-note TEXT]
Reads LIVE_OUT_DIR/episodes/<task>.json and images/ (live_job.py) and BATCH_DIR/cases.json (make_live_ra.py).
Writes RUN_DIR/samples/step_<N>/<person id>/{photo.jpg, build.jpg, trace.txt, result.json} and appends the 'live' rows
of this checkpoint to RUN_DIR/eval_laptop.jsonl (sync_live.py merges them into eval.jsonl).
  photo.jpg   the person's first reference photo
  build.jpg   the model's last picture in the first photo's own view (its own light and camera); without one, the final front
              picture of the handed-in build (fixed evaluation light and camera); without that, the last picture the model saw
  trace.txt   the cells as the model wrote them, each with the first lines of the scene's reply; place names masked
  result.json the numbers of this person at this checkpoint
Front gap: the build's head = start head + the sum of its face edits (from the handed-in character file), against the
person's true head, front view, after scaling (the build agent's gap2, rounda/roundb/prod_counts.py); start = doing nothing.
Light side: the tree's own light measure on photo.jpg and build.jpg (light_side.py). Pictures are copied only when the
person's place check passes; no file holds a place id or a person word (placemask.LABEL_WORD) (checked at the end, the folder is removed if one does)."""
import argparse, collections, json, os, re, shutil, subprocess, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import telemetry as TL, placemask as PM

HERE = os.path.dirname(os.path.abspath(__file__))
MEASURE_PY = os.path.expanduser('~/venvs/chargen-tools/bin/python')
ASSETS = os.path.expandvars('${CHARGEN_REPO}/assets')
REFUSED = re.compile(r'(?:^|\n)not_measured (\w+)\n(\w+):')
DELTA = re.compile(r'cg\.face\.set_delta\(feature="([a-z_0-9]+)", total_mm=(-?[0-9.]+)\)')
ENDS = {'submitted': 'handed in', 'budget': 'ran out of render budget; nothing was handed in', 'max_turns': 'ran out of steps; nothing was handed in',
        'error': 'stopped by an error', 'stuck': 'got stuck repeating a step that fails; nothing was handed in'}


GAP_REF = {'points': 'seen face (12,851 head-skin points)', 'unit': 'median mm, 3-D / front view',
           'start head': {'3d': 1.81, 'front': 1.32, 'measured_on': "today's development block + rehearsal, 76 people with a read-out (25 Nov)"},
           'scripted build': {'3d': 1.50, 'front': 0.95, 'measured_on': "today's development block + rehearsal, 76 people with a read-out (25 Nov)"},
           'best possible with the 23 controls': {'3d': 0.97, 'front': 0.74, 'measured_on': '107 older held-out people (25 Nov)'}}
GAP_WHAT = ('SEEN FACE: mean distance in mm between the 12,851 seen head-skin points of the build and of the true head; 3-D after a rigid fit, '
            'front view after a fit with scale; smaller is closer; start = the start head (doing nothing). Regions: the same fit, the mean over the region\'s points.')


READ_EDIT = re.compile(r'cg\.face\.adjust_(\w+)\(\s*delta_mm\s*=\s*(\w+)\["\1"\]\["edit_mm"\]')
SERVED = None                                   # the served controls, read in main() from the tree's table file (never a constant)


class Mesh:
    """The true heads on the SEEN-FACE points (mesh_feats_seen.py files: key 'idx', 'region', 'region_names'). The gap
    functions are prod_counts.py's gap3 (3-D, rigid) and gap2 (front view, scale-free). A file on the old fit points
    (no 'idx': mostly teeth, saliva and mouth) is refused."""

    def __init__(self, path):
        z = np.load(path, allow_pickle=False)
        if 'idx' not in z.files or 'region' not in z.files:
            raise SystemExit(f'{path}: this true-head file is on the old fit points (mostly teeth, saliva and mouth); use the seen-face file (rounda/roundb/fr/)')
        self.names = [str(n) for n in z['names']]; self.pid = {str(p): k for k, p in enumerate(z['pids'])}
        self.r0, self.JF, self.lo, self.hi, self.rt = z['r0_face'].astype(float), z['JF'].astype(float), z['lo'], z['hi'], z['rt_face']
        self.fit = z['deltas']                                      # the table's own fitted edits per person (the best the controls can do)
        self.region, self.region_names = z['region'].astype(int), [str(n) for n in z['region_names']]
        self.label = f'seen face ({len(self.r0):,} head-skin points)'
        mean, ext = self.r0.mean(0), np.ptp(self.r0, axis=0)
        ax_x = int(np.argmin(np.abs(mean) / ext)); ax_up = int(np.argmax(np.where(np.arange(3) == ax_x, -1, ext)))
        self.FV = [ax_x, ax_up]

    def res3(self, a, t):
        """Per-point distance in mm after the rigid fit of a onto t (mean = prod_counts.gap3)."""
        ca, cb = a.mean(0), t.mean(0)
        U, _s, Vt = np.linalg.svd((a - ca).T @ (t - cb))
        D = np.diag([1.0, 1.0, float(np.sign(np.linalg.det(U @ Vt)))])
        return np.linalg.norm((a - ca) @ (U @ D @ Vt) + cb - t, axis=1) * 10.0

    def res2(self, a, t):
        """Per-point distance in mm in the front view after the fit with scale (mean = prod_counts.gap2)."""
        A, T = a[:, self.FV] - a[:, self.FV].mean(0), t[:, self.FV] - t[:, self.FV].mean(0)
        U, s, Vt = np.linalg.svd(A.T @ T)
        D = np.diag([1.0, float(np.sign(np.linalg.det(U @ Vt)))])
        k = (s * np.diag(D)).sum() / (A ** 2).sum()
        return np.linalg.norm(k * A @ (U @ D @ Vt) - T, axis=1) * 10.0

    def one(self, a, t):
        r3, r2 = self.res3(a, t), self.res2(a, t)
        return {'3d': round(float(r3.mean()), 3), 'front': round(float(r2.mean()), 3),
                'by_region': {n: {'3d': round(float(r3[self.region == k].mean()), 3), 'front': round(float(r2[self.region == k].mean()), 3)}
                              for k, n in enumerate(self.region_names) if (self.region == k).any()}}

    def build(self, d):
        return self.r0 + self.JF @ np.clip(d, self.lo, self.hi)

    def gaps(self, person, deltas):
        """(start, end): each {'3d', 'front', 'by_region'} in mm; end None when the build's edits are not known.
        None, None for a person not in the table."""
        if person not in self.pid:
            return None, None
        t = self.rt[self.pid[person]].astype(float)
        start = self.one(self.build(np.zeros(len(self.names))), t)
        if deltas is None:
            return start, None
        d = np.zeros(len(self.names))
        for k, v in deltas.items():
            if k in self.names:
                d[self.names.index(k)] = v
        return start, self.one(self.build(d), t)


def gap_fields(start, end):
    """The gap part of a result.json (front_gap_mm keeps its two keys for the page; everything is on the seen face)."""
    f = lambda x, k: None if x is None else x[k]                    # noqa: E731
    return {'gap_points': GAP_REF['points'],
            'front_gap_mm': {'start': f(start, 'front'), 'end': f(end, 'front'), 'what': GAP_WHAT
                             + ('' if end is not None or start is None else ' No end value: nothing was handed in, so the final head is not known.')},
            'gap_3d_mm': {'start': f(start, '3d'), 'end': f(end, '3d')},
            'gap_by_region_mm': None if start is None else {n: {'start_3d': v['3d'], 'start_front': v['front'],
                                                                'end_3d': None if end is None else end['by_region'][n]['3d'],
                                                                'end_front': None if end is None else end['by_region'][n]['front']}
                                                            for n, v in start['by_region'].items()}}


def tool_text(c):
    return (c.get('result') or {}).get('text') or ''


def code_of_call(c):
    return (c.get('args') or {}).get('code') or ''


def code_of(t):
    return '\n'.join((c.get('args') or {}).get('code') or ('submit()' if c.get('name') == 'submit' else '') for c in t.get('calls') or [])


def trace_of(tl):
    out = []
    for k, t in enumerate(tl, 1):
        said = (t.get('content') or '').split('<tool_call>')[0].strip()
        res = '\n'.join(tool_text(c) for c in t.get('calls') or []).strip().splitlines()
        npic = sum(len((c.get('result') or {}).get('images') or []) for c in t.get('calls') or [])
        body = code_of(t).rstrip() or '(no tool call: ' + (t.get('content') or '')[:300] + ')'
        out.append(f'--- cell {k}' + (f'   (the model said: {said})' if said else '') + '\n' + body + '\n'
                   + '\n'.join('  > ' + ln for ln in res[:6]) + (f'\n  > ... {len(res) - 6} more lines' if len(res) > 6 else '')
                   + (f'\n  > [{npic} picture(s) shown to the model]' if npic else ''))
    return '\n\n'.join(out)


VIEWS = re.compile(r'cg\.render\(\s*views\s*=\s*\[([^\]]*)\]')


def own_view(tl, idir):
    """Path of the last picture rendered in the first photo's own view (views=["match:ref1"]), or None. A cell's pictures
    are matched to its render calls' views in order; a cell where the counts differ counts only if every view is that one."""
    for t in reversed(tl):
        for c in reversed(t.get('calls') or []):
            ims = (c.get('result') or {}).get('images') or []
            views = [v.strip().strip('"\'') for m in VIEWS.findall(code_of_call(c)) for v in m.split(',') if v.strip()]
            if not ims or not views:
                continue
            if len(views) == len(ims):
                hit = [im for v, im in zip(views, ims) if v == 'match:ref1']
            else:
                hit = ims if all(v == 'match:ref1' for v in views) else []
            for im in reversed(hit):
                p = os.path.join(idir, str(im.get('sha256')) + '.jpg')
                if os.path.exists(p):
                    return p
    return None


def one(case, e, a, mesh):
    """-> (result dict, photo path, build path, masked trace)"""
    pid, tl = case['person_id'], [t for t in (e.get('turn_log') or []) if t.get('role') == 'assistant']
    idir = os.path.join(a.out, 'images')
    photo = os.path.join(idir, case['photo_sha256'][0] + '.jpg') if case.get('photo_sha256') else None
    if photo is None or not os.path.exists(photo):          # the build's own first user message names the photos the model saw
        first = next((m for m in e.get('messages') or [] if m.get('role') == 'user' and isinstance(m.get('content'), list)), {'content': []})
        sh = [x.get('sha256') for x in first['content'] if x.get('type') == 'image' and x.get('sha256')]
        photo = os.path.join(idir, sh[0] + '.jpg') if sh else None
    if photo is None or not os.path.exists(photo):
        photo = os.path.join(case.get('export') or '', 'images', (case.get('photo_sha256') or ['-'])[0] + '.jpg')
    if not os.path.exists(photo):
        photo = None
    # build.jpg: the model's last picture in the photo's own view (its light and camera are the model's; the final front
    # picture is made with the fixed evaluation light and camera, so it says nothing about the light the model set)
    ff = e.get('final_front') if isinstance(e.get('final_front'), dict) else None
    own = own_view(tl, idir)
    own_ok = own is not None
    if own_ok:
        build, build_is = own, "the model's last picture in the view of the first photo"
    elif ff and os.path.exists(ff.get('path') or ''):
        build, build_is = ff['path'], "the final front picture of the handed-in build (the build has no picture in the photo's view)"
    else:
        build, build_is = None, None
        last = [im for t in tl for c in t.get('calls') or [] for im in (c.get('result') or {}).get('images') or []]
        if last and os.path.exists(os.path.join(idir, last[-1]['sha256'] + '.jpg')):
            build, build_is = os.path.join(idir, last[-1]['sha256'] + '.jpg'), 'the last picture the model saw (no final picture)'
    cells = [c for t in tl for c in (t.get('cells') or [])]
    ran = sum(bool(c.get('run')) for c in cells) if cells else sum(t.get('committed') is not False for t in tl)
    n_cells = len(cells) or len(tl)
    texts = [(t, '\n'.join(tool_text(c) for c in t.get('calls') or [])) for t in tl]
    met = handled = 0
    for k, (t, txt) in enumerate(texts):
        for _var, name in REFUSED.findall(txt):
            met += 1
            nxt = texts[k + 1] if k + 1 < len(texts) else None
            handled += nxt is not None and 'failed]' not in nxt[1] and nxt[0].get('committed') is not False
    renders = [int(m) for _t, txt in texts for m in re.findall(r'renders (\d+) of \d+ used', txt)]
    alltxt = '\n'.join(code_of(t) for t in tl)
    final = e.get('final') if isinstance(e.get('final'), dict) else {}
    finished = bool(e.get('submitted')) and final.get('status') == 'ok'
    given = [k for k, (_t, txt) in enumerate(texts) if re.search(r'face_points \w+: d\[name\]', txt)]      # turns where a read-out came back
    set_from = [m[0] for t, _x in texts[given[0] + 1:] for m in READ_EDIT.findall(code_of(t))] if given else []      # controls set from the read-out's own values
    used = bool(set_from)
    fault = bool(e.get('exception')) and not tl                 # the laptop stopped this build before any result came back: not the model's doing
    deltas = {k: float(v) for k, v in DELTA.findall(e.get('export_text') or '')} if e.get('export_text') else None
    start, end = mesh.gaps(pid, deltas) if mesh else (None, None)
    longest = max([g.get('n_prompt') or 0 for g in e.get('gen_turns') or []] or [0])
    why = e.get('exception') or (e.get('error') if e.get('end_reason') == 'error' else None)
    fault = fault or str(e.get('error') or '').startswith('infra:')
    trace = trace_of(tl)
    mk = PM.Masker()
    masked = mk(trace)
    word = PM.LABEL_WORD.search(masked)
    if word:
        masked = PM.LABEL_WORD.sub('[word removed]', masked)
    ok, place = PM.person_check(pid, [trace])
    res = {'person': pid, 'step': a.step, 'finished': finished,
           'ended': 'the laptop stopped this build (a fault on the laptop side, not of the model)' if fault else
                    ENDS.get(e.get('end_reason'), str(e.get('end_reason'))) if not (e.get('submitted') and not finished) else 'handed in, but the final check of the build failed',
           'laptop_fault': fault,
           'cells_run': ran, 'cells_failed': n_cells - ran, 'renders_used': max(renders) if renders else 0, 'render_budget': case.get('budget'),
           **gap_fields(start, end),
           'light_side': None, 'refused_measures': {'met': met, 'handled': handled, 'what': 'a measure refused a picture; handled = the next cell ran'},
           'read_out_used': used if given else None,
           'read_out': {'asked': 'cg.measure.face_points(' in alltxt, 'given': len(given), 'used': used if given else None,
                        'controls_set_from_it': len(set(set_from)) if given else None, 'served_controls': len(SERVED) if SERVED else None,
                        'sets_every_served_control': (set(set_from) == set(SERVED)) if given and SERVED else None,
                        'sets_a_control_not_served': sorted(set(set_from) - set(SERVED)) if given and SERVED else None,
                        'what': 'asked = the build called the read-out; given = it came back with numbers (it refuses photos that are not front views); used = a later cell sets face controls from its values; served = the controls the tree\'s face-reading table serves (read from the table file)'},
           'expression_set': 'cg.expr.' in alltxt, 'seconds': e.get('elapsed_s'), 'model_seconds': round(sum(g.get('seconds') or 0 for g in e.get('gen_turns') or []), 1),
           'longest_prompt_tokens': longest, 'over_trained_length': longest > 16000, 'place_check': place, 'photos': len(case.get('photo_sha256') or []),
           'build_picture': build_is, 'own_view_picture': own_ok, 'failure': (str(why)[:300] if why else None), 'words_removed_from_trace': bool(word)}
    if a.fake_note:
        res['fake'] = True; res['note'] = a.fake_note
    return res, (photo if ok and photo and os.path.exists(photo) else None), (build if ok else None), mk(str(res['failure'])) if res['failure'] else None, masked


def main():
    p = argparse.ArgumentParser()
    for k in ('batch', 'out', 'run-dir'):
        p.add_argument('--' + k, required=True)
    p.add_argument('--mesh', default=''); p.add_argument('--step', type=int, required=True); p.add_argument('--tree', default='')
    p.add_argument('--set', default='live')              # the set name of the rows: 'live' = the fixed people of every checkpoint; 'eval' = the final builds of the evaluation block
    p.add_argument('--model', default='this run'); p.add_argument('--fake-note', default=''); p.add_argument('--no-eval', action='store_true')
    a = p.parse_args()
    mesh = Mesh(a.mesh) if a.mesh else None
    global SERVED
    tb = os.path.join(a.tree, 'scene_server', 'measure', 'data', 'readout_table_v1.json') if a.tree else ''
    if tb and os.path.exists(tb):
        t = json.load(open(tb)); SERVED = [n for n, sv in zip(t['names'], t['served']) if sv]
    cases = json.load(open(os.path.join(a.batch, 'cases.json')))
    sdir = os.path.join(a.run_dir, 'samples', f'step_{a.step}')
    rows, light_jobs = [], []
    for case in cases:
        ep = os.path.join(a.out, 'episodes', case['task_id'] + '.json')
        d = os.path.join(sdir, case['person_id'])
        if os.path.isdir(d):
            shutil.rmtree(d)
        os.makedirs(d)
        if not os.path.exists(ep):
            res = {'person': case['person_id'], 'step': a.step, 'finished': False, 'ended': 'this build did not run', 'cells_run': 0, 'cells_failed': 0,
                   **gap_fields(mesh.gaps(case['person_id'], None)[0] if mesh else None, None), 'light_side': None,
                   'refused_measures': {'met': 0, 'handled': 0}, 'place_check': 'not checked', 'failure': 'no result file for this person'}
            TL.write_json(os.path.join(d, 'result.json'), res); rows.append(res); continue
        res, photo, build, fail, masked = one(case, json.load(open(ep)), a, mesh)
        if fail is not None:
            res['failure'] = fail
        if photo:
            shutil.copyfile(photo, os.path.join(d, 'photo.jpg'))
        if build:
            shutil.copyfile(build, os.path.join(d, 'build.jpg'))
        if photo and build and res.get('own_view_picture'):
            light_jobs.append((res, os.path.join(d, 'photo.jpg'), os.path.join(d, 'build.jpg')))
        with open(os.path.join(d, 'trace.txt'), 'w') as f:
            f.write((f'{a.fake_note}\n\n' if a.fake_note else '') + masked + '\n')
        rows.append(res)
    if light_jobs and a.tree:
        tmp = os.path.join(sdir, 'light_tmp.json')
        pr = subprocess.run(['nice', '-n', '15', MEASURE_PY, '-I', '-B', os.path.join(HERE, 'light_side.py'), a.tree, tmp] + [x for _, ph, b in light_jobs for x in (ph, b)],
                            env=dict(os.environ, CHARGEN_MEASURE_ASSETS=ASSETS), capture_output=True, text=True, timeout=1200)
        got = TL.read_json(tmp, {}) or {}
        if os.path.exists(tmp):
            os.remove(tmp)
        for res, ph, b in light_jobs:
            x, y = got.get(ph), got.get(b)
            if x is None or y is None:
                res['light_side'] = {'matches': None, 'what': 'the light reader did not run: ' + (pr.stderr or '').strip().splitlines()[-1][:120] if pr.returncode else 'not read'}
            else:
                both = x['key_side'] is not None and y['key_side'] is not None
                res['light_side'] = {'matches': (x['key_side'] == y['key_side']) if both else None, 'photo': x['key_side'], 'build': y['key_side'],
                                     'photo_key_az_deg': x['key_az_deg'], 'build_key_az_deg': y['key_az_deg'],
                                     'not_read': None if both else 'the light could not be read on ' + ('the photo' if x['key_side'] is None else 'the build picture'),
                                     'what': "the side the key light is read on, the photo against the model's last picture in the same view"}
    for res in rows:
        TL.write_json(os.path.join(sdir, res['person'], 'result.json'), res)
    # ---- no place id, no person word in any text file of this checkpoint (a folder that holds one is removed)
    for res in rows:
        d = os.path.join(sdir, res['person'])
        for fn in ('trace.txt', 'result.json'):
            fp = os.path.join(d, fn)
            if not os.path.exists(fp):
                continue
            txt = open(fp).read()
            mk = PM.Masker(); mk.learn(txt)
            if mk.named or any(w in txt for w in PM.Masker.WORDY_SET) or PM.LABEL_WORD.search(txt):
                shutil.rmtree(d); os.makedirs(d)
                res2 = {'person': res['person'], 'step': a.step, 'withheld': 'a text of this sample held a place name or a word that may not be shown; the sample is withheld'}
                TL.write_json(os.path.join(d, 'result.json'), res2)
                print('WITHHELD', res['person'], fn)
                break
    # ---- the checkpoint's rows
    faults = [r for r in rows if r.get('laptop_fault') or r.get('ended') == 'this build did not run']
    rows_all, rows = rows, [r for r in rows if r not in faults] or rows      # builds the laptop itself stopped are counted apart
    n = len(rows)
    fin = [r for r in rows if r.get('finished')]
    g = [r for r in rows if r.get('front_gap_mm', {}).get('end') is not None]
    ls = [r['light_side']['matches'] for r in rows if isinstance(r.get('light_side'), dict) and r['light_side'].get('matches') is not None]
    met, handled = sum(r['refused_measures']['met'] for r in rows), sum(r['refused_measures']['handled'] for r in rows)
    cr, cf = sum(r['cells_run'] for r in rows), sum(r['cells_failed'] for r in rows)
    base = dict(t=TL.now(), step=a.step, set=a.set, model=a.model)
    per = {r['person']: {'finished': bool(r.get('finished')), 'ended': r.get('ended'), 'gap_start': r['front_gap_mm']['start'], 'gap_end': r['front_gap_mm']['end']} for r in rows_all}
    ev = [dict(base, metric='live builds handed in', value=round(len(fin) / n, 4), n=n, unit='share', better='higher',
               detail={'what': 'the model drives the scene on the fixed held-out people from their photos; handed in = it submitted and the final check of the build passed',
                       'reference_v3': '37 of 38 (older format, other people)', 'stopped_by_the_laptop_not_counted': len(faults) if faults != rows_all else 0, 'per_person': per})]
    if cr + cf:
        ev.append(dict(base, metric='live: cells that ran', value=round(cr / (cr + cf), 4), n=cr + cf, unit='share', better='higher', detail={'failed': cf}))
    if g:
        med = lambda xs: round(float(np.median(xs)), 3)             # noqa: E731
        for key, name in (('front_gap_mm', 'front view'), ('gap_3d_mm', '3-D')):
            st, en = [r[key]['start'] for r in g], [r[key]['end'] for r in g]
            sfx = 'front' if key == 'front_gap_mm' else '3d'
            regs = {n: {'at_start': med([r['gap_by_region_mm'][n]['start_' + sfx] for r in g]), 'at_end': med([r['gap_by_region_mm'][n]['end_' + sfx] for r in g])}
                    for n in g[0]['gap_by_region_mm']}
            ev.append(dict(base, metric=f'live: gap to the true head, seen face, {name}, mm', value=med(en), n=len(g), unit='mm', better='lower',
                           detail={'points': GAP_REF['points'], 'at_start': med(st), 'at_end': med(en), 'mean_at_start': round(float(np.mean(st)), 3), 'mean_at_end': round(float(np.mean(en)), 3),
                                   'closer_than_start': sum(e < s0 for s0, e in zip(st, en)), 'by_region': regs,
                                   'what': 'median over the people who handed in; start = the start head (doing nothing); ' + GAP_WHAT, 'reference': GAP_REF}))
    if ls:
        ev.append(dict(base, metric='live: light side matches', value=round(sum(ls) / len(ls), 4), n=len(ls), unit='share', better='higher',
                       detail={'what': "the side the key light is read on, the photo against the model's last picture in the same view", 'not_readable': n - len(ls)}))
    if met:
        ev.append(dict(base, metric='live: refused measures handled', value=round(handled / met, 4), n=met, unit='share', better='higher',
                       detail={'what': 'a measure refused a picture; handled = the next cell ran'}))
    ro = [r for r in rows if r.get('read_out_used') is not None]
    ev.append(dict(base, metric='live: read-out used', value=round(sum(bool(r['read_out_used']) for r in ro) / len(ro), 4) if ro else None, n=len(ro), unit='share', better='higher',
                   detail={'what': 'of the builds where the read-out came back with numbers: a later cell sets face controls from its values', 'builds_where_no_read_out_came_back': n - len(ro),
                           'served_controls': len(SERVED) if SERVED else None, 'builds_setting_every_served_control': sum(bool((r.get('read_out') or {}).get('sets_every_served_control')) for r in ro),
                           'builds_that_asked': sum(bool((r.get('read_out') or {}).get('asked')) for r in rows), 'seconds_per_build': round(float(np.mean([r.get('seconds') or 0 for r in rows])), 1),
                           'builds_over_the_trained_length': sum(bool(r.get('over_trained_length')) for r in rows)}))
    ev = [r for r in ev if r.get('value') is not None]
    if a.fake_note:
        for r in ev:
            r['fake'] = True
    if not a.no_eval:
        with open(os.path.join(a.run_dir, 'eval_laptop.jsonl'), 'a') as f:
            f.write(''.join(json.dumps(r) + '\n' for r in ev))
        with open(os.path.join(a.run_dir, 'events_laptop.jsonl'), 'a') as f:
            f.write(json.dumps({'t': TL.now(), 'level': 'info' if len(fin) == n else 'warn',
                                'note': f'Checkpoint of step {a.step:,}: live builds done, {len(fin)} of {n} people handed in a build.' + (f' {len(faults)} more could not run on the laptop (not counted).' if faults and faults != rows_all else '')}) + '\n')
    for r in ev:
        print(f'{r["metric"]:44s} {r["value"]}  n {r["n"]}')
    for r in rows_all:
        print(' ', r['person'], '| finished', r.get('finished'), '|', r.get('ended'), '| cells', r.get('cells_run'), '+', r.get('cells_failed'), 'failed | gap', r['front_gap_mm']['start'], '->', r['front_gap_mm']['end'],
              '| light', (r.get('light_side') or {}).get('matches'), '| refused', r['refused_measures'], '| place', r.get('place_check'))


if __name__ == '__main__':
    main()
