"""R3b export (adapted copy of train1/code/export.py): records -> OUT/{train,val}.jsonl + images/ + system text + stats.
Read-only on the runs. The split is the same as train1's (about 10 % of PEOPLE held out, per stratum, by sha256 rank).

  python export_r3b.py OUT --job JOBOUT [--job JOBOUT ...] [--keep IDS.json] [--slip-map MAP.json] [--system FILE]
                           [--dry-test]
  python export_r3b.py OUT --journal dataset.jsonl --runs-root DIR [--outcomes FILE ...] [...]   (train1's way)

  --job JOBOUT   one job's output folder: JOBOUT/<run id>/records.jsonl + images/, and JOBOUT/job/outcomes.jsonl
                 (read by itself for the slip marks)
  --keep         a JSON list of task ids; only these are exported (e.g. the records that passed the adult check).
                 Without it EVERY record of the --job folders is exported; the journal way keeps only 'kept' records.
  --slip-map     JSON {task_id: null | {"cell": n, ...}}; an entry here wins over the outcomes files
  --system       the pinned system text (default: system_r3a_code.txt beside this file = the R3b text)
  --face-no-loss default off. A full build's face-edit cells (only cg.face.adjust_* calls) get no loss (role
                 'assistant_context', 'no_loss': 'face'); the row carries 'face_no_loss': the number of such cells
  --dry-test     for tests on dry-run records only: lets dry-run records, records made under another system text and
                 repeated task ids (they get '@<run id>') through, and counts them in the stats
  KEEP_VAL       (environment, as before) a JSON list of person ids that stay held out

What is new against train1's export.py:
 1. text before the calls: a solver turn may hold one line of plain text in turn['content'] (the "cannot be done"
    rows); common.messages (the copy beside this file) renders it as text + '\\n' + markup.
 2. the slipped cell of a full build gets NO loss: the turn of oracle.slip.cell (0-based among the record's python
    cells) is written with role 'assistant_context' (and 'no_loss': 'slip'); common.messages gives loss only to role
    'assistant', so train.py and evalgen.py honour it with no change. The row keeps the mark in row['slip'].
 3. no filter on family names or on the number of calls or edits in a cell."""
import argparse, collections, glob, hashlib, json, os, re, shutil, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as CM, chat as C
import fault_vis as FV

FINAL_GAP_MAX = 3.0
FLAT_SD, FLAT_MEAN, FLAT = 4.0, 12.0, {}     # a flat picture (see dropped_flat_picture below); FLAT: sha256 -> bool
import numpy as np
from PIL import Image
ap = argparse.ArgumentParser()
ap.add_argument('out')
ap.add_argument('--job', action='append', default=[])
ap.add_argument('--journal')
ap.add_argument('--runs-root')
ap.add_argument('--outcomes', action='append', default=[])
ap.add_argument('--adult-keep', action='append', default=[])   # ex_verdict.py files: the END pictures' adult read
ap.add_argument('--slip-map')
ap.add_argument('--one-split')          # an eval set: every row goes to NAME.jsonl (no train/val split of people)
ap.add_argument('--val-exact', action='store_true')    # val = the KEEP_VAL people exactly (no per-kind picks added)
ap.add_argument('--keep')
ap.add_argument('--system', default=os.path.join(CM.HERE, 'system_r3a_code.txt'))
ap.add_argument('--dry-test', action='store_true')
ap.add_argument('--face-no-loss', action='store_true')
ap.add_argument('--keep-invisible', action='store_true')      # test sheets: keep builds with an invisible fault
ap.add_argument('--keep-unmeasured', action='store_true')     # test sheets only: keep builds with a failed cell or measure
ap.add_argument('--draws', action='append', default=[])        # folders of drawn people (DIR/<person>/target.json): the photo's place
# Round A: the place classes (a place that was not noted is right when its KIND is the photo's), the
# end pictures' face check (end_faces.py's file: sha256 -> a face was found), the tree whose runner/r3a_expr_shift.py
# says how far a photo's known pose moves the face rows a build used
ap.add_argument('--manifest')
ap.add_argument('--end-faces')
ap.add_argument('--shift-tree')
# 25 Nov, after the rehearsal (longest record 15,146 tokens): a record longer than the trainer takes (train.py asserts
# len(ids) <= --max-len, default 16000) is dropped and counted here (dropped_over_token_limit); 0: no limit
ap.add_argument('--max-tokens', type=int, default=16000)
ap.add_argument('--drops')              # a file for the dropped records: one line each, {task_id, kind, why: [...]}
a = ap.parse_args()
out = a.out
os.makedirs(os.path.join(out, 'images'), exist_ok=True)
system_text = open(a.system, 'rb').read()
SYS_SHA = hashlib.sha256(system_text).hexdigest()
system_text = system_text.decode()


TEX = {}     # task id -> 'true' | 'first': whether the build took the drawn skin texture or the first listed one
RA = {}      # task id -> a Round A build's own note (oracle.reactive with 'unknown'): what its task left out, which
#              photo gave the face rows, whether the colour compare refused


def read_outcomes(path, slips):
    """{task_id: (record_sha256, slip or None)} of the written tasks whose outcome line carries the 'slip' key."""
    for l in open(path):
        d = json.loads(l)
        if d.get('outcome') == 'written' and 'slip' in (d.get('oracle') or {}):
            TEX[d['task_id']] = (d['oracle'].get('reactive') or {}).get('texture')
            if 'unknown' in (d['oracle'].get('reactive') or {}):
                RA[d['task_id']] = d['oracle']['reactive']
            slips[d['task_id']] = (d.get('record_sha256'), d['oracle']['slip'],
                                   d['oracle'].get('wrong_cells') or [], d['oracle'].get('faults') or [])


# K: (task id, run id, record, folder of the run, slips of its job)
K = []
if a.journal:
    from kept import kept_records
    slips = {}
    for p in a.outcomes:
        read_outcomes(p, slips)
    K += [(tid, run, r, os.path.join(a.runs_root, run), slips, None) for tid, run, r in kept_records(a.journal, a.runs_root)]
for job in a.job:
    slips = {}
    for p in [os.path.join(job, 'job', 'outcomes.jsonl')] + a.outcomes:
        if os.path.exists(p):
            read_outcomes(p, slips)
    recs = sorted(glob.glob(os.path.join(job, '*', 'records.jsonl')))
    assert recs, 'no <run id>/records.jsonl in ' + job
    for p in recs:
        for ln in open(p, 'rb'):
            if ln.strip():
                r = json.loads(ln)
                K.append((r['meta']['runner']['task_id'], os.path.basename(os.path.dirname(p)), r, os.path.dirname(p),
                          slips, hashlib.sha256(ln.rstrip(b'\n')).hexdigest()))
if a.keep:
    keep = set(json.load(open(a.keep)))
    K = [k for k in K if k[0] in keep]
slip_map = json.load(open(a.slip_map)) if a.slip_map else {}
seen = collections.Counter(k[0] for k in K)
assert a.dry_test or max(seen.values()) == 1, 'a task id is there twice: ' + str([t for t, n in seen.items() if n > 1][:5])
note = collections.Counter()
AK = {}
for f in a.adult_keep:
    for k, v in json.load(open(f))['examples'].items():
        assert k not in AK, k
        AK[k] = v
note['adult_keep_files'] = len(a.adult_keep)
# 24 Nov: the place a person's photos were lit with, from the draw (--draws). A full build that ends in ANOTHER place
# (its look-up took the first listed place of the kind, not the photo's) is not exported: full_dropped_other_place.
PLACE, POSE = {}, {}
CLASS = {}
if a.manifest:
    _m = json.load(open(a.manifest))['rows']
    CLASS = {k: v['class'] for k, v in (_m.items() if isinstance(_m, dict) else ((x['id'], x) for x in _m))}
END_FACE = json.load(open(a.end_faces)) if a.end_faces else None
XSH = None
if a.shift_tree:
    sys.path.insert(0, os.path.join(a.shift_tree, 'runner'))
    import r3a_expr_shift as XSH
_USED = re.compile(r'cg\.face\.adjust_(\w+)\(delta_mm=\(0\.5 \* \(s2?\["')
_SET_HDRI = re.compile(r'''set_hdri\(\s*hdri_id\s*=\s*["']([^"'\n]+)["']''')
for d in a.draws:
    for t in glob.glob(os.path.join(d, '*', 'target.json')):
        tj = json.load(open(t))
        rec = ((tj.get('env') or {}).get('record') or {})
        hid = rec.get('hdri_id') if isinstance(rec.get('hdri_id'), str) else None
        for c in rec.get('calls') or []:
            if isinstance(c, dict) and c.get('tool') == 'env.hdri':
                hid = (c.get('args') or {}).get('hdri_id') or hid
        assert tj['person_id'] not in PLACE, tj['person_id']
        PLACE[tj['person_id']] = hid
        # each photo's pose calls and yaw (Round A: a stored record carries the drawn poses)
        POSE[tj['person_id']] = {sh.get('ref'): (((sh.get('expr') or {}).get('calls')) or [],
                                                 float(((sh.get('slots') or {}).get('camera.set_view') or {}).get('yaw_deg', 0.0)))
                                 for sh in tj.get('shots') or []}
note['draw_people'] = len(PLACE)
rows, people, src = [], collections.defaultdict(list), {}
DROPS = []                                # --drops: (task id, kind, reasons) of every record dropped below
READOUT_KEPT = collections.Counter()      # Round B: kept full builds by the photo their face edits were read from
for tid, run, r, run_dir, slips, line_sha in K:
    note['read.' + ('full' if r['task']['kind'] == 'full' else 'short')] += 1
    assert r['provenance']['model'].startswith('oracle_r2:'), r['provenance']      # the scripted solver only
    assert r['task']['form'] == 'code'
    if r['task']['system']['sha256'] != SYS_SHA:
        assert a.dry_test, (tid, 'made under another system text', r['task']['system']['sha256'][:12])
        note['other_system_text'] += 1
    if r['meta']['runner']['dry_run'] is not False:
        assert a.dry_test, (tid, 'a dry-run record')
        note['dry_run'] += 1
    assert r['meta']['runner']['submitted']
    assert not str(r['meta']['person_id']).startswith('eval')
    assert r['meta']['runner']['same'] and r['meta']['runner']['rebuild_ok']
    # 22 Nov (the box builds whose face measure never answered): a FULL build is not exported when a cell failed (a
    # refused call undid the cell) or when a measure the script relies on printed not_measured. One case stays: the
    # hair colour check in a cell that removes the hair (the wrong cell of a planted "hair missing" fault has no hair
    # to measure). Dropped builds are counted per reason in stats r3b.full_dropped_*.
    # 22 Nov (the user's rule: adults only on every kept example): with --adult-keep, an example is exported only
    # when its END picture (a full build's final front picture, a short task's last picture) passed rule R3b-A in a
    # box read of exactly this record. A short task that showed no picture has nothing to read and stays.
    if a.adult_keep:
        v = AK.get(f'{run}|{tid}')
        kd = 'full' if r['task']['kind'] == 'full' else 'short'
        if v is None or (line_sha is not None and v['record_sha256'] != line_sha):
            note['dropped_adult_unread'] += 1
            note['dropped_adult_unread.' + kd] += 1
            continue
        if v['verdict'] == 'no_picture':
            note['adult_read_no_picture'] += 1
        elif v['verdict'] == 'PASS':
            note['adult_read_pass'] += 1
        else:
            note['dropped_adult_read' if v['verdict'] == 'FAIL' else 'dropped_adult_unread'] += 1
            note[('dropped_adult_read.' if v['verdict'] == 'FAIL' else 'dropped_adult_unread.') + kd] += 1
            continue
    if r['task']['kind'] == 'full':
        why = set()
        ra = RA.get(tid)                  # Round A: a measure that refused is handled by the build, not dropped
        if ra is not None:
            note['ra.full_read'] += 1
            for k in ra.get('unknown') or ['none']:
                note['ra.unknown.' + k] += 1
            note['ra.place.' + str(ra.get('place_mode'))] += 1
            note['ra.face_rows_from.' + str(ra.get('shape'))] += 1
            if 'readout' in ra:           # Round B: the photo the read-out's face edits came from ('none': no face edit)
                note['ra.face_edit_from.' + str(ra['readout'])] += 1
            note['ra.colour_compare_refused'] += bool(ra.get('colour_refused'))
        if TEX.get(tid) == 'first':       # 22 Nov: the look-up did not list the drawn texture (trees up to v10)
            why.add('texture_not_drawn')
        # the final cheek colour gap: a build that submits with its last cheek reading over FINAL_GAP_MAX
        # (de2000) does not look like its photo and is not exported. 90 rehearsal builds: median 0.68, 95 % under
        # 2.3; the bar drops the 3 over it (3.5, 4.3, 7.4).
        last = None
        for t in r['turns']:
            if t['role'] != 'assistant':
                continue
            for c in t['calls']:
                code = (c['args'].get('code') or '') if isinstance(c['args'], dict) else ''
                if 'region="cheeks"' in code:
                    g = re.findall(r'compare_colour ref1 vs r\d+: de2000=([\d.]+)', c['result'].get('text') or '')
                    last = float(g[-1]) if g else last
        if last is None:
            if ra is None:
                why.add('no_cheek_reading')
            else:                         # the colour compare refused its photo: the build went on without a fix
                note['ra.kept_without_cheek_reading'] += 1
        elif last > FINAL_GAP_MAX:
            why.add('final_cheek_gap')
        for t in r['turns']:
            if t['role'] != 'assistant':
                continue
            for c in t['calls']:
                code = (c['args'].get('code') or '') if isinstance(c['args'], dict) else ''
                if c['result']['ok'] is not True:
                    why.add('failed_cell')
                for var in re.findall(r'not_measured (\w+)', c['result'].get('text') or ''):
                    m = re.search(r'\b' + re.escape(var) + r' = cg\.measure\.(\w+)\((.*)', code)
                    name = m.group(1) if m else 'unknown'
                    if name == 'compare_colour' and m and 'region="hair"' in m.group(2) and 'cg.hair.remove()' in code:
                        note['full_hair_check_on_removed_hair'] += 1
                        continue
                    if ra is not None:    # kept: the cells after it take the right next move (the solver's tests)
                        note['ra.kept_not_measured.' + name] += 1
                        continue
                    why.add('not_measured.' + name)
        if a.draws:
            pid = r['meta']['person_id']
            assert pid in PLACE, (tid, pid, 'not in the --draws folders')
            ends = [m for t in r['turns'] if t['role'] == 'assistant' for c in t['calls']
                    for m in _SET_HDRI.findall((c['args'].get('code') or '') if isinstance(c['args'], dict) else '')]
            if ra is not None and ra.get('place_mode') == 'kind' and PLACE[pid] and ends:
                assert CLASS, '--manifest is needed for a place that was not noted'
                if CLASS.get(ends[-1]) != CLASS[PLACE[pid]]:      # any place of the photo's kind is right
                    why.add('other_place_kind')
                note['ra.place_kind_same_place' if ends[-1] == PLACE[pid] else 'ra.place_kind_other_place'] += 1
                # coordinator, 24 Nov: a place that was not noted is kept only if its light agrees with the photo's
                # at the end (the light measure on the build's last own view against the photo: both a key light on
                # the same side, or neither). 'unread' (a picture gave the measure no reading) is kept and counted.
                # The rule itself is the solver's (oracle_r2.light_agree: its tolerances of 25 Nov too), read here
                # from the solver's note, so the reasoning a build prints and what is kept cannot differ.
                pl = str(ra.get('place_light'))
                note['ra.place_light.' + pl] += 1
                note['ra.place_turned'] += bool(ra.get('place_turns'))
                note['ra.place_tried_another'] += bool(ra.get('place_tries'))
                if pl not in ('agree', 'unread'):
                    why.add('place_light_differs')
            elif PLACE[pid] and ends and ends[-1] != PLACE[pid]:
                why.add('other_place')
            elif PLACE[pid] and not ends:
                why.add('no_place_set')
        if ra is not None:
            # a planted wrong tone class is set back (the slip's own repair, or the fix cell of a tone fault)
            sl = slips[tid][1] if tid in slips else None
            if sl and sl.get('arg') == 'tone' and not sl.get('fixed'):
                why.add('tone_not_set_back')
            # a face is found in the end picture
            endpic = None
            for t in r['turns']:
                for c in t.get('calls') or []:
                    for im in (c.get('result') or {}).get('images') or []:
                        endpic = im['sha256']
            assert END_FACE is not None, '--end-faces is needed for Round A builds (end_faces.py)'
            assert endpic in END_FACE, (tid, 'end picture not in --end-faces')
            if not END_FACE[endpic]:
                why.add('no_face_in_end_picture')
            # 25 Nov (coordinator): the head handed in looks as the MAIN photo does. Its pose is on at the end where
            # ref1 shows one; where ref1 is at rest the last expression call, if any, is expr.reset (oracle_r2 rb.2)
            xcalls = [c['name'] for c in r['server_calls'] if c['name'].startswith('expr.')]
            main_posed = bool(((POSE.get(r['meta']['person_id']) or {}).get('ref1') or ([], 0.0))[0])
            pose_on = bool(xcalls) and xcalls[-1] != 'expr.reset'
            note['ra.final_expression.' + ('main_photos_pose_on' if main_posed and pose_on else
                                           'at_rest_after_reset' if not main_posed and xcalls and not pose_on else
                                           'at_rest_none_set' if not main_posed and not xcalls else 'NOT_the_main_photos')] += 1
            if main_posed != pose_on:
                why.add('final_expression_not_the_main_photos')
            # the expression agent's rule: the photo that gave the face rows shows a pose the picture signal missed
            # (the rows were printed) and that pose moves a row the build edited by more than the limit
            used = sorted({m for t in r['turns'] if t['role'] == 'assistant' for c in t['calls']
                           for m in _USED.findall((c['args'].get('code') or '') if isinstance(c['args'], dict) else '')})
            calls, yaw = (POSE.get(r['meta']['person_id']) or {}).get(ra.get('shape'), ([], 0.0))
            # coordinator, 24 Nov: named expressions and the jaw dial only; the eyelid and gaze dials shift the rows
            # by 3 to 6 %, which the expression agent reads as the instrument's own noise
            calls = [c for c in calls if c[0] in ('expr.set', 'expr.set_preset', 'expr.open_jaw')]
            if used and calls:
                assert XSH is not None, '--shift-tree is needed: a posed photo gave face rows'
                try:
                    dirty = XSH.dirty_rows(calls, used, yaw)
                except XSH.ShiftError:
                    dirty = None
                if dirty is None:
                    why.add('pose_shift_not_in_table')
                elif dirty:
                    why.add('pose_shift_over_limit')
                else:
                    note['ra.posed_photo_rows_kept'] += 1
        if why:
            for w in sorted(why):
                note['full_dropped_' + w] += 1
            note['full_dropped_measure_or_cell'] += 1
            if not a.keep_unmeasured:
                DROPS.append((tid, 'full', sorted(why)))
                continue
    if r['task']['kind'] != 'full' and not all(c['result']['ok'] is True for t in r['turns'] if t['role'] == 'assistant'
                                               for c in t['calls']):
        note['short_dropped_failed_cell'] += 1          # 22 Nov, the real run: counted and dropped, never a crash
        if not a.keep_unmeasured:
            continue
    assert a.keep_unmeasured or all(c['result']['ok'] is True for t in r['turns'] if t['role'] == 'assistant' for c in t['calls']), tid
    rid = tid if seen[tid] == 1 else tid + '@' + run
    row = {'id': rid, 'run': run, 'kind': r['task']['kind'], 'family': r['task']['family'],
           'recovery': r['task']['recovery'], 'person_id': r['meta']['person_id'], 'turns': r['turns']}
    note['text_turns'] += sum(1 for t in r['turns'] if t['role'] == 'assistant' and t.get('content'))
    # the slipped cell of a full build: no loss
    if tid in slip_map:
        slip, known = slip_map[tid], True
    elif tid in slips:
        assert line_sha is None or slips[tid][0] in (None, line_sha), (tid, 'the outcome line is of another record')
        slip, known = slips[tid][1], True
    else:
        slip, known = None, False
    # check-and-fix: every cell written wrong on purpose (a planted fault) gets no loss; the fix cell that
    # follows keeps it. The job's outcome line lists them (oracle.wrong_cells, 0-based among the python cells).
    wrong = [c for c in (slips[tid][2] if tid in slips and tid not in slip_map else [])
             if not (slip and c == slip.get('cell'))]
    if wrong:
        cells = [i for i, t in enumerate(r['turns']) if t['role'] != 'user' and any(c['name'] == 'python' for c in t['calls'])]
        for c in wrong:
            t = r['turns'][cells[c]]
            assert t['role'] == 'assistant', (tid, c)
            t['role'], t['no_loss'] = 'assistant_context', 'fault'
        row['faults'] = [dict(f, turns=[cells[c] for c in f['cells']], fix_turn=cells[f['fix_cell']]) for f in slips[tid][3]]
        # the visibility rule (the coordinator): a planted fault whose wrong picture and fixed picture do not
        # differ clearly (fault_vis) must not be trained on: "The hair is too light." under two equal pictures teaches
        # the gesture. The record is dropped and counted per fault type (stats r3b.fault_seen / fault_invisible).
        def _img(t):
            for c in t.get('calls') or []:
                for im in (c.get('result') or {}).get('images') or []:
                    return os.path.join(run_dir, 'images', im['sha256'] + '.jpg')
        bad = []
        for f in row['faults']:
            note['fault_seen.' + f['kind']] += 1
            # the wrong picture: the first one from the wrong cell up to the fix cell (a wrong FACE edit is shown by
            # the next cell's picture); the fixed picture: the first one from the fix cell on
            pa = next((x for x in (_img(t) for t in r['turns'][f['turns'][-1]:f['fix_turn']]) if x), None)
            pb = next((x for x in (_img(t) for t in r['turns'][f['fix_turn']:]) if x), None)
            ok, sc = FV.visible(f['stage'], pa, pb) if pa and pb else (False, None)
            f['visibility'] = sc
            if not ok:
                note['fault_invisible.' + f['kind']] += 1
                bad.append(f['kind'])
        if bad and not a.keep_invisible:
            note['full_dropped_invisible_fault'] += 1
            DROPS.append((tid, 'full', ['invisible_fault'] + sorted(bad)))
            continue
        note['full_fault_cells'] += len(wrong)
        note['full_fault_builds'] += 1
    if row['kind'] == 'full':
        note['full_slip_' + ('masked' if slip else 'none' if known else 'UNKNOWN')] += 1
    if slip:
        assert row['kind'] == 'full' and slip.get('cell') is not None, (tid, slip)
        cells = [i for i, t in enumerate(r['turns']) if t['role'] != 'user' and any(c['name'] == 'python' for c in t['calls'])]
        ti = cells[slip['cell']]
        t = r['turns'][ti]
        assert t['role'] == 'assistant' and ti + 1 in cells, (tid, ti)                # a repair cell follows it
        if slip.get('arg'):
            assert any(str(slip['arg']) in c['args'].get('code', '') for c in t['calls']), (tid, 'cell without the slip argument')
        t['role'], t['no_loss'] = 'assistant_context', 'slip'
        row['slip'] = dict(slip, turn=ti)
    # --face-no-loss (default off; for a comparison adapter): a full build's cells whose calls are face.adjust_*
    # edits are context only (the fitted deltas do not follow the printed face read in about a quarter of the cases)
    if a.face_no_loss and row['kind'] == 'full':
        nf = 0
        for t in r['turns']:
            code = [c['args'].get('code', '') for c in t.get('calls') or [] if c['name'] == 'python']
            if t['role'] == 'assistant' and code and any('cg.face.adjust_' in x for x in code):
                lines = [ln for x in code for ln in x.split('\n') if ln.strip()]
                assert all(ln.startswith('cg.face.adjust_') for ln in lines), (tid, 'a face cell with other calls')
                t['role'], t['no_loss'] = 'assistant_context', 'face'
                nf += 1
        assert nf >= 1, (tid, 'a full build with no face-edit cell')
        note['full_face_masked'] += nf
        row['face_no_loss'] = nf
    # 22 Nov (12 box builds rendered beside a loaded judge came out with no face and no error): the renderer's own
    # check is only "Blender raised nothing and wrote a file", so every picture of an example is looked at here: one
    # that is flat (all black, one colour: sd of its 64 x 64 grey under FLAT_SD, or mean under FLAT_MEAN) or cannot
    # be opened drops the example. 1,167 pictures of the review builds: sd 8.8 at least, mean 33 at least.
    flat = 0
    for m, _, _ in CM.messages(row, system_text):
        for x in CM.images_of([m]):
            if x['sha256'] not in FLAT:
                try:
                    g = np.asarray(Image.open(os.path.join(run_dir, 'images', x['sha256'] + '.jpg')).convert('L')
                                   .resize((64, 64), Image.BILINEAR), np.float32)
                    FLAT[x['sha256']] = bool(g.std() < FLAT_SD or g.mean() < FLAT_MEAN)
                except (OSError, ValueError):
                    FLAT[x['sha256']] = True
            flat += FLAT[x['sha256']]
    note['pictures_checked'] = len(FLAT)
    if flat:
        note['dropped_flat_picture'] += 1
        note['dropped_flat_picture.' + ('full' if row['kind'] == 'full' else 'short')] += 1
        DROPS.append((tid, row['kind'], ['flat_picture']))
        continue
    rows.append(row)
    if row['kind'] == 'full' and 'readout' in (RA.get(tid) or {}):
        READOUT_KEPT[str(RA[tid]['readout'])] += 1
    people[row['person_id']].append(row)
    src[rid] = run_dir
# token counts with the local LFM3 tokenizer; a record over --max-tokens is dropped here, before the split
from tokenizers import Tokenizer
tok = C.Tok(Tokenizer.from_file(os.path.expanduser('~/models/lfm3-vl-2b/tokenizer.json')))
_kept = []
for row in rows:
    tagged = CM.messages(row, system_text)
    ids, labels, imgs, _ = CM.encode(tok, [m for m, _, _ in tagged], [f for _, f, _ in tagged], False)
    row['n_tokens'], row['n_loss_tokens'] = len(ids), sum(1 for x in labels if x != CM.IGNORE)
    if a.max_tokens and len(ids) > a.max_tokens:
        note['dropped_over_token_limit'] += 1
        note['dropped_over_token_limit.' + ('full' if row['kind'] == 'full' else 'short')] += 1
        DROPS.append((row['id'].split('@')[0], row['kind'], ['over_token_limit', len(ids)]))
        people[row['person_id']].remove(row)
        if not people[row['person_id']]:
            del people[row['person_id']]
        _tid = row['id'].split('@')[0]
        if row['kind'] == 'full' and 'readout' in (RA.get(_tid) or {}):
            READOUT_KEPT[str(RA[_tid]['readout'])] -= 1
        continue
    _kept.append(row)
rows = _kept
if note['full_slip_UNKNOWN']:
    print('WARNING:', note['full_slip_UNKNOWN'], 'full records have no slip answer (no outcomes line with oracle.slip, '
          'no --slip-map entry): all their cells keep the loss', file=sys.stderr)
# strata: people with a full episode; else by the family (+recovery) of their first short record
strata = collections.defaultdict(list)
for pid, rs in people.items():
    if any(x['kind'] == 'full' for x in rs):
        strata['full'].append(pid)
    else:
        strata[rs[0]['family'] + ':' + str(rs[0]['recovery'])].append(pid)
KEEP_VAL = set(json.load(open(os.environ['KEEP_VAL']))) if os.environ.get('KEEP_VAL') else set()
val_people = set(KEEP_VAL)
for s, pids in sorted(strata.items()):
    # KEEP_VAL (a JSON list of person ids, e.g. v1's val people): they stay held out and rank first, so a later
    # export never moves a held-out person into training
    pids = sorted(pids, key=lambda p: (p not in KEEP_VAL, hashlib.sha256(('train1-split:' + p).encode()).hexdigest()))
    n = max(1, round(0.10 * len(pids)))
    if s == 'full':
        n = max(2, n)
    if not a.val_exact:
        val_people |= set(pids[:n])
if a.one_split:
    split, val_people = {a.one_split: list(rows)}, set()
else:
    split = {'train': [], 'val': []}
    for row in rows:
        split['val' if row['person_id'] in val_people else 'train'].append(row)
    assert not ({x['person_id'] for x in split['train']} & {x['person_id'] for x in split['val']})
# images
n_img = 0
for row in rows:
    for m, _, _ in CM.messages(row, system_text):
        for x in CM.images_of([m]):
            dst = os.path.join(out, 'images', x['sha256'] + '.jpg')
            if not os.path.exists(dst):
                data = open(os.path.join(src[row['id']], 'images', x['sha256'] + '.jpg'), 'rb').read()
                assert hashlib.sha256(data).hexdigest() == x['sha256']
                with open(dst, 'wb') as f:
                    f.write(data)
                n_img += 1
stats = {}
for name, rs in split.items():
    toks, loss, turns = [], [], 0
    for row in rs:
        toks.append(row['n_tokens']); loss.append(row['n_loss_tokens'])     # counted above, before the split
        turns += sum(1 for t in row['turns'] if t['role'] == 'assistant')
    with open(os.path.join(out, name + '.jsonl'), 'w') as f:
        for row in rs:
            f.write(json.dumps(row) + '\n')
    st = sorted(toks) or [0]

    def _pct(kind):
        v = sorted(x['n_tokens'] for x in rs if (x['kind'] == 'full') == (kind == 'full')) or [0]
        return {'n': sum(1 for x in rs if (x['kind'] == 'full') == (kind == 'full')), 'median': v[len(v) // 2],
                'p95': v[min(len(v) - 1, int(0.95 * len(v)))], 'max': v[-1]}
    stats[name] = {'records': len(rs), 'people': len({x['person_id'] for x in rs}),
                   'full': sum(x['kind'] == 'full' for x in rs), 'short': sum(x['kind'] == 'small' for x in rs),
                   'families': dict(collections.Counter(x['family'] + (':' + x['recovery'] if x['recovery'] else '') for x in rs)),
                   'assistant_turns': turns, 'tokens': {'min': st[0], 'median': st[len(st) // 2], 'max': st[-1], 'sum': sum(toks)},
                   'tokens_p95': st[min(len(st) - 1, int(0.95 * len(st)))],
                   'tokens_by_kind': {'full': _pct('full'), 'short': _pct('short')},
                   'tokens_full_max': max([x['n_tokens'] for x in rs if x['kind'] == 'full'] or [0]),
                   'tokens_short_max': max([x['n_tokens'] for x in rs if x['kind'] == 'small'] or [0]),
                   'loss_tokens': {'sum': sum(loss), 'max': max(loss or [0])}}
stats['images'] = len(os.listdir(os.path.join(out, 'images')))
stats['val_people'] = sorted(val_people)
stats['people'] = len({x['person_id'] for x in rows})
stats['records'] = {'all': len(rows), 'full': sum(x['kind'] == 'full' for x in rows), 'short': sum(x['kind'] != 'full' for x in rows)}
stats['r3b'] = dict(sorted(note.items()), system_sha256=SYS_SHA)
stats['token_limit'] = a.max_tokens
if RA:           # coordinator, 24 Nov: the limit that travels with a Round A set
    stats['limits'] = ['In builds with framing, lens or light not noted, the shape compare and the in-between looks '
                       'use the photo\'s own camera, light and exposure through the match view; only the camera '
                       'step, the place fit and the last look show the build\'s own view.',
                       'A place that was not noted is kept where the light of the build\'s own view agrees with the '
                       'photo\'s; a key the measure puts behind the face plane and its "little direct light" refusal '
                       'count as agreeing, and that refusal also covers flat front light, so a flat-lit photo can be '
                       'matched to a back-lit view.']
_table = os.path.join(a.shift_tree or '', 'scene_server', 'measure', 'data', 'readout_table_v1.json')
if READOUT_KEPT and os.path.isfile(_table):
    # Round B: the face edits of these builds are measure.face_points' rows (the read-out), not the fitted values. Which
    # controls a photo gives, each with its error on held-out people against its spread, and the builds without any
    _t = json.load(open(_table))
    _row = lambda i: {'control': _t['names'][i], 'held_out_error_sd_mm': round(_t['held_err'][i], 2),
                      'held_out_bias_mm': round(_t['held_bias'][i], 2), 'spread_sd_mm': round(_t['spread'][i], 2),
                      'fit_r2': round(_t['r2'][i], 2)}
    stats['face_edits'] = {
        'source': 'measure.face_points (scene_server/measure/readout.py), table sha256 '
                  + hashlib.sha256(open(_table, 'rb').read()).hexdigest(),
        'fitted_on_people': _t['train_n'], 'held_out_people': _t['held_n'],
        'edited_from_the_photo': [_row(i) for i, s in enumerate(_t['served']) if s],
        'left_at_the_start': [_row(i) for i, s in enumerate(_t['served']) if not s],
        'kept_full_builds_by_photo_read': dict(sorted(READOUT_KEPT.items())),
        'kept_full_builds_without_a_face_edit': READOUT_KEPT.get('none', 0)}
with open(os.path.join(out, 'system_r3a_code.txt'), 'wb') as f:     # the name train.py and evalgen.py read
    f.write(system_text.encode())
json.dump(stats, open(os.path.join(out, 'export_stats.json'), 'w'), indent=1)
if a.drops:
    with open(a.drops, 'w') as f:
        for tid, kind, why in DROPS:
            f.write(json.dumps({'task_id': tid, 'kind': kind, 'why': why}) + '\n')
print(json.dumps(stats, indent=1))
