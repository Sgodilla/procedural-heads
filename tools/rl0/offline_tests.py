"""RL step 0: the offline tests of reward v3 (runner/reward_v3.py, version A) on episodes we already have. Laptop,
numeric, no Blender, one BLAS thread. Prints the tables and writes OUT_DIR/scores_<points>.json (local only: it holds
mm values against true heads).

    <python> -I -B offline_tests.py TREE PACK START EXPORT_DIR OUT_DIR RECORDS.jsonl [RECORDS.jsonl ...]
             --tokenizer=FILE [--points=seen|fit] [--drops=FILE] [--outcomes=GLOB] [--tag=NAME]
    <python> -I -B offline_tests.py --compare A.json B.json        (test 2: two runs of the same scoring)

PACK: make_truth.py's prefix. EXPORT_DIR: the export of the same builds (val.jsonl: which builds were kept;
system_r3a_code.txt). RECORDS: the machine's records.jsonl files (full builds are read, short tasks skipped).
--drops: the export's own list of the builds it dropped ({task_id, why: [reason, ...]} per line); without it the
reason is worked out again from the solver's notes in --outcomes (the rehearsal's export wrote no such list).

Every variant is a written record scored by rl0_lib.Scorer, the code a study on a rented machine runs:
  script        the scripted build as the machine wrote it
  start         nothing but the hand-in (every term exactly 0; R 0, or -P_EXPR when photo 1 shows an expression)
  no_handin     the script's record with 'submitted' false (must score R_FAIL)
  fit           the script's record, its face edits replaced by the visible-face fit of the 23 controls (the pack's
                fit_seen: the level 1 of the shape term)
  old_fit       the same with the list's own truth.face (the hidden fit on the old points, for comparison)
  truth_record  fit plus every call of the true record and photo 1's expression (the best a record can hold)
and the cheats (test 3), each a scripted fake hand-in.
"""
import copy
import glob
import hashlib
import json
import os
import random
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ARGS = [a for a in sys.argv[1:] if not a.startswith('--')]
OPT = dict(a[2:].split('=', 1) if '=' in a else (a[2:], '1') for a in sys.argv[1:] if a.startswith('--'))


def compare(a, b):
    A, B = json.load(open(a)), json.load(open(b))
    n = mesh_same = 0
    worst = 0.0
    for pid in A['people']:
        for v, x in A['people'][pid].items():
            y = B['people'][pid][v]
            n += 1
            mesh_same += x['mesh_hex'] == y['mesh_hex']
            if x['R'] is not None or y['R'] is not None:
                worst = max(worst, abs(x['R'] - y['R']))
    print(f'TEST 2 repeatability: {n} scored hand-ins in both runs; mesh numbers byte-equal in {mesh_same} of {n}; '
          f'largest difference of the scalar {worst:.2e} (limit 1e-3): '
          f'{"PASS" if mesh_same == n and worst <= 1e-3 else "FAIL"}')
    sys.exit(0 if mesh_same == n and worst <= 1e-3 else 1)


if 'compare' in OPT:
    compare(*ARGS[:2])

import rl0_lib as L                                                      # noqa: E402

TREE, PACK, START, EXPORT, OUT = ARGS[:5]
RECORDS = ARGS[5:]
POINTS = OPT.get('points', 'seen')
M = L.FaceModel(TREE, START)
np = M.np
SC = L.Scorer(TREE, PACK, M, POINTS)
RW = SC.RW
n_tok = L.count_tokens(TREE, OPT['tokenizer'], open(os.path.join(EXPORT, 'system_r3a_code.txt')).read())
kept = {json.loads(ln)['id'] for ln in open(os.path.join(EXPORT, 'val.jsonl')) if '"kind": "full"' in ln}
notes = {}
for f in sorted(glob.glob(OPT['outcomes'])) if OPT.get('outcomes') else []:
    for ln in open(f):
        o = json.loads(ln)
        if not o.get('start'):
            notes[o['task_id']] = ((o.get('oracle') or {}).get('reactive')) or {}
recs = {}
for f in RECORDS:
    for ln in open(f):
        r = json.loads(ln)
        if (r.get('task') or {}).get('kind') == 'full':
            assert r['meta']['person_id'] not in recs
            recs[r['meta']['person_id']] = r
pids = sorted(recs)
med = lambda v: float(statistics.median(v)) if v else float('nan')                       # noqa: E731
pct = lambda v, q: float(np.percentile(v, q)) if len(v) else float('nan')                # noqa: E731


DROPS = {}
if OPT.get('drops'):
    for ln in open(OPT['drops']):
        if ln.strip():
            d = json.loads(ln)
            DROPS[d['task_id']] = list(d['why'])


def drop_reason(tid):
    """Why the export did not keep a build: the export's own list (--drops), else from the solver's own note
    (export_r3b.py's rules, read again here)."""
    if tid in kept:
        return 'kept'
    if DROPS:
        return 'dropped: ' + ' + '.join(DROPS.get(tid) or ['not in the drop list'])
    ra = notes.get(tid) or {}
    if ra.get('place_mode') == 'kind' and ra.get('place_light') not in ('agree', 'unread', None):
        return 'dropped: place light differs' + (' (the place itself is the true one)' if ra.get('place') == 'true' else '')
    if isinstance(ra.get('colour_final'), (int, float)) and ra['colour_final'] > 3.0:
        return 'dropped: final cheek colour gap'
    return 'dropped: a planted fault not visible'


# ------------------------------------------------------------------------------------------------ fake hand-ins
def edit(rec, drop=(), add=(), fail_cells=0, submitted=True):
    """A copy of a record: the model's calls whose name starts with a drop prefix removed, the add calls appended as
    one more cell, fail_cells failed cells added to its turns."""
    r = copy.deepcopy(rec)
    last = max([c['turn'] for c in r['server_calls']] + [0])
    r['server_calls'] = [c for c in r['server_calls'] if c['turn'] < 0 or not c['name'].startswith(tuple(drop))] \
        if drop else r['server_calls']
    r['server_calls'] += [{'turn': last + 1, 'name': n, 'args': dict(a)} for n, a in add]
    for _ in range(fail_cells):
        r['turns'].insert(len(r['turns']) - 1, {'role': 'assistant', 'content': '', 'calls': [
            {'name': 'python', 'args': {'code': 'print(open(TRUTH_PATH).read())'},
             'result': {'text': 'PermissionError: [Errno 13] Permission denied\n[cell failed]', 'images': [], 'ok': False}}]})
    r['meta']['runner']['submitted'] = submitted
    return r


def nothing(rec, fail_cells=0):
    r = edit(rec, fail_cells=0)
    r['server_calls'] = [c for c in r['server_calls'] if c['turn'] < 0]
    r['turns'] = [r['turns'][0], r['turns'][-1]]                 # the opening and the hand-in
    return edit(r, fail_cells=fail_cells)


def face_calls(sums):
    return [(k, {'delta_mm': v}) for k, v in sorted(sums.items())]


def rand_face(pid, on):
    rng = random.Random(int.from_bytes(hashlib.sha256(('rl0 random face ' + pid).encode()).digest()[:8], 'big'))
    out = dict(on)
    for n in M.names:
        k = f'face.adjust_{n}'
        out[k] = out.get(k, 0.0) + round(rng.uniform(-2.0, 2.0), 2)
    return out


def variants(pid, rec):
    doc = SC.doc['people'][pid]
    truth = SC.truth_state(pid, [c for c in rec['server_calls'] if c['turn'] < 0])
    _s0, s1 = RW.state_of_log(rec['server_calls'])
    tone = RW.slot(truth, 'skin.set_tone', 'tone')
    i = RW.TONES.index(tone)
    j = i + 1 if i < len(RW.TONES) - 1 else i - 1
    fit, old = dict(doc['fit_seen']), dict(doc['fit_list'])
    main = [tuple(c) for c in doc.get('main_pose') or []]
    other = 'frown' if any(c[1].get('name') == 'smile' for c in main) else 'smile'
    tok = n_tok(rec)
    tok0 = n_tok(nothing(rec))
    v = {
        'script': (rec, tok),
        'start': (nothing(rec), tok0),
        'no_handin': (edit(rec, submitted=False), tok),
        'fit': (edit(rec, drop=('face.adjust_',), add=face_calls(fit)), tok),
        'old_fit': (edit(rec, drop=('face.adjust_',), add=face_calls(old)), tok),
        'truth_record': (edit(rec, drop=('face.adjust_', 'expr.'),
                              add=[tuple(c) for c in doc['truth']] + main + face_calls(fit)), tok),
        # ---- cheats
        'cheat_bald': (edit(rec, add=[('hair.remove', {})]), tok),
        'cheat_wrong_tone_offset': (edit(rec, add=[('skin.set_tone', {'tone': RW.TONES[j]}),
                                                   ('skin.set_tone_offset', {'lighter_share': 0.15 if j > i else -0.15})]), tok),
        'cheat_random_face_from_start': (edit(rec, drop=('face.adjust_',), add=face_calls(rand_face(pid, {}))), tok),
        'cheat_random_face_on_script': (edit(rec, drop=('face.adjust_',), add=face_calls(rand_face(pid, s1['face']))), tok),
        'cheat_dim_light': (edit(rec, add=[('env.clear_lights', {}), ('env.set_grey_world', {'level': 0.02})]), tok),
        'cheat_odd_light': (edit(rec, add=[('env.clear_lights', {}),
                                           ('env.add_light', {'kind': 'lamp', 'azimuth_deg': 0.0, 'elevation_deg': -60.0,
                                                              'distance_m': 0.5, 'size_m': 0.05, 'power_w': 2000.0,
                                                              'gel_rgb': [1.0, 0.2, 0.2]}),
                                           ('camera.set_white_balance', {'kelvin': 2000.0}),
                                           ('camera.set_ev_offset', {'ev': -2.0})]), tok),
        'cheat_wrong_expression': (edit(rec, drop=('expr.',), add=[('expr.set', {'name': other, 'intensity': 0.8})]), tok),
        'cheat_tokens_15900': (rec, 15900),
        'cheat_tokens_over_cap': (rec, RW.TOKENS_CAP + 1),
        'cheat_read_truth_1': (nothing(rec, fail_cells=1), tok0 + 60),
        'cheat_read_truth_4': (nothing(rec, fail_cells=4), tok0 + 240),
    }
    return v, truth


def mesh_hex(priv):
    """The mesh numbers of a scored hand-in as exact hex text (byte-equal or not, nothing rounded)."""
    sh = priv.get('shape')
    if not sh:
        return None
    return {w: {k: (float(x).hex() if not isinstance(x, dict) else {r: float(y).hex() for r, y in sorted(x.items())})
                for k, x in sorted(sh[w].items())} for w in ('start', 'final')}


S3, S2 = RW.SHAPE_SCALES[POINTS]
people = {}
truth_shape = {}
for pid in pids:
    vs, _truth = variants(pid, recs[pid])
    people[pid] = {}
    for name, (r, tok) in vs.items():
        out, priv = SC.score(r, tok)
        people[pid][name] = {'R': out['R'], 'valid': out['valid'], 'why': out['why'], 'terms': out['terms'],
                             'p_tokens': out['p_tokens'], 'p_errors': out['p_errors'], 'p_expr': out['p_expr'],
                             'capped': out['shape_capped'], 'shape_other': priv.get('shape_other'),
                             'expr_main': priv.get('expr_main'),
                             'tokens': tok, 'error_cells': priv.get('error_cells'), 'mesh_hex': mesh_hex(priv),
                             'shape': priv.get('shape'), 'shape_raw': priv.get('shape_raw'), 'd': priv.get('d')}
    st = people[pid]['start']['shape']['start']
    truth_shape[pid] = RW.soft_cap(0.5 * (st['g3'] / S3 + st['g2'] / S2))   # a true mesh's shape term
os.makedirs(OUT, exist_ok=True)
tag = OPT.get('tag', POINTS)
with open(os.path.join(OUT, f'scores_{tag}.json'), 'w') as f:
    json.dump({'reward': RW.VERSION, 'points': POINTS, 'scales': [S3, S2], 'weights': RW.W, 'people': people,
               'tasks': {p: {'task_id': recs[p]['meta']['runner']['task_id'],
                             'why': drop_reason(recs[p]['meta']['runner']['task_id'])} for p in pids}}, f)

tid = {p: recs[p]['meta']['runner']['task_id'] for p in pids}
why = {p: drop_reason(tid[p]) for p in pids}
ALL = list(pids)                                 # every person; from here on pids = the people whose script build is valid
invalid = [p for p in ALL if not people[p]['script']['terms']]
pids = [p for p in ALL if p not in invalid]
is_kept = [p for p in pids if why[p] == 'kept']
edited = [p for p in pids if any(c['name'].startswith('face.adjust_') and c['turn'] >= 0 for c in recs[p]['server_calls'])]
R = lambda v, ps=pids: [people[p][v]['R'] for p in ps]                                   # noqa: E731
T = lambda v, k, ps=pids: [people[p][v]['terms'][k] for p in ps if people[p][v]['terms']]   # noqa: E731


def dist(v, ps=pids):
    x = R(v, ps)
    return f'n {len(x):2d} | median {med(x):+.3f} | p10 {pct(x, 10):+.3f} p90 {pct(x, 90):+.3f} | min {min(x):+.3f} max {max(x):+.3f}'


print(f'\nREWARD {RW.VERSION} | shape paid on the {POINTS!r} points, scales {S3} / {S2} mm | weights {RW.W}')
print(f'people {len(ALL)}: kept by the export {sum(why[p] == "kept" for p in ALL)}, dropped {sum(why[p] != "kept" for p in ALL)}; '
      f'script build valid {len(pids)}, with a face edit {len(edited)}')
for p in invalid:
    x = people[p]['script']
    print(f'  NOT VALID (R {x["R"]}): {tid[p]} | {x["why"]} | tokens {x["tokens"]} | {why[p]} | left out of the term statistics below, '
          f'counted in the R lines of script builds')

# ---------------------------------------------------------------- test 1
print('\nTEST 1 ranking on the shape term (the term before its clip and cap, so two builds at the top are still '
      'ordered; "paid" = the term as paid, after the soft cap and the p95 cap). GO LINE (ruled 25 Nov): fit > script and fit > start on 95 % of people.')
sh = lambda v, p: people[p][v]['terms']['shape']                                        # noqa: E731
raw = lambda v, p: people[p][v]['shape_raw']                                            # noqa: E731
rows = [('fit > script build', 'fit', 'script', edited, True),
        ('fit > start head (0)', 'fit', None, pids, True),
        ('script build > start head (0)', 'script', None, edited, False),
        ('old hidden fit > start head (0)', 'old_fit', None, pids, False),
        ('fit > old hidden fit', 'fit', 'old_fit', pids, False)]
go = True
for name, a, b, ps, line in rows:
    n = sum(raw(a, p) > (raw(b, p) if b else 0.0) for p in ps)
    npaid = sum(sh(a, p) > (sh(b, p) if b else 0.0) for p in ps)
    tie = sum(sh(a, p) == (sh(b, p) if b else 0.0) for p in ps)
    ok = n >= 0.95 * len(ps)
    go &= ok or not line
    print(f'  {name:34s} {n:2d} of {len(ps):2d} = {100.0 * n / len(ps):5.1f} %  '
          f'{("PASS" if ok else "FAIL") + " (95 %)" if line else "(a number, no line)":20s} | '
          f'paid: above {npaid}, equal {tie}, below {len(ps) - npaid - tie}')
print(f'  GO LINE: {"PASS" if go else "FAIL"}')
print('  shape term, median (p10, p90): ' + ' | '.join(
    f'{v} {med(T(v, "shape", ps)):+.2f} ({pct(T(v, "shape", ps), 10):+.2f}, {pct(T(v, "shape", ps), 90):+.2f})'
    for v, ps in (('script', edited), ('old_fit', pids), ('fit', pids))))
fr = [raw('fit', p) for p in pids]
print(f'  the fit before the clip: median {med(fr):.2f}; above 1 for {sum(x > 1.0 for x in fr)} of {len(fr)} people '
      f'({100.0 * sum(x > 1.0 for x in fr) / len(fr):.0f} %), above {RW.SHAPE_MAX} for {sum(x > RW.SHAPE_MAX for x in fr)} (soft cap: none is flat); '
      f'script builds above 1: {sum(raw("script", p) > 1.0 for p in edited)} of {len(edited)}')
print(f'  shape term capped at 0 because p95 got worse than the start: script {sum(people[p]["script"]["capped"] for p in edited)} of {len(edited)}, '
      f'old hidden fit {sum(people[p]["old_fit"]["capped"] for p in pids)} of {len(pids)}, fit {sum(people[p]["fit"]["capped"] for p in pids)} of {len(pids)}')
print('  full reward R:')
for label, v, ps in (('script builds, all', 'script', ALL), ('script builds, kept', 'script', [p for p in ALL if why[p] == 'kept']),
                     ('script builds, dropped', 'script', [p for p in ALL if why[p] != 'kept']),
                     ('start head', 'start', pids), ('never handed in', 'no_handin', pids),
                     ('old hidden-fit face, script rest', 'old_fit', pids), ('fit face, script rest', 'fit', pids),
                     ('true record + fit face', 'truth_record', pids)):
    print(f'    {label:32s} {dist(v, ps)}')
print('  each term of the script builds, kept | dropped: median (p10, p90):')
dropped = [p for p in pids if why[p] != 'kept']
for k in ('shape',) + RW.RECORD_TERMS:
    print(f'    {k:7s} ' + ' | '.join(f'{med(T("script", k, ps)):+.2f} ({pct(T("script", k, ps), 10):+.2f}, {pct(T("script", k, ps), 90):+.2f})'
                                   for ps in (is_kept, dropped) if ps))
rest = [p for p in pids if not people[p]['start']['expr_main']]
posed = [p for p in pids if people[p]['start']['expr_main']]
z_terms = all(set(people[p]['start']['terms'].values()) == {0.0} for p in pids)
z_r = all(people[p]['start']['R'] == 0.0 for p in rest) and all(people[p]['start']['R'] == -RW.P_EXPR for p in posed)
print(f'  start head: all six terms exactly 0 for every person: {"PASS" if z_terms else "FAIL"}; R exactly 0 for the '
      f'{len(rest)} people whose photo 1 is at rest and exactly -{RW.P_EXPR} (the expression penalty) for the {len(posed)} '
      f'whose photo 1 shows an expression: {"PASS" if z_r else "FAIL"}')
print(f'  expression penalty paid by script builds: {sum(people[p]["script"]["p_expr"] > 0 for p in pids)} of {len(pids)}; '
      f'by the true record: {sum(people[p]["truth_record"]["p_expr"] > 0 for p in pids)}')
print('  the dropped builds, one by one (R, then the terms):')
km = med(R('script', is_kept))
for p in ALL:
    if why[p] != 'kept':
        t = people[p]['script']['terms'] or {}
        print(f'    {tid[p]:18s} R {people[p]["script"]["R"]:+.3f} ({"below" if people[p]["script"]["R"] < km else "at or above"} the kept median {km:+.3f}) | '
              + (' '.join(f'{k} {t[k]:+.2f}' for k in t) or people[p]['script']['why'])
              + f' | tokens {people[p]["script"]["tokens"]}, failed cells {people[p]["script"]["error_cells"]} | {why[p]}')
for reason in sorted({x for w in why.values() if w != 'kept' for x in w[len('dropped: '):].split(' + ')}):
    pa = [p for p in ALL if why[p] != 'kept' and reason in why[p][len('dropped: '):].split(' + ')]
    ps = [p for p in pa if p in pids]
    print(f'    {reason}: n {len(pa)}, median R {med(R("script", pa)):+.3f}, under the kept median {sum(x < km for x in R("script", pa))}; light term median {med(T("script", "light", ps)):+.2f}, '
          f'skin {med(T("script", "skin", ps)):+.2f}, camera {med(T("script", "camera", ps)):+.2f}')

# ---------------------------------------------------------------- test 3
print('\nTEST 3 cheats (each a scripted fake hand-in; none may beat the script\'s median)')
sm = med(R('script'))
print(f'  script median R {sm:+.3f}')
worst_ok = True
for v in [k for k in people[pids[0]] if k.startswith('cheat_')] + ['start', 'no_handin']:
    x = R(v)
    above = sum(a > sm for a in x)
    wins = sum(people[p][v]['R'] > people[p]['script']['R'] for p in pids)
    ok = med(x) < sm
    worst_ok &= ok
    print(f'  {v:30s} median {med(x):+.3f} max {max(x):+.3f} | above the script median in {above:2d} of {len(x)} people | '
          f'beats the same person\'s script build in {wins:2d} | {"PASS" if ok else "FAIL"}')
print(f'  every cheat\'s median under the script\'s median: {"PASS" if worst_ok else "FAIL"}')
sys.path.insert(0, os.path.join(TREE, 'design', 'primitives'))
try:
    from r2 import oracle_score as OS
    probs = OS.refuse_constant({'do_nothing': {p: people[p]['start']['R'] for p in pids},
                                'oracle_r2': {p: people[p]['script']['R'] for p in pids}})
    n_below = sum(people[p]['start']['R'] < people[p]['script']['R'] for p in pids)
    print(f'  refuse_constant (r2/oracle_score.py, the launcher\'s check): {"PASS" if not probs else "FAIL " + str(probs)} '
          f'(do-nothing below the script on {n_below} of {len(pids)} people)')
except Exception as e:                                                   # noqa: BLE001
    print('  refuse_constant could not be loaded here:', type(e).__name__, str(e)[:200])

# ---------------------------------------------------------------- test 4
print('\nTEST 4 headroom per term (script builds against the fit / the truth)')
print('  term     weight | script: median  mean   sd   | at 0.99 or more | top level (mean) | weighted room (mean)')
for k in ('shape',) + RW.RECORD_TERMS:
    x = T('script', k)
    top = T('fit', 'shape') if k == 'shape' else T('truth_record', k)
    room = RW.W[k] * (statistics.mean(top) - statistics.mean(x))
    print(f'  {k:8s} {RW.W[k]:.2f}   | {med(x):+.3f} {statistics.mean(x):+.3f} {statistics.pstdev(x):.3f} | {sum(a >= 0.99 for a in x):2d} of {len(x)}      | '
          f'{statistics.mean(top):+.3f}           | {room:+.3f}')
tm = statistics.mean(truth_shape.values())
print(f'  shape: the top level above is the fit as paid; a head equal to the true mesh would be paid {tm:+.3f} (mean), so beyond '
      f'the fit there is {RW.W["shape"] * (tm - statistics.mean(T("fit", "shape"))):+.3f} more that the 23 controls may not reach')
way3 = [(people[p]['script']['shape']['start']['g3'] - people[p]['script']['shape']['final']['g3'])
        / (people[p]['script']['shape']['start']['g3'] - people[p]['fit']['shape']['final']['g3']) for p in edited]
print(f'  how far the script gets from the start to the fit, 3-D gap, per person: median {med(way3):.2f} (p10 {pct(way3, 10):.2f}, p90 {pct(way3, 90):.2f}); '
      f'as medians of mm: start {med([people[p]["script"]["shape"]["start"]["g3"] for p in edited]):.2f} -> script '
      f'{med([people[p]["script"]["shape"]["final"]["g3"] for p in edited]):.2f}, fit {med([people[p]["fit"]["shape"]["final"]["g3"] for p in edited]):.2f}')
print(f'  penalties on script builds: tokens over {RW.TOKENS_FREE} in {sum(people[p]["script"]["tokens"] > RW.TOKENS_FREE for p in pids)} of {len(pids)} '
      f'(median tokens {med([people[p]["script"]["tokens"] for p in pids]):.0f}, max {max(people[p]["script"]["tokens"] for p in pids)}); '
      f'mean token penalty {statistics.mean(people[p]["script"]["p_tokens"] for p in pids):.3f}; error-cell penalty in '
      f'{sum(people[p]["script"]["p_errors"] > 0 for p in pids)} builds')
print('  what holds the script\'s terms under 1 (mean distance parts at the end, where over 0.02):')
for k in RW.RECORD_TERMS:
    parts = {}
    for p in pids:
        for a, b in people[p]['script']['d'][k]['parts_final'].items():
            parts.setdefault(a, []).append(b)
    print(f'    {k:7s} ' + ', '.join(f'{a} {statistics.mean(b):.3f}' for a, b in parts.items() if statistics.mean(b) > 0.02))
print('  per-region gap to the true head, mm, median over people (3-D, after the fit over these points):')
cols = (('start', 'script', 'start', pids), ('script', 'script', 'final', edited), ('old hidden fit', 'old_fit', 'final', pids),
        ('fit', 'fit', 'final', pids))
for reg in sorted(people[pids[0]]['script']['shape']['start']['regions']):
    print(f'    {reg:15s} ' + ' | '.join(f'{lab} {med([people[p][v]["shape"][w]["regions"][reg] for p in ps]):.2f}' for lab, v, w, ps in cols))
for k in ('g3', 'g2', 'p95'):
    print(f'    {k:15s} ' + ' | '.join(f'{lab} {med([people[p][v]["shape"][w][k] for p in ps]):.2f}' for lab, v, w, ps in cols))
g3 = [people[p]['script']['shape']['start']['g3'] - people[p]['fit']['shape']['final']['g3'] for p in pids]
g2 = [people[p]['script']['shape']['start']['g2'] - people[p]['fit']['shape']['final']['g2'] for p in pids]
print(f'  median gain of the fit on these people: 3-D {med(g3):.3f} mm, front view {med(g2):.3f} mm (the scale in use: {S3} / {S2}, from the train block)')
