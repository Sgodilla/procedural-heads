"""RL step 0: score written records with reward v3 (runner/reward_v3.py, version A). Numeric, no Blender, one BLAS
thread, no network. For a sampling study: N hand-ins per person from a trained model, scored one by one, with the
best, the mean and the first of each person's hand-ins.

    <python> -I -B score_records.py TREE PACK START OUT.jsonl RECORDS.jsonl [RECORDS.jsonl ...]
             --tokenizer=FILE --system=FILE [--points=seen|fit] [--outcomes=GLOB] [--expect=N]

TREE     this code tree.
PACK     the truth pack's prefix (make_truth.py: PACK.npz + PACK.json; the people the records are about).
START    the pooled-mean start state the episodes started from (its sha256 must be the pack's and each record's).
RECORDS  the runner's records.jsonl files (records.py's form: turns, server_calls, meta.runner). Full builds are
         scored; other tasks are skipped. Several hand-ins of one person are told apart by their order of reading.
--tokenizer, --system   the trainer's tokenizer.json and the system text: the episode's token count is the length of
         the record as one training sequence (the export's count, tools/r3b/export).
--outcomes   the jobs' outcomes.jsonl files: an attempt that ended with no record written (never handed in, the turn
         cap, a void episode is NOT one of these: 'void' lines are skipped) is scored R_FAIL for its person.
--expect=N   every person is expected to have N scored hand-ins; fewer is reported (never filled in).

OUT.jsonl: one line per hand-in {person_id, task_id, k, reward (the record-safe block), private (mm values and
distances: local only)}; the summary goes to stdout and to OUT.jsonl.summary.json.
The output holds measured values against true heads: it stays on the machine or D:, never in git or a record.
"""
import glob
import json
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rl0_lib as L                                                      # noqa: E402

ARGS = [a for a in sys.argv[1:] if not a.startswith('--')]
OPT = dict(a[2:].split('=', 1) if '=' in a else (a[2:], '1') for a in sys.argv[1:] if a.startswith('--'))
if len(ARGS) < 5 or set(OPT) - {'tokenizer', 'system', 'points', 'outcomes', 'expect'} or \
        not ('tokenizer' in OPT and 'system' in OPT):
    sys.exit(__doc__)
TREE, PACK, START, OUT = ARGS[:4]
t_load = time.time()
M = L.FaceModel(TREE, START)
SC = L.Scorer(TREE, PACK, M, OPT.get('points', 'seen'))
RW = SC.RW
n_tok = L.count_tokens(TREE, OPT['tokenizer'], open(OPT['system']).read())
t_load = time.time() - t_load
by, n, secs, skipped, terms, pexpr = {}, 0, [], 0, {}, []
with open(OUT, 'w') as fo:
    for f in ARGS[4:]:
        for ln in open(f):
            if not ln.strip():
                continue
            rec = json.loads(ln)
            if (rec.get('task') or {}).get('kind') != 'full':
                skipped += 1
                continue
            t0 = time.time()
            pid = rec['meta']['person_id']
            out, priv = SC.score(rec, n_tok(rec))
            secs.append(time.time() - t0)
            k = len(by.setdefault(pid, []))
            by[pid].append(out['R'])
            if out['terms']:
                pexpr.append(out['p_expr'] > 0)
                terms.setdefault(pid, []).append(out['terms'])
            fo.write(json.dumps({'person_id': pid, 'task_id': rec['meta']['runner'].get('task_id'), 'k': k,
                                 'source': os.path.basename(os.path.dirname(f)),
                                 'reward': RW.public_block(out), 'private': priv}) + '\n')
            n += 1
    task_pid = {v['task_id']: p for p, v in SC.doc['people'].items()}
    failed = 0
    for f in sorted(glob.glob(OPT['outcomes'])) if OPT.get('outcomes') else []:
        for ln in open(f):
            o = json.loads(ln)
            if o.get('start') or o.get('outcome') in ('written', 'void') or o.get('task_id') not in task_pid:
                continue
            pid = task_pid[o['task_id']]
            k = len(by.setdefault(pid, []))
            by[pid].append(RW.R_FAIL)
            fo.write(json.dumps({'person_id': pid, 'task_id': o['task_id'], 'k': k, 'source': 'outcomes',
                                 'reward': {'version': RW.VERSION, 'R': RW.R_FAIL, 'valid': False,
                                            'why': 'no record written: ' + str(o.get('outcome'))}, 'private': {}}) + '\n')
            failed += 1
unscored = sum(1 for v in by.values() for r in v if r is None)
ok = {p: [r for r in v if r is not None] for p, v in by.items()}
ok = {p: v for p, v in ok.items() if v}
med = lambda v: statistics.median(v) if v else None                                      # noqa: E731
summ = {'reward': RW.VERSION, 'points': SC.points_set, 'hand_ins': n, 'no_record': failed, 'skipped_other_tasks': skipped,
        'unscored': unscored, 'people': len(by),
        'per_person_counts': {str(k): sum(1 for v in by.values() if len(v) == k) for k in sorted({len(v) for v in by.values()})},
        'median_first': med([v[0] for v in ok.values()]), 'median_mean': med([statistics.mean(v) for v in ok.values()]),
        'median_best': med([max(v) for v in ok.values()]),
        'mean_first': statistics.mean([v[0] for v in ok.values()]) if ok else None,
        'mean_best': statistics.mean([max(v) for v in ok.values()]) if ok else None,
        'share_expression_penalty': (sum(1 for l_ in pexpr if l_) / max(1, len(pexpr))),
        'share_invalid': (sum(1 for v in ok.values() for r in v if r == RW.R_FAIL) / max(1, sum(map(len, ok.values())))),
        'seconds_per_score_median': med(secs), 'seconds_per_score_max': max(secs) if secs else None,
        'seconds_to_load': round(t_load, 2)}
# per term, over the valid hand-ins: where the samples of one person differ (something to choose between, so something
# for RL to climb) and where they do not (the term is flat or already at its top)
summ['terms'] = {}
for k in ('shape',) + RW.RECORD_TERMS:
    per = [[t[k] for t in v] for v in terms.values()]
    if per:
        summ['terms'][k] = {'weight': RW.W[k], 'mean': statistics.mean(x for v in per for x in v),
                            'within_person_sd': statistics.mean(statistics.pstdev(v) for v in per),
                            'best_minus_mean': statistics.mean(max(v) - statistics.mean(v) for v in per),
                            'share_at_0.99_or_more': statistics.mean(x >= 0.99 for v in per for x in v)}
if 'expect' in OPT:
    summ['people_short_of_expected'] = sorted(p for p, v in by.items() if len(v) < int(OPT['expect']))
with open(OUT + '.summary.json', 'w') as f:
    json.dump(summ, f, indent=1, sort_keys=True)
print(json.dumps(summ, indent=1, sort_keys=True))
