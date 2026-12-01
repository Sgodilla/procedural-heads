"""GATE C rehearsal scores (the fitter round): reward v3's shape term (seen-face points, mm) of the
rehearsal's full builds, per person, start head and handed-in head, for one or more build runs. Token counts are not
needed here (tokens=0: the token penalty is not part of this table). Numeric, no Blender. Output holds mm against
true heads: D: only, never git.

    <python> -I -B score_reh.py TREE PACK START OUT.json NAME=OUT_DIR [NAME=OUT_DIR ...]
"""
import glob
import json
import os
import re
import statistics
import sys

ROW = re.compile(r'^(\w+): (-?[0-9.]+) ([0-9.]+)$', re.M)


def readout_sums(rec):
    """The Round A recipe's face from a record: the first face_points print that gives rows (main photo, else the later
    photos in turn: the oracle's order in both recipes), each row's edit_mm as one face.adjust_<control> from the
    start head (on the old dev people, the Round A builds' handed-in face equals exactly this for 52 of 53)."""
    for t in rec['turns']:
        for c in t.get('calls') or []:
            code = c['args'].get('code', '') if c['name'] == 'python' else ''
            text = (c.get('result') or {}).get('text') or ''
            if 'measure.face_points' in code and text.startswith('face_points '):
                rows = {f'face.adjust_{k}': float(v) for k, v, _se in ROW.findall(text)}
                if rows:
                    return rows
    return {}

TREE, PACK, START, OUT = sys.argv[1:5]
RUNS = [a.split('=', 1) for a in sys.argv[5:]]


def main():
    sys.path.insert(0, os.path.join(TREE, 'tools', 'rl0'))
    import rl0_lib as RL
    M = RL.FaceModel(TREE, START, {})
    sc = RL.Scorer(TREE, PACK, M)
    res = {}
    for name, d in RUNS:
        rows = {}
        for f in sorted(glob.glob(os.path.join(d, '*', '*', 'records.jsonl'))):
            for ln in open(f):
                if not ln.strip():
                    continue
                rec = json.loads(ln)
                if (rec.get('task') or {}).get('kind') != 'full':
                    continue
                pid = rec['meta']['person_id']
                if pid not in sc.doc['people']:
                    print('not in the pack:', pid)
                    continue
                rw, priv = sc.score(rec, tokens=0)
                sh = priv.get('shape') or {}
                rows[pid] = {'valid': rw.get('valid'), 'why': rw.get('why'),
                             'g3_start': (sh.get('start') or {}).get('g3'), 'g3_final': (sh.get('final') or {}).get('g3'),
                             'regions_final': (sh.get('final') or {}).get('regions'), 'R': rw.get('R'),
                             'terms': rw.get('terms')}
                ro = readout_sums(rec)
                rows[pid]['g3_readout_only'] = sc.shape_numbers(pid, ro, 'seen')['g3'] if ro else rows[pid]['g3_start']
                rows[pid]['readout_rows'] = len(ro)
        res[name] = rows
    with open(OUT, 'w') as f:
        json.dump(res, f, indent=1, sort_keys=True)
    for name, rows in res.items():
        ok = {p: r for p, r in rows.items() if r['g3_final'] is not None}
        med = (lambda k: round(statistics.median([r[k] for r in ok.values()]), 3)) if ok else (lambda k: None)
        print(name, 'builds', len(rows), 'scored', len(ok), 'median g3 start', med('g3_start'), 'final',
              med('g3_final'), 'round A recipe (read-out only)', med('g3_readout_only'), 'closer than start',
              sum(r['g3_final'] < r['g3_start'] for r in ok.values()), 'better than round A recipe',
              sum(r['g3_final'] < r['g3_readout_only'] for r in ok.values()))


if __name__ == '__main__':
    main()
