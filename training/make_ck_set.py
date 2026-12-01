"""train1 Round A: the fixed list of held-out turns that every checkpoint is tested on (next-step tests on the machine).
From the development block only. Chosen by sha256 order of record ids, never by results.
  python3 -I make_ck_set.py --export DIR --out ck_turns.json [--short-per-kind 10] [--builds 16]
Holds: every turn of N short tasks per task kind; of the full builds: every repair turn after a planted wrong cell and
every tone set-back turn (all builds); and of the first --builds builds without anything planted: the look turns, the
read-out turn and the edits turn, the framing turn, the expression turns and the turns after a refused measure."""
import argparse, collections, hashlib, json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as CM
import score_v3 as V3


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--export', required=True); p.add_argument('--out', required=True)
    p.add_argument('--short-per-kind', type=int, default=6); p.add_argument('--builds', type=int, default=10)
    a = p.parse_args()
    rows = CM.load_jsonl(os.path.join(a.export, 'val.jsonl'))
    info = V3.index_eval(rows)
    h = lambda r: hashlib.sha256(r['id'].encode()).hexdigest()
    turns, why = {}, collections.Counter()
    fam = collections.defaultdict(list)
    for r in sorted((r for r in rows if r['kind'] != 'full'), key=h):
        fam[r['family'] + (':' + r['recovery'] if r.get('recovery') else '')].append(r)
    for k, rs in sorted(fam.items()):
        for r in rs[:a.short_per_kind]:
            turns[r['id']] = [i for i, t in enumerate(r['turns']) if t['role'] == 'assistant']
            why['short task turns'] += len(turns[r['id']])
    n_clean = 0
    for r in sorted((r for r in rows if r['kind'] == 'full'), key=h):
        inf, T, ts = info[r['id']], r['turns'], set()
        for ft in inf['fix']:
            ts.add(ft); why['repair turns'] += 1
        if inf['back'] is not None:
            ts.add(inf['back']); why['tone set-back turns'] += 1
        if inf['clean'] and n_clean < a.builds:
            n_clean += 1
            prev = None
            for i, t in enumerate(T):
                if t['role'] == 'user':
                    continue
                code = V3.cell_code(t)
                if t['role'] == 'assistant':
                    reason = ('look turns' if i in inf['look'] and not t.get('content') else None,
                              'read-out turns' if 'cg.measure.face_points(' in code else None,
                              'edits turns' if code.count('cg.face.adjust_') >= 5 else None,
                              'framing turns' if re.search(r'set_framing\([^)]*offset_x', code) else None,
                              'expression turns' if 'cg.expr.' in code else None,
                              'turns after a refused measure' if prev is not None and re.search(r'(^|\n)not_measured ', T[prev]['calls'][-1]['result']['text']) else None)
                    for x in reason:
                        if x:
                            ts.add(i); why[x] += 1
                prev = i
        if ts:
            turns[r['id']] = sorted(ts)
    json.dump(turns, open(a.out, 'w'))
    n = sum(len(v) for v in turns.values())
    full_t = sum(len(v) for k, v in turns.items() if info[k]['row']['kind'] == 'full')
    print(f'{len(turns)} records, {n} turns ({full_t} in full builds, {n - full_t} in short tasks); counted by reason (a turn can have several): {dict(why)}')
    print(f'rough time on one RTX 5090, one stream: {(full_t * 8 + (n - full_t) * 2) / 60:.0f} min')


if __name__ == '__main__':
    main()
