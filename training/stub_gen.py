"""train1 TEST stand-in for evalgen.py (no model): writes evalgen-shaped rows whose answers are the scripted cells
(--damage: spoiled ones), for the turns of a turns file.  stub_gen.py --export DIR --turns F --out FILE --shard i/n [--damage]"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import score_ra as R
p = argparse.ArgumentParser()
for k in ('export', 'turns', 'out', 'shard'):
    p.add_argument('--' + k, required=True)
p.add_argument('--damage', action='store_true')
a = p.parse_args()
only = json.load(open(a.turns)); i, n = [int(x) for x in a.shard.split('/')]
ids = sorted(only)[i::n]
rows = [r for r in R.fake_gen(a.export, a.damage) if r['id'] in ids and r['turn'] in only[r['id']]]
with open(a.out, 'w') as f:
    f.write(''.join(json.dumps(r) + '\n' for r in rows))
print('DONE stub gen', len(rows), 'turns')
