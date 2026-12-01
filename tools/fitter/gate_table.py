"""The fitter gate's table from gate.py's OUT.jsonl: medians (mm) of the seen-face gap to the true head, 3-D (g3) and
front view (g2), and per region (3-D), by photo condition and per person.
    python3 gate_table.py OUT.jsonl [OUT2.jsonl ...]
Photo conditions: front (|yaw| <= 20, neutral), turned (|yaw| > 20, neutral), expression (any other expression).
"""
import json
import statistics as st
import sys

REG = ('brows_forehead', 'eyes_lids', 'nose', 'mouth_lips', 'cheeks', 'jaw_chin')
SHORT = ('brow', 'eyes', 'nose', 'mouth', 'cheek', 'jaw+chin')


def med(xs):
    xs = [x for x in xs if x is not None]
    return round(st.median(xs), 2) if xs else None


def row(name, gaps, n=None):
    g = [x for x in gaps if x]
    vals = [med([x['g3'] for x in g]), med([x['g2'] for x in g])] + [med([x['regions'].get(r) for x in g]) for r in REG]
    print(f'| {name:34s} | {len(g) if n is None else n:4d} | ' + ' | '.join('' if v is None else f'{v:.2f}' for v in vals) + ' |')


def head():
    print('| method | n | 3-D | front | ' + ' | '.join(SHORT) + ' |')
    print('|---|---|---|---|' + '---|' * len(SHORT))


def main():
    people = [json.loads(ln) for f in sys.argv[1:] for ln in open(f)]
    cond = {'front': [], 'turned': [], 'expression': []}
    for p in people:
        for ph in p['photos']:
            if 'c' not in ph:
                continue
            c = 'expression' if ph['expression'] != 'neutral' else ('front' if abs(ph['yaw']) <= 20 else 'turned')
            cond[c].append((p, ph))
    for c, rows in cond.items():
        print(f'\n### one photo: {c} ({len(rows)} photos, {len({p["pid"] for p, _ in rows})} people)')
        head()
        row('start head (no edit)', [p['start'] for p, _ in rows])
        row('(a) read-out on this photo', [ph['a'] for _, ph in rows])
        row('(b) studio fitter -> controls', [ph.get('b', {}).get('ctl') for _, ph in rows])
        row('(b) studio fitter, raw shape', [ph.get('b', {}).get('raw') for _, ph in rows])
        row('(c) fitter+corrections -> controls', [ph['c']['ctl'] for _, ph in rows])
        row('(c) fitter+corrections, raw shape', [ph['c']['raw'] for _, ph in rows])
        row('(c) fitter -> face.set_shape', [ph['c'].get('shape') for _, ph in rows])
        sub = [(p, ph) for p, ph in rows if ph.get('ac')]
        if sub:
            print(f'photos the read-out serves ({len(sub)}):')
            row('  (a) read-out alone', [ph['a'] for _, ph in sub])
            row('  (c) fitter -> controls', [ph['c']['ctl'] for _, ph in sub])
            row('  mean of (a) and (c)', [ph['ac'] for _, ph in sub])
        ref = sum(1 for _, ph in rows if ph.get('readout_refused'))
        print(f'read-out refused {ref} of {len(rows)} photos')
    print(f'\n### per person, all photos ({len(people)} people)')
    head()
    row('start head (no edit)', [p['start'] for p in people])
    row('(a) Round A scripted build', [(p.get('script') or {}).get('shape', {}).get('final') if (p.get('script') or {}).get('shape') else None for p in people])
    row('(a) read-out, recipe photo order', [p['a_readout'] for p in people])
    row('(c) fitter, all photos -> controls', [p.get('c_all', {}).get('ctl') for p in people])
    row('(c) fitter, all photos, raw shape', [p.get('c_all', {}).get('raw') for p in people])
    row('mean of read-out and (c) all photos', [p.get('ac_all') for p in people])
    row('(c) all photos -> face.set_shape', [p.get('c_all', {}).get('shape') for p in people])
    row('set_shape + half the read-out gap', [p.get('shape_ac') for p in people])
    both = [p for p in people if (p.get('script') or {}).get('shape') and p.get('c_all')]
    if both:
        w = sum(1 for p in both if p['c_all']['ctl']['g3'] < p['script']['shape']['final']['g3'])
        print(f'fitter (all photos -> controls) nearer than the Round A build (3-D): {w} of {len(both)} people')
        w = sum(1 for p in both if p['c_all']['raw']['g3'] < p['script']['shape']['final']['g3'])
        print(f'fitter raw shape nearer than the Round A build (3-D): {w} of {len(both)} people')
        sh = [p for p in both if p['c_all'].get('shape')]
        w = sum(1 for p in sh if p['c_all']['shape']['g3'] < p['script']['shape']['final']['g3'])
        print(f'face.set_shape nearer than the Round A build (3-D): {w} of {len(sh)} people')


if __name__ == '__main__':
    main()
