"""GATE A table (the fitter round): gate_tool.py's people (the tools end to end) against gate.py's (c)
all-photos fit and Round A's scripted build (gate_a.jsonl). A person whose fit the guards refused keeps the start head
(what an episode would build). Local only: mm against true heads.

    python3 gate_tool_table.py GATE_A.jsonl GATE_TOOL.jsonl [GATE_TOOL.jsonl ...]
"""
import json
import statistics as st
import sys

gate = {json.loads(ln)['pid']: json.loads(ln) for ln in open(sys.argv[1])}
rows = list({r['pid']: r for r in (json.loads(ln) for f in sys.argv[2:] for ln in open(f))}.values())   # last wins
dropped = [r['pid'] for r in rows if r.get('dropped')]
ok = [r for r in rows if r.get('set_shape') == 'ok']
bad = [r for r in rows if r.get('set_shape') != 'ok']
print('people', len(rows), 'set_shape ok', len(ok), 'refused or no fit', len(bad), '| a turned photo left out and '
      'fitted again:', len(dropped))
for r in bad:
    print('  ', r['pid'], (r.get('set_shape') or r.get('error') or '')[:160])


def final(r):
    if r.get('set_shape') == 'ok':
        return r['g3_tool']
    return gate[r['pid']]['start']['g3']


tool = [final(r) for r in rows]
ra = [((((gate[r['pid']]['script'] or {}).get('shape') or {}).get('final')) or {}).get('g3') for r in rows]
print('median g3 mm: start %.3f | Round A %.3f | gate (c) all photos %.3f | tool end to end %.3f' % (
    st.median(gate[r['pid']]['start']['g3'] for r in rows), st.median(x for x in ra if x is not None),
    st.median(r['g3_gate_c_all'] for r in ok), st.median(tool)))
same = [r for r in ok if not r.get('dropped')]
print('  (the comparison with gate (c) below: the %d people fitted on the same photos)' % len(same))
d = [abs(r['g3_tool'] - r['g3_gate_c_all']) for r in same]
print('tool vs gate (c): max |g3 diff| %.5f mm, max head vertex diff %.5f mm, max weight diff %.5f' % (
    max(d), max(r['max_mm_vs_gate_head'] for r in same), max(r['max_w_vs_gate'] for r in same)))
pair = [(t, a) for t, a in zip(tool, ra) if a is not None]
print('paired vs Round A: median diff %+.3f mm, nearer %d of %d' % (
    st.median(t - a for t, a in pair), sum(t < a for t, a in pair), len(pair)))
print('reward shape term: median %.3f' % st.median(r['reward_shape'] for r in ok if r['reward_shape'] is not None))
regs = {}
for r in ok:
    for k, v in r['regions_tool'].items():
        regs.setdefault(k, []).append(v)
print('regions (median mm):', ', '.join(f'{k} {st.median(v):.2f}' for k, v in sorted(regs.items())))
print('seconds per person: median %.1f' % st.median(r['seconds'] for r in rows))
