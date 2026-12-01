"""The varied-face data run fv1: which candidate people are drawn. Laptop only; no Blender; no labels.

  python -I -B fv_select.py TREE BLOCK N_CAND N_SELECT LEDGER OUT.json [SEED]

Every candidate person's photo conditions are read from the person's own seed and id, with the R3a draw's own
functions (nothing is drawn twice, nothing new is drawn): the main photo's pose (r3a_round_a.with_round_a_poses on the
person's shots), the main photo's turn (shot 1's yaw), the exposure offset (env_spec's camera.ev_offset) and the hair
colour (r3a_target.r3b_rows: prim/hair.draw at the person's skin texture's wrinkle level). The faces are not read: the
shape comes later from the varied draw, by selection order (varied_block.py's SELECT).

N_SELECT people are then drawn WITHOUT replacement, each at a weight that moves the share of four conditions from the
candidates' own share b to the TARGET share t (weight = product over the conditions of t/b where the person has it,
(1-t)/(1-b) where not; Efraimidis-Spirakis keys log(u)/w, u from sha256(SEED, person)). The conditions are the ones
the old model failed on (the 2012 portrait: a smile with teeth, light exposure, grey hair; the unseen photo: turned):
  smile    the main photo posed with smile, smile_teeth or laugh
  turned   |yaw| of the main photo over 18 degrees
  bright   an exposure offset above 0 EV
  grey     a hair style (not none) with grey_share >= 0.3
Everything else keeps the draw's own mix. No person label of any kind (age or other) is read or written. Prints counts.
"""
import hashlib
import json
import math
import os
import sys

TREE, BLOCK, NC, NS, LEDGER, OUT = sys.argv[1:7]
SEED = int(sys.argv[7]) if len(sys.argv) > 7 else 20261130
sys.path.insert(0, os.path.join(TREE, 'runner'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r3a_target as T  # noqa: E402
import r3a_round_a as RA  # noqa: E402

VERSION = 'fv_select_v1'
TARGET = {'smile': 0.35, 'turned': 0.50, 'bright': 0.35, 'grey': 0.30}
SMILES = ('smile', 'smile_teeth', 'laugh')
GREY_MIN, TURN_MIN = 0.3, 18.0


class DevLedger(T.Ledger):
    """r3a_target.Ledger without the run ID file (as varied_block.py's): split_guard's id, seed and check_seed run."""

    def __init__(self, block, ledger_path):          # noqa: D107 - no run ID file is read
        self.SG = T.dep('split_guard')
        self.block, self.path = block, os.path.abspath(ledger_path)
        self._run = '<no run ID: fitter data-run ledger>'
        b = self.SG._named(self.SG._load(self.path), block)
        self.kind, self.entry, self.ok = b['kind'], b, None
        self.lo = b['lo']

    def people(self, first=None):
        listed = list(self.SG.admitted(self.block, ledger_path=self.path))
        return listed if first is None else listed[:first]

    def check(self, pid):
        split, k = self.SG.parse_id(pid)
        seed = self.SG.seed_of(split, k)
        self.SG.check_seed(pid, seed)
        return seed, k


def conditions(pid, seed):
    skin = T.skin_spec(seed, pid)
    tone = next(kw['tone'] for n, kw in skin['calls'] if n == 'skin.set_tone')
    env = T.env_spec(seed, pid, tone=tone)
    shots = T.shot_specs(seed, pid)
    rec = {'person_id': pid, 'seed': seed, 'skin': skin, 'env': env, 'shots': shots}
    posed = RA.with_round_a_poses(rec)
    main = posed['shots'][0]
    name = None
    for n, kw in ((c[0], c[1]) for c in (main.get('expr') or {}).get('calls') or ()):
        if n == 'expr.set':
            name = kw.get('name')
    ev = sum(float(c['args']['ev']) for c in env['record']['calls'] if c.get('tool') == 'camera.ev_offset')
    hair = {r['name']: r['args'] for r in T.r3b_rows(rec)}
    grey = 'hair.grow_style' in hair and float((hair.get('hair.set_colour') or {}).get('grey_share', 0.0)) >= GREY_MIN
    return {'smile': name in SMILES, 'turned': abs(float(main['slots']['camera.set_view']['yaw_deg'])) > TURN_MIN,
            'bright': ev > 0.0, 'grey': bool(grey)}


def main():
    led = DevLedger(BLOCK, LEDGER)
    cands = led.people(int(NC))
    feats = {}
    for i, pid in enumerate(cands):
        seed, _k = led.check(pid)
        feats[pid] = conditions(pid, seed)
        if i % 500 == 0:
            print('read', i, flush=True)
    base = {c: sum(f[c] for f in feats.values()) / len(feats) for c in TARGET}
    for c, b in base.items():
        if not 0.0 < b < 1.0:
            raise SystemExit(f'condition {c}: candidate share {b} (no weight can move it)')

    def weight(f):
        return math.prod(TARGET[c] / base[c] if f[c] else (1 - TARGET[c]) / (1 - base[c]) for c in TARGET)

    def key(pid):
        h = hashlib.sha256(f'{VERSION}\x00{SEED}\x00{pid}'.encode()).digest()
        u = (int.from_bytes(h[:8], 'little') + 0.5) / 2.0 ** 64
        return math.log(u) / weight(feats[pid])
    chosen = sorted(cands, key=key, reverse=True)[:int(NS)]
    order = [p for p in cands if p in set(chosen)]          # the block's own order
    got = {c: sum(feats[p][c] for p in order) / len(order) for c in TARGET}
    doc = {'version': VERSION, 'block': BLOCK, 'seed': SEED, 'candidates': len(cands), 'selected': len(order),
           'target': TARGET, 'candidate_share': {c: round(v, 4) for c, v in base.items()},
           'selected_share': {c: round(v, 4) for c, v in got.items()},
           'rules': {'smile': list(SMILES), 'turn_min_deg': TURN_MIN, 'grey_min': GREY_MIN, 'bright': 'ev > 0'},
           'people': order}
    with open(OUT, 'x') as f:
        json.dump(doc, f, indent=1)
    print(json.dumps({k: v for k, v in doc.items() if k != 'people'}))


if __name__ == '__main__':
    main()
