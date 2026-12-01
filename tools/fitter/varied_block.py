"""The varied-face people as an R3a draw folder (the fitter round, GATE C's rehearsal and the data run).
Laptop only; no Blender.

  python -I -B varied_block.py TREE BLOCK N OUT LEDGER VARIED_JSON [SELECT_JSON]

r3a_target.Builder with a sampler whose faces are varied_draw.py's people (r3a_faces.varied_state: the start slot's
state plus the drawn shape; person i of the block's list takes the draw's person i), everything else as any R3a draw:
the person's seed from the ledger draws skin, eyes, hair, place and shots (no draw groups: no grouping of any kind),
the reachability count runs, and the folder is a normal draw folder (manifest, target.json, state.json per person).
The ledger is a laptop copy that declares BLOCK (the person ids and seeds; split_guard's checks run, no claim: the
DevLedger of tools/r3b/laptop/b_driver.py). Prints counts only.
SELECT_JSON (the data run fv1, fv_select.py's file): only its people of the block's first N are drawn (the rest are
left out as a reach-flagged person is), and the i-th selected person takes the varied draw's person i (selection
order), so the shapes stay independent of the photo conditions the selection weighted.
"""
import json
import os
import sys

TREE, BLOCK, N, OUT, LEDGER, VARIED = sys.argv[1:7]
SELECT = sys.argv[7] if len(sys.argv) > 7 else None
sys.path.insert(0, os.path.join(TREE, 'runner'))
import r3a_target as T  # noqa: E402
F = T.F


class DevLedger(T.Ledger):
    """r3a_target.Ledger without the run ID file (no claim check): split_guard's id, seed and check_seed still run."""

    def __init__(self, block, runid_file, ledger_path):          # noqa: D107 - no run ID file is read
        self.SG = T.dep('split_guard')
        self.block, self.path = block, os.path.abspath(ledger_path)
        self._run = '<no run ID: fitter rehearsal ledger>'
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


class VariedSampler:
    """The block's faces from the varied draw: person k - lo of the draw's kept people (draw order). Everything else is
    the pinned pool sampler's (its inputs, guard, pool document: the reachability count's start)."""

    def __init__(self, base, people, lo, index=None):
        self.base, self.people, self.lo, self.index = base, people, lo, index
        self._start = F.start_state(base)
        F.admit_start_slot(self._start, base.inputs)

    def __getattr__(self, name):
        return getattr(self.base, name)

    def draw(self, pid, seed, k):
        p = self.people[k - self.lo if self.index is None else self.index[pid]]
        st = F.varied_state(self._start, pid, p['weights'], {'draw_version': p['draw_version'],
                                                              'seed': list(p['seed']), 'kind': p['kind']})
        return st, {'attempts': {'varied': int(p['tries'])}, 'refused': {}, 'guard': None}


def main():
    T.Ledger = DevLedger
    people = json.load(open(VARIED))['people']
    inputs = F.Inputs()
    base = F.PoolSampler(inputs, F.SharedMeshGuard(inputs), pool_doc=F.pool_doc_of('all28'))
    led = DevLedger(BLOCK, None, LEDGER)
    index = None
    if SELECT:
        sel = json.load(open(SELECT))
        if sel.get('block') != BLOCK:
            raise SystemExit(f'the selection is of block {sel.get("block")}, not {BLOCK}')
        index = {pid: i for i, pid in enumerate(sel['people'])}
        if len(index) > len(people):
            raise SystemExit(f'{len(index)} selected people but only {len(people)} varied shapes')
    b = T.Builder(BLOCK, None, LEDGER, OUT, sampler=VariedSampler(base, people, led.lo, index))
    # as b_driver's drawblock: a person the reachability count flags (an E2 edit the guard refuses from the
    # start head: the old solver's limit, not the shape tool's) is left out; the stopped draw's files move to
    # OUT.stoppedN/, the person's folder to OUT.flagged/, and the draw runs again (the others are read back)
    people_of, draw_of, got, flag = b.people, b.draw, {}, set()

    def people2(first=None):
        for pid in people_of(first):
            if pid in flag or (index is not None and pid not in index):
                continue
            d = os.path.join(OUT, pid)
            if os.path.isfile(os.path.join(d, 'state.json')) and os.path.isfile(os.path.join(d, 'target.json')):
                got[pid] = (json.load(open(os.path.join(d, 'target.json'))), json.load(open(os.path.join(d, 'state.json'))))
            else:
                got[pid] = draw_of(pid)
            yield pid
    b.people, b.draw = people2, (lambda pid: got.pop(pid))
    out = OUT.rstrip('/')
    for rnd in range(1, 6):
        try:
            mfst, recs = b.draw_block(first=int(N))
            break
        except T.BlockStopped:
            fl = json.load(open(os.path.join(out, 'STOPPED.json')))['flagged_people']
            print('reach flags, left out:', len(fl), 'round', rnd, flush=True)
            os.makedirs(f'{out}.stopped{rnd}')
            os.makedirs(f'{out}.flagged', exist_ok=True)
            for n in ('manifest.json', 'reach.json', 'reach_people.json', 'STOPPED.json'):
                if os.path.exists(os.path.join(out, n)):
                    os.rename(os.path.join(out, n), os.path.join(f'{out}.stopped{rnd}', n))
            for pid in fl:
                os.rename(os.path.join(out, pid), os.path.join(f'{out}.flagged', pid))
            flag.update(fl)
    else:
        raise SystemExit('the draw stopped five times')
    print(json.dumps({'people': len(mfst['people']), 'summary': mfst['summary'],
                      'reach': {k: v for k, v in (mfst['reach'] or {}).items() if k not in ('edges', 'flagged_people')}}))


if __name__ == '__main__':
    main()
