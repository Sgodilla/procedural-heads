"""Counts of an expression read block's adult read: which expressions, at which strengths, cost passes.

    python -I -B runner/r3a_expr_read.py PEOPLE_TABLE.jsonl BLOCK_FOLDER [BLOCK_FOLDER ...]

PEOPLE_TABLE.jsonl: the adult read's people table of the block (one person a line: person_id, verdict, shots
[{shot: the ref name, verdict, reasons}]), as the ruling gate writes it. BLOCK_FOLDER: the block's draw folder
(runner/r3a_expr_block.py), which says what each ref shows. Every person of these blocks passed the read with a
neutral face, so a picture that does not pass here was failed by its expression or by read noise; the block's own
'neutral' pictures (each person's main photo again) give the noise floor.

Prints counts only, never a person's numbers or id: per expression and per strength the pictures read and the
pictures by verdict with their reasons, and the people with at least one picture that did not pass.
"""
import collections
import json
import os
import sys


def what(blocks):
    """{(person_id, ref): (expression, intensity)} of the block folders."""
    out = {}
    for b in blocks:
        with open(os.path.join(b, 'manifest.json')) as f:
            mfst = json.load(f)
        if 'expr_block' not in mfst:
            raise SystemExit(f'{b}: not an expression read block')
        for r in mfst['people']:
            with open(os.path.join(b, r['dir'], 'target.json')) as f:
                rec = json.load(f)
            for s in rec['shots']:
                call, kw = s['expr']['calls'][0] if s.get('expr') else ('expr.set', {'name': 'neutral', 'intensity': 0.0})
                if 'name' in kw:                  # a named expression at its strength; a dial picture by its label
                    out[(r['person_id'], s['ref'])] = (kw['name'], float(kw['intensity']))
                else:
                    out[(r['person_id'], s['ref'])] = (s['expression'], 'dial')
    return out


def counts(table, blocks):
    key = what(blocks)
    by_name, by_k = collections.defaultdict(collections.Counter), collections.defaultdict(collections.Counter)
    reasons, people = collections.defaultdict(collections.Counter), collections.Counter()
    seen = 0
    with open(table) as f:
        for line in f:
            if not line.strip():
                continue
            p = json.loads(line)
            bad = 0
            for s in p.get('shots') or []:
                k = key.get((p['person_id'], s['shot']))
                if k is None:
                    continue
                seen += 1
                by_name[k[0]][s['verdict']] += 1
                by_k[k[1]][s['verdict']] += 1
                if s['verdict'] != 'PASS':
                    bad += 1
                    for r in s.get('reasons') or []:
                        reasons[k[0]][str(r)[:60]] += 1
            if any((p['person_id'], s['shot']) in key for s in p.get('shots') or []):
                people['with a picture that did not pass' if bad else 'every picture passed'] += 1
    return {'pictures_in_blocks': len(key), 'pictures_read': seen, 'people': dict(people),
            'by_expression': {n: dict(c) for n, c in sorted(by_name.items())},
            'by_strength': {str(k): dict(c) for k, c in sorted(by_k.items(), key=lambda kv: str(kv[0]))},
            'reasons_by_expression': {n: dict(c) for n, c in sorted(reasons.items())}}


if __name__ == '__main__':
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    print(json.dumps(counts(sys.argv[1], sys.argv[2:]), indent=1, sort_keys=True))
