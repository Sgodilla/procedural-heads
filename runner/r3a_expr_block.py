"""An expression read block for the adult question: a draw folder made from a finished draw, whose
people are that draw's adult-read passers and whose photos are expression pictures.

    python -I -B runner/r3a_expr_block.py --draw SRC_DRAW --pass-list PASS.txt --n 30 --out NEW_DRAW

An expression can make a face read younger, and the adult read is made per picture (one failing picture fails the
person). Before any expression picture enters a kept set, this block is rendered and read like any block: the output is
a draw folder (manifest.json, <person>/target.json, <person>/state.json) that runner/r3a_render.py renders with its
usual arguments (an mh: template; the expression basis at <mh_lib>/expr/expr_basis_v1 or $CHARGEN_EXPR_BASIS).

Per person: the neutral main photo once more (ref1: the read's noise floor), then every expression of the draw
(r3a_expr.EXPR_SHARES, twelve names), one picture each, on the person's own main-photo camera, light and character
rows; the strength of each picture is drawn from the draw's own grid
(EXPR_STRENGTHS) from the record's seed, id and the expression's index, so the block reads the strengths the draw
would make. People: the first --n ids of the pass list that are in the source draw, in the draw's order. Nothing here
reads a label: ids, seeds and the stored records only. The source draw is not changed.

    python -I -B runner/r3a_expr_block.py --dials --draw SRC_DRAW --pass-list PASS.txt --n 20 --out NEW_DRAW

--dials (the second read block): per person the neutral main photo once more, then the dials a short task may show
(r3a_expr.DIAL_BLOCK: the eyes closed, half closed and a quarter closed, the jaw open by 12 and 25 mm, the eyes turned
20 degrees left, right, up and down), one picture each on the main photo's camera. Read like the first block.

    python -I -B runner/r3a_expr_block.py --photos --draw SRC_DRAW [--pass-list PASS.txt] [--n N] --out NEW_DRAW

--photos (the photo draw of a set with expressions): the same people, each record with the person's drawn expression
(r3a_expr.with_expression: one name and strength from the seed and id) on every photo but the main one, which stays
neutral. The new folder is a draw folder like any other (the fitted face file face_fit.json is copied): its photos
are rendered, read and released as usual, and the task list (families_r3a, with r2/expr_switch.ON) reads each
person's expression from the record's shots and writes the build's expression stage. Without --pass-list: every
person of the source draw.
"""
import argparse
import hashlib
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r3a_expr as X  # noqa: E402
T = X.T

VERSION = 'r3a_expr_block_v1'
CTR0 = 60                                    # counters 60..71: the strength of expression i (r3a_target.unit)


def block_of(rec):
    return [('neutral', 0.0)] + [(n, X.expr_strength(n, T.unit(int(rec['seed']), rec['person_id'], CTR0 + i)))
                                 for i, (n, _) in enumerate(X.EXPR_SHARES)]


def hair_style(rec):
    """The person's drawn hair style (r3a_target.r3b_rows: from the seed, id and tone; None without hair). It follows
    $CHARGEN_HAIR_LANE as the refs run does: build a block under the lane its photos will be rendered with."""
    return next((r['args'].get('style') for r in T.r3b_rows(rec) if r['name'] == 'hair.grow_style'), None)


def dial_block():
    return [('neutral', 0.0)] + [(label, calls) for label, calls in X.DIAL_BLOCK]


def build(draw, pass_list, n, out, styles=None, skip=(), photos=False, dials=False):
    draw, out = os.path.abspath(draw), os.path.abspath(out)
    mfst = T.check_draw_dir(draw, 'expression block')
    if pass_list is None:
        passed = {r['person_id'] for r in mfst['people']}
    else:
        with open(pass_list) as f:
            passed = {x.strip() for x in f if x.strip()}
    rows = [r for r in mfst['people'] if r['person_id'] in passed and r['person_id'] not in set(skip)]
    if styles:                                   # --styles: only people whose drawn hair style is one of these
        rows = [r for r in rows if hair_style(T.block_record(draw, r['person_id'])[0]) in set(styles)]
    rows = rows[:n] if n else rows
    if not rows:
        raise SystemExit('no person of the pass list is in this draw (after --styles and --skip-block)')
    if os.path.lexists(out):
        raise SystemExit(f'{out} exists: a block folder is written once')
    os.makedirs(out)
    pictures = 0
    for r in rows:
        rec, _ = T.block_record(draw, r['person_id'])
        T.check_block_dir(draw, r['person_id'], rec)
        new = X.with_expression(rec) if photos else \
            X.with_expression(rec, block=dial_block() if dials else block_of(rec))
        d = os.path.join(out, r['dir'])
        os.makedirs(d)
        shutil.copyfile(os.path.join(draw, r['dir'], 'state.json'), os.path.join(d, 'state.json'))
        with open(os.path.join(d, 'target.json'), 'w') as f:
            json.dump(new, f, sort_keys=True, indent=1)
        pictures += len(new['shots'])
    with open(os.path.join(draw, 'manifest.json'), 'rb') as f:
        src_sha = hashlib.sha256(f.read()).hexdigest()
    pass_sha = None
    if pass_list is not None:
        with open(pass_list, 'rb') as f:
            pass_sha = hashlib.sha256(f.read()).hexdigest()
    new_mfst = dict(mfst, people=rows)
    if photos:
        fit = os.path.join(draw, 'face_fit.json')
        if os.path.isfile(fit):
            shutil.copyfile(fit, os.path.join(out, 'face_fit.json'))
        new_mfst['expr_draw'] = {'version': VERSION, 'draw_version': X.EXPR_DRAW_VERSION, 'source_manifest_sha256': src_sha,
                                'pass_list_sha256': pass_sha, 'n_people': len(rows), 'n_pictures': pictures,
                                'note': 'the drawn expression on every photo but the main one; the pictures need '
                                        'their own adult read before any is kept'}
        with open(os.path.join(out, 'manifest.json'), 'w') as f:
            json.dump(new_mfst, f, sort_keys=True, indent=1)
        return new_mfst['expr_draw']
    new_mfst['expr_block'] = {'version': VERSION, 'draw_version': X.EXPR_DRAW_VERSION, 'source_manifest_sha256': src_sha,
                             'pass_list_sha256': pass_sha, 'n_people': len(rows), 'n_pictures': pictures,
                             'expressions': [n for n, _ in dial_block()] if dials else
                             ['neutral'] + [n for n, _ in X.EXPR_SHARES],
                             'strengths': None if dials else list(X.EXPR_STRENGTHS), 'dials': bool(dials),
                             'camera': 'the main photo\'s (s1)', 'styles': sorted(styles) if styles else None,
                             'note': 'expression pictures for the adult read; no picture of this block is kept or '
                                     'handed out'}
    with open(os.path.join(out, 'manifest.json'), 'w') as f:
        json.dump(new_mfst, f, sort_keys=True, indent=1)
    return new_mfst['expr_block']


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--draw', required=True)
    ap.add_argument('--pass-list', default=None)
    ap.add_argument('--n', type=int, default=None)
    ap.add_argument('--photos', action='store_true', help='the photo draw with the drawn expression, not a read block')
    ap.add_argument('--dials', action='store_true', help='the read block of the dials (lids, jaw, eye direction)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--styles', default='', help='only people whose drawn hair style is one of these (comma list)')
    ap.add_argument('--skip-block', action='append', default=[], metavar='BLOCK_FOLDER',
                    help='leave out the people of this block folder (may be given more than once)')
    a = ap.parse_args()
    skip = []
    for b in a.skip_block:
        with open(os.path.join(b, 'manifest.json')) as f:
            skip += [r['person_id'] for r in json.load(f)['people']]
    if not a.photos and a.pass_list is None:
        ap.error('a read block needs --pass-list')
    if a.photos and a.dials:
        ap.error('--photos or --dials, not both')
    print(json.dumps(build(a.draw, a.pass_list, a.n if a.photos else a.n or 30, a.out,
                           [x for x in a.styles.split(',') if x], skip, photos=a.photos, dials=a.dials),
                     sort_keys=True))
