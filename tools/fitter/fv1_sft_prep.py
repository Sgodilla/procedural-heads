"""The fitter data runs fv1 and fv2: the training set of a FRESH LoRA on the public base model (no adapter goes to a
training machine; upload_guard.py stays as it is).

  python3 -I -B fv1_sft_prep.py --new X/fv1 --old X/ra1_final --out X/fv1_sft --model LFM3_DIR [--replay -1] [--replay-val 100]
      [--stage DIR]
  python3 -I -B fv1_sft_prep.py --stage-only DIR --system TREE/design/primitives/r2/system_r3a_code.txt --old X/ra1_final --model LFM3_DIR
The second form does the slow half BEFORE the fv1 export exists (the replay rows counted again under the FIT text and
their pictures, ~15-20 min); the first form with --stage DIR then takes them (same text, checked; the pictures are
moved, not copied) and adds the fv1 rows.

train/train.jsonl = every fv1 train row (the kept full builds of the varied-face people: the FIT recipe)
                    + REPLAY short rows of ra1_final/train (-1 = all of them; never ra1's full builds: they take the face
                    from the read-out alone and would teach the model to skip face_fit under the FIT system text)
train/val.jsonl   = fv1 val rows + --replay-val short rows of ra1_final/train/val.jsonl
dev/val.jsonl     = fv1 dev rows (varied-face development people) + every short row of ra1_final/dev (ra1's development
                    people): the held-out set of the fixed sub-sample (train.py --sub-from dev takes full AND short rows)
                    and of the next-cell checks (make_ck_set.py). Never trained on.
Replay rows are picked per family in proportion to ra1's own mix, by sha256 of the row id (seeded; never by results).
Every set takes fv1's system text (the tree's FIT text). A replayed row is the same row with n_tokens counted again
under that text (train.py refuses a row whose count differs); n_loss_tokens must not change (checked).
The mix: a full build trains about 14 times the tokens of a short row (ra1: 1,697 vs 117 trained tokens), so all of
ra1's 14,004 short rows beside about 1,050 new full builds is about 50/50 by trained tokens in ONE pass of ~1,880 steps
(accum 8). train.py --max-steps cuts that pass and keeps every full build (short rows are dropped first).
Pictures: every sha256 a row names is copied beside it. No person is in two sets (checked). Only jsonl, the system
text and pictures are written (upload_guard.py's list)."""
import argparse
import collections
import hashlib
import json
import math
import os
import re
import shutil
import sys

CODE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'code_ra')
sys.path.insert(0, CODE)
import common as CM  # noqa: E402
import chat as C  # noqa: E402

SHA = re.compile(r'"sha256":\s*"([0-9a-f]{64})"')


def rows_of(path):
    return CM.load_jsonl(path) if os.path.isfile(path) else []


def pick(rows, n, salt):
    """n rows of rows (n < 0 or n >= len: all), per family in proportion to its share (largest remainders), by sha256(salt, id)."""
    if n < 0 or n >= len(rows):
        n = len(rows)
    fam = collections.defaultdict(list)
    for r in rows:
        fam[r['family'] + (':' + r['recovery'] if r.get('recovery') else '')].append(r)
    tot = len(rows)
    want = {k: n * len(v) // tot for k, v in fam.items()}
    rest = sorted(fam, key=lambda k: (-(n * len(fam[k]) % tot), k))
    for k in rest[:n - sum(want.values())]:
        want[k] += 1
    h = lambda r: hashlib.sha256(f'{salt}\x00{r["id"]}'.encode()).hexdigest()   # noqa: E731
    out = []
    for k in sorted(fam):
        out += sorted(fam[k], key=h)[:want[k]]
    return out, {k: want[k] for k in sorted(fam)}


def recount(tok, r, system_text):
    tagged = CM.messages(r, system_text)
    msgs, flags = [m for m, _, _ in tagged], [f for _, f, _ in tagged]
    ids, labels, _imgs, _t = CM.encode(tok, msgs, flags, False)
    nl = sum(1 for x in labels if x != CM.IGNORE)
    if nl != r.get('n_loss_tokens'):
        raise SystemExit(f'{r["id"]}: {nl} trained tokens under the new text, the export counted {r.get("n_loss_tokens")}')
    return dict(r, n_tokens=len(ids))


def copy_pics(rows, srcs, dst):
    os.makedirs(dst, exist_ok=True)
    n = 0
    for r in rows:
        for h in set(SHA.findall(json.dumps(r))):
            if os.path.exists(f'{dst}/{h}.jpg'):
                continue
            for s in srcs:
                if os.path.exists(f'{s}/{h}.jpg'):
                    try:                           # a hard link (same disk: instant; tar stores it as a plain file)
                        os.link(f'{s}/{h}.jpg', f'{dst}/{h}.jpg')
                    except OSError:
                        shutil.copyfile(f'{s}/{h}.jpg', f'{dst}/{h}.jpg')
                    n += 1
                    break
            else:
                raise SystemExit(f'{r["id"]}: picture {h[:12]} is in no source folder')
    return n


def write(rows, path):
    with open(path, 'x') as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True) + '\n')


def replay_rows(a, tok, sys_new):
    ot = [r for r in rows_of(f'{a.old}/train/train.jsonl') if r['kind'] != 'full']
    ov = [r for r in rows_of(f'{a.old}/train/val.jsonl') if r['kind'] != 'full']
    od = [r for r in rows_of(f'{a.old}/dev/val.jsonl') if r['kind'] != 'full']
    rt, want_t = pick(ot, a.replay, a.salt)
    rv, _w = pick(ov, a.replay_val, a.salt + ' val')
    return ([recount(tok, r, sys_new) for r in rt], [recount(tok, r, sys_new) for r in rv],
            [recount(tok, r, sys_new) for r in od], want_t)


def stage_replay(a, tok):
    d = a.stage_only
    if os.path.exists(d):
        raise SystemExit(f'{d} exists')
    sys_new = open(a.system).read()
    rt, rv, rd, want_t = replay_rows(a, tok, sys_new)
    os.makedirs(d)
    for n, rows in (('replay_train', rt), ('replay_val', rv), ('replay_dev', rd)):
        write(rows, f'{d}/{n}.jsonl')
    pt = copy_pics(rt + rv, [f'{a.old}/train/images'], f'{d}/train_images')
    pd = copy_pics(rd, [f'{a.old}/dev/images'], f'{d}/dev_images')
    st = {'system_sha256': hashlib.sha256(sys_new.encode()).hexdigest(), 'replay': a.replay, 'replay_val': a.replay_val,
          'salt': a.salt, 'replay_per_family': want_t, 'rows': {'train': len(rt), 'val': len(rv), 'dev': len(rd)},
          'pictures': {'train': pt, 'dev': pd}}
    json.dump(st, open(f'{d}/stage.json', 'x'), indent=1)
    print('STAGED', json.dumps(st))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--new'); p.add_argument('--old', required=True); p.add_argument('--out')
    p.add_argument('--stage', default=''); p.add_argument('--stage-only', default=''); p.add_argument('--system', default='')
    p.add_argument('--model', required=True); p.add_argument('--replay', type=int, default=-1)
    p.add_argument('--replay-val', type=int, default=100); p.add_argument('--salt', default='fv1 replay v1')
    p.add_argument('--accum', type=int, default=8)
    a = p.parse_args()
    from transformers import AutoProcessor
    tok = C.Tok(AutoProcessor.from_pretrained(a.model, trust_remote_code=True).tokenizer)
    if a.stage_only:
        return stage_replay(a, tok)
    sys_new = open(f'{a.new}/train/system_r3a_code.txt').read()
    assert open(f'{a.new}/dev/system_r3a_code.txt').read() == sys_new, 'dev: another system text'
    if os.path.exists(a.out):
        raise SystemExit(f'{a.out} exists')
    nt, nv, nd = rows_of(f'{a.new}/train/train.jsonl'), rows_of(f'{a.new}/train/val.jsonl'), rows_of(f'{a.new}/dev/val.jsonl')
    assert nt and nd, 'fv1 train or dev rows missing'
    if a.stage:
        st = json.load(open(f'{a.stage}/stage.json'))
        assert st['system_sha256'] == hashlib.sha256(sys_new.encode()).hexdigest(), 'the staged replay was counted under another system text'
        assert (st['replay'], st['replay_val'], st['salt']) == (a.replay, a.replay_val, a.salt), 'the staged replay has other settings'
        rt, rv, rd = (rows_of(f'{a.stage}/{n}.jsonl') for n in ('replay_train', 'replay_val', 'replay_dev'))
        want_t = st['replay_per_family']
    else:
        rt, rv, rd, want_t = replay_rows(a, tok, sys_new)
    ids = [r['id'] for r in nt + nv + nd + rt + rv + rd]
    assert len(ids) == len(set(ids)), 'a row id twice'
    people = {'train': {r['person_id'] for r in nt + rt}, 'val': {r['person_id'] for r in nv + rv},
              'dev': {r['person_id'] for r in nd + rd}}
    for x, y in (('train', 'val'), ('train', 'dev'), ('val', 'dev')):
        assert not people[x] & people[y], f'a person in {x} and {y}'
    os.makedirs(f'{a.out}/train'); os.makedirs(f'{a.out}/dev')
    if a.stage:                                    # the staged pictures move into place (same disk); the rest is copied
        for s in ('train', 'dev'):
            os.rename(f'{a.stage}/{s}_images', f'{a.out}/{s}/images')
    write(nt + rt, f'{a.out}/train/train.jsonl'); write(nv + rv, f'{a.out}/train/val.jsonl'); write(nd + rd, f'{a.out}/dev/val.jsonl')
    for s in ('train', 'dev'):
        shutil.copyfile(f'{a.new}/train/system_r3a_code.txt', f'{a.out}/{s}/system_r3a_code.txt')
    pt = copy_pics(nt + nv + rt + rv, [f'{a.new}/train/images', f'{a.old}/train/images'], f'{a.out}/train/images')
    pd = copy_pics(nd + rd, [f'{a.new}/dev/images', f'{a.old}/dev/images'], f'{a.out}/dev/images')
    tok_n = lambda rs: sum(r['n_tokens'] for r in rs)   # noqa: E731
    loss_n = lambda rs: sum(r['n_loss_tokens'] for r in rs)   # noqa: E731
    print(json.dumps({'train': {'new_full': len(nt), 'replay_short': len(rt), 'tokens_new': tok_n(nt), 'tokens_replay': tok_n(rt),
                                'trained_tokens_new': loss_n(nt), 'trained_tokens_replay': loss_n(rt),
                                'new_share_of_trained_tokens': round(loss_n(nt) / max(1, loss_n(nt + rt)), 3),
                                'one_pass_steps': math.ceil(len(nt + rt) / a.accum)},
                      'val': {'new': len(nv), 'replay_short': len(rv)}, 'dev': {'new_full': len(nd), 'ra1_dev_short': len(rd)},
                      'pictures': {'train': pt, 'dev': pd}, 'replay_per_family': want_t}, indent=1))


if __name__ == '__main__':
    main()
