"""train1 Round A: dry load of an export through the trainer's own loader, tokenizer and picture processor (laptop
CPU, no model weights). Every row of every file named is built exactly as train.py builds it, and checked harder:
  - nothing is dropped and nothing is cut: a row over --max-len is listed (train.py stops on such a row);
  - our token count and loss-token count against the export's own n_tokens / n_loss_tokens;
  - every picture: the file is there, its true pixel size is the recorded size, and the processor's own expansion of
    the whole row (text + all pictures) gives the same ids as ours (train.py checks only the first rows this way);
  - every trained turn's length against the generation caps of evalgen.py (4,096) and serve.py (2,048 by default).
  python dryload.py --model MODEL_DIR --max-len 16000 DIR/val.jsonl [DIR/train.jsonl ...]   -> prints; exit 1 on a problem"""
import argparse, collections, json, os, statistics, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as CM, chat as C


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True); p.add_argument('--max-len', type=int, default=16000)
    p.add_argument('--full-check', type=int, default=10**9)      # how many rows get the processor's own expansion (all by default)
    p.add_argument('--json', default='')
    p.add_argument('files', nargs='+')
    a = p.parse_args()
    from transformers import AutoProcessor
    from PIL import Image
    proc = AutoProcessor.from_pretrained(a.model, trust_remote_code=True)
    tok = C.Tok(proc.tokenizer)
    problems, rep, people = [], {}, {}
    for path in a.files:
        data = os.path.dirname(os.path.abspath(path))
        system_text = open(os.path.join(data, 'system_r3a_code.txt')).read()
        rows = CM.load_jsonl(path)
        people[path] = {r['person_id'] for r in rows}
        t0 = time.time()
        by = collections.defaultdict(lambda: {'n': [], 'loss': [], 'pics': [], 'pic_tok': [], 'turn_max': []})
        sizes, seen_pic, over, diff_n, diff_l, bad_pic, n_checked, fam = collections.Counter(), {}, [], [], [], [], 0, collections.Counter()
        ids_seen = set()
        for i, r in enumerate(rows):
            assert r['id'] not in ids_seen, ('duplicate id', r['id']); ids_seen.add(r['id'])
            try:
                tagged = CM.messages(r, system_text)
                msgs, flags = [m for m, _, _ in tagged], [f for _, f, _ in tagged]
                ids, labels, imgs, _text = CM.encode(tok, msgs, flags, False)
            except Exception as e:                  # noqa: BLE001   a row the loader refuses: train.py would stop here
                problems.append((path, r['id'], 'the loader refuses this row', f'{type(e).__name__}: {e}'[:200])); continue
            n, nl = len(ids), sum(1 for x in labels if x != CM.IGNORE)
            pos = [q for q, x in enumerate(labels) if x != CM.IGNORE]
            if not pos or pos[0] == 0:
                problems.append((path, r['id'], 'no trained token'))
            if n > a.max_len:
                over.append((r['id'], n))
            if n != r.get('n_tokens'):
                diff_n.append((r['id'], n, r.get('n_tokens')))
            if nl != r.get('n_loss_tokens'):
                diff_l.append((r['id'], nl, r.get('n_loss_tokens')))
            ptok = 0
            for x in imgs:
                w, h = x['size']; sizes[(w, h)] += 1; ptok += C.image_tokens(w, h)
                if x['sha256'] not in seen_pic:
                    fp = os.path.join(data, 'images', x['sha256'] + '.jpg')
                    try:
                        with Image.open(fp) as im:
                            seen_pic[x['sha256']] = im.size
                    except OSError as e:
                        seen_pic[x['sha256']] = None
                        bad_pic.append((r['id'], x['sha256'][:12], 'missing or unreadable'))
                if seen_pic[x['sha256']] is not None and tuple(seen_pic[x['sha256']]) != (w, h):
                    bad_pic.append((r['id'], x['sha256'][:12], f'file is {seen_pic[x["sha256"]]}, record says {(w, h)}'))
            if i < a.full_check and not any(seen_pic.get(x['sha256']) is None for x in imgs):
                try:
                    CM.model_inputs(proc, tok, data, msgs, flags, False, check=True)      # asserts the processor's ids equal ours
                    n_checked += 1
                except AssertionError as e:
                    problems.append((path, r['id'], 'processor expansion differs', str(e)[:120]))
            # the longest single trained turn (what generation must be able to write in one go)
            tmax = max((len(tok.encode(m['content'])[0]) + 1 for m, f in zip(msgs, flags) if m['role'] == 'assistant' and f), default=0)
            kind = 'full' if r['kind'] == 'full' else 'short'
            b = by[kind]; b['n'].append(n); b['loss'].append(nl); b['pics'].append(len(imgs)); b['pic_tok'].append(ptok); b['turn_max'].append(tmax)
            fam[r['family'] + (':' + r['recovery'] if r.get('recovery') else '')] += 1
        print(f'== {path}: {len(rows)} rows read, {sum(len(b["n"]) for b in by.values())} built, dropped by the loader 0 (it has no drop path), '
              f'cut 0 (it has no cut path); {time.time() - t0:.0f} s')
        out = {}
        for kind, b in sorted(by.items()):
            s = sorted(b['n'])
            out[kind] = {'rows': len(s), 'tokens_sum': sum(s), 'tokens_median': s[len(s) // 2], 'tokens_p95': s[int(0.95 * (len(s) - 1))], 'tokens_max': s[-1],
                         'loss_tokens_sum': sum(b['loss']), 'pictures_max': max(b['pics']), 'pictures_median': statistics.median(b['pics']),
                         'picture_tokens_max': max(b['pic_tok']), 'longest_trained_turn': max(b['turn_max'])}
            print(f'   {kind:5s}: rows {len(s)}, tokens sum {sum(s)} median {s[len(s) // 2]} p95 {out[kind]["tokens_p95"]} longest {s[-1]}; trained tokens {sum(b["loss"])}; '
                  f'pictures per row median {statistics.median(b["pics"])} most {max(b["pics"])} (most picture tokens in one row {max(b["pic_tok"])}); '
                  f'longest trained turn {max(b["turn_max"])} tokens')
        print(f'   picture sizes: {dict(sizes)}; distinct pictures {len(seen_pic)}; rows checked against the processor\'s own expansion: {n_checked} of {len(rows)}')
        print(f'   families: {dict(sorted(fam.items()))}')
        print(f'   over {a.max_len} tokens: {len(over)} {over[:8]}')
        print(f'   token count differs from the export\'s n_tokens: {len(diff_n)} {diff_n[:5]}; trained-token count differs: {len(diff_l)} {diff_l[:5]}')
        print(f'   picture problems: {len(bad_pic)} {bad_pic[:5]}')
        tm = max((o['longest_trained_turn'] for o in out.values()), default=0)
        print(f'   longest trained turn {tm} tokens: evalgen cap 4096 {"ok" if tm < 4096 else "TOO SMALL"}, serve default cap 2048 {"ok" if tm < 2048 else "TOO SMALL"}')
        for name, lst in (('over the length limit', over), ('token count differs', diff_n), ('trained-token count differs', diff_l), ('picture problem', bad_pic)):
            if lst:
                problems.append((path, name, len(lst)))
        rep[path] = dict(out, rows=len(rows), over=over, sizes={f'{w}x{h}': k for (w, h), k in sizes.items()}, pictures=len(seen_pic), families=dict(fam))
    for path in a.files:                           # no person of a training file may be in any other file
        if os.path.basename(path) == 'train.jsonl':
            for other in a.files:
                if other != path:
                    both = people[path] & people[other]
                    print(f'people of {path} also in {other}: {len(both)} {sorted(both)[:5]}')
                    if both:
                        problems.append((other, 'people shared with the training file', len(both)))
    if a.json:
        json.dump(rep, open(a.json, 'w'), indent=1)
    print('PROBLEMS:', problems or 'none')
    sys.exit(1 if problems else 0)


if __name__ == '__main__':
    main()
