"""train1: greedy next-cell generation on held-out records. For every scripted (role 'assistant') turn the model gets
the scripted conversation up to that turn (gold history, tool replies, images) and writes the next cell.
  python evalgen.py --data DATA --model MODEL --out FILE.jsonl [--adapter DIR] [--split val]"""
import argparse, json, os, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as CM, chat as C


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True); p.add_argument('--model', required=True); p.add_argument('--out', required=True)
    p.add_argument('--adapter', default=''); p.add_argument('--split', default='val'); p.add_argument('--limit', type=int, default=0)
    p.add_argument('--shard', default='')          # 'i/n': every n-th record starting at i (parallel processes on one GPU)
    p.add_argument('--turns', default='')          # JSON {record id: [turn, ...]}: only these records and turns (the tests of a checkpoint)
    a = p.parse_args()
    from transformers import AutoProcessor, AutoModelForImageTextToText
    proc = AutoProcessor.from_pretrained(a.model, trust_remote_code=True)
    tok = C.Tok(proc.tokenizer)
    dev = torch.device('cuda')
    model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16, trust_remote_code=True).to(dev)
    if a.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, a.adapter)
    model.eval()
    system_text = open(os.path.join(a.data, 'system_r3a_code.txt')).read()
    rows = CM.load_jsonl(os.path.join(a.data, a.split + '.jsonl'))
    if a.limit:
        rows = [r for r in rows if r['kind'] == 'full'][:1] + [r for r in rows if r['kind'] != 'full'][:a.limit]
    only = json.load(open(a.turns)) if a.turns else None
    if only is not None:
        rows = [r for r in rows if r['id'] in only]
        assert len(rows) == len(only), 'the turns file names records that are not in this set'
    if a.shard:
        si, sn = [int(x) for x in a.shard.split('/')]
        rows = rows[si::sn]
    done = set()
    if os.path.exists(a.out):
        done = {(d['id'], d['turn']) for d in CM.load_jsonl(a.out)}
    out = open(a.out, 'a')
    t0 = time.time()
    for r in rows:
        tagged = CM.messages(r, system_text)
        steps = [ti for m, _, ti in tagged if m['role'] == 'assistant']          # every solver turn, scored or not
        noloss = {ti for m, f, ti in tagged if m['role'] == 'assistant' and not f}
        for k, (m, loss, ti) in enumerate(tagged):
            if not loss or (r['id'], ti) in done or (only is not None and ti not in only[r['id']]):
                continue
            ctx = [x for x, _, _ in tagged[:k]]
            kw, ids, _ = CM.model_inputs(proc, tok, a.data, ctx, [False] * len(ctx), True)
            kw = {kk: v.to(dev) for kk, v in kw.items()}
            if 'pixel_values' in kw:
                kw['pixel_values'] = kw['pixel_values'].to(torch.bfloat16)
            kw['attention_mask'] = torch.ones_like(kw['input_ids'])
            gold = m['content']
            n_gold = len(tok.encode(gold)[0]) + 1
            cap = min(4096, int(n_gold * 1.3) + 96)
            ts = time.time()
            with torch.no_grad():
                g = model.generate(**kw, max_new_tokens=cap, do_sample=False, eos_token_id=tok.eos_id, pad_token_id=tok.eos_id)
            new = g[0, len(ids):].tolist()
            text = tok.decode(new)
            last_user = [x for x, _, _ in tagged[:k] if x['role'] == 'user'][-1]['content']
            utext = last_user if isinstance(last_user, str) else ' '.join(x.get('text', '') for x in last_user if x.get('type') == 'text')
            prev_tool = next((x['content'] for x in reversed(ctx) if x['role'] == 'tool'), '')
            prev_tool = prev_tool if isinstance(prev_tool, str) else ' '.join(y.get('text', '') for y in prev_tool if y.get('type') == 'text')
            si_ = steps.index(ti)
            row = {'step': si_, 'n_steps': len(steps), 'after_no_loss': si_ > 0 and steps[si_ - 1] in noloss,
                   'slip': r.get('slip'), 'prev_tool_text': prev_tool[-6000:], 'n_images': len(CM.images_of(ctx)),
                   'id': r['id'], 'turn': ti, 'kind': r['kind'], 'family': r['family'], 'recovery': r['recovery'],
                   'person_id': r['person_id'], 'instruction': utext, 'gold': gold, 'pred': text, 'n_gold': n_gold,
                   'n_new': len(new), 'hit_cap': len(new) >= cap and tok.eos_id not in new, 'context_tokens': len(ids),
                   'seconds': round(time.time() - ts, 2)}
            out.write(json.dumps(row) + '\n'); out.flush()
            print(time.strftime('%H:%M:%S'), r['id'], ti, f'ctx {len(ids)} gold {n_gold} new {len(new)} {row["seconds"]} s',
                  'SAME' if text.split('<|im_end|>')[0] == gold else 'diff', flush=True)
    print('DONE evalgen', a.adapter or 'base', round(time.time() - t0), 's', flush=True)


if __name__ == '__main__':
    main()
