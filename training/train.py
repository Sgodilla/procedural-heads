"""train1: LoRA SFT of LFM3-VL-2B on the kept records (plain PyTorch loop; the recipe of e7/train_e7.py and
r1_codeact/sft_train.py without their gates). Loss: token mean over assistant tool-call markup + <|im_end|>.
  python train.py --data DATA --model MODEL --out OUT [--epochs 6 --lr 1e-4 --accum 4 --evals-per-epoch 2]
Round A: held-out sets beside the train folder's own val (--eval-set dev=DIR), the live page's files
(telemetry.py: run.json, metrics.jsonl, eval_box.jsonl, events.jsonl under OUT/live), numbered checkpoints for the
checks that run beside training (--ckpt-at), a LIVE_WINDOW file that makes the trainer small while a model server
shares the card, and a cost stop line. A row over --max-len stops the run: nothing is ever cut or dropped here."""
import argparse, concurrent.futures, hashlib, json, math, os, random, re, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as CM, chat as C
import telemetry as TL

LORA_TARGET = (r'^model\.language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|conv\.(in_proj|out_proj)'
               r'|feed_forward\.(w1|w2|w3))$')
GRAD_HOOKS = ('make_inputs_require_grads', 'make_inputs_require_grad')


DEVICE = os.environ.get('TRAIN1_DEVICE', 'cuda')          # 'cpu' only for the dry run of the loop with a stand-in model


def peak_mem():
    return torch.cuda.max_memory_allocated() if DEVICE == 'cuda' else 0


def sync(reset=False):
    if DEVICE == 'cuda':
        if reset:
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def drop_vision_grad_hooks(model):
    n = 0
    for m in model.modules():
        if type(m).__name__ == 'Lfm3VlVisionModel':
            emb = m.get_input_embeddings()
            for k, fn in list(emb._forward_hooks.items()):
                if getattr(fn, '__name__', '') in GRAD_HOOKS:
                    del emb._forward_hooks[k]
                    n += 1
    return n


PIX = {}          # image sha256 -> (pixel_values as float16, image_grid_thw): each picture is processed once, on first use
CTX = {}


def pix(sha):
    """One picture's processor output. Cached as float16 (9 MiB each) up to 40 % of the machine's memory; past that
    it is processed again on each use (about 0.04 s)."""
    if sha in PIX:
        return PIX[sha]
    ip = CTX['proc'].image_processor(images=[CM.load_image(CTX['dirs'].get(sha, CTX['data']), sha)], return_tensors='pt')
    got = (ip['pixel_values'].to(torch.float16), ip['image_grid_thw'])
    if 'cap' not in CTX:
        tot = next(int(l.split()[1]) for l in open('/proc/meminfo') if l.startswith('MemTotal:')) * 1024
        try:                                       # a rented container has its own limit, well under the machine's memory
            tot = min(tot, int(open('/sys/fs/cgroup/memory.max').read()))
        except (OSError, ValueError):
            pass
        CTX['cap'] = 0.33 * tot
        CTX['held'] = 0
    if CTX['held'] + got[0].numel() * 2 <= CTX['cap']:
        PIX[sha] = got
        CTX['held'] += got[0].numel() * 2
    return got


def build(rows, system_text, proc, tok, data, max_len, name='train'):
    """ids and labels only (no pictures in memory: v2 has about 2,500 of them); the first 2 rows and the first 2 full
    builds are checked against the processor's own expansion, and their per-picture tensors against the joint call.
    Every row is built whole: a row over max_len stops the run with its id (no row is cut, none is left out)."""
    exs, n_full = [], 0
    for i, r in enumerate(rows):
        tagged = CM.messages(r, system_text)
        msgs, flags = [m for m, _, _ in tagged], [f for _, f, _ in tagged]
        ids, labels, imgs, _text = CM.encode(tok, msgs, flags, False)
        for x in imgs:
            CTX.setdefault('dirs', {}).setdefault(x['sha256'], data)
        if len(ids) != r.get('n_tokens', len(ids)):
            raise RuntimeError(f'{name} row {r["id"]}: {len(ids)} tokens here, the export counted {r["n_tokens"]}')
        check = i < 2 or (r['kind'] == 'full' and n_full < 2)
        n_full += r['kind'] == 'full'
        if check:
            kw, ids2, _ = CM.model_inputs(proc, tok, data, msgs, flags, False, check=True)
            assert ids2 == ids
            if imgs:
                pv = torch.cat([pix(x['sha256'])[0] for x in imgs]).float()
                assert pv.shape == kw['pixel_values'].shape and torch.allclose(pv, kw['pixel_values'].float(), atol=2e-3), 'per-picture tensors differ'
                assert torch.equal(torch.cat([pix(x['sha256'])[1] for x in imgs]), kw['image_grid_thw'])
        if len(ids) > max_len:
            raise RuntimeError(f'{name} row {r["id"]} has {len(ids)} tokens, over --max-len {max_len}: the run stops (nothing is cut)')
        pos = [p for p, x in enumerate(labels) if x != CM.IGNORE]
        assert pos and pos[0] > 0, r['id']
        fam = r['family'] + (':' + r['recovery'] if r.get('recovery') else '')
        exs.append({'id': r['id'], 'kind': 'full' if r['kind'] == 'full' else 'short', 'set': name, 'family': fam, 'ids': torch.tensor([ids], dtype=torch.long),
                    'imgs': [x['sha256'] for x in imgs], 'n': len(ids),
                    'keep': torch.tensor([p - 1 for p in pos]), 'tgt': torch.tensor([labels[p] for p in pos])})
    return exs


def capped_order(order, kinds, slots):
    """fv1 step cap: the shuffled order cut to `slots` rows, keeping every full build and the first short rows of the
    order (the order of what is kept does not change)."""
    n_full = sum(1 for i in order if kinds[i] == 'full')
    keep = set([i for i in order if kinds[i] != 'full'][:max(0, slots - n_full)])
    return [i for i in order if kinds[i] == 'full' or i in keep][:slots]


def set_ckpt(model, on):
    """Gradient checkpointing on or off per example (short rows fit the card without it and run faster)."""
    if CTX.get('ckpt') == on:
        return
    for m in model.modules():
        if hasattr(m, 'gradient_checkpointing'):
            m.gradient_checkpointing = on
    CTX['ckpt'] = on


def pics_of(ex):
    return [pix(s) for s in ex['imgs']]


def ex_loss(model, ex, dev, got=None):
    kw = {'input_ids': ex['ids'].to(dev)}
    if ex['imgs']:
        got = got if got is not None else pics_of(ex)
        kw['pixel_values'] = torch.cat([g[0] for g in got]).to(dev).to(torch.bfloat16)
        kw['image_grid_thw'] = torch.cat([g[1] for g in got]).to(dev)
    keep = ex['keep'].to(dev)
    o = model(**kw, use_cache=False, logits_to_keep=keep)
    logits = o.logits[0]
    if logits.shape[0] != keep.shape[0]:           # logits_to_keep ignored: slice here
        assert logits.shape[0] == ex['n'], logits.shape
        logits = logits[keep]
    logits = logits.float()
    tgt = ex['tgt'].to(dev)
    ce = torch.nn.functional.cross_entropy(logits, tgt, reduction='sum')
    return ce, int(tgt.shape[0]), int((logits.argmax(-1) == tgt).sum())


@torch.no_grad()
def evaluate(model, exs, dev):
    model.eval()
    agg = {}
    pool, ahead = CTX.get('pool'), {}
    for j, ex in enumerate(exs):
        if pool:
            for q in range(j, min(len(exs), j + 12)):
                if q not in ahead:
                    ahead[q] = pool.submit(pics_of, exs[q])
        ce, n, hit = ex_loss(model, ex, dev, ahead.pop(j).result() if pool else None)
        st = 'set:' + ex['set']
        for k in ('all', ex['kind'], 'fam:' + ex['family'], st, st + ':' + ex['kind'], st + ':fam:' + ex['family']):
            a = agg.setdefault(k, [0.0, 0, 0, 0])
            a[0] += float(ce); a[1] += n; a[2] += hit; a[3] += 1
    model.train()
    return {k: {'loss': a[0] / a[1], 'token_acc': a[2] / a[1], 'tokens': a[1], 'rows': a[3]} for k, a in agg.items()}


def bench(model, tr, dev, params, n_full, n_short):
    """Seconds per 1,000 tokens and peak memory, forward + backward, with gradient checkpointing on / off for short
    rows / off for all rows; the longest row of each kind is in the sample. No optimizer step."""
    full = sorted([e for e in tr if e['kind'] == 'full'], key=lambda e: -e['n'])
    short = sorted([e for e in tr if e['kind'] != 'full'], key=lambda e: -e['n'])
    pick = lambda xs, n: xs[:1] + xs[len(xs) // 2:len(xs) // 2 + n - 1]
    sample = [('full', e) for e in pick(full, n_full)] + [('short', e) for e in pick(short, n_short)]
    for _, e in sample:
        pics_of(e)                                            # pictures prepared before the clock starts
    limit = {'checkpointing on': 0, 'off for short rows': 1 + max([e['n'] for k, e in sample if k == 'short'] or [0]), 'off for all rows': 10**9}
    model.train()                                             # checkpointing only acts in training mode
    for name, under in limit.items():
        sync(reset=True)
        t, n, oom = {'full': 0.0, 'short': 0.0}, {'full': 0, 'short': 0}, set()
        for warm in (True, False):
            for kind, e in (sample[:1] + sample[-1:] if warm else sample):
                if kind in oom:
                    continue
                set_ckpt(model, e['n'] >= under)
                try:
                    sync(); ts = time.time()
                    ce, k, _ = ex_loss(model, e, dev)
                    (ce / k).backward()
                    sync()
                    if not warm:
                        t[kind] += time.time() - ts; n[kind] += e['n']
                except torch.OutOfMemoryError:
                    oom.add(kind)
                    ce = None
                for q in params:
                    q.grad = None
                if kind in oom:
                    sync(reset=False); torch.cuda.empty_cache()
        log(f'BENCH {name:20s}: full rows {1e3 * t["full"] / max(1, n["full"]):.4f} s per 1K tokens ({n["full"]} tok), short rows '
            f'{1e3 * t["short"] / max(1, n["short"]):.4f} ({n["short"]} tok); peak {peak_mem() / 2**30:.1f} GB; out of memory on: {sorted(oom) or "nothing"}')
    set_ckpt(model, True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True); p.add_argument('--model', required=True); p.add_argument('--out', required=True)
    p.add_argument('--epochs', type=int, default=3); p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--accum', type=int, default=8); p.add_argument('--r', type=int, default=64)
    p.add_argument('--build-only', action='store_true'); p.add_argument('--evals-per-epoch', type=int, default=2); p.add_argument('--seed', type=int, default=20261121)
    p.add_argument('--max-len', type=int, default=16000); p.add_argument('--limit', type=int, default=0)
    p.add_argument('--warmup', type=float, default=0.05); p.add_argument('--init-adapter', default='')
    p.add_argument('--warmup-steps', type=int, default=0)          # > 0: this many steps instead of --warmup (a share)
    p.add_argument('--val-sub', type=int, default=100)             # the fixed held-out sub-sample for the checks inside an epoch
    p.add_argument('--val-sub-full', type=int, default=40)         # how many of them are full builds
    p.add_argument('--workers', type=int, default=6)               # threads that prepare the pictures ahead of the GPU
    p.add_argument('--no-ckpt-under', type=int, default=0)         # rows shorter than this many tokens run without gradient checkpointing
    p.add_argument('--bench', default='')                          # 'F,S': time F full and S short rows per setting, then stop
    p.add_argument('--save-every', type=int, default=200)
    p.add_argument('--first-epoch', type=int, default=0)           # with --init-adapter: epochs already done (same order and schedule)
    p.add_argument('--first-step', type=int, default=0)            # with --init-adapter: optimizer steps already done (a run that died inside an epoch)
    p.add_argument('--rewarm', type=int, default=0)                # the first N steps after a restart ramp up to the curve (the optimizer's averages start empty)
    p.add_argument('--eval-set', action='append', default=[])      # NAME=DIR: one more held-out set (DIR/val.jsonl + images); NAME is val|dev|eval|...
    p.add_argument('--sub-from', default='')                       # the set the fixed sub-sample is drawn from ('' = every held-out row)
    p.add_argument('--ckpt-at', default='')                        # 'N,N,...': optimizer steps at which adapter_step_<N> is saved for the checks beside training
    p.add_argument('--ckpt-epochs', default='')                    # 'x,x,...': the same as shares of an epoch (0.25,0.5,1,1.5,2), turned into steps here
    p.add_argument('--run-name', default='run'); p.add_argument('--live-dir', default='')
    p.add_argument('--usd-per-hour', type=float, default=0.0); p.add_argument('--billing-start', type=float, default=0.0)
    p.add_argument('--usd-stop', type=float, default=0.0)          # > 0: the run saves and stops when the machine's cost reaches this
    p.add_argument('--max-steps', type=int, default=0)             # fv1: > 0 and under one pass: a one-pass run of this many steps that keeps
                                                                   # EVERY full build and fills the rest with short rows (capped_order)
    p.add_argument('--start-weights', default=''); p.add_argument('--base-name', default='LiquidAI/LFM3-VL-2B')
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    tele = TL.Tele(a.live_dir or os.path.join(a.out, 'live'))
    bill0 = a.billing_start or time.time()
    usd = lambda: round((time.time() - bill0) / 3600 * a.usd_per_hour, 3)
    tele.run(run=a.run_name, started_at=(tele._run.get('started_at') if a.first_step or a.first_epoch else None) or TL.now(), base_model=a.base_name,
             start_weights=a.start_weights or (f'continues the adapter {os.path.basename(a.init_adapter.rstrip("/"))}' if a.init_adapter else f'fresh LoRA (rank {a.r}) on the base model'),
             machine={'gpu': None, 'usd_per_hour': a.usd_per_hour, 'billing_started_at': TL.now(bill0)}, state='preparing', doing='reading the data')
    if not os.path.exists(os.path.join(tele.dir, 'events.jsonl')) or not a.init_adapter:
        tele.event(f'Run {a.run_name}: reading the data.')
    try:
        _main(a, tele, usd)
    except BaseException as e:                     # the page must say that the run is over, and why
        if isinstance(e, SystemExit) and e.code in (0, None):
            raise
        why = 'stopped by hand' if isinstance(e, KeyboardInterrupt) else f'{type(e).__name__}: {e}'[:300]
        tele.event('The run failed: ' + why, 'fail')
        tele.run(state='failed', failure=why, doing='')
        raise


def _main(a, tele, usd):
    random.seed(a.seed); torch.manual_seed(a.seed)
    from transformers import AutoProcessor, AutoModelForImageTextToText, get_cosine_schedule_with_warmup
    from peft import LoraConfig, get_peft_model
    proc = AutoProcessor.from_pretrained(a.model, trust_remote_code=True)
    tok = C.Tok(proc.tokenizer)
    CTX.update(proc=proc, data=a.data)
    system_text = open(os.path.join(a.data, 'system_r3a_code.txt')).read()
    train_rows, val_rows = CM.load_jsonl(os.path.join(a.data, 'train.jsonl')), CM.load_jsonl(os.path.join(a.data, 'val.jsonl'))
    if a.limit:                                    # smoke: a few short + one full of each
        pick = lambda rs: [r for r in rs if r['kind'] == 'full'][:2] + [r for r in rs if r['kind'] != 'full'][:a.limit]
        train_rows, val_rows = pick(train_rows), pick(val_rows)
    t0 = time.time()
    tr, va = build(train_rows, system_text, proc, tok, a.data, a.max_len, 'train'), build(val_rows, system_text, proc, tok, a.data, a.max_len, 'val')
    for spec in a.eval_set:                        # more held-out sets, each with its own pictures (its system text must be the train one)
        name, d = spec.split('=', 1)
        assert name in TL.SETS and name != 'val', name
        assert open(os.path.join(d, 'system_r3a_code.txt')).read() == system_text, f'{name}: another system text than the train set'
        rows = CM.load_jsonl(os.path.join(d, 'val.jsonl'))
        if a.limit:
            rows = pick(rows)
        va += build(rows, system_text, proc, tok, d, a.max_len, name)
    log(f'examples: train {len(tr)} val {len(va)}; tokens train {sum(e["n"] for e in tr)}; loss tokens train '
        f'{sum(len(e["tgt"]) for e in tr)} val {sum(len(e["tgt"]) for e in va)}; built in {time.time() - t0:.0f} s')
    count = lambda xs: {'rows': len(xs), 'full_builds': sum(e['kind'] == 'full' for e in xs), 'short_tasks': sum(e['kind'] != 'full' for e in xs),
                        'tokens': sum(e['n'] for e in xs), 'trained_tokens': sum(len(e['tgt']) for e in xs), 'longest_row_tokens': max((e['n'] for e in xs), default=0)}
    data_counts = {'train': count(tr)}
    for name in sorted({e['set'] for e in va}):
        data_counts[name] = count([e for e in va if e['set'] == name])
    tele.run(data=data_counts, state='preparing', doing='loading the model')
    tele.event(f'Data read: {len(tr):,} training rows ({data_counts["train"]["full_builds"]:,} full builds, {data_counts["train"]["short_tasks"]:,} short tasks), '
               f'{len(va):,} held-out rows. No row was cut or left out; the longest has {max(e["n"] for e in tr + va):,} tokens (limit {a.max_len:,}).')
    if a.build_only:
        log('build only: ok'); return
    # the fixed sub-sample of val: the rows with the smallest sha256(id), full builds and short tasks apart
    hkey = lambda e: hashlib.sha256(e['id'].encode()).hexdigest()
    vf, vs = sorted([e for e in va if e['kind'] == 'full'], key=hkey), sorted([e for e in va if e['kind'] != 'full'], key=hkey)
    if a.sub_from:                                 # the fixed sub-sample comes from one set (Round A: the development block)
        vf, vs = [e for e in vf if e['set'] == a.sub_from], [e for e in vs if e['set'] == a.sub_from]
    nf = min(len(vf), a.val_sub_full, a.val_sub)
    va_sub = vf[:nf] + vs[:max(0, a.val_sub - nf)]
    json.dump([e['id'] for e in va_sub], open(os.path.join(a.out, 'val_sub_ids.json'), 'w'))
    log(f'val sub-sample: {len(va_sub)} rows ({nf} full builds), {sum(e["n"] for e in va_sub)} tokens; all of val: {len(va)} rows, {sum(e["n"] for e in va)} tokens')
    if a.workers:
        CTX['pool'] = concurrent.futures.ThreadPoolExecutor(a.workers)
    dev = torch.device(DEVICE)
    model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16, trust_remote_code=True).to(dev)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.enable_input_require_grads()
    if a.init_adapter:                             # more epochs on top of an earlier adapter
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, a.init_adapter, is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(r=a.r, lora_alpha=a.r, lora_dropout=0.0, bias='none', target_modules=LORA_TARGET))
    removed = drop_vision_grad_hooks(model)
    n_mod = len([n for n, m in model.named_modules() if hasattr(m, 'lora_A') and 'default' in getattr(m, 'lora_A', {})])
    params = [q for q in model.parameters() if q.requires_grad]
    log(f'LoRA modules {n_mod}; trainable {sum(q.numel() for q in params) / 1e6:.1f} M; vision grad hooks removed {removed}; '
        f'lora dtype {params[0].dtype}')
    assert n_mod > 0
    if a.bench:
        nfb, nsb = [int(x) for x in a.bench.split(',')]
        bench(model, tr, dev, params, nfb, nsb)
        log('bench only: done'); return
    per = math.ceil(len(tr) / a.accum)
    if a.max_steps and a.max_steps < per * a.epochs:   # fv1 step cap: the cosine curve, checks and checkpoints fit the shorter run
        assert a.epochs == 1, '--max-steps cuts one pass only'
        per = a.max_steps
        log(f'step cap {per}: one pass of {per * a.accum} of {len(tr)} rows; every full build kept, short rows fill the rest')
    total = per * a.epochs
    opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
    sched = get_cosine_schedule_with_warmup(opt, a.warmup_steps or max(1, round(a.warmup * total)), total)
    eval_at = sorted({round(per * (e + (k + 1) / a.evals_per_epoch)) for e in range(a.epochs) for k in range(a.evals_per_epoch)})
    ckpt_at = sorted({int(x) for x in a.ckpt_at.split(',') if x.strip()} | {max(1, round(per * float(x))) for x in a.ckpt_epochs.split(',') if x.strip()})
    assert all(0 < c <= total for c in ckpt_at), ckpt_at
    tele.run(plan={'epochs': a.epochs, 'total_steps': total, 'steps_per_epoch': per, 'eval_every': per // a.evals_per_epoch, 'batch': a.accum,
                   'batch_note': f'one row at a time, {a.accum} rows per optimizer step', 'lr': a.lr, 'lr_curve': 'cosine with warm-up',
                   'held_out_checks_at': eval_at, 'checkpoints_at': ckpt_at, 'usd_stop_line': a.usd_stop or None},
             machine={'gpu': torch.cuda.get_device_name(0) if DEVICE == 'cuda' else 'cpu (dry run)'},
             progress={'step': a.first_step or a.first_epoch * per, 'total_steps': total}, state='preparing', doing='first held-out check (the untrained model)')
    cfg = dict(vars(a), steps_per_epoch=per, optimizer_steps=total, lora_modules=n_mod, eval_at=eval_at,
               train_examples=len(tr), val_examples=len(va), gpu=torch.cuda.get_device_name(0) if DEVICE == 'cuda' else 'cpu', torch=torch.__version__)
    json.dump(cfg, open(os.path.join(a.out, 'config.json'), 'w'), indent=1)
    tlog, vlog = open(os.path.join(a.out, 'train_log.jsonl'), 'a'), open(os.path.join(a.out, 'val_log.jsonl'), 'a')

    def do_eval(step, epoch, which='sub'):
        t = time.time()
        set_ckpt(model, True)
        v = evaluate(model, va_sub if which == 'sub' else va, dev)
        row = {'step': step, 'epoch': round(epoch, 3), 'set': 'val_sub' if which == 'sub' else 'val_all', 'val': v, 'seconds': round(time.time() - t, 1)}
        vlog.write(json.dumps(row) + '\n'); vlog.flush()
        log(f'VAL[{row["set"]}] step {step} epoch {epoch:.2f} ({row["seconds"]} s; {len(PIX)} pictures cached): ' + ' '.join(f'{k} loss {x["loss"]:.4f} acc {x["token_acc"]:.4f}' for k, x in v.items() if not k.startswith('fam:')))
        log('   by family: ' + ' '.join(f'{k[4:]} {x["loss"]:.4f}' for k, x in sorted(v.items()) if k.startswith('fam:')))
        r4 = lambda x: round(x, 4)
        for name in sorted({k.split(':')[1] for k in v if k.startswith('set:')}):
            x = v['set:' + name]
            tele.check(t=TL.now(), step=step, set=name, metric='held-out loss, fixed sample' if which == 'sub' else 'held-out loss, all rows',
                       value=r4(x['loss']), n=x['rows'], model='untrained' if step == 0 else 'this run',
                       detail={'trained_tokens': x['tokens'], 'token_accuracy': r4(x['token_acc']),
                               'by_kind': {k.split(':')[2]: {'loss': r4(y['loss']), 'rows': y['rows']} for k, y in v.items() if k.startswith(f'set:{name}:') and ':fam:' not in k},
                               'by_task_kind': {k.split(':fam:')[1]: {'loss': r4(y['loss']), 'rows': y['rows']} for k, y in sorted(v.items()) if k.startswith(f'set:{name}:fam:')}})
        return v['all']['loss']

    start = a.first_step or a.first_epoch * per
    assert not start or a.init_adapter, 'a later start needs --init-adapter'
    best = (do_eval(start, start / per), start)     # step 0 = the base model (LoRA B is zero)
    if not start:
        do_eval(0, 0.0, 'all')
    model.train()
    step, t_start, pool, tok_done = start, time.time(), CTX.get('pool'), 0
    if start:                                      # a run that goes on after a stop: its clock goes on too
        t_start -= max([r['elapsed_s'] for r in TL.read_jsonl(os.path.join(tele.dir, 'metrics.jsonl')) if r['step'] <= start] or [0])
    tele.event(f'Training {"goes on from step " + format(start, ",") if start else "starts"}: {total:,} steps in {a.epochs} epochs; held-out loss before: {best[0]:.3f}.')
    tele.run(state='training', doing='training', best={'held_out_loss': round(best[0], 4), 'step': best[1]})
    recent, small = [], False                       # (seconds, tokens) of the last steps; small = a model server shares the card
    cur_mode = 'normal'

    def ack(mode):
        with open(os.path.join(a.out, 'live_ack'), 'w') as f:
            f.write(f'{mode} {step}\n')
        log('LIVE_WINDOW', mode)
    for _ in range(step):
        sched.step()                               # a resumed run goes on along the same cosine curve

    def ramp():
        if a.rewarm and step - start < a.rewarm:
            for g in opt.param_groups:
                g['lr'] *= (step - start + 1) / a.rewarm
    ramp()
    for e in range(start // per, a.epochs):
        order = list(range(len(tr)))
        random.Random(a.seed + e).shuffle(order)
        if per * a.accum < len(order):             # the step cap (same seed, same order on a restart)
            order = capped_order(order, [x['kind'] for x in tr], per * a.accum)
        ahead = {}
        for b in range((start - e * per) * a.accum if e == start // per else 0, len(order), a.accum):
            ts = time.time()
            batch = order[b:b + a.accum]
            if pool:                               # the pictures of the next 3 steps are prepared while the GPU works
                for q in range(b, min(len(order), b + 4 * a.accum)):
                    if q not in ahead:
                        ahead[q] = pool.submit(pics_of, tr[order[q]])
            n_tok = sum(len(tr[i]['tgt']) for i in batch)
            tot = 0.0
            # LIVE_WINDOW file: a model server shares the card for the checks of a checkpoint. Its text says how:
            # 'small' = training goes on with checkpointing for every row; 'pause' = training waits until the file is gone.
            lw = os.path.join(a.out, 'LIVE_WINDOW')
            read_mode = lambda: ((open(lw).read().strip() or 'small') if os.path.exists(lw) else 'normal')
            mode = read_mode()
            if mode != cur_mode:
                if mode != 'normal' and DEVICE == 'cuda':
                    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
                ack(mode)
                if mode == 'pause':
                    tele.run(state='evaluating', doing=f'training waits at step {step:,} while the checks of a checkpoint use the card')
                    tp = time.time()
                    while mode == 'pause':
                        time.sleep(5)
                        mode = read_mode()
                    t_start += time.time() - tp; ts = time.time()
                    tele.run(state='training', doing='training')
                    ack(mode)
                cur_mode = mode
            small = mode != 'normal'
            by_kind, step_tok = {}, 0
            for q, i in enumerate(batch, start=b):
                set_ckpt(model, small or tr[i]['n'] >= a.no_ckpt_under)
                got = ahead.pop(q).result() if pool else None
                try:
                    ce, n, _ = ex_loss(model, tr[i], dev, got)
                    (ce / n_tok).backward()
                except torch.OutOfMemoryError:     # a short row that does not fit without checkpointing: once more with it
                    if CTX.get('ckpt'):
                        raise
                    log('OUT OF MEMORY without checkpointing on', tr[i]['id'], tr[i]['n'], 'tokens: again with checkpointing')
                    ce = None
                    torch.cuda.empty_cache()
                    set_ckpt(model, True)
                    ce, n, _ = ex_loss(model, tr[i], dev, got)
                    (ce / n_tok).backward()
                tot += float(ce)
                tok_done += tr[i]['n']; step_tok += tr[i]['n']
                bk = by_kind.setdefault(tr[i]['kind'], [0.0, 0]); bk[0] += float(ce); bk[1] += n
            gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
            if not math.isfinite(gn) or not math.isfinite(tot):
                raise RuntimeError(f'non-finite loss or gradient at step {step}')
            lr_used = opt.param_groups[0]['lr']
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1
            ramp()
            row = {'step': step, 'epoch': round(e + (b + len(batch)) / len(order), 3), 'loss': tot / n_tok, 'lr': lr_used,
                   'grad_norm': gn, 'loss_tokens': n_tok, 'examples': len(batch), 'seconds': round(time.time() - ts, 2),
                   'mem_gb': round(peak_mem() / 2**30, 2)}
            tlog.write(json.dumps(row) + '\n'); tlog.flush()
            recent = (recent + [(time.time() - ts, step_tok)])[-50:]
            sec_per_step = sum(x for x, _ in recent) / len(recent)
            cost = usd()
            tele.metric(t=TL.now(), step=step, epoch=row['epoch'], loss=round(row['loss'], 5), lr=lr_used, grad_norm=round(gn, 4),
                        tokens_per_s=round(sum(y for _, y in recent[-20:]) / max(1e-6, sum(x for x, _ in recent[-20:]))), gpu_mem_gb=row['mem_gb'],
                        elapsed_s=round(time.time() - t_start), eta_s=round((total - step) * sec_per_step), usd_so_far=cost,
                        loss_full_builds=round(by_kind['full'][0] / by_kind['full'][1], 5) if 'full' in by_kind else None,
                        loss_short_tasks=round(by_kind['short'][0] / by_kind['short'][1], 5) if 'short' in by_kind else None,
                        rows=len(batch), step_seconds=row['seconds'], sharing_card=small)
            if step % 10 == 0 or step == total or step in ckpt_at:
                tele.run(state='training', progress={'step': step, 'total_steps': total, 'epoch': row['epoch'], 'last_step_at': TL.now(),
                                                     'eta_s': round((total - step) * sec_per_step), 'usd_so_far': cost})
            if step in ckpt_at:                    # a numbered checkpoint: the checks beside training pick it up from its marker file
                model.save_pretrained(os.path.join(a.out, f'adapter_step_{step}'))
                os.makedirs(os.path.join(a.out, 'ckpt_ready'), exist_ok=True)
                with open(os.path.join(a.out, 'ckpt_ready', f'step_{step}'), 'w') as f:
                    f.write(json.dumps({'step': step, 'epoch': row['epoch'], 't': TL.now()}) + '\n')
                tele.event(f'Checkpoint saved at step {step:,} (epoch {row["epoch"]:.2f}). Its tests and the live builds on the fixed people start now.')
            if a.usd_stop and cost >= a.usd_stop:
                model.save_pretrained(os.path.join(a.out, 'adapter_last'))
                json.dump({'step': step, 'epoch': row['epoch']}, open(os.path.join(a.out, 'last.json'), 'w'))
                tele.event(f'Stop line reached: the machine has cost USD {cost:.2f} (line {a.usd_stop:.2f}). The adapter of step {step:,} is saved; training stops.', 'fail')
                tele.run(state='stopped', doing='', failure=f'cost stop line USD {a.usd_stop:.2f} reached at step {step}')
                log('STOP LINE', cost); sys.exit(3)
            if step % 5 == 0 or step == 1:
                log(f'step {step}/{total} ep {row["epoch"]} loss {row["loss"]:.4f} lr {row["lr"]:.2e} gn {gn:.2f} '
                    f'{row["seconds"]} s mem {row["mem_gb"]} GB elapsed {time.time() - t_start:.0f} s; {sum(y for _, y in recent) / max(1e-6, sum(x for x, _ in recent)):.0f} tok/s')
            if a.save_every and step % a.save_every == 0:
                model.save_pretrained(os.path.join(a.out, 'adapter_last'))
                json.dump({'step': step, 'epoch': row['epoch']}, open(os.path.join(a.out, 'last.json'), 'w'))
            if step in eval_at:
                v = do_eval(step, row['epoch'])
                if v < best[0]:
                    best = (v, step)
                    model.save_pretrained(os.path.join(a.out, 'adapter_best'))
                    json.dump({'step': step, 'epoch': row['epoch'], 'val_loss': v}, open(os.path.join(a.out, 'best.json'), 'w'))
                    log(f'saved adapter_best (val loss {v:.4f} at step {step})')
                tele.event(f'Held-out check at step {step:,}: loss {v:.3f}' + (' (the best so far).' if best[1] == step else f' (best so far {best[0]:.3f} at step {best[1]:,}).'))
                tele.run(state='training', best={'held_out_loss': round(best[0], 4), 'step': best[1]})
                model.save_pretrained(os.path.join(a.out, 'adapter_last'))
        # the end of an epoch: its own adapter, all of val, and the place where a STOP file ends the run
        model.save_pretrained(os.path.join(a.out, f'adapter_ep{e + 1}'))
        do_eval(step, float(e + 1), 'all')
        model.train()
        json.dump({'epochs_done': e + 1, 'step': step, 'seconds': round(time.time() - t_start, 1)}, open(os.path.join(a.out, 'epoch_done.json'), 'w'))
        tele.event(f'Epoch {e + 1} of {a.epochs} done at step {step:,}; its adapter is saved.')
        if os.path.exists(os.path.join(a.out, 'STOP_AFTER_EPOCH')):
            log(f'STOP_AFTER_EPOCH file: training ends after epoch {e + 1}')
            break
    model.save_pretrained(os.path.join(a.out, 'adapter_last'))
    json.dump({'best_val_loss': best[0], 'best_step': best[1], 'steps': step, 'train_seconds': round(time.time() - t_start, 1),
               'peak_mem_gb': round(peak_mem() / 2**30, 2)}, open(os.path.join(a.out, 'done.json'), 'w'), indent=1)
    log('DONE', json.dumps({'best_val_loss': best[0], 'best_step': best[1], 'steps': step}))
    tele.event(f'Training done: {step:,} steps in {(time.time() - t_start) / 3600:.1f} h; best held-out loss {best[0]:.3f} at step {best[1]:,}. The final evaluation follows.')
    tele.run(state='evaluating', doing='final evaluation', progress={'step': step, 'total_steps': total, 'eta_s': 0, 'usd_so_far': usd(), 'last_step_at': TL.now()})


if __name__ == '__main__':
    main()
