"""train1 v2 scoring (laptop, CPU). usage: score_v2.py OUT_DIR DATA_DIR
OUT_DIR holds gen_tuned*.jsonl, gen_base*.jsonl (shards are merged), train_log.jsonl, val_log.jsonl; DATA_DIR is the
export (train.jsonl is read for: which held-out cell texts also occur in training, and the per-argument training
median / most common value = the "knows nothing about this person" baseline).
Writes metrics_v2.json, loss_curves.png, samples.html and prints the tables."""
import ast, collections, glob, html, json, os, re, statistics, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as CM
import score as S

NEW = ('cannot_do', 'lookup', 'recovery:fix_lookup', 'multi_edit', 'hair_edit', 'iris_edit')
SHAPE_RE = re.compile(r'^\s*([a-z_]+): (-?[\d.]+) (-?[\d.]+) (-?[\d.]+) \w+\s*$', re.M)


def fam(r):
    return r['family'] + (':' + r['recovery'] if r.get('recovery') else '')


def split_text(markup):
    """(the plain text before the first call, the rest)."""
    markup = markup.split('<|im_end|>')[0]
    i = markup.find('<tool_call>')
    return (markup.strip(), '') if i < 0 else (markup[:i].strip(), markup[i:])


def literal(n):
    v = S.num(n)
    if v is not None:
        return v
    try:
        return ast.literal_eval(n)
    except Exception:                               # noqa: BLE001
        return None


def kwargs_of(code):
    """[(fn, {kw: literal})] of the cg.* calls of a cell ([] if it does not parse)."""
    return [(d, {k.arg: literal(k.value) for k in n.keywords if k.arg}) for d, n in (S.cg_calls(code) or [])]


def slot(fn, kw):
    return fn + (':' + str(kw.get('region')) if fn == 'cg.skin.set_redness' else '')


def load(out, name):
    rows = []
    for f in sorted(glob.glob(os.path.join(out, f'gen_{name}*.jsonl'))):
        rows += CM.load_jsonl(f)
    seen, uniq = set(), []
    for r in rows:
        if (r['id'], r['turn']) not in seen:
            seen.add((r['id'], r['turn'])); uniq.append(r)
    return uniq


def pct(a, b):
    return None if not b else round(100.0 * a / b, 1)


def table(rs):
    py = [r for r in rs if r['s']['tool'] == 'python']
    sub = [r for r in rs if r['s']['tool'] == 'submit']
    calls = sum(r['s']['calls'] for r in py)
    return {'turns': len(rs), 'turn_exact': f"{sum(r['s']['exact'] for r in rs)}/{len(rs)}", 'turn_exact_pct': pct(sum(r['s']['exact'] for r in rs), len(rs)),
            'python_cells': len(py), 'python_cell_exact_pct': pct(sum(r['s']['exact'] for r in py), len(py)),
            'python_cell_parses_pct': pct(sum(bool(r['s']['parses']) for r in py), len(py)),
            'tool_right_pct': pct(sum(r['s']['tool_right'] for r in rs), len(rs)),
            'submit_turns': len(sub), 'submit_right_pct': pct(sum(r['s']['exact'] for r in sub), len(sub)),
            'cg_calls': calls, 'call_fn_right_pct': pct(sum(r['s']['fn_right'] for r in py), calls),
            'call_fn_and_args_right_pct': pct(sum(r['s']['call_right'] for r in py), calls),
            'extra_cg_calls': sum(r['s']['extra_calls'] for r in py), 'hit_token_cap': sum(bool(r.get('hit_cap')) for r in rs)}


def main():
    out, data = sys.argv[1], sys.argv[2]
    train = CM.load_jsonl(os.path.join(data, 'train.jsonl'))
    seen_cells, argvals = set(), collections.defaultdict(list)
    for r in train:
        for t in r['turns']:
            if t['role'] not in ('assistant', 'assistant_context'):
                continue
            seen_cells.add(((t.get('content') or '') + '\n' if t.get('content') else '') + CM.render_calls(t['calls']))
            if r['kind'] == 'full' and t['role'] == 'assistant':
                for c in t['calls']:
                    for fn, kw in kwargs_of(c['args'].get('code', '')):
                        for k, v in kw.items():
                            if k != 'region' and v is not None:
                                argvals[(slot(fn, kw), k)].append(v)
    base_guess = {}
    for key, vs in argvals.items():
        nums = [v for v in vs if isinstance(v, (int, float)) and not isinstance(v, bool)]
        base_guess[key] = statistics.median(nums) if len(nums) == len(vs) else collections.Counter(map(str, vs)).most_common(1)[0][0]
    res, by = {}, {}
    for name in ('tuned', 'base'):
        rows = load(out, name)
        for r in rows:
            gt, gm = split_text(r['gold'])
            pt, pm = split_text(r['pred'])
            r['s'] = S.score_turn(gm if gm else r['gold'], pm if pm else r['pred'].split('<|im_end|>')[0])
            r['s']['exact'] = r['pred'].split('<|im_end|>')[0].strip() == r['gold'].strip()       # the whole turn, text line included
            r['text_gold'], r['text_pred'] = gt, pt
            r['seen'] = r['gold'] in seen_cells
            r['fam'] = fam(r)
        by[name] = {(r['id'], r['turn']): r for r in rows}
        m = {'all': table(rows), 'short': table([r for r in rows if r['kind'] != 'full']), 'full': table([r for r in rows if r['kind'] == 'full'])}
        m['by_family'] = {k: table([r for r in rows if r['fam'] == k]) for k in sorted({r['fam'] for r in rows})}
        m['new_kinds'] = {k: m['by_family'][k] for k in NEW if k in m['by_family']}
        # text turns (cannot be done): does it decline (text + submit, no python), and with the scripted sentence
        tx = [r for r in rows if r['text_gold']]
        m['text_turns'] = {'n': len(tx), 'text_and_submit_only': sum(bool(r['text_pred']) and r['s']['tool_right'] and r['s']['tool'] == 'submit' for r in tx),
                           'text_exact': sum(r['text_pred'] == r['text_gold'] for r in tx), 'whole_turn_exact': sum(r['s']['exact'] for r in tx)}
        # short tasks: the turn after the opening render etc. by step
        full = [r for r in rows if r['kind'] == 'full']
        m['full_fixed_text_steps'] = table([r for r in full if r['seen']])
        m['full_person_value_steps'] = table([r for r in full if not r['seen']])
        m['full_by_step'] = {str(k): dict(table([r for r in full if r['step'] == k]), seen_in_training=sum(r['seen'] for r in full if r['step'] == k))
                             for k in sorted({r['step'] for r in full})}
        m['after_a_no_loss_cell'] = table([r for r in rows if r.get('after_no_loss')])
        # per argument, on the full builds' person-value cells: the model against the scripted value and against the
        # training median / most common value
        per = collections.defaultdict(lambda: {'n': 0, 'missing': 0, 'err': [], 'base_err': [], 'right': 0, 'base_right': 0, 'gold': [], 'pred': []})
        for r in full:
            if r['seen'] or r['s']['tool'] != 'python':
                continue
            pk = {}
            for fn, kw in kwargs_of(r['s']['pred_code'] or ''):
                pk.setdefault(slot(fn, kw), kw)
            for fn, kw in kwargs_of(r['s']['gold_code']):
                for k, g in kw.items():
                    if k == 'region' or g is None or (slot(fn, kw), k) not in base_guess:
                        continue
                    a = per[(slot(fn, kw), k)]
                    a['n'] += 1
                    p = pk.get(slot(fn, kw), {}).get(k, None) if slot(fn, kw) in pk else None
                    b = base_guess[(slot(fn, kw), k)]
                    if isinstance(g, (int, float)) and not isinstance(g, bool):
                        a['base_err'].append(abs(float(b) - g) if isinstance(b, (int, float)) else None)
                        if isinstance(p, (int, float)) and not isinstance(p, bool):
                            a['err'].append(abs(p - g)); a['gold'].append(g); a['pred'].append(p)
                            a['right'] += abs(p - g) <= max(1e-9, S.REL_TOL * abs(g))
                        else:
                            a['missing'] += 1
                    else:
                        a['right'] += str(p) == str(g); a['base_right'] += str(b) == str(g)
                        a['missing'] += p is None

        def corr(x, y):
            if len(x) < 3 or len(set(x)) < 2 or len(set(y)) < 2:
                return None
            mx, my = sum(x) / len(x), sum(y) / len(y)
            sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
            return round(sxy / (sum((a - mx) ** 2 for a in x) ** 0.5 * sum((b - my) ** 2 for b in y) ** 0.5), 3)
        m['full_arguments'] = {}
        for (sl, k), a in sorted(per.items()):
            be = [x for x in a['base_err'] if x is not None]
            m['full_arguments'][f'{sl}.{k}'] = {
                'n': a['n'], 'missing': a['missing'], 'right_within_1pct_or_equal': a['right'],
                'median_abs_err': round(statistics.median(a['err']), 4) if a['err'] else None,
                'median_abs_err_of_training_median': round(statistics.median(be), 4) if be else None,
                'most_common_value_right': a['base_right'] if not be else None,
                'corr_pred_vs_scripted': corr(a['gold'], a['pred'])}
        # known weak point: face edits against the measurement printed just before them
        fe = {'with': [0, 0, 0], 'against': [0, 0, 0]}          # [n, model sign = scripted sign, model sign = measurement sign]
        for r in full:
            if r['s']['tool'] != 'python' or 'cg.face.adjust_' not in r['s']['gold_code']:
                continue
            meas = {m_.group(1): float(m_.group(2)) - float(m_.group(4)) for m_ in SHAPE_RE.finditer(r.get('prev_tool_text') or '')}
            pk = {fn: kw for fn, kw in kwargs_of(r['s']['pred_code'] or '')}
            for fn, kw in kwargs_of(r['s']['gold_code']):
                f = fn.replace('cg.face.adjust_', '')
                g = kw.get('delta_mm')
                if not fn.startswith('cg.face.adjust_') or f not in meas or not isinstance(g, (int, float)) or g == 0 or meas[f] == 0:
                    continue
                key = 'with' if (g > 0) == (meas[f] > 0) else 'against'
                p = (pk.get(fn) or {}).get('delta_mm')
                fe[key][0] += 1
                if isinstance(p, (int, float)) and p != 0:
                    fe[key][1] += (p > 0) == (g > 0)
                    fe[key][2] += (p > 0) == (meas[f] > 0)
        m['face_edits_vs_printed_measurement'] = {k: {'scripted_edits': v[0], 'model_sign_equals_scripted': v[1], 'model_sign_equals_measurement': v[2]} for k, v in fe.items()}
        res[name] = m
    tl, vl = S.curves(out)
    res['val_loss'] = [{'step': r['step'], 'epoch': r['epoch'], **{k: round(v['loss'], 4) for k, v in r['val'].items()},
                        'token_acc': round(r['val']['all']['token_acc'], 4)} for r in vl]
    ep = {}
    for r in tl:
        ep.setdefault(int(r['epoch'] - 1e-9) + 1, []).append((r['loss'], r['loss_tokens']))
    res['train_loss_by_epoch'] = {e: round(sum(l * n for l, n in v) / sum(n for _, n in v), 4) for e, v in ep.items()}
    json.dump(res, open(os.path.join(out, 'metrics_v2.json'), 'w'), indent=1)

    # ---- printed tables
    def line(label, t, b):
        return (f'{label:34s} {t["turns"]:4d} turns | exact {t["turn_exact"]:>9s} vs base {b.get("turn_exact", "-"):>9s} | cells exact {t["python_cell_exact_pct"]} % '
                f'| calls {t["cg_calls"]}: fn {t["call_fn_right_pct"]} % (base {b.get("call_fn_right_pct")}), fn+args {t["call_fn_and_args_right_pct"]} % (base {b.get("call_fn_and_args_right_pct")}) '
                f'| submit right {t["submit_right_pct"]} %')
    T, B = res['tuned'], res.get('base') or {}
    empty = {}
    for k in ('all', 'short', 'full'):
        print(line(k, T[k], B.get(k, empty)))
    print('--- by family')
    for k, t in T['by_family'].items():
        print(line(('NEW ' if k in NEW else '    ') + k, t, (B.get('by_family') or {}).get(k, empty)))
    print('--- text turns (cannot be done):', T['text_turns'], 'base', B.get('text_turns'))
    print('--- full builds: fixed-text steps vs person-value steps')
    print(line('fixed text (seen in training)', T['full_fixed_text_steps'], B.get('full_fixed_text_steps', empty)))
    print(line('person values (not in training)', T['full_person_value_steps'], B.get('full_person_value_steps', empty)))
    for k, t in T['full_by_step'].items():
        print(line(f'  step {k} (seen {t["seen_in_training"]}/{t["turns"]})', t, (B.get('full_by_step') or {}).get(k, empty)))
    print('--- after a no-loss (slipped) cell:', line('repair turn', T['after_a_no_loss_cell'], B.get('after_a_no_loss_cell', empty)) if T['after_a_no_loss_cell']['turns'] else 'none in the held-out set')
    print('--- full builds, per argument (person-value cells): n | right | median abs error (training-median guess) | corr')
    for k, a in T['full_arguments'].items():
        print(f'  {k:44s} n {a["n"]:3d} missing {a["missing"]:2d} right {a["right_within_1pct_or_equal"]:3d} | err {a["median_abs_err"]} (guess {a["median_abs_err_of_training_median"]}'
              f'{"" if a["most_common_value_right"] is None else ", most common right " + str(a["most_common_value_right"])}) | corr {a["corr_pred_vs_scripted"]}')
    print('--- face edits vs the measurement printed before them:', json.dumps(T['face_edits_vs_printed_measurement']))
    print('--- val loss:', json.dumps(res['val_loss'][:1] + res['val_loss'][-3:]))
    print('--- train loss by epoch:', res['train_loss_by_epoch'])

    # ---- samples: one python (or text) turn per family, plus one of each full-build step
    keys, seen = [], set()
    for k, r in by['tuned'].items():
        tag = r['fam'] if r['kind'] != 'full' else f'full step {r["step"]}'
        if tag not in seen and (r['s']['tool'] == 'python' or r['text_gold']):
            seen.add(tag); keys.append(k)
    esc = html.escape
    h = ['<!doctype html><meta charset="utf-8"><title>train1 v2 samples</title><style>body{font:14px system-ui;margin:16px;background:#f6f7f9;color:#1c2330}'
         'table{border-collapse:collapse;width:100%;table-layout:fixed;margin-bottom:22px;background:#fff}td,th{border:1px solid #c9d0da;padding:6px;vertical-align:top}'
         'pre{white-space:pre-wrap;word-break:break-word;margin:0;font:12px ui-monospace,monospace}.ok{background:#e3f4e6}.no{background:#fbe6e3}h3{margin:4px 0}</style>',
         f'<h2>train1 v2: held-out next-cell samples ({len(keys)})</h2><p>Each model saw the scripted conversation up to this turn and wrote the next cell (greedy). '
         'Green = identical to the scripted cell. Full numbers: metrics_v2.json.</p>']
    show = lambda r: ((r['text_pred'] + '\n') if r['text_pred'] else '') + (r['s']['pred_code'] or '')
    for k in keys:
        t, b = by['tuned'][k], by['base'].get(k)
        h.append(f'<h3>{esc(t["id"])} step {t["step"]} ({esc(t["fam"])}; cell text {"also" if t["seen"] else "not"} in training)</h3>'
                 f'<p><b>Instruction:</b> {esc(t["instruction"][:600])}</p><table><tr><th>scripted cell</th><th>trained model</th><th>base model</th></tr><tr>'
                 f'<td><pre>{esc(((t["text_gold"] + chr(10)) if t["text_gold"] else "") + t["s"]["gold_code"])}</pre></td>'
                 f'<td class="{"ok" if t["s"]["exact"] else "no"}"><pre>{esc(show(t))}</pre></td>'
                 + (f'<td class="{"ok" if b["s"]["exact"] else "no"}"><pre>{esc(show(b))}</pre></td>' if b else '<td>-</td>') + '</tr></table>')
    open(os.path.join(out, 'samples.html'), 'w').write('\n'.join(h))
    print('wrote', os.path.join(out, 'metrics_v2.json'), 'and samples.html')


if __name__ == '__main__':
    main()
