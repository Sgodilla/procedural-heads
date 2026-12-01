"""train1 scoring (laptop, CPU): next-cell exact match and per-call accuracy of tuned vs base on held-out turns,
side-by-side samples (HTML) and the loss curves (PNG). usage: score.py OUT_DIR (holds gen_tuned.jsonl, gen_base.jsonl,
train_log.jsonl, val_log.jsonl)"""
import ast, collections, html, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as CM

REL_TOL = 0.01          # a numeric argument counts as right within 1 % of the scripted value (or 1e-9)


def code_of(markup):
    calls = CM.parse_calls(markup)
    if len(calls) != 1:
        return None, None
    c = calls[0]
    return c['name'], c['args'].get('code', '') if c['name'] == 'python' else ''


def dotted(n):
    parts = []
    while isinstance(n, ast.Attribute):
        parts.append(n.attr); n = n.value
    if isinstance(n, ast.Name):
        return '.'.join([n.id] + parts[::-1])
    return None


def cg_calls(code):
    """[(dotted name, call node)] of every cg.* call in source order; None if the code does not parse."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    out = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Call):
            d = dotted(n.func)
            if d and d.startswith('cg.'):
                out.append((n.lineno, n.col_offset, d, n))
    return [(d, n) for _, _, d, n in sorted(out, key=lambda x: (x[0], x[1]))]


def num(n):
    if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
        return float(n.value)
    if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
        v = num(n.operand)
        return None if v is None else (-v if isinstance(n.op, ast.USub) else v)
    return None


def same_value(g, p, strict):
    a, b = num(g), num(p)
    if a is not None and b is not None:
        return a == b if strict else abs(a - b) <= max(1e-9, REL_TOL * abs(a))
    return ast.dump(g) == ast.dump(p)


def same_args(g, p, strict=False):
    if len(g.args) != len(p.args) or sorted(k.arg or '' for k in g.keywords) != sorted(k.arg or '' for k in p.keywords):
        return False
    if not all(same_value(x, y, strict) for x, y in zip(g.args, p.args)):
        return False
    pk = {k.arg: k.value for k in p.keywords}
    return all(same_value(k.value, pk[k.arg], strict) for k in g.keywords)


def score_turn(gold, pred):
    """One held-out turn. gold: the scripted markup; pred: the generated text."""
    pred = pred.split('<|im_end|>')[0]
    gname, gcode = code_of(gold)
    pname, pcode = code_of(pred)
    r = {'tool': gname, 'tool_right': pname == gname, 'well_formed': pname is not None,
         'exact': pred.strip() == gold.strip(), 'pred_code': pcode if pname == 'python' else (f'[{pname}]' if pname else pred[:1500]),
         'gold_code': gcode if gname == 'python' else f'[{gname}]', 'calls': 0, 'fn_right': 0, 'call_right': 0,
         'call_right_strict': 0, 'extra_calls': 0, 'parses': None}
    if gname != 'python':
        return r
    g = cg_calls(gcode) or []
    p = cg_calls(pcode) if pname == 'python' else None
    r['calls'], r['parses'] = len(g), p is not None
    used = set()
    for name, node in g:
        cand = [j for j, (pn, _) in enumerate(p or []) if pn == name and j not in used]
        if not cand:
            continue
        r['fn_right'] += 1
        best = next((j for j in cand if same_args(node, p[j][1])), cand[0])
        used.add(best)
        r['call_right'] += same_args(node, p[best][1])
        r['call_right_strict'] += same_args(node, p[best][1], strict=True)
    r['extra_calls'] = len(p or []) - len(used)
    return r


def summarise(rows):
    out = {}
    for key in ('all', 'short', 'full'):
        rs = [r for r in rows if key == 'all' or (r['kind'] == 'full') == (key == 'full')]
        if not rs:
            continue
        py = [r for r in rs if r['s']['tool'] == 'python']
        sub = [r for r in rs if r['s']['tool'] == 'submit']
        calls = sum(r['s']['calls'] for r in py)
        pct = lambda a, b: None if not b else round(100.0 * a / b, 1)
        out[key] = {'turns': len(rs), 'turn_exact_pct': pct(sum(r['s']['exact'] for r in rs), len(rs)),
                    'tool_right_pct': pct(sum(r['s']['tool_right'] for r in rs), len(rs)),
                    'python_cells': len(py), 'python_cell_exact_pct': pct(sum(r['s']['exact'] for r in py), len(py)),
                    'python_cell_parses_pct': pct(sum(bool(r['s']['parses']) for r in py), len(py)),
                    'submit_turns': len(sub), 'submit_right_pct': pct(sum(r['s']['exact'] for r in sub), len(sub)),
                    'cg_calls': calls, 'call_fn_right_pct': pct(sum(r['s']['fn_right'] for r in py), calls),
                    'call_fn_and_args_right_pct': pct(sum(r['s']['call_right'] for r in py), calls),
                    'call_fn_and_args_exact_pct': pct(sum(r['s']['call_right_strict'] for r in py), calls),
                    'extra_cg_calls': sum(r['s']['extra_calls'] for r in py), 'hit_token_cap': sum(r['hit_cap'] for r in rs)}
    fam = collections.defaultdict(list)
    for r in rows:
        fam[r['family'] + (':' + r['recovery'] if r.get('recovery') else '')].append(r)
    out['by_family_turn_exact'] = {k: f"{sum(r['s']['exact'] for r in v)}/{len(v)}" for k, v in sorted(fam.items())}
    return out


def curves(out):
    tl, vl = CM.load_jsonl(os.path.join(out, 'train_log.jsonl')), CM.load_jsonl(os.path.join(out, 'val_log.jsonl'))
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 4), dpi=110)
        ax.plot([r['epoch'] for r in tl], [r['loss'] for r in tl], color='#9aa7b8', lw=1, label='train (per optimizer step)')
        k = max(1, len(tl) // 25)
        sm = [sum(r['loss'] for r in tl[max(0, i - k + 1):i + 1]) / len(tl[max(0, i - k + 1):i + 1]) for i in range(len(tl))]
        ax.plot([r['epoch'] for r in tl], sm, color='#2f5d9b', lw=2, label=f'train (mean of last {k} steps)')
        ax.plot([r['epoch'] for r in vl], [r['val']['all']['loss'] for r in vl], color='#c8553d', lw=2, marker='o', label='validation (held-out people)')
        ax.set_yscale('log'); ax.set_xlabel('epoch'); ax.set_ylabel('loss per token (nats, log scale)')
        ax.set_title('LFM3-VL-2B LoRA SFT: loss on scripted cells'); ax.grid(alpha=0.3, which='both'); ax.legend()
        fig.tight_layout(); fig.savefig(os.path.join(out, 'loss_curves.png'))
    except ImportError:
        print('no matplotlib: no PNG')
    return tl, vl


def main():
    out = sys.argv[1]
    res = {}
    by = {}
    for name in ('tuned', 'base'):
        rows = CM.load_jsonl(os.path.join(out, f'gen_{name}.jsonl'))
        for r in rows:
            r['s'] = score_turn(r['gold'], r['pred'])
        res[name] = summarise(rows)
        by[name] = {(r['id'], r['turn']): r for r in rows}
    tl, vl = curves(out)
    res['val_loss'] = [{'step': r['step'], 'epoch': r['epoch'], **{k: round(v['loss'], 4) for k, v in r['val'].items()},
                        'token_acc': round(r['val']['all']['token_acc'], 4)} for r in vl]
    res['train_loss_by_epoch'] = {}
    for r in tl:
        res['train_loss_by_epoch'].setdefault(int(r['epoch'] - 1e-9) + 1, []).append((r['loss'], r['loss_tokens']))
    res['train_loss_by_epoch'] = {e: round(sum(l * n for l, n in v) / sum(n for _, n in v), 4) for e, v in res['train_loss_by_epoch'].items()}
    json.dump(res, open(os.path.join(out, 'metrics.json'), 'w'), indent=1)
    print(json.dumps(res, indent=1))
    # side-by-side samples: first python turn of one record per family, then two more cells of a full episode
    keys, seen = [], set()
    for k, r in by['tuned'].items():
        fam = r['family'] + str(r.get('recovery'))
        if r['s']['tool'] == 'python' and fam not in seen:
            seen.add(fam); keys.append(k)
    full = [k for k, r in by['tuned'].items() if r['kind'] == 'full' and r['s']['tool'] == 'python' and k not in keys]
    keys += full[1:2] + full[4:5]
    esc = html.escape
    h = ['<!doctype html><meta charset="utf-8"><title>train1 samples</title><style>body{font:14px system-ui;margin:16px;background:#f6f7f9;color:#1c2330}'
         'table{border-collapse:collapse;width:100%;table-layout:fixed;margin-bottom:22px;background:#fff}td,th{border:1px solid #c9d0da;padding:6px;vertical-align:top}'
         'pre{white-space:pre-wrap;word-break:break-word;margin:0;font:12px ui-monospace,monospace}.ok{background:#e3f4e6}.no{background:#fbe6e3}h3{margin:4px 0}</style>',
         f'<h2>train1: held-out next-cell samples ({len(keys)})</h2><p>Each model saw the scripted conversation up to this turn and wrote the next cell (greedy). '
         'Green = identical to the scripted cell. Full metrics: metrics.json.</p>']
    for k in keys:
        t, b = by['tuned'][k], by['base'].get(k)
        h.append(f'<h3>{esc(t["id"])} turn {t["turn"]} ({esc(t["family"])}{" / " + esc(t["recovery"]) if t.get("recovery") else ""})</h3>'
                 f'<p><b>Instruction:</b> {esc(t["instruction"][:600])}</p><table><tr><th>scripted cell</th><th>trained model</th><th>base model</th></tr><tr>'
                 f'<td><pre>{esc(t["s"]["gold_code"])}</pre></td>'
                 f'<td class="{"ok" if t["s"]["exact"] else "no"}"><pre>{esc(t["s"]["pred_code"] or "")}</pre></td>'
                 + (f'<td class="{"ok" if b["s"]["exact"] else "no"}"><pre>{esc(b["s"]["pred_code"] or "")}</pre></td>' if b else '<td>-</td>') + '</tr></table>')
    open(os.path.join(out, 'samples.html'), 'w').write('\n'.join(h))
    print('wrote', os.path.join(out, 'samples.html'))


if __name__ == '__main__':
    main()
