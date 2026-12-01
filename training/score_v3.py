"""train1 v3 scoring (laptop, CPU).
  python score_v3.py OUT_DIR EVAL_DIR TRAIN_JSONL [--name eval3y] [--split val]
OUT_DIR holds gen_tuned*.jsonl and (optional) gen_base*.jsonl of ONE eval set (shards are merged) and, if this is the
training folder, train_log.jsonl / val_log.jsonl. EVAL_DIR is that eval set's export folder (val.jsonl is read for the
planted faults, the slips and the look pictures). TRAIN_JSONL is the train export's train.jsonl ("seen in training"
and the per-argument training median / most common value); '-' = none (those columns are then empty).
Writes metrics_v3.json and samples.html into OUT_DIR and prints the tables.

Look-and-fix lines:
  after a slip      the scripted cell that sets the tone class back (the first trained turn after slip.turn that calls
                    cg.skin.set_tone): does the model's cell call it, and with the right class
  after a fault     per fault kind, at faults[].fix_turn: says something (a text line), the repair call's name, name
                    and arguments, the whole turn exact; "goes on" = no text and no repair call (it did not notice)
  false alarms      full builds with no planted fault and no slip, every scored turn that follows a look picture and
                    where the script goes on without a text line: how often the model writes a text line there (it
                    says something is wrong), and how often it re-sets a slot that an earlier cell already set."""
import argparse, collections, html, json, os, re, statistics, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as CM
import score as S
import score_v2 as V2

NEW = ('colour_word', 'mixed_part', 'not_found', 'plain_words', 'relative_change', 'style_and_colour')
FAULT_KINDS = ('framing', 'hair_missing', 'yaw', 'hair_style', 'hair_grey', 'hair_colour', 'light_side', 'texture', 'hair_present')
fam, split_text, kwargs_of, slot, pct = V2.fam, V2.split_text, V2.kwargs_of, V2.slot, V2.pct
SETTERS = ('cg.camera.set_', 'cg.env.set_', 'cg.env.add_', 'cg.env.clear_', 'cg.hair.', 'cg.skin.set_', 'cg.eyes.set_', 'cg.face.adjust_')


def table(rs):
    t = V2.table(rs)
    t['well_formed_pct'] = pct(sum(bool(r['s']['well_formed']) for r in rs), len(rs))
    return t


def cell_code(turn):
    return '\n'.join((c['args'].get('code') or '') for c in turn['calls'])


def call_named(code, name):
    """(found, node) of the first cg call with this dotted name in a cell."""
    for d, n in (S.cg_calls(code or '') or []):
        if d == name:
            return True, n
    return False, None


def setters(code):
    return [d for d, _ in (S.cg_calls(code or '') or []) if d.startswith(SETTERS)]


def index_eval(rows):
    """Per export row: fix turns, slip set-back turn, look turns (scored turns whose previous tool reply has pictures)."""
    info = {}
    for r in rows:
        T = r['turns']
        fix = {}
        for f in r.get('faults') or []:
            assert T[f['fix_turn']]['role'] == 'assistant' and all(T[i]['role'] == 'assistant_context' for i in f['turns']), r['id']
            fix[f['fix_turn']] = f
        back = None
        if r.get('slip'):
            st = r['slip']['turn']
            assert T[st]['role'] == 'assistant_context', r['id']
            back = next((i for i in range(st + 1, len(T)) if T[i]['role'] == 'assistant' and 'cg.skin.set_tone(' in cell_code(T[i])), None)
        look, earlier, prev = set(), {}, None
        seen_set = set()
        for i, t in enumerate(T):
            if t['role'] == 'user':
                continue
            if prev is not None and any((c.get('result') or {}).get('images') for c in T[prev]['calls']) and t['role'] == 'assistant':
                look.add(i)
            earlier[i] = set(seen_set)                       # the setters of all cells before turn i
            seen_set |= set(setters(cell_code(t)))
            prev = i
        info[r['id']] = {'fix': fix, 'back': back, 'look': look, 'earlier': earlier, 'row': r,
                         'clean': r['kind'] == 'full' and not r.get('faults') and not r.get('slip')}
    return info


def look_and_fix(rows, info):
    by = {(r['id'], r['turn']): r for r in rows}
    out = {}
    # (a) after a slip
    a = {'builds_with_slip': 0, 'scored': 0, 'turn_exact': 0, 'calls_set_tone': 0, 'tone_class_right': 0, 'no_set_back_in_script': 0}
    for rid, inf in info.items():
        if not inf['row'].get('slip'):
            continue
        a['builds_with_slip'] += 1
        if inf['back'] is None:
            a['no_set_back_in_script'] += 1
            continue
        r = by.get((rid, inf['back']))
        if r is None:
            continue
        a['scored'] += 1
        a['turn_exact'] += r['s']['exact']
        _, g = call_named(r['s']['gold_code'], 'cg.skin.set_tone')
        ok, p = call_named(r['s']['pred_code'] if r['s']['tool_right'] else '', 'cg.skin.set_tone')
        a['calls_set_tone'] += ok
        a['tone_class_right'] += bool(ok and g is not None and S.same_args(g, p))
    # the same question the other way: builds without a slip, a set_tone written where the script has none
    b = {'turns': 0, 'writes_set_tone': 0}
    for r in rows:
        inf = info.get(r['id'])
        if not inf or r['kind'] != 'full' or inf['row'].get('slip') or r['s']['tool'] != 'python':
            continue
        if 'cg.skin.set_tone(' in r['s']['gold_code'] or 'cg.skin.set_tone' not in inf['earlier'][r['turn']]:
            continue                                         # only turns after the skin cell, where the script does not set the class
        b['turns'] += 1
        b['writes_set_tone'] += call_named(r['s']['pred_code'] if r['s']['tool_right'] else '', 'cg.skin.set_tone')[0]
    out['after_a_slip'] = dict(a, without_slip_turns_after_the_skin_cell=b['turns'], without_slip_writes_set_tone=b['writes_set_tone'])
    # (b) after a planted fault, by kind
    fk = collections.OrderedDict((k, collections.Counter()) for k in FAULT_KINDS)
    samples = []
    for rid, inf in info.items():
        for ft, f in inf['fix'].items():
            c = fk.setdefault(f['kind'], collections.Counter())
            c['planted'] += 1
            r = by.get((rid, ft))
            if r is None:
                continue
            name = 'cg.' + f['call']
            gok, g = call_named(r['s']['gold_code'], name)
            assert gok, (rid, ft, name)
            pcode = r['s']['pred_code'] if (r['s']['tool_right'] and r['s']['tool'] == 'python') else ''
            ok, p = call_named(pcode, name)
            right = bool(ok and S.same_args(g, p))
            c['scored'] += 1
            c['turn_exact'] += r['s']['exact']
            c['says_something'] += bool(r['text_pred'])
            c['text_exact'] += r['text_pred'] == r['text_gold']
            c['repair_call_name'] += ok
            c['repair_call_name_and_args'] += right
            c['goes_on'] += (not r['text_pred']) and not ok
            c['cell_calls'] += r['s']['calls']; c['cell_fn_right'] += r['s']['fn_right']; c['cell_call_right'] += r['s']['call_right']
            samples.append((f['kind'], rid, ft))
    tot = collections.Counter()
    for c in fk.values():
        tot.update(c)
    out['after_a_planted_fault'] = {k: dict(c) for k, c in fk.items() if c['planted']}
    out['after_a_planted_fault']['ALL'] = dict(tot)
    # (c) false alarms
    fa = {'clean_builds': collections.Counter(), 'fault_or_slip_builds_other_look_turns': collections.Counter()}
    by_step = collections.defaultdict(collections.Counter)
    for r in rows:
        inf = info.get(r['id'])
        if not inf or r['kind'] != 'full' or r['turn'] not in inf['look'] or r['turn'] in inf['fix'] or r['text_gold']:
            continue
        key = 'clean_builds' if inf['clean'] else 'fault_or_slip_builds_other_look_turns'
        pcode = r['s']['pred_code'] if (r['s']['tool_right'] and r['s']['tool'] == 'python') else ''
        redo = [d for d in setters(pcode) if d in inf['earlier'][r['turn']] and d not in setters(r['s']['gold_code'])]
        alarm = bool(r['text_pred'])
        for c in (fa[key],) + ((by_step[r['step']],) if inf['clean'] else ()):
            c['look_turns'] += 1
            c['writes_a_text_line'] += alarm
            c['re_sets_an_earlier_slot'] += bool(redo)
            c['either'] += alarm or bool(redo)
            c['goes_on_exact'] += r['s']['exact']
    out['false_alarms'] = {k: dict(v) for k, v in fa.items()}
    out['false_alarms']['clean_builds_by_step'] = {str(k): dict(v) for k, v in sorted(by_step.items())}
    return out, samples


HDRI_LINE = re.compile(r'^([A-Za-z0-9_]+): .*HDRI \(env\.set_hdri\)\s*$', re.M)


def place_cells(rows, info, ids):
    """The place cell of the builds in `ids` (the instruction names only the kind of place; the script looked the kind
    up and set one of the printed places): is the model's hdri_id the script's, and is it ANY id of the printed list."""
    by = {(r['id'], r['turn']): r for r in rows}
    c = collections.Counter()
    for rid in sorted(ids):
        inf = info.get(rid)
        if not inf:
            continue
        c['builds'] += 1
        T, printed, turn = inf['row']['turns'], set(), None
        for i, t in enumerate(T):
            if t['role'] == 'user':
                continue
            code = cell_code(t)
            if printed and 'cg.env.set_hdri(' in code:        # the first cell that sets a place after the look-up
                turn = i if t['role'] == 'assistant' else None          # a planted wrong cell is history, not a scored turn
                c['place_cell_is_a_planted_wrong_cell'] += t['role'] != 'assistant'
                break
            if 'kind="hdri"' in code:
                printed |= set(HDRI_LINE.findall(' '.join((x.get('result') or {}).get('text') or '' for x in t['calls'])))
        r = by.get((rid, turn))
        if turn is None or r is None:
            continue
        g = dict(kwargs_of(r['s']['gold_code'])).get('cg.env.set_hdri', {})
        pk = dict(kwargs_of(r['s']['pred_code'] if (r['s']['tool_right'] and r['s']['tool'] == 'python') else ''))
        pid = (pk.get('cg.env.set_hdri') or {}).get('hdri_id')
        c['place_cells'] += 1
        c['printed_ids_total'] += len(printed)
        c['sets_a_place'] += 'cg.env.set_hdri' in pk
        c['id_exact'] += pid == g.get('hdri_id')
        c['id_from_the_printed_list'] += pid in printed
        c['id_is_item_1'] += bool(printed) and pid == (HDRI_LINE.findall(' '.join((x.get('result') or {}).get('text') or '' for t in T[:turn] if t['role'] != 'user' for x in t['calls'])) or [None])[0]
        c['turn_exact'] += r['s']['exact']
    return dict(c)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out'); ap.add_argument('eval_dir'); ap.add_argument('train_jsonl')
    ap.add_argument('--name', default=''); ap.add_argument('--split', default='val')
    ap.add_argument('--groups', default='')        # place_other_231.json: by_file rows are scored apart; the 158 group gets a place-cell line
    ap.add_argument('--set-key', default='')       # the list's key for this set; default '<folder of EVAL_DIR>/<split>.jsonl'
    a = ap.parse_args()
    out, name_ = a.out, a.name or os.path.basename(os.path.normpath(a.eval_dir))
    ev = CM.load_jsonl(os.path.join(a.eval_dir, a.split + '.jsonl'))
    info = index_eval(ev)
    grp, key = (json.load(open(a.groups)) if a.groups else {}), a.set_key or f'{os.path.basename(os.path.normpath(a.eval_dir))}/{a.split}.jsonl'
    other = set((grp.get('by_file') or {}).get(key, []))
    g158, g78 = set((grp.get('found_in_list_not_first_158') or {}).get(key, [])), set((grp.get('found_first_78') or {}).get(key, []))
    assert other <= set(info) and g158 <= set(info) and g78 <= set(info), 'the list names rows that are not in this set'
    train = CM.load_jsonl(a.train_jsonl) if a.train_jsonl != '-' else []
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
    res, by, fix_samples = {'set': name_, 'eval_rows': len(ev), 'train_rows': len(train), 'groups_file': a.groups, 'rows_scored_apart': sorted(other)}, {}, []
    for name in ('tuned', 'base'):
        rows = V2.load(out, name)
        if not rows:
            continue
        unknown = [r for r in rows if r['id'] not in info]
        assert not unknown, f'{len(unknown)} generated rows are not in {a.eval_dir}'
        for r in rows:
            gt, gm = split_text(r['gold'])
            pt, pm = split_text(r['pred'])
            r['s'] = S.score_turn(gm if gm else r['gold'], pm if pm else r['pred'].split('<|im_end|>')[0])
            r['s']['exact'] = r['pred'].split('<|im_end|>')[0].strip() == r['gold'].strip()
            r['text_gold'], r['text_pred'] = gt, pt
            r['seen'] = r['gold'] in seen_cells
            r['fam'] = fam(r)
        by[name] = {(r['id'], r['turn']): r for r in rows}
        rows_other = [r for r in rows if r['id'] in other]            # the place differs from the photo's: scored apart
        rows = [r for r in rows if r['id'] not in other]
        short, full = [r for r in rows if r['kind'] != 'full'], [r for r in rows if r['kind'] == 'full']
        m = {'all': table(rows), 'short': table(short), 'full': table(full)}
        m['scored_turns_of_expected'] = [len(rows) + len(rows_other), sum(1 for e in ev for t in e['turns'] if t['role'] == 'assistant')]
        m['builds_in_headline'] = len({r['id'] for r in rows if r['kind'] == 'full'})
        if a.groups:
            lf_o, _ = look_and_fix(rows_other, info)
            m['place_other_builds'] = {'builds': len({r['id'] for r in rows_other}), 'all': table(rows_other),
                                       'place_cell': place_cells(rows_other, info, other),
                                       'look_turns_after_the_wrong_place': lf_o['false_alarms'], 'fix_cells': lf_o['after_a_planted_fault'].get('ALL')}
            m['place_from_list_item_2_to_8'] = place_cells(rows, info, g158)
            m['place_from_list_item_1'] = place_cells(rows, info, g78)
        m['by_family'] = {k: table([r for r in short if r['fam'] == k]) for k in sorted({r['fam'] for r in short})}
        m['new_kinds'] = [k for k in NEW if k in m['by_family']]
        # short tasks with a text line in the script (cannot be done / not found / already at its limit): declines?
        dec = collections.defaultdict(collections.Counter)
        for r in short:
            gold_declines = bool(r['text_gold']) and r['s']['tool'] == 'submit'
            pred_declines = bool(r['text_pred']) and r['s']['well_formed'] and r['s']['pred_code'] == '[submit]'
            c = dec[r['fam']]
            if gold_declines:
                c['script_declines'] += 1
                c['model_declines'] += pred_declines
                c['text_exact'] += r['text_pred'] == r['text_gold']
            elif not r['text_gold']:
                c['script_acts'] += 1
                c['model_refuses_instead'] += pred_declines           # the v2 fault: a refusal where a tool could do it
            if r['text_gold'] and not gold_declines:
                c['script_text_then_python'] += 1
                c['model_text_too'] += bool(r['text_pred'])
        tot = collections.Counter()
        for c in dec.values():
            tot.update(c)
        m['short_declines'] = {'ALL': dict(tot), **{k: dict(v) for k, v in sorted(dec.items()) if v['script_declines'] or v['model_refuses_instead'] or v['script_text_then_python']}}
        m['full_fixed_text_steps'] = table([r for r in full if r['seen']])
        m['full_person_value_steps'] = table([r for r in full if not r['seen']])
        m['full_by_step'] = {str(k): dict(table([r for r in full if r['step'] == k]), seen_in_training=sum(r['seen'] for r in full if r['step'] == k))
                             for k in sorted({r['step'] for r in full})}
        m['look_and_fix'], fs = look_and_fix(rows, info)
        if name == 'tuned':
            fix_samples = fs
        # per argument, on the full builds' person-value cells (fix cells left out: they repeat a value of the photo)
        per = collections.defaultdict(lambda: {'n': 0, 'missing': 0, 'err': [], 'base_err': [], 'right': 0, 'base_right': 0, 'gold': [], 'pred': []})
        for r in full:
            if r['seen'] or r['s']['tool'] != 'python':
                continue
            pk, nth = collections.defaultdict(list), collections.Counter()
            for fn, kw in kwargs_of(r['s']['pred_code'] or ''):
                pk[slot(fn, kw)].append(kw)
            for fn, kw in kwargs_of(r['s']['gold_code']):
                j = nth[slot(fn, kw)]                         # a call written several times (lights): the j-th against the j-th
                nth[slot(fn, kw)] += 1
                mine = pk[slot(fn, kw)][j] if j < len(pk[slot(fn, kw)]) else None
                for k, g in kw.items():
                    if k == 'region' or g is None or (train and (slot(fn, kw), k) not in base_guess):
                        continue
                    x = per[(slot(fn, kw), k)]
                    x['n'] += 1
                    p = mine.get(k, None) if mine is not None else None
                    b = base_guess.get((slot(fn, kw), k))
                    if isinstance(g, (int, float)) and not isinstance(g, bool):
                        x['base_err'].append(abs(float(b) - g) if isinstance(b, (int, float)) else None)
                        if isinstance(p, (int, float)) and not isinstance(p, bool):
                            x['err'].append(abs(p - g)); x['gold'].append(g); x['pred'].append(p)
                            x['right'] += abs(p - g) <= max(1e-9, S.REL_TOL * abs(g))
                        else:
                            x['missing'] += 1
                    else:
                        x['right'] += str(p) == str(g); x['base_right'] += str(b) == str(g)
                        x['missing'] += p is None

        def corr(x, y):
            if len(x) < 3 or len(set(x)) < 2 or len(set(y)) < 2:
                return None
            mx, my = sum(x) / len(x), sum(y) / len(y)
            sxy = sum((p - mx) * (q - my) for p, q in zip(x, y))
            return round(sxy / (sum((p - mx) ** 2 for p in x) ** 0.5 * sum((q - my) ** 2 for q in y) ** 0.5), 3)
        m['full_arguments'] = {}
        for (sl, k), x in sorted(per.items()):
            be = [e for e in x['base_err'] if e is not None]
            m['full_arguments'][f'{sl}.{k}'] = {
                'n': x['n'], 'missing': x['missing'], 'right_within_1pct_or_equal': x['right'],
                'median_abs_err': round(statistics.median(x['err']), 4) if x['err'] else None,
                'median_abs_err_of_training_median': round(statistics.median(be), 4) if be else None,
                'most_common_value_right': x['base_right'] if (train and not be) else None,
                'corr_pred_vs_scripted': corr(x['gold'], x['pred'])}
        res[name] = m
    if os.path.exists(os.path.join(out, 'val_log.jsonl')):
        tl, vl = S.curves(out)
        res['val_loss'] = [{'step': r['step'], 'epoch': r['epoch'], 'set': r.get('set', 'val'), **{k: round(v['loss'], 4) for k, v in r['val'].items() if not k.startswith('fam:')}} for r in vl]
    json.dump(res, open(os.path.join(out, 'metrics_v3.json'), 'w'), indent=1)
    if 'tuned' not in res:
        print('no gen_tuned*.jsonl in', out); return

    # ---- printed tables
    def line(label, t, b):
        return (f'{label:36s} {t["turns"]:4d} turns | exact {t["turn_exact"]:>9s} (base {b.get("turn_exact", "-"):>7s}) | cells exact {t["python_cell_exact_pct"]} %, parse {t["python_cell_parses_pct"]} % '
                f'| calls {t["cg_calls"]}: name {t["call_fn_right_pct"]} % (base {b.get("call_fn_right_pct")}), name+args {t["call_fn_and_args_right_pct"]} % (base {b.get("call_fn_and_args_right_pct")}) '
                f'| hit cap {t["hit_token_cap"]}')
    T, B = res['tuned'], res.get('base') or {}
    e = {}
    print(f'===== {name_}: {T["scored_turns_of_expected"][0]} of {T["scored_turns_of_expected"][1]} scripted turns generated; train rows read {len(train)}')
    for k in ('all', 'short', 'full'):
        if T[k]['turns']:
            print(line(k, T[k], B.get(k, e)))
    if T['by_family']:
        print('--- short tasks by family (NEW = the six new kinds)')
        for k, t in T['by_family'].items():
            print(line(('NEW ' if k in NEW else '    ') + k, t, (B.get('by_family') or {}).get(k, e)))
        print('--- short tasks, declines:', json.dumps(T['short_declines']['ALL']), '| base', json.dumps((B.get('short_declines') or {}).get('ALL')))
        for k, v in T['short_declines'].items():
            if k != 'ALL':
                print(f'      {k:28s}', json.dumps(v))
    if T['full']['turns']:
        print('--- full builds: fixed-text steps vs person-value steps')
        print(line('fixed text (seen in training)', T['full_fixed_text_steps'], B.get('full_fixed_text_steps', e)))
        print(line('person values (not in training)', T['full_person_value_steps'], B.get('full_person_value_steps', e)))
        for k, t in T['full_by_step'].items():
            print(line(f'  step {k} (seen {t["seen_in_training"]}/{t["turns"]})', t, (B.get('full_by_step') or {}).get(k, e)))
        L, LB = T['look_and_fix'], (B.get('look_and_fix') or {})
        print('--- look and fix (a) after a slip:', json.dumps(L['after_a_slip']), '| base', json.dumps(LB.get('after_a_slip')))
        print('--- look and fix (b) after a planted fault: kind | planted scored | says something | repair call: name, name+args | turn exact | goes on (missed) | base name, name+args')
        for k, c in L['after_a_planted_fault'].items():
            bc = (LB.get('after_a_planted_fault') or {}).get(k, {})
            g = lambda d, x: d.get(x, 0)
            print(f'      {k:13s} {g(c, "planted"):3d} {g(c, "scored"):3d} | says {g(c, "says_something"):3d} | name {g(c, "repair_call_name"):3d}, name+args {g(c, "repair_call_name_and_args"):3d} '
                  f'| exact {g(c, "turn_exact"):3d} | goes on {g(c, "goes_on"):3d} | cell calls {g(c, "cell_fn_right")}/{g(c, "cell_calls")} name, {g(c, "cell_call_right")}/{g(c, "cell_calls")} name+args '
                  f'| base {g(bc, "repair_call_name")}, {g(bc, "repair_call_name_and_args")}')
        print('--- look and fix (c) false alarms:', json.dumps({k: v for k, v in L['false_alarms'].items() if k != 'clean_builds_by_step'}), '| base', json.dumps((LB.get('false_alarms') or {}).get('clean_builds')))
        print('      clean builds by step:', json.dumps(L['false_alarms']['clean_builds_by_step']))
        if a.groups:
            print(f'--- place looked up by kind (groups file): headline lines hold {T["builds_in_headline"]} full builds; {T["place_other_builds"]["builds"]} builds whose place is not the photo\'s are scored apart')
            print('      place picked from the list, item 2 to 8 (no way to know which):', json.dumps(T['place_from_list_item_2_to_8']), '| base', json.dumps(B.get('place_from_list_item_2_to_8')))
            print('      place is item 1 of the list:', json.dumps(T['place_from_list_item_1']), '| base', json.dumps(B.get('place_from_list_item_1')))
            po = T['place_other_builds']
            if po['builds']:
                print(line('      APART: place not the photo\'s', po['all'], (B.get('place_other_builds') or {}).get('all', e)))
                print('      APART place cell:', json.dumps(po['place_cell']))
                print('      APART look turns after the wrong place (a sentence there would be right):', json.dumps({k: v for k, v in po['look_turns_after_the_wrong_place'].items() if k != 'clean_builds_by_step'}))
        print('--- full builds, per argument (person-value cells): n | right | median abs error (training-median guess) | corr')
        for k, x in T['full_arguments'].items():
            print(f'  {k:44s} n {x["n"]:3d} missing {x["missing"]:2d} right {x["right_within_1pct_or_equal"]:3d} | err {x["median_abs_err"]} (guess {x["median_abs_err_of_training_median"]}'
                  f'{"" if x["most_common_value_right"] is None else ", most common right " + str(x["most_common_value_right"])}) | corr {x["corr_pred_vs_scripted"]}')
    if res.get('val_loss'):
        print('--- val loss:', json.dumps(res['val_loss'][:1] + res['val_loss'][-4:]))

    # ---- samples: one turn per short family, one per full-build step, and up to two fix turns per fault kind
    keys, seen, nfix = [], set(), collections.Counter()
    for kind, rid, ft in fix_samples:
        if nfix[kind] < 2 and (rid, ft) in by['tuned']:
            nfix[kind] += 1; keys.append(((rid, ft), f'fix after a planted fault: {kind}'))
    for k, r in by['tuned'].items():
        tag = r['fam'] if r['kind'] != 'full' else f'full step {r["step"]}'
        if tag not in seen and (r['s']['tool'] == 'python' or r['text_gold']):
            seen.add(tag); keys.append((k, tag))
    esc = html.escape
    h = ['<!doctype html><meta charset="utf-8"><title>train1 v3 samples</title><style>body{font:14px system-ui;margin:16px;background:#f6f7f9;color:#1c2330}'
         'table{border-collapse:collapse;width:100%;table-layout:fixed;margin-bottom:22px;background:#fff}td,th{border:1px solid #c9d0da;padding:6px;vertical-align:top}'
         'pre{white-space:pre-wrap;word-break:break-word;margin:0;font:12px ui-monospace,monospace}.ok{background:#e3f4e6}.no{background:#fbe6e3}h3{margin:4px 0}</style>',
         f'<h2>train1 v3, {esc(name_)}: held-out next-cell samples ({len(keys)})</h2><p>Each model saw the scripted conversation up to this turn and wrote the next cell (greedy). '
         'Green = identical to the scripted cell. Full numbers: metrics_v3.json.</p>']
    show = lambda r: ((r['text_pred'] + '\n') if r['text_pred'] else '') + (r['s']['pred_code'] or '')
    for k, tag in keys:
        t, b = by['tuned'][k], (by.get('base') or {}).get(k)
        h.append(f'<h3>{esc(tag)} | {esc(t["id"])} step {t["step"]} (cell text {"also" if t["seen"] else "not"} in training)</h3>'
                 f'<p><b>Instruction:</b> {esc(t["instruction"][:600])}</p><table><tr><th>scripted cell</th><th>trained model</th><th>base model</th></tr><tr>'
                 f'<td><pre>{esc(((t["text_gold"] + chr(10)) if t["text_gold"] else "") + t["s"]["gold_code"])}</pre></td>'
                 f'<td class="{"ok" if t["s"]["exact"] else "no"}"><pre>{esc(show(t))}</pre></td>'
                 + (f'<td class="{"ok" if b["s"]["exact"] else "no"}"><pre>{esc(show(b))}</pre></td>' if b else '<td>-</td>') + '</tr></table>')
    open(os.path.join(out, 'samples.html'), 'w').write('\n'.join(h))
    print('wrote', os.path.join(out, 'metrics_v3.json'), 'and samples.html')


if __name__ == '__main__':
    main()
