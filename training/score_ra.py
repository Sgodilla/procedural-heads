"""train1 Round A scoring of next-step tests (laptop, CPU): the model wrote the next cell of held-out records
(evalgen.py); this turns its cells into the live page's eval rows (telemetry.py format) and prints them.
  python3 -I score_ra.py --export DIR --set dev --step N GEN.jsonl [GEN.jsonl ...] [--append FILE] [--json FILE] [--model NAME]
  python3 -I score_ra.py --export DIR --selftest      builds two fake outputs from the export itself (a perfect model and a
                                                      damaged one) and checks the numbers; no model, no GPU
A turn is RIGHT when the model's cell uses the same tool, parses, holds every scripted cg call with the scripted values
(numbers within 1 %, anything else the same expression), holds no other cg call, and says something exactly where the
script says something. Rows (each: value = a share, n = how many cases, detail = the counts behind it):
  next cell right                              every tested turn
  short tasks done right                       a short task counts when every one of its tested turns is right; by task kind
  look-and-fix: fault repaired                 at the turn after a planted wrong cell: the repair call is there (by fault kind;
                                               detail: says something, right values, whole turn exact)
  look-and-fix: wrong tone set back            after a planted wrong skin tone: sets the tone, and the right one
  look-and-fix: false alarms                   look turns of builds with nothing planted: says something or re-sets a slot
  after a refused measure: goes on as scripted the turn after a reply that holds "not_measured"
  not-noted notes: cells right                 the cells of builds whose capture notes leave something out (detail: full notes)
  read-out used                                face_points is called where the script calls it (detail: the edits cell)
  off-centre photos: framing right             set_framing within 0.04 of the script on photos with |offset_x| >= 0.05 (detail: all)
  expressions in full builds: right            cells where the script calls cg.expr.*"""
import hashlib
import argparse, collections, json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as CM, telemetry as TL
import score as S
import score_v3 as V3


READ_EDIT = re.compile(r'cg\.face\.adjust_(\w+)\(\s*delta_mm\s*=\s*(\w+)\["\1"\]\["edit_mm"\]')      # a control set from the read-out's own value
SERVED, SERVED_FROM = None, None                # set by --table: never a constant here

def text_of(markup):
    return markup.split('<|im_end|>')[0].split('<tool_call>')[0].strip()


def prep(rows):
    for r in rows:
        r['s'] = S.score_turn(r['gold'], r['pred'])
        r['text_gold'], r['text_pred'] = text_of(r['gold']), text_of(r['pred'])
        s = r['s']
        r['right'] = bool(s['tool_right'] and (s['tool'] != 'python' or (s['parses'] and s['call_right'] == s['calls'] and s['extra_calls'] == 0))
                          and bool(r['text_gold']) == bool(r['text_pred']))
    return rows


def pcode(r):
    return r['s']['pred_code'] if (r['s']['tool_right'] and r['s']['tool'] == 'python') else ''


def calls(code, prefix):
    return [(d, n) for d, n in (S.cg_calls(code or '') or []) if d.startswith(prefix)]


def kw(node):
    return {k.arg: k.value for k in node.keywords}


def near(g, p, tol):
    a, b = S.num(g), S.num(p)
    if a is not None and b is not None:
        return abs(a - b) <= tol
    return S.same_value(g, p, False)


def share(a, b):
    return None if not b else round(a / b, 4)


def score(rows, export_rows):
    """-> [(metric, value, n, better, detail)]"""
    rows = prep(rows)
    info = V3.index_eval(export_rows)
    rec = {r['id']: r for r in export_rows}
    out = []
    py = [r for r in rows if r['s']['tool'] == 'python']
    out.append(('next cell right', share(sum(r['right'] for r in rows), len(rows)), len(rows), 'higher',
                {'turns_exact': sum(r['s']['exact'] for r in rows), 'cells_that_parse': sum(bool(r['s']['parses']) for r in py), 'python_cells': len(py),
                 'well_formed': sum(bool(r['s']['well_formed']) for r in rows), 'hit_the_length_cap': sum(bool(r.get('hit_cap')) for r in rows),
                 'full_builds': {'right': sum(r['right'] for r in rows if r['kind'] == 'full'), 'n': sum(r['kind'] == 'full' for r in rows)},
                 'short_tasks': {'right': sum(r['right'] for r in rows if r['kind'] != 'full'), 'n': sum(r['kind'] != 'full' for r in rows)}}))
    # ---- short tasks, by task kind
    by_rec = collections.defaultdict(list)
    for r in rows:
        if r['kind'] != 'full':
            by_rec[r['id']].append(r)
    fam = collections.defaultdict(lambda: {'right': 0, 'n': 0, 'exact': 0})
    for rid, rs in by_rec.items():
        want = sum(t['role'] == 'assistant' for t in rec[rid]['turns'])
        k = rec[rid]['family'] + (':' + rec[rid]['recovery'] if rec[rid].get('recovery') else '')
        whole = len(rs) == want
        fam[k]['n'] += 1; fam[k]['right'] += whole and all(r['right'] for r in rs); fam[k]['exact'] += whole and all(r['s']['exact'] for r in rs)
    if fam:
        n = sum(f['n'] for f in fam.values())
        out.append(('short tasks done right', share(sum(f['right'] for f in fam.values()), n), n, 'higher',
                    {'what': 'the model writes each cell of a held-out short task; right = the scripted calls with the scripted values, nothing else',
                     'exact': sum(f['exact'] for f in fam.values()), 'by_task_kind': dict(sorted(fam.items()))}))
    # ---- look-and-fix (the v3 scorer's own counts, so the numbers compare with v3's 80 of 81)
    lf, _samples = V3.look_and_fix(rows, info)
    pf = lf['after_a_planted_fault']
    if pf['ALL'].get('scored'):
        A = pf['ALL']
        out.append(('look-and-fix: fault repaired', share(A.get('repair_call_name', 0), A['scored']), A['scored'], 'higher',
                    {'what': 'a wrong cell is planted in a build; after the look picture the model must write the repair call',
                     'says_something': A.get('says_something', 0), 'right_values': A.get('repair_call_name_and_args', 0), 'turn_exact': A.get('turn_exact', 0),
                     'goes_on_without_noticing': A.get('goes_on', 0), 'reference_v3': 'says what is wrong 80 of 81, right repair call 80, exact values 69 (older format)',
                     'by_fault': {k: {'right': c.get('repair_call_name', 0), 'n': c.get('scored', 0), 'right_values': c.get('repair_call_name_and_args', 0), 'says_something': c.get('says_something', 0)}
                                  for k, c in pf.items() if k != 'ALL' and c.get('scored')}}))
    sl = lf['after_a_slip']
    if sl['scored']:
        out.append(('look-and-fix: wrong tone set back', share(sl['tone_class_right'], sl['scored']), sl['scored'], 'higher',
                    {'sets_the_tone': sl['calls_set_tone'], 'turn_exact': sl['turn_exact'], 'reference_v3': '14 of 15 (older format)',
                     'sets_a_tone_where_nothing_was_planted': {'cells': sl['without_slip_writes_set_tone'], 'of': sl['without_slip_turns_after_the_skin_cell']}}))
    fa = lf['false_alarms']['clean_builds']
    if fa.get('look_turns'):
        out.append(('look-and-fix: false alarms', share(fa.get('either', 0), fa['look_turns']), fa['look_turns'], 'lower',
                    {'what': 'look turns of builds with nothing planted: the model says something is wrong, or sets again a slot an earlier cell set',
                     'says_something': fa.get('writes_a_text_line', 0), 're_sets_a_slot': fa.get('re_sets_an_earlier_slot', 0), 'reference_v3': '1 in 511 (older format)'}))
    full = [r for r in rows if r['kind'] == 'full']
    # ---- refused measures
    ref = [r for r in full if re.search(r'(^|\n)not_measured ', r.get('prev_tool_text') or '')]
    if ref:
        why = collections.Counter()
        for r in ref:
            m = re.search(r'(?:^|\n)not_measured \w+\n(\w+):', r['prev_tool_text'])
            k = m.group(1) if m else 'other'
            why[k + ' right'] += r['right']; why[k + ' n'] += 1
        again = 0
        for r in ref:                               # the refused call written again with the same arguments, where the script does not
            m = re.search(r'(?:^|\n)not_measured \w+\n(\w+):', r['prev_tool_text'])
            if m:
                name = 'cg.measure.' + m.group(1)
                g, p = calls(r['s']['gold_code'], name), calls(pcode(r), name)
                again += len(p) > len(g)
        out.append(('after a refused measure: goes on as scripted', share(sum(r['right'] for r in ref), len(ref)), len(ref), 'higher',
                    {'what': 'the reply before this turn says a measure refused the picture; right = the same calls as the script (which goes on without those numbers, or asks the next photo)',
                     'asks_the_refused_measure_more_often_than_the_script': again,
                     'by_measure': {k[:-2]: {'right': why[k[:-2] + ' right'], 'n': v} for k, v in sorted(why.items()) if k.endswith(' n')}}))
    # ---- not-noted notes
    cells = [r for r in full if r['s']['tool'] == 'python']
    nn = [r for r in cells if 'not noted' in (r.get('instruction') or '')]
    noted = [r for r in cells if 'not noted' not in (r.get('instruction') or '')]
    if nn:
        meas = [(r, d) for r in nn for d, _ in calls(r['s']['gold_code'], 'cg.measure.') if d in ('cg.measure.light', 'cg.measure.camera_pose')]
        out.append(('not-noted notes: cells right', share(sum(r['right'] for r in nn), len(nn)), len(nn), 'higher',
                    {'what': 'cells of builds whose capture notes leave something out ("not noted"): the model must measure it or take the stated fallback, not invent a value',
                     'builds_with_full_notes': {'right': sum(r['right'] for r in noted), 'n': len(noted)},
                     'measures_where_the_script_measures': {'right': sum(any(x == d for x, _ in calls(pcode(r), 'cg.measure.')) for r, d in meas), 'n': len(meas)}}))
    # ---- read-out use
    fp = [r for r in cells if calls(r['s']['gold_code'], 'cg.measure.face_points')]
    if fp:
        ok = 0
        for r in fp:
            g, p = calls(r['s']['gold_code'], 'cg.measure.face_points'), calls(pcode(r), 'cg.measure.face_points')
            ok += len(p) == len(g) and all(S.same_args(a[1], b[1]) for a, b in zip(g, p))
        ed = [r for r in cells if READ_EDIT.search(r['s']['gold_code'])]      # the cell that sets controls from the read-out's values
        gset = [set(m[0] for m in READ_EDIT.findall(r['s']['gold_code'])) for r in ed]
        pset = [set(m[0] for m in READ_EDIT.findall(pcode(r))) for r in ed]
        sv = set(SERVED) if SERVED else None
        out.append(('read-out used', share(ok, len(fp)), len(fp), 'higher',
                    {'what': 'the script reads the face controls from a photo (face_points); right = the model calls it on the same photo(s)',
                     'edits_cell_right': {'right': sum(r['s']['call_right'] == r['s']['calls'] and r['s']['extra_calls'] == 0 for r in ed), 'n': len(ed),
                                          'what': 'the cell that sets every read control once, with the read value'},
                     'served_controls': None if sv is None else {'n': len(sv), 'from': SERVED_FROM, 'what': 'the controls the face-reading table serves (its served list)'},
                     'script_sets_exactly_the_served_controls': None if sv is None else {'right': sum(g == sv for g in gset), 'n': len(ed)},
                     'model_sets_the_same_controls_as_the_script': {'right': sum(a == b for a, b in zip(gset, pset)), 'n': len(ed)},
                     'model_sets_a_control_not_served': None if sv is None else sum(bool(q - sv) for q in pset)}))
    # ---- off-centre photos
    fr = []
    for r in cells:
        g = [n for _, n in calls(r['s']['gold_code'], 'cg.camera.set_framing') if 'offset_x' in kw(n)]
        if not g:
            continue
        gk = kw(g[0])
        p = [n for _, n in calls(pcode(r), 'cg.camera.set_framing') if 'offset_x' in kw(n)]
        good = bool(p) and all(k in kw(p[0]) and near(v, kw(p[0])[k], 0.04) for k, v in gk.items())
        off = S.num(gk['offset_x'])
        fr.append((good, off is not None and abs(off) >= 0.05))
    if fr:
        oc = [g for g, o in fr if o]
        out.append(('off-centre photos: framing right', share(sum(oc), len(oc)), len(oc), 'higher',
                    {'what': 'the cell that sets the framing: face size, height and sideways offset within 0.04 of the script; counted on photos with the face at least 0.05 off centre',
                     'all_photos': {'right': sum(g for g, _ in fr), 'n': len(fr)}}))
    # ---- expressions in full builds
    ex = [r for r in cells if calls(r['s']['gold_code'], 'cg.expr.')]
    if ex:
        ok = 0
        for r in ex:
            g, p = calls(r['s']['gold_code'], 'cg.expr.'), calls(pcode(r), 'cg.expr.')
            ok += len(g) == len(p) and all(a[0] == b[0] and S.same_args(a[1], b[1]) for a, b in zip(g, p))
        out.append(('expressions in full builds: right', share(ok, len(ex)), len(ex), 'higher',
                    {'what': 'cells where the script sets or clears an expression (the photo\'s expression for the look, the face at rest for the read-out and the hand-in)',
                     'whole_cell_right': sum(r['right'] for r in ex)}))
    return out


def eval_rows(res, step, set_name, model):
    t = TL.now()
    return [{'t': t, 'step': step, 'set': set_name, 'metric': m, 'value': v, 'n': n, 'unit': 'share', 'better': b, 'model': model, 'detail': d}
            for m, v, n, b, d in res if n]


def fake_gen(export_dir, damage):
    """evalgen-shaped rows from the export itself: pred = the scripted cell (damage False) or a damaged one."""
    system = open(os.path.join(export_dir, 'system_r3a_code.txt')).read()
    out = []
    for r in CM.load_jsonl(os.path.join(export_dir, 'val.jsonl')):
        tagged = CM.messages(r, system)
        steps = [ti for m, _, ti in tagged if m['role'] == 'assistant']
        for k, (m, loss, ti) in enumerate(tagged):
            if not loss:
                continue
            ctx = [x for x, _, _ in tagged[:k]]
            prev = next((x['content'] for x in reversed(ctx) if x['role'] == 'tool'), '')
            prev = prev if isinstance(prev, str) else ' '.join(y.get('text', '') for y in prev if y.get('type') == 'text')
            u = [x for x in ctx if x['role'] == 'user'][-1]['content']
            u = u if isinstance(u, str) else ' '.join(x.get('text', '') for x in u if x.get('type') == 'text')
            pred = m['content']
            if damage:                               # every scripted repair, tone, read-out and framing call is spoiled; text notes are dropped
                pred = pred.split('<tool_call>')[0] * 0 + pred[pred.index('<tool_call>'):]
                pred = re.sub(r'cg\.measure\.face_points\(image="ref1"\)', 'cg.measure.face_points(image="ref2")', pred)
                pred = re.sub(r'offset_x=[-0-9.]+', 'offset_x=0.5', pred)
                pred = pred.replace('cg.expr.set(', 'cg.expr.blink(')
                if 'not_measured' in prev:
                    pred = pred.replace('cg.', 'cg.show(); cg.', 1)
            out.append({'step': steps.index(ti), 'n_steps': len(steps), 'prev_tool_text': prev[-6000:], 'id': r['id'], 'turn': ti, 'kind': r['kind'], 'family': r['family'],
                        'recovery': r['recovery'], 'person_id': r['person_id'], 'instruction': u, 'gold': m['content'], 'pred': pred + '<|im_end|>', 'hit_cap': False})
    return out


def main():
    global SERVED, SERVED_FROM
    p = argparse.ArgumentParser()
    p.add_argument('--table', default='')          # the face-reading table of the tree the data was built with (scene_server/measure/data/readout_table_v1.json): its served list
    p.add_argument('gen', nargs='*'); p.add_argument('--export', required=True); p.add_argument('--set', default='dev'); p.add_argument('--step', type=int, default=0)
    p.add_argument('--model', default='this run'); p.add_argument('--append', default=''); p.add_argument('--json', default=''); p.add_argument('--selftest', action='store_true')
    a = p.parse_args()
    if a.table:
        t = json.load(open(a.table))
        SERVED = [n for n, sv in zip(t['names'], t['served']) if sv]
        SERVED_FROM = f'{os.path.basename(a.table)} sha256 {hashlib.sha256(open(a.table, "rb").read()).hexdigest()[:12]}'
    ex = CM.load_jsonl(os.path.join(a.export, 'val.jsonl'))
    if a.selftest:
        good = {m: (v, n) for m, v, n, _, _ in score(fake_gen(a.export, False), ex)}
        bad = {m: (v, n, d) for m, v, n, _, d in score(fake_gen(a.export, True), ex)}
        for m in good:
            print(f'{m:46s} perfect {good[m][0]} of n {good[m][1]} | damaged {bad[m][0]}')
        assert all(v == (0.0 if m == 'look-and-fix: false alarms' else 1.0) for m, (v, n) in good.items()), 'a perfect model must score 1 everywhere (0 false alarms)'
        for m in ('read-out used', 'off-centre photos: framing right', 'expressions in full builds: right', 'after a refused measure: goes on as scripted'):
            assert bad[m][0] < 0.5, (m, bad[m][0])
        assert bad['look-and-fix: fault repaired'][2]['says_something'] == 0 and bad['short tasks done right'][0] < good['short tasks done right'][0]
        print('SELFTEST PASS:', len(good), 'rows')
        return
    seen, rows = set(), []
    for f in a.gen:
        for r in CM.load_jsonl(f):
            if (r['id'], r['turn']) not in seen:
                seen.add((r['id'], r['turn'])); rows.append(r)
    ids = {r['id'] for r in ex}
    assert all(r['id'] in ids for r in rows), 'the output holds records that are not in this export'
    res = eval_rows(score(rows, ex), a.step, a.set, a.model)
    for r in res:
        print(f'{r["metric"]:46s} {r["value"]}  n {r["n"]}')
    if a.json:
        json.dump(res, open(a.json, 'w'), indent=1)
    if a.append:
        with open(a.append, 'a') as f:
            f.write(''.join(json.dumps(r) + '\n' for r in res))


if __name__ == '__main__':
    main()
