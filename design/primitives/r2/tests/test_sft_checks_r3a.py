"""Tests of L2a, the R3a SFT data checks (r2/sft_checks_r3a.py; package L2a).

Planted faults (ruling 2): each fault is planted into a clean fixture (l2a_fixture.Fx: 2 full episodes + 4 small
tasks, every derived file regenerated after a semantic fault) and the exact set of failed checks is declared: the
fault's own check, or its own check and 'files' when the exporter refuses it too. A clean fixture passes every check
(test and dry profiles). Also: blocked statuses, the load error, the code check, the report writer (write-once, a pass
report only for a production pass), the R-1 and person-id hygiene of reports, the audit hook, FORBIDDEN_KEYS against
runner/r3a_faces, load_deciders failing closed, the CLI refusals, a fixture on D: with the real D_DATA, and the
processor child (real LFM3 processor; L2A_SKIP_PROCESSOR=1 skips it).

    nice -n 19 PY -I -B design/primitives/r2/tests/test_sft_checks_r3a.py [-k PATTERN]

$L2A_TEST_TMP (a /var/tmp/l2a_* folder) holds the fixtures; unset, each run makes its own new one and removes it at exit.
The tests that build a fixture need the person-block ledger ($CHARGEN_LEDGER, else photoreal/block_ledger.json; the
fixture copies it) and skip without it.
"""
import atexit
import copy
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import unittest.mock

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
if _ROOT not in sys.path:
    sys.path.append(_ROOT)
from testneeds import LFM3_PROCESSOR_FILES, needs_lfm3, needs_modules, require_lfm3  # noqa: E402
require_lfm3()           # l2a_fixture loads r2, which loads only with the LFM3 tokenizer and chat template
if not os.environ.get('L2A_TEST_TMP'):
    # this run's own new folder, never a fixed /var/tmp path (a folder of that name another user made cannot be
    # written); the fixture's folders go inside it, and it is removed at exit
    os.environ['L2A_TEST_TMP'] = tempfile.mkdtemp(prefix='l2a_test_', dir='/var/tmp')
    atexit.register(shutil.rmtree, os.environ['L2A_TEST_TMP'], True)
import l2a_fixture as X  # noqa: E402

M = X.M
if M.ROOT not in sys.path:
    sys.path.insert(0, M.ROOT)
from testneeds import file_reason  # noqa: E402

# Fx.write copies the block ledger ($CHARGEN_LEDGER, else this tree's photoreal/block_ledger.json): the private list of
# person blocks, which this repository does not ship
LEDGER_WHY = None if os.environ.get('CHARGEN_LEDGER') else file_reason(M.LEDGER_REL, 'the person-block ledger')
needs_ledger = unittest.skipIf(LEDGER_WHY is not None, LEDGER_WHY or '')
REL = M.REL_SELF
R2B = X.RUN + '.b2'


def sha(b):
    return X.sha(b)


def result_of(rec, k=-2):
    """The first call's result of a record's k-th turn (the edit turn by default)."""
    return rec['turns'][k]['calls'][0]['result']


def buggy_loss_labels(marker, how):
    """A loss_labels decider with a planted bug on the view whose turns hold marker."""
    def ll(view, system_text):
        ids, labels, info = X.fake_loss_labels(view, system_text)
        if marker in X.canon(view.get('turns')):
            img = X.PL.ME.image_token_id()
            if how == 'unmask_head':
                for j in range(4):
                    labels[j] = ids[j]
            elif how == 'image_loss':
                for j, t in enumerate(ids):
                    if t == img:
                        labels[j] = t
                        break
            elif how == 'drop_last_turn':
                last = max(j for j, x in enumerate(labels) if x != -100)
                j = last
                while j >= 0 and labels[j] != -100:
                    labels[j] = -100
                    j -= 1
            elif how == 'shift_span':          # same count, labels equal their tokens, no special token
                a = next(j for j, x in enumerate(labels) if x != -100)
                b = next(j for j in range(a, len(labels)) if labels[j] == -100)
                labels[a] = -100
                labels[b] = ids[b]
            elif how == 'label_not_token':     # same positions and count; one label is another token id
                a = next(j for j, x in enumerate(labels) if x != -100)
                labels[a] = ids[a] + 1
            elif how == 'raise':
                raise RuntimeError('planted: the mask cannot be made')
        return ids, labels, info
    return ll


def set_manifest(*path, value):
    def h(st, mfst):
        d = mfst
        for k in path[:-1]:
            d = d[k]
        d[path[-1]] = value(d[path[-1]]) if callable(value) else value
    return h


OTHER_ORACLE = 'oracle_r2:0badc0de'


def rec_set(i, fn):
    def h(st, _obj):
        fn(st.records[i], st)
    return h


def swap_small(st, _obj):
    st.records[2], st.records[3] = st.records[3], st.records[2]


def q75(st, _obj):
    res = result_of(st.records[2])
    b = X.jpeg(7777, quality=75)
    st.images[sha(b)] = b
    res['images'][0]['sha256'] = sha(b)


def png(st, _obj):
    res = result_of(st.records[3])
    b = X.jpeg(7778, fmt='PNG')
    st.images[sha(b)] = b
    res['images'][0]['sha256'] = sha(b)


def replace_image_bytes(fx):
    sh = result_of(fx.st.records[2])['images'][0]['sha256']
    p = os.path.join(fx.build_dir, M.IMAGES_DIR, f'{sh}.jpg')
    os.remove(p)
    with open(p, 'xb') as f:
        f.write(X.jpeg(4242))


def extra_image(fx):
    b = X.jpeg(4343)
    with open(os.path.join(fx.build_dir, M.IMAGES_DIR, f'{sha(b)}.jpg'), 'xb') as f:
        f.write(b)


def stray_entry(fx):
    with open(os.path.join(fx.build_dir, M.IMAGES_DIR, 'notes.txt'), 'x') as f:
        f.write('x')


def drop_image(st, shown):
    shown.discard(result_of(st.records[4])['images'][0]['sha256'])


def train_row_marked_test(st, _obj):
    st.rows_small[0]['split'] = 'test'


def plan_keeps_task(st, plan):
    # the plan and the outcome log still list the task, so only the split rule sees the row
    row = st.rows_small[0]
    plan['tasks'].insert(len(st.rows_full), {'task_id': row['id'], 'kind': 'small', 'index': 0, 'spare': False})


def extra_listed_image(st, shown):
    b = X.jpeg(4444)
    st.images[sha(b)] = b
    shown.add(sha(b))


def tokens_plus_one(st, obj):
    if isinstance(obj, dict) and 'lines' in obj:            # the build manifest
        for x in obj['lines']:
            x['n_tokens'] += 1
        obj['max_n_tokens'] += 1
    else:                                                   # the kept manifest
        for x in obj['records']:
            x['n_tokens'] += 1
            obj['offered'][x['record_sha256']] += 1


def resize_stated(st, _obj):
    for it in st.records[0]['turns'][0]['content']:
        if it.get('type') == 'image':
            it['size'] = [48, 64]
            break


def set_person(i, pid, block=None):
    def h(st, _obj):
        r = st.records[i]
        r['meta']['person_id'] = pid
        if block:
            r['meta']['block'] = block
        if r['task']['kind'] == 'small':
            r['server_calls'][0]['args']['face']['id'] = pid
    return h


def same_person(st, _obj):
    pid = st.records[2]['meta']['person_id']
    set_person(3, pid)(st, None)


def mix_counts(st, _obj):
    st.records[2]['task']['family'] = 'skin_edit'
    st.rows_small[0]['family'] = 'skin_edit'


def drop_last_kept(items, outcomes):
    kept, rep = X.fake_select_kept(items, outcomes)
    return kept[:-1], rep


def prompt_seen(st, _obj):
    row = copy.deepcopy(st.rows_small[3])          # skin_edit 000: the row with a history cell
    row.update(id='r3a_test_skin_edit_009', split='test', person_id='dev30409')
    st.test_small.append(row)


def held_image(st, _obj):
    sh = st.records[0]['turns'][0]['content'][1]['sha256']
    st.eval_table['rows'][0]['refs'][0]['image_sha256'] = sh


def empty_held(st, o):
    """Review probe 1b: 1a's prompt and held image, but empty tables and a test list of one train-split row."""
    prompt_seen(st, o)
    held_image(st, o)
    st.eval_table = {}
    st.test_table = {'rows': []}
    st.test_small = [dict(st.test_small[-1], split='train')]


def retable(t, block, k0):
    """A target table moved to another ledger block, its rows' people with it (dev{k0}, dev{k0 + 1}, ...)."""
    t['block'] = block
    for k, x in enumerate(t['rows']):
        x['person_id'] = f'dev{k0 + k}'


def full_test_copy(st, person, index):
    """A copy of the first test episode: another person (same task id) or, with index, another task (same person)."""
    row = copy.deepcopy(st.test_full[0])
    if person is not None:
        row['spec']['meta']['person_id'] = person
    if index is not None:
        row['spec']['task_id'] = f'r3a_test_full_{index:03d}'
        row['index'] = index
    return row


def other_instruction(st, _o):
    """Review S1: a kept small row's instruction is not what its record shows (the rebuilt key finds no row)."""
    rec = next(r for r in st.records if r['task']['kind'] == 'small')
    row = next(x for x in st.rows_small if X.M.row_id(x) == rec['meta']['runner']['task_id'])
    row['instruction'] = 'An instruction the runner never showed.'


def front_in_line(st, _o):
    """Review probe 2: a record's final front (the eval-shot render) is one of its own result images."""
    r = st.records[2]
    r['meta']['runner']['final_front']['sha256'] = result_of(r)['images'][0]['sha256']


def system_r1(st, _o):
    """An R-1 letter in the system text only, with every pin and record following the new text."""
    st.system_text = st.system_text + '\nSize F.\n'
    s = X.sha(st.system_text)
    st.pins['SYSTEM_PINS_R3A'] = {M.SYSTEM_FILE: s}
    for r in st.records:
        r['task']['system']['sha256'] = s


def other_run(st, _o):
    """Every record (and so the run log and the run folders) of another dataset run than plan.json's."""
    for r in st.records:
        r['provenance']['run_id'] = r['provenance']['run_id'].replace(X.RUN, 'r3a-another-run')


def train_task_system(st, lines):
    v = json.loads(lines[1])
    v['task']['system']['sha256'] = '0' * 64
    lines[1] = (json.dumps(v) + '\n').encode('ascii')


def train_reserialize(st, lines):
    lines[1] = (json.dumps(json.loads(lines[1]), sort_keys=True) + '\n').encode('ascii')


def runline_reserialize(st, _obj):
    st.runlines[R2B][0] = json.dumps(json.loads(st.runlines[R2B][0]), sort_keys=True).encode('utf-8')


def remove_kept_manifest(fx):
    os.remove(os.path.join(fx.root, M.KEPT_NAME))


# name: (hooks, fakes setup, overrides of the deciders, profile change, expected failed set)
FAULTS = {
    # ---- files
    'files_train_sha': ({'manifest': set_manifest('files', 'train', 'sha256', value='0' * 64)}, None, {}, None,
                        {'files'}),
    'files_train_reserialized': ({'train': train_reserialize}, None, {}, None, {'files'}),
    'files_runline_differs': ({'runlines': runline_reserialize}, None, {}, None, {'files'}),
    'files_mode_dev': ({'manifest': set_manifest('mode', value='dev')}, None, {}, None, {'files'}),
    'files_pin_differs': ({'manifest': set_manifest('pins', 'LICENCE_TAG_R3A', value='another tag')}, None, {}, None,
                          {'files'}),
    'files_not_for_training': ({'manifest': set_manifest('not_for_training', value=True)}, None, {}, None, {'files'}),
    'files_plan_sha': ({'kept': lambda st, k: k.update(plan_sha256='0' * 64)}, None, {}, None, {'files'}),
    'files_run_log_stale': ({'manifest': set_manifest('inputs', 'run_log_sha256', value='0' * 64)}, None, {}, None,
                            {'files'}),
    'files_code_sha': ({'manifest': set_manifest('code_sha256', REL, value='0' * 64)}, None, {}, None, {'files'}),
    'files_plan_provisional': ({'plan': lambda st, p: p['pins']['PREREG_R3A_SHA256'].update(provisional=True)}, None,
                               {}, None, {'files'}),
    'files_line_count': ({'manifest': set_manifest('files', 'sft', 'lines', value=lambda n: n + 1)}, None, {}, None,
                         {'files'}),
    'files_manifest_line_sha': ({'manifest': lambda st, m: m['lines'][2].update(record_sha256='0' * 64)}, None, {},
                                None, {'files'}),
    'files_pins_provisional': ({'manifest': set_manifest('pins_provisional', value=True)}, None, {}, None, {'files'}),
    'files_model_md5': ({'manifest': set_manifest('model_md5', 'tokenizer.json', value='0' * 32)}, None, {}, None,
                        {'files'}),
    # ---- provenance
    'prov_claude_model': ({'records': rec_set(2, lambda r, st: r['provenance'].update(model='claude-opus-5-5'))},
                          None, {}, None, {'provenance', 'files'}),
    'prov_other_oracle': ({'records': rec_set(2, lambda r, st: r['provenance'].update(model='oracle_r2:0badc0de'))},
                          None, {}, None, {'provenance', 'files'}),
    # every record and run-log row agree on another oracle: only the pin rule (and the exporter) can see it
    'prov_other_oracle_everywhere': ({'records': lambda st, _o: [r['provenance'].update(model=OTHER_ORACLE)
                                                                for r in st.records],
                                      'runlog': lambda st, rows: [x.update(model=OTHER_ORACLE) for x in rows]},
                                     None, {}, None, {'provenance', 'files'}),
    'prov_oracle_pin_vs_blob': ({}, lambda F: F.blob_override.update({M.ORACLE_REL: b'another oracle\n'}), {}, None,
                                {'provenance'}),
    'prov_world': ({'records': rec_set(3, lambda r, st: r['provenance'].update(world='sim2'))}, None, {}, None,
                   {'provenance', 'files'}),
    'prov_tag': ({'records': rec_set(3, lambda r, st: r['provenance'].update(licence_tag='test'))}, None, {}, None,
                 {'provenance', 'files'}),
    'prov_dry_run_id': ({'records': rec_set(4, lambda r, st: r['provenance'].update(run_id=X.DRY_RUN + '.b2'))},
                        None, {}, None, {'provenance'}),
    'prov_dry_run_flag': ({'records': rec_set(5, lambda r, st: r['meta']['runner'].update(dry_run=True))}, None, {},
                          None, {'provenance'}),
    'prov_library_view': ({'records': rec_set(0, lambda r, st: r['meta']['runner'].update(library_view='full'))},
                          None, {}, None, {'provenance'}),
    'prov_groom': ({'records': rec_set(1, lambda r, st: r['meta']['runner'].update(groom_builder='legacy'))}, None,
                   {}, None, {'provenance'}),
    'prov_claim_string': ({'records': rec_set(2, lambda r, st: result_of(r).update(
        text=result_of(r)['text'] + ' (' + X.CLAIM_RUN + ')'))}, None, {}, None, {'provenance'}),
    'prov_evidence_kind': ({'records': rec_set(3, lambda r, st: r.update(undo_evidence=[{'kind': 'measured'}]))},
                           None, {}, None, {'provenance'}),
    'prov_wall_basis': ({'records': rec_set(0, lambda r, st: r['meta']['runner']['timing'].update(
        wall_basis='wall clock'))}, None, {}, None, {'provenance'}),
    'prov_runlog_mode': ({'runlog': lambda st, rows: rows[0].update(mode='r2')}, None, {}, None,
                         {'provenance', 'files'}),
    'prov_writer_mode': ({'records': rec_set(4, lambda r, st: r['meta']['runner'].update(writer_mode='dev'))}, None,
                         {}, None, {'provenance'}),
    'prov_seed': ({'records': rec_set(5, lambda r, st: r['provenance'].update(seed='7'))}, None, {}, None,
                  {'provenance', 'files'}),
    'prov_seed_runlog': ({'records': rec_set(4, lambda r, st: r['provenance'].update(seed=8))}, None, {}, None,
                         {'provenance', 'files'}),
    # ---- mask
    'mask_unmask_head': ({}, None, {'loss_labels': buggy_loss_labels('change number 1', 'unmask_head')}, None,
                         {'mask'}),
    'mask_image_loss': ({}, None, {'loss_labels': buggy_loss_labels('Episode 0', 'image_loss')}, None, {'mask'}),
    'mask_drops_last_turn': ({}, None, {'loss_labels': buggy_loss_labels('Episode 1', 'drop_last_turn')}, None,
                             {'mask'}),
    'mask_shifted_span': ({}, None, {'loss_labels': buggy_loss_labels('change number 0', 'shift_span')}, None,
                          {'mask'}),
    'mask_label_not_token': ({}, None, {'loss_labels': buggy_loss_labels('Episode 1', 'label_not_token')}, None,
                             {'mask'}),
    'mask_planted_problem': ({}, lambda F: setattr(F, 'mask_flag', 'skin edit change number 1'), {}, None, {'mask'}),
    'mask_manifest_loss_count': ({'manifest': lambda st, m: m['lines'][0].update(
        n_loss_tokens=m['lines'][0]['n_loss_tokens'] + 1)}, None, {}, None, {'mask'}),
    # ---- bound
    'bound_over': ({}, None, {}, lambda p: p._replace(token_bound=300), {'bound'}),
    'bound_offered': ({'kept': lambda st, k: k['records'][1].update(n_tokens=k['records'][1]['n_tokens'] + 1)}, None, {},
                      None, {'bound'}),
    'bound_offered_map': ({'kept': lambda st, k: k['offered'].update(
        {k['records'][3]['record_sha256']: k['offered'][k['records'][3]['record_sha256']] + 1})}, None, {}, None,
                          {'bound'}),
    'bound_manifest_n': ({'manifest': lambda st, m: m['lines'][2].update(n_tokens=m['lines'][2]['n_tokens'] + 1)},
                         None, {}, None, {'bound'}),
    'bound_max': ({'manifest': set_manifest('max_n_tokens', value=lambda n: n + 1)}, None, {}, None, {'bound'}),
    'bound_two_counts': ({'kept': tokens_plus_one, 'manifest': tokens_plus_one}, None, {'record_tokens': 'plus_one'},
                         None, {'bound'}),
    # ---- images
    'img_bytes_replaced': ({'written': lambda st, fx: replace_image_bytes(fx)}, None, {}, None, {'images'}),
    'img_extra': ({'written': lambda st, fx: extra_image(fx)}, None, {}, None, {'images'}),
    'img_stray_entry': ({'written': lambda st, fx: stray_entry(fx)}, None, {}, None, {'images'}),
    'img_missing': ({'images': drop_image}, None, {}, None, {'images'}),
    'img_extra_listed': ({'images': extra_listed_image}, None, {}, None, {'images'}),
    'img_q75': ({'records': q75}, None, {}, None, {'images'}),
    'img_png': ({'records': png}, None, {}, None, {'images'}),
    'img_size_stated': ({'records': resize_stated}, None, {}, None, {'images'}),
    'img_processor': ({}, 'proc_plus_one', {}, None, {'images'}),
    'img_manifest_count': ({'manifest': set_manifest('files', 'images', 'count', value=lambda n: n + 1)}, None, {},
                           None, {'images'}),
    # ---- ledger
    'ledger_wrong_block': ({'records': set_person(2, 'dev30600', X.DEV_BLOCK)}, None, {}, None, {'ledger'}),
    'ledger_twice_small': ({'records': same_person}, None, {}, None, {'ledger'}),
    'ledger_other_id': ({'records': rec_set(4, lambda r, st: result_of(r).update(
        text=result_of(r)['text'] + ' like dev30123'))}, None, {}, None, {'ledger'}),
    'ledger_full_face': ({'records': rec_set(0, lambda r, st: r['meta'].update(face_state_sha256=sha('x')))}, None,
                         {}, None, {'ledger'}),
    'ledger_small_face': ({'records': rec_set(5, lambda r, st: r['server_calls'][0]['args']['face'].update(
        sha256=sha('x')))}, None, {}, None, {'ledger'}),
    'ledger_spare': ({'records': set_person(5, 'dev30185')}, None, {}, None, {'ledger'}),
    'ledger_refs_order': ({'records': lambda st, o: st.target_rows[1]['refs'].reverse()}, None, {}, None, {'ledger'}),
    'ledger_meta_block_missing': ({'records': rec_set(3, lambda r, st: r['meta'].update(block=None))}, None, {},
                                  None, {'ledger'}),
    'ledger_meta_block': ({'records': rec_set(2, lambda r, st: r['meta'].update(block='dev30400-dev30509'))}, None,
                          {}, None, {'ledger'}),
    # ---- mix
    'mix_family_mismatch': ({'records': rec_set(2, lambda r, st: r['task'].update(family='skin_edit'))}, None, {},
                            None, {'mix'}),
    'mix_order': ({'records': swap_small}, None, {}, None, {'mix'}),
    'mix_extra_outcome': ({'outcomes': lambda st, o: o.update({'r3a_train_face_delta_002': 'kept'})}, None, {}, None,
                          {'mix'}),
    'mix_rule_a': ({'records': rec_set(3, lambda r, st: result_of(r).update(ok=False))}, None, {}, None, {'mix'}),
    'mix_rule_b': ({'records': rec_set(4, lambda r, st: r['meta']['runner'].update(same=False))}, None, {}, None,
                   {'mix'}),
    'mix_gate_refuses': ({'gate': lambda st, rows: rows.pop()}, None, {}, None, {'mix', 'files'}),
    'files_adult_screen': ({'people': lambda st, rows: rows[3].update(verdict='FAIL')}, None, {}, None, {'files'}),
    'mix_counts': ({'records': mix_counts}, None, {}, None, {'mix'}),
    'mix_select_kept': ({}, None, {'select_kept': drop_last_kept}, None, {'mix'}),
    'mix_kept_counts': ({'kept': lambda st, k: k['counts'].update(offered=k['counts']['offered'] + 1)}, None, {},
                        None, {'mix'}),
    'mix_kept_order': ({'kept': lambda st, k: k['records'].insert(2, k['records'].pop(3))}, None, {}, None, {'mix'}),
    'mix_kept_front': ({'kept': lambda st, k: k['records'][4].update(front_sha256='0' * 64)}, None, {}, None, {'mix'}),
    'mix_plan_mix_sha': ({'plan': lambda st, p: p.update(mix_sha256='0' * 64)}, None, {}, None, {'mix'}),
    'mix_admit_missing': ({'kept': lambda st, k: k['admitted'].pop()}, None, {}, None, {'mix', 'files'}),
    'mix_wrong_split_row': ({'rows': train_row_marked_test, 'plan': plan_keeps_task}, None, {}, None, {'mix'}),
    'mix_full_first': ({'records': lambda st, o: st.records.insert(2, st.records.pop(0))}, None, {}, None, {'mix'}),
    'mix_outcome_order': ({'outcome_lines': lambda st, lines: lines.reverse()}, None, {}, None, {'mix'}),
    # ---- overlap
    'overlap_prompt_seen': ({'rows': prompt_seen}, None, {}, None, {'overlap'}),
    'overlap_held_image': ({'rows': held_image}, None, {}, None, {'overlap'}),
    # ---- r1
    'r1_value': ({'records': rec_set(4, lambda r, st: result_of(r).update(text='an older face'))}, None, {}, None,
                 {'r1'}),
    'r1_key': ({'records': rec_set(5, lambda r, st: result_of(r).update(age='x'))}, None, {}, None, {'r1'}),
    'r1_manifest_key': ({'manifest': set_manifest('age', value=1)}, None, {}, None, {'r1'}),
    'r1_code': ({'records': rec_set(2, lambda r, st: r['turns'][-2]['calls'][0]['args'].update(
        code='old = 1'))}, None, {}, None, {'r1'}),
    # ---- system
    'system_pin': ({'records': lambda st, o: st.pins.update(SYSTEM_PINS_R3A={M.SYSTEM_FILE: '0' * 64})}, None, {},
                   None, {'system'}),
    'system_blob': ({}, lambda F: F.blob_override.update({M.SYSTEM_REL: b'another system text\n'}), {}, None,
                    {'system'}),
    'system_train_task': ({'train': train_task_system}, None, {}, None, {'system', 'files'}),
    'files_plan_system_pin': ({'plan': lambda st, p: p['pins']['SYSTEM_PINS_R3A'].update(
        value={M.SYSTEM_FILE: '0' * 64})}, None, {}, None, {'files'}),
    # ---- fix round 1 (review 17 Nov 15:12): M1, the held-out inputs (any profile, when given)
    # an empty list file is refused on load (jsonl_lines: 'empty'), so 'files' fails and every other check is blocked
    'ovl_test_small_empty': ({'rows': lambda st, o: st.test_small.clear()}, None, {}, None, {'files'}),
    'ovl_test_full_empty': ({'rows': lambda st, o: st.test_full.clear()}, None, {}, None, {'files'}),
    'ovl_test_small_split': ({'rows': lambda st, o: st.test_small[0].update(split='train')}, None, {}, None,
                             {'overlap'}),
    'ovl_test_full_split': ({'rows': lambda st, o: st.test_full[0].update(split='dev')}, None, {}, None, {'overlap'}),
    'ovl_eval_not_object': ({'rows': lambda st, o: setattr(st, 'eval_table', [])}, None, {}, None, {'overlap'}),
    # fix 2: the rows' people move with the block, so only the kind rule (not the row-person rule) sees it
    'ovl_eval_block_kind': ({'rows': lambda st, o: retable(st.eval_table, X.TEST_BLOCK, 30300)}, None, {}, None,
                            {'overlap'}),
    'ovl_test_block_kind': ({'rows': lambda st, o: retable(st.test_table, X.EVAL_BLOCK, 30200)}, None, {}, None,
                            {'overlap'}),
    'ovl_table_no_block': ({'rows': lambda st, o: st.test_table.pop('block')}, None, {}, None, {'overlap'}),
    'ovl_table_no_rows': ({'rows': lambda st, o: st.test_table.update(rows=[])}, None, {}, None, {'overlap'}),
    'ovl_table_row_no_ref': ({'rows': lambda st, o: st.eval_table['rows'][1].update(refs=[{'image_sha256': None}])},
                             None, {}, None, {'overlap'}),     # fix 2 N1: the second row (a first-row-only rule)
    'ovl_table_first_row_no_ref': ({'rows': lambda st, o: st.test_table['rows'][0].update(refs=[])}, None, {}, None,
                                   {'overlap'}),
    # ---- fix round 2 N1: unique ids and (person, kind) pairs; persons of the right blocks
    'ovl_test_small_dup_id': ({'rows': lambda st, o: st.test_small.append(dict(st.test_small[0],
                                                                                person_id='dev30409'))},
                              None, {}, None, {'overlap'}),
    'ovl_test_full_dup_id': ({'rows': lambda st, o: st.test_full.append(full_test_copy(st, 'dev30301', None))}, None,
                             {}, None, {'overlap'}),
    'ovl_test_small_dup_person': ({'rows': lambda st, o: st.test_small[-1].update(
        person_id=st.test_small[0]['person_id'])}, None, {}, None, {'overlap'}),
    'ovl_test_full_dup_person': ({'rows': lambda st, o: st.test_full.append(full_test_copy(st, None, 1))}, None, {},
                                 None, {'overlap'}),
    'ovl_test_small_person_trn': ({'rows': lambda st, o: st.test_small[2].update(person_id='dev30001')}, None, {},
                                  None, {'overlap'}),
    'ovl_test_small_person_bad': ({'rows': lambda st, o: st.test_small[1].update(person_id=None)}, None, {}, None,
                                  {'overlap'}),
    'ovl_test_full_person_eval': ({'rows': lambda st, o: st.test_full[0]['spec']['meta'].update(person_id='dev30201')},
                                  None, {}, None, {'overlap'}),
    # the eval table's second row of a test person; the test table's second row of the OTHER r3a_test block's person
    'ovl_eval_row_person': ({'rows': lambda st, o: st.eval_table['rows'][1].update(person_id='dev30300')}, None, {},
                            None, {'overlap'}),
    'ovl_test_row_other_block': ({'rows': lambda st, o: st.test_table['rows'][1].update(person_id='dev30405')}, None,
                                 {}, None, {'overlap'}),
    'ovl_empty_inputs_1b': ({'rows': empty_held}, None, {}, None, {'overlap'}),
    # S1: the overlap key's positive control
    'ovl_own_key': ({'rows': other_instruction}, None, {}, None, {'overlap'}),
    # M1: the plan's train target table is of the profile's block kind
    'ledger_target_block': ({'rows': lambda st, o: setattr(st, 'target_block', X.EVAL_BLOCK)}, None, {}, None,
                            {'ledger'}),
    # S2: a final front in a line fails
    'img_final_front': ({'records': front_in_line}, None, {}, None, {'images'}),
    # S4: one case per rule no fault exercised
    'prov_claude_in_meta': ({'records': rec_set(3, lambda r, st: r['meta']['runner'].update(
        note='drafted by Claude'))}, None, {}, None, {'provenance'}),
    'r1_system_text': ({'records': system_r1}, None, {}, None, {'r1'}),
    'prov_dataset_run': ({'records': other_run}, None, {}, None, {'provenance'}),
    'img_over_limit': ({}, None, {'image_limit': 1}, None, {'images'}),
    'mix_admit_extra': ({'kept': lambda st, k: k['admitted'].append(dict(
        k['admitted'][0], n=len(k['admitted']), record_sha256=X.sha('not a line')))}, None, {}, None, {'mix'}),
    'prov_out_root': ({'runlog': lambda st, rows: [x.update(out_root=x['out_root'] + '/elsewhere') for x in rows]},
                      None, {}, None, {'provenance'}),
    # NIT: counts are ints, never a float or a bool that compares equal
    'bound_offered_float': ({'kept': lambda st, k: k['offered'].update(
        {k['records'][0]['record_sha256']: float(k['offered'][k['records'][0]['record_sha256']])})}, None, {}, None,
        {'bound'}),
    'mix_counts_float': ({'kept': lambda st, k: k['counts'].update(kept=float(k['counts']['kept']))}, None, {}, None,
                         {'mix'}),
    'bound_manifest_float': ({'manifest': lambda st, m: m['lines'][0].update(n_tokens=float(m['lines'][0]['n_tokens']))},
                             None, {}, None, {'bound'}),
}
# mask_shifted_span, mask_label_not_token, bound_two_counts and img_extra_listed each keep every other count consistent,
# so one rule alone sees them (the mutants of those rules need them).


class Base(unittest.TestCase):
    fx = None

    def tearDown(self):
        X.cleanup(self.fx)

    def make(self, hooks=None, fakes=None, dry=False, **kw):
        self.fx = X.Fx(self.id().split('.')[-1][:60], dry=dry, **kw)
        if fakes == 'proc_plus_one':
            pass
        elif callable(fakes):
            fakes(self.fx.fakes)
        self.fx.write(hooks)
        if fakes == 'proc_plus_one':
            sh = result_of(self.fx.st.records[3])['images'][0]['sha256']
            self.fx.fakes.proc_override[sh] = X.CHAT.image_tokens(*X.SIZE) + 1
        return self.fx

    def run_fault(self, name):
        hooks, fakes, over, prof, want = FAULTS[name]
        fx = self.make(hooks, fakes)
        if over.get('record_tokens') == 'plus_one':
            over = dict(over, record_tokens=lambda rec: fx.fakes.record_tokens(rec) + 1)
        profile = prof(fx.profile) if prof else None
        rep = fx.check(profile, **over)
        got = X.failed(rep)
        self.assertEqual(got, want, f'{name}: {X.statuses(rep)}; '
                                    f'{ {n: c["problems"][:3] for n, c in rep["checks"].items() if n in got ^ want} }')
        self.assertFalse(rep['passed'])
        self.assertFalse(rep['production'])
        return rep


def _fault_test(name):
    def t(self):
        self.run_fault(name)
    t.__name__ = f'test_fault_{name}'
    return t


@needs_ledger
class PlantedFaults(Base):
    pass


for _n in FAULTS:
    setattr(PlantedFaults, f'test_fault_{_n}', _fault_test(_n))


def rename_sft(st, fx):
    """The sft file under another name, the manifest naming it (only production's file-name rule sees it)."""
    bd = fx.build_dir
    os.rename(os.path.join(bd, M.SFT_NAME), os.path.join(bd, 'sft_other.jsonl'))
    mp = os.path.join(bd, M.MANIFEST_NAME)
    with open(mp, encoding='utf-8') as f:
        mfst = json.load(f)
    mfst['files']['sft']['name'] = 'sft_other.jsonl'
    os.remove(mp)
    with open(mp, 'x', encoding='utf-8') as f:
        f.write(json.dumps(mfst, indent=1, sort_keys=True))


def tree_ledger(fx):
    return {'ledger_path': os.path.join(M.ROOT, M.LEDGER_REL)}      # read in place (no copy)


def ledger_copy_elsewhere(fx):
    """The same ledger bytes at another path (on D:, deleted with the fixture): only the path rule sees it."""
    p = os.path.join(fx.d_base, 'ledger_b', 'block_ledger.json')
    os.makedirs(os.path.dirname(p))
    shutil.copyfile(fx.ledger_path, p)
    return {'ledger_path': p}


# Production-like faults (review S4): the fixture under X.PROD_LIKE, which Fx.check swaps in as M.PRODUCTION, so every
# production-only rule runs. name: (hooks, decider overrides or fn(fx) -> overrides, want): want is the exact failed
# set, or ('load', text): a load refusal ('files' fails, the rest blocked) whose problem names text.
PROD_FAULTS = {
    'prod_eval_table_null': ({'inputs': lambda st, i: i.update(eval_target_table=None)}, {},
                             ('load', 'eval_target_table: no {path, sha256} entry')),
    'prod_test_list_null': ({'inputs': lambda st, i: i.update(test_small_tasks=None)}, {},
                            ('load', 'test_small_tasks: no {path, sha256} entry')),
    'prod_target_table_null': ({'plan': lambda st, p: p.update(target_table=None)}, {},
                               ('load', 'target_table: no {path, sha256} entry')),
    'prod_file_names': ({'written': rename_sft}, {}, ('load', "the sft file is not 'sft_")),
    'prod_mix_pin': ({'inputs': lambda st, i: i.update(r3a_mix_sha256='0' * 64)}, {}, {'mix'}),
    'prod_test_quota_small': ({'rows': lambda st, o: st.test_small.pop()}, {}, {'overlap'}),
    'prod_test_quota_full': ({}, {'full_test_n': 2}, {'overlap'}),
    'prod_empty_inputs_1c': ({'rows': empty_held}, {}, {'overlap'}),
    'prod_ledger_override': ({'inputs': lambda st, i: i.update(ledger={'path': st.ledger_path})}, {}, {'ledger'}),
    'prod_ledger_elsewhere': ({}, tree_ledger, {'ledger'}),
    'prod_ledger_copy_elsewhere': ({}, ledger_copy_elsewhere, {'ledger'}),
    'prod_ledger_plan_sha': ({'plan': lambda st, p: p['ledger']['keep'].update(sha256='0' * 64)}, {}, {'ledger'}),
    # fix 2 S1: plan.json's ledger is exactly {source, keep}, each with the ledger's sha256 (P26b writes both)
    'prod_ledger_plan_source_sha': ({'plan': lambda st, p: p['ledger']['source'].update(sha256='0' * 64)}, {},
                                    {'ledger'}),
    'prod_ledger_plan_absent': ({'plan': lambda st, p: p.pop('ledger')}, {}, {'ledger'}),
    'prod_ledger_plan_null': ({'plan': lambda st, p: p.update(ledger=None)}, {}, {'ledger'}),
    'prod_ledger_plan_keep_only': ({'plan': lambda st, p: p['ledger'].pop('source')}, {}, {'ledger'}),
    'prod_ledger_plan_source_only': ({'plan': lambda st, p: p['ledger'].pop('keep')}, {}, {'ledger'}),
    'prod_ledger_plan_extra': ({'plan': lambda st, p: p['ledger'].update(other=dict(p['ledger']['keep']))}, {},
                               {'ledger'}),
    # fix 2 N2: a dry_run marker alone (no not_for_training) on plan.json, the kept manifest or the build manifest
    'prod_dry_stamp_plan': ({'plan': lambda st, p: p.update(dry_run=True)}, {}, {'files'}),
    'prod_dry_stamp_kept': ({'kept': lambda st, k: k.update(dry_run=1)}, {}, {'files'}),
    'prod_dry_stamp_manifest': ({'manifest': lambda st, m: m.update(dry_run='false')}, {}, {'files'}),
    # 17 Nov: the provisional and frozen licence tags are one value, so production refuses each record dry marker in
    # provenance, beside the dataset-run rule (dry records of a dry dataset run: the run's own prefix is files')
    'prod_dry_run_flag': ({'records': rec_set(5, lambda r, st: r['meta']['runner'].update(dry_run=True))}, {},
                          {'provenance'}),
    'prod_dry_run_flag_one': ({'records': rec_set(2, lambda r, st: r['meta']['runner'].update(dry_run=1))}, {},
                              {'provenance'}),
    'prod_dry_run_flag_zero': ({'records': rec_set(1, lambda r, st: r['meta']['runner'].update(dry_run=0))}, {},
                               {'provenance'}),
    'prod_dry_run_id': ({}, {}, {'provenance', 'files'}, {'run': X.DRY_RUN}),
}


@needs_ledger
class ProductionFaults(Base):
    """Each fault, built under X.PROD_LIKE (swapped in as M.PRODUCTION for the call), fails exactly as stated. Most
    are production-only rules; the dry markers (prod_dry_*) are refused by the TEST profile too, which mirrors
    production there. No test here runs the same build under TEST."""

    def run_prod(self, name):
        hooks, over, want, *fx_kw = PROD_FAULTS[name]
        fx = self.make(hooks, prod=True, **(fx_kw[0] if fx_kw else {}))
        over = over(fx) if callable(over) else over
        rep = fx.check(**over)
        got = X.failed(rep)
        if isinstance(want, tuple):
            self.assertEqual(got, {'files'}, f'{name}: {X.statuses(rep)}')
            self.assertTrue(any(want[1] in p for p in rep['checks']['files']['problems']),
                            f"{name}: {rep['checks']['files']['problems'][:3]}")
        else:
            self.assertEqual(got, want, f'{name}: {X.statuses(rep)}; '
                                        f'{ {n: c["problems"][:3] for n, c in rep["checks"].items() if n in got ^ want} }')
        self.assertFalse(rep['passed'])
        self.assertFalse(rep['production'])
        return rep


def _prod_test(name):
    def t(self):
        self.run_prod(name)
    t.__name__ = f'test_prod_{name}'
    return t


for _n in PROD_FAULTS:
    setattr(ProductionFaults, f'test_prod_{_n}', _prod_test(_n))


@needs_ledger
class Clean(Base):
    def test_production_like_clean_passes(self):
        fx = self.make(prod=True)
        rep = fx.check()
        self.assertTrue(rep['passed'], {n: c['problems'][:3] for n, c in rep['checks'].items() if c['problems']})
        self.assertTrue(rep['production'])
        # fix 2 S2: production's own numbers (PROD_LIKE replaces n_full, n_small and min_lines, so pin them here)
        self.assertEqual(M.PRODUCTION, M.Profile('production', 'r3a', 'r3a_trn', 'train', 100, 150, 'R3A_MIX', 250,
                                                 16000))
        self.assertEqual(M.DRY, M.Profile('dry', 'dry', 'r3a_dev', 'dev', None, None, None, 10, 16000))
        self.assertEqual(M.TOKEN_BOUND, 16000)
        self.assertEqual(X.PROD_LIKE.token_bound, 16000)
        self.assertIsNot(X.PROD_LIKE, M.PRODUCTION)       # the swap lasts for the call only
        self.assertEqual(M.PROD_LEDGER, os.path.join(M.ROOT, M.LEDGER_REL))

    def test_the_real_dry_profile_needs_ten_lines(self):
        fx = self.make(dry=True)
        self.assertEqual(M.DRY.min_lines, 10)
        rep = fx.check(M.DRY)
        self.assertEqual(X.failed(rep), {'mix'})
        self.assertTrue(any('fewer than 10' in p for p in rep['checks']['mix']['problems']))

    def test_clean_passes(self):
        fx = self.make()
        rep = fx.check()
        self.assertTrue(rep['passed'], X.statuses(rep))
        self.assertEqual(set(X.statuses(rep).values()), {'passed'})
        self.assertFalse(rep['production'])
        self.assertTrue(rep['not_for_training'])
        self.assertEqual(rep['totals']['lines'], 6)
        self.assertEqual(rep['checks']['overlap']['counts']['held_out_images'], 4)
        self.assertEqual(rep['checks']['overlap']['counts']['test_small'], 6)
        self.assertEqual(rep['checks']['overlap']['counts']['test_prompt_key_duplicates'], 0)
        self.assertEqual(rep['checks']['images']['counts']['checked'], 10)
        self.assertEqual(rep['checks']['mix']['counts']['families'], {'face_delta': 2, 'skin_edit': 2})
        for n in M.CHECKS:
            self.assertEqual(rep['checks'][n]['source'], M.SOURCES[n])
        path, rsha = M.write_report(rep, fx.root, 'b1')
        self.assertEqual(os.path.basename(path), 'test_report.json')
        with open(path, 'rb') as f:
            self.assertEqual(sha(f.read()), rsha)
        with open(os.path.join(os.path.dirname(path), 'SHA256SUMS')) as f:
            self.assertEqual(f.read(), f'{rsha}  test_report.json\n')

    def test_dry_clean_passes(self):
        fx = self.make(dry=True)
        rep = fx.check()
        self.assertTrue(rep['passed'], {n: c['problems'][:3] for n, c in rep['checks'].items() if c['problems']})
        self.assertEqual(rep['profile'], 'dry')
        self.assertTrue(rep['not_for_training'])
        path, _ = M.write_report(rep, fx.root, 'b1')
        self.assertEqual(os.path.basename(path), 'dry_report.json')

    def test_dry_needs_every_marker(self):
        fx = self.make({'records': rec_set(0, lambda r, st: r['meta']['runner'].update(dry_run=False))}, dry=True)
        self.assertEqual(X.failed(fx.check()), {'provenance'})

    def test_dry_manifest_unstamped(self):
        fx = self.make({'manifest': lambda st, m: m.pop('not_for_training')}, dry=True)
        self.assertEqual(X.failed(fx.check()), {'files'})

    def test_dry_build_under_production_rules(self):
        fx = self.make(dry=True)
        rep = fx.check(X.TEST._replace(block_kind='r3a_dev', split='dev', n_full=None, n_small=None, mix=None,
                                       min_lines=1))
        self.assertEqual(X.failed(rep), {'files', 'provenance'})

    def test_full_text_match_is_reported_only(self):
        def same_text(st, _o):
            st.test_full[0]['spec']['opening'][0]['user'][0]['text'] = st.records[0]['turns'][0]['content'][0]['text']
        fx = self.make({'rows': same_text})
        rep = fx.check()
        self.assertTrue(rep['passed'], X.statuses(rep))
        self.assertEqual(rep['checks']['overlap']['counts']['full_text_matches'], 1)

    def test_a_person_with_one_small_and_one_full_test_task_passes(self):
        fx = self.make({'rows': lambda st, o: st.test_small[0].update(
            person_id=st.test_full[0]['spec']['meta']['person_id'])})
        rep = fx.check()
        self.assertTrue(rep['passed'], X.statuses(rep))

    def test_duplicate_test_prompt_keys_are_counted_only(self):
        def same_key(st, _o):
            for x in st.test_small[1:3]:
                x.update(history=st.test_small[0]['history'], instruction=st.test_small[0]['instruction'])
        fx = self.make({'rows': same_key})
        rep = fx.check()
        self.assertTrue(rep['passed'], X.statuses(rep))
        self.assertEqual(rep['checks']['overlap']['counts']['test_prompt_key_duplicates'], 2)

    def test_instruction_only_match_is_reported_only(self):
        def same_instr(st, _o):
            st.test_small[0]['instruction'] = st.records[5]['turns'][-3]['content']
            st.test_small[0]['history'] = [{'cell': 'something else'}]
        fx = self.make({'rows': same_instr})
        rep = fx.check()
        self.assertTrue(rep['passed'], X.statuses(rep))
        self.assertEqual(rep['checks']['overlap']['counts']['instruction_only_matches'], 1)


UNUSUAL_CODE = ('x = "\u00e9 \u00fc \u2014 \u6f22\u5b57"\n\tprint(x)  ', 'a = 1\r\nb = 2', 'e = "\U0001f642"',
                'f()\n', '  g( 1 ,2 )  \n\n', 'h = "<tool_call>"')


class RoundTrip(Base):
    @needs_ledger
    def test_unusual_code_decodes_exactly(self):
        """The mask check's own invariant (the loss runs decode to the markup + <|im_end|>) holds on code with
        non-ASCII text, tabs, CR LF, an emoji, leading and trailing blanks and a markup-like string."""
        def unusual(st, _o):
            for i, rec in enumerate(st.records):
                rec['turns'][-2]['calls'][0]['args']['code'] = UNUSUAL_CODE[i % len(UNUSUAL_CODE)]
        fx = self.make({'records': unusual})
        rep = fx.check()
        self.assertTrue(rep['passed'], {n: c['problems'][:3] for n, c in rep['checks'].items() if c['problems']})

    def test_q90_tables_are_the_ijg_standard(self):
        """The q90 reference is a fresh PIL encode (ruling 10). On this laptop it equals libjpeg's standard tables
        scaled to quality 90 (natural order), so a box whose libjpeg(-turbo) keeps the IJG tables gives the same."""
        lum = [16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56, 14, 17,
               22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92, 49, 64, 78,
               87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99]
        chr_ = [17, 18, 24, 47, 99, 99, 99, 99, 18, 21, 26, 66, 99, 99, 99, 99, 24, 26, 56, 99, 99, 99, 99, 99, 47, 66,
                99, 99, 99, 99, 99, 99] + [99] * 32
        scale = 200 - 2 * 90
        want = {k: [min(255, max(1, (v * scale + 50) // 100)) for v in t] for k, t in ((0, lum), (1, chr_))}
        self.assertEqual(M.Run.q90_tables(), want)


@needs_ledger
class Statuses(Base):
    def test_a_mask_failure_blocks_bound_and_images(self):
        fx = self.make()
        rep = fx.check(loss_labels=buggy_loss_labels('Episode 1', 'raise'))
        st = X.statuses(rep)
        self.assertEqual(X.failed(rep), {'mask'})
        self.assertEqual((st['bound'], st['images']), ('blocked', 'blocked'))
        self.assertEqual(rep['checks']['bound']['blocked_by'], ['mask'])
        self.assertEqual(rep['checks']['images']['blocked_by'], ['mask'])
        self.assertFalse(rep['passed'])

    def test_a_load_error_blocks_every_check_but_code(self):
        fx = self.make({'written': lambda st, fx: remove_kept_manifest(fx)})
        rep = fx.check()
        st = X.statuses(rep)
        self.assertEqual(st['files'], 'failed')
        self.assertEqual(st['code'], 'passed')
        self.assertEqual({st[n] for n in M.CHECKS if n not in ('files', 'code')}, {'blocked'})
        self.assertIn('kept_manifest', rep['checks']['files']['problems'][0])

    def test_a_crashing_check_fails(self):
        fx = self.make()
        rep = fx.check(stratum_of=None)               # caught inside the bound check
        self.assertEqual(X.failed(rep), {'bound'})

        def boom(_s):
            raise RuntimeError('planted')
        rep = fx.check(r1_hits=boom)                  # not caught by the check: run() fails it (fail closed)
        self.assertEqual(X.failed(rep), {'r1'})
        self.assertIn('the check crashed', rep['checks']['r1']['problems'][0])
        self.assertFalse(rep['passed'])

    def test_an_export_refusal_is_named(self):
        fx = self.make({'records': rec_set(2, lambda r, st: r['provenance'].update(model='claude-opus-5-5'))})
        probs = fx.check()['checks']['files']['problems']
        self.assertTrue(any(p.startswith('export_file refused the sft file') for p in probs), probs)

    def test_a_tampered_task_list_is_a_load_error(self):
        def tamper(st, fx):
            p = os.path.join(fx.base, 'lists', 'small_rows.jsonl')
            with open(p, 'ab') as f:
                f.write(b'{"id": "x"}\n')
        fx = self.make({'written': tamper})
        rep = fx.check()
        self.assertEqual(X.failed(rep), {'files'})
        self.assertIn('task_list_small', rep['checks']['files']['problems'][0])

    def test_duplicate_json_keys_are_a_load_error(self):
        def dup(st, fx):
            p = os.path.join(fx.base, 'inputs.json')
            with open(p, 'rb') as f:
                b = f.read()
            os.remove(p)
            with open(p, 'xb') as f:
                f.write(b[:-1] + b', "r3a_mix_sha256": "x"}')
        fx = self.make({'written': dup})
        self.assertEqual(X.failed(fx.check()), {'files'})


class Code(Base):
    def run_code(self, profile, blob=None, commit=X.COMMIT, build=None):
        fx = self.fx or self.make()
        D = fx.deciders(blob=blob or fx.fakes.blob)
        run = M.Run(fx.build_dir, commit, profile, D, fx.inputs_path)
        run.B = build
        r = M.Result('code')
        run.check_code(r)
        return r, run

    @needs_ledger
    def test_production_refuses_a_file_that_differs_from_the_commit(self):
        r, _ = self.run_code(M.PRODUCTION, blob=lambda c, rel: b'other bytes')
        self.assertEqual(r.status(), 'failed')
        self.assertIn(REL, r.problems[0])

    @needs_ledger
    def test_production_passes_files_equal_to_the_commit(self):
        r, run = self.run_code(M.PRODUCTION)
        self.assertEqual(r.status(), 'passed', r.problems)
        with open(os.path.join(M.ROOT, REL), 'rb') as f:
            self.assertEqual(run.code_shas, {REL: sha(f.read())})

    @needs_ledger
    def test_production_refuses_a_bad_commit(self):
        r, _ = self.run_code(M.PRODUCTION, commit='HEAD')
        self.assertEqual(r.status(), 'failed')

    @needs_ledger
    def test_production_refuses_snapshot_inputs(self):
        fx = self.make()
        D = fx.deciders(inputs_mode='frozen')
        run = M.Run(fx.build_dir, X.COMMIT, M.PRODUCTION, D, fx.inputs_path)
        r = M.Result('code')
        run.check_code(r)
        self.assertEqual(r.status(), 'failed')

    @needs_ledger
    def test_production_refuses_a_manifest_of_another_commit(self):
        fx = self.make()
        B = type('B', (), {'manifest': {'commit': '1' * 40}})()
        r, _ = self.run_code(M.PRODUCTION, build=B)
        self.assertEqual(r.status(), 'failed')

    @needs_ledger
    def test_dry_records_dirty_files(self):
        r, _ = self.run_code(M.DRY, blob=lambda c, rel: None)
        self.assertEqual(r.status(), 'passed')
        self.assertEqual(r.counts['dirty_files'], [REL])

    def test_tree_code_files_lists_this_module(self):
        files = M.tree_code_files()
        self.assertIn(REL, files)
        self.assertIn(M.REL_CHILD, files)
        self.assertIn(M.EPISODE_REL, files)
        self.assertTrue(all(not os.path.isabs(f) for f in files))


class Reports(Base):
    def prod_report(self):
        return {'schema': M.SCHEMA, 'profile': 'production', 'mode': 'r3a', 'passed': True, 'production': True,
                'checks': {n: {'status': 'passed'} for n in M.CHECKS}}

    def test_pass_report_only_for_a_production_pass(self):
        d = X.new_dir('reports')
        self.fx = type('F', (), {'base': d, 'top': X.TEST_ROOT})()
        path, rsha = M.write_report(self.prod_report(), d, 'b1')
        self.assertEqual(os.path.basename(path), 'pass_report.json')
        self.assertEqual(os.stat(path).st_mode & 0o777, 0o444)
        for bad in (dict(self.prod_report(), production=False), dict(self.prod_report(), mode='dry'),
                    dict(self.prod_report(), not_for_training=True)):
            with self.assertRaises(ValueError):
                M.write_report(bad, d, 'b1')
        failing = dict(self.prod_report(), passed=False, production=False)
        self.assertEqual(os.path.basename(M.write_report(failing, d, 'b1')[0]), 'fail_report.json')
        dry = dict(self.prod_report(), profile='dry', mode='dry', production=False, not_for_training=True)
        self.assertEqual(os.path.basename(M.write_report(dry, d, 'b1')[0]), 'dry_report.json')
        self.assertEqual(sorted(os.listdir(os.path.join(d, 'l2a', 'b1'))), ['0001', '0002', '0003'])

    def test_write_once_never_overwrites(self):
        d = X.new_dir('wonce')
        self.fx = type('F', (), {'base': d, 'top': X.TEST_ROOT})()
        p = os.path.join(d, 'x.json')
        M.write_once(p, b'1')
        with self.assertRaises(FileExistsError):
            M.write_once(p, b'2')
        with open(p, 'rb') as f:
            self.assertEqual(f.read(), b'1')
        self.assertEqual([n for n in os.listdir(d) if n.endswith('.tmp')], [])

    def test_report_names(self):
        self.assertEqual(M.report_name({'passed': False, 'profile': 'production'}), 'fail_report.json')
        self.assertEqual(M.report_name({'passed': True, 'profile': 'test'}), 'test_report.json')
        self.assertEqual(M.report_name({'passed': True, 'profile': 'other'}), 'fail_report.json')

    @needs_ledger
    def test_reports_hold_no_person_id_and_no_label_word(self):
        for name in ('ledger_wrong_block', 'ledger_other_id', 'r1_value', 'r1_key', 'ledger_spare', 'prov_claim_string'):
            rep = self.run_fault(name)
            text = M.canon(rep)
            self.assertIsNone(M.PERSON_ID.search(text), name)
            self.assertNotIn('older', text)
            self.assertNotIn(X.CLAIM_RUN, text)
            X.cleanup(self.fx)
            self.fx = None


class Guards(unittest.TestCase):
    def test_forbidden_keys_are_r3a_faces(self):
        import ast
        with open(os.path.join(M.ROOT, 'runner', 'r3a_faces.py'), encoding='utf-8') as f:
            tree = ast.parse(f.read())
        got = [ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
               and any(isinstance(t, ast.Name) and t.id == 'FORBIDDEN_KEYS' for t in n.targets)]
        self.assertEqual(got, [M.FORBIDDEN_KEYS])

    def test_refused_paths(self):
        for p in ('/x/presets_meta.json', '/x/u9_labels/a', '/x/quarantine/y', '/x/identities/PR_1',
                  '/data/other_private/z', '/home/u/private/other_project/a'):
            self.assertTrue(M.refused_path(p), p)
        for p in ('/x/presets_meta.json.bak', '/x/plan.json', '/data/chargen_data/x'):
            self.assertFalse(M.refused_path(p), p)

    def test_audit_hook_refuses_a_label_open_in_a_child(self):
        d = tempfile.mkdtemp(prefix='hook_', dir=X.tmp_root())
        try:
            code = ('import importlib.util, sys, os\n'
                    f'R2 = {X.R2!r}\n'
                    "s = importlib.util.spec_from_file_location('r2', R2 + '/__init__.py', "
                    'submodule_search_locations=[R2])\n'
                    "m = importlib.util.module_from_spec(s); sys.modules['r2'] = m; s.loader.exec_module(m)\n"
                    "M = importlib.import_module('r2.sft_checks_r3a')\n"
                    'M.install_audit_hook()\n'
                    f"p = os.path.join({d!r}, 'presets_meta.json')\n"
                    'try:\n    open(p, "w")\n    print("OPENED")\nexcept PermissionError:\n    print("REFUSED")\n')
            r = subprocess.run([sys.executable, '-I', '-B', '-c', code], capture_output=True, text=True, timeout=300,
                               cwd=d, env=dict(os.environ, CHARGEN_LAPTOP='1'))
            self.assertIn('REFUSED', r.stdout, r.stderr[-2000:])
            self.assertFalse(os.path.exists(os.path.join(d, 'presets_meta.json')))
        finally:
            shutil.rmtree(d, ignore_errors=True)

    def test_load_deciders_fails_closed(self):
        have = all(os.path.isfile(os.path.join(X.R2, f)) for f in ('loss_labels_r3a.py', 'sft_r3a.py',
                                                                    'families_r3a.py'))
        if not have:
            with self.assertRaises(M.DeciderMissing):
                M.load_deciders()
            return
        # fix 2: R2i-a and R2g-a are on main, so the real deciders load, and hiding any one module of
        # theirs still fails closed
        D = M.load_deciders(profile=M.DRY)
        self.assertIsInstance(D, M.Deciders)
        self.assertTrue(M.is_int(D.full_test_n))
        for gone in ('r2.families_r3a', 'r2.sft_r3a', 'r2.loss_labels_r3a'):
            with unittest.mock.patch.dict(sys.modules, {gone: None}):
                with self.assertRaises(M.DeciderMissing, msg=gone):
                    M.load_deciders(profile=M.DRY)

    def test_deciders_need_every_name(self):
        fx = X.Fx('names')
        try:
            kw = dict(fx.deciders().__dict__)
            kw.pop('gate')
            with self.assertRaises(M.DeciderMissing):
                M.Deciders(**kw)
            with self.assertRaises(M.DeciderMissing):
                M.Deciders(**dict(fx.deciders().__dict__, extra=1))
        finally:
            X.cleanup(fx)

    def test_the_d_test_root_override_stays_in_an_agent_tmp_package(self):
        code = f'import sys; sys.path.insert(0, {HERE!r}); import l2a_fixture as X; print(X.D_TEST_ROOT)'

        def child(v):
            env = dict(os.environ, L2A_D_TEST_ROOT=v, L2A_SKIP_PROCESSOR='1')
            return subprocess.run([sys.executable, '-I', '-B', '-c', code], capture_output=True, text=True,
                                  timeout=300, env=env, cwd=X.tmp_root())
        ok = child('/data/chargen_data/agent_tmp/rv_l2a/test_tmp')
        self.assertEqual(ok.returncode, 0, ok.stderr[-500:])
        self.assertEqual(ok.stdout.strip(), '/data/chargen_data/agent_tmp/rv_l2a/test_tmp')
        for bad in ('/data/chargen_data/agent_tmp', '/data/chargen_data/other', '/var/tmp/l2a_x',
                    '/data/chargen_data/agent_tmp/l2a/../../x'):
            r = child(bad)
            self.assertNotEqual(r.returncode, 0, bad)
            self.assertIn('L2A_D_TEST_ROOT', r.stderr, bad)

    @needs_ledger
    def test_the_ledger_copy_is_on_d_or_the_test_skips(self):
        """COMMON_RULES addendum 1: the real-ledger copy lies on D: (realpath, st_dev) and is deleted; without D: the
        fixture skips instead of writing it elsewhere."""
        fx = X.Fx('ledger_on_d')
        try:
            fx.write()
            p = get_ledger_path(fx)
            self.assertTrue(os.path.realpath(p).startswith(X.d_root() + os.sep))
            self.assertEqual(os.path.dirname(X.d_root()), X.D_TEST_ROOT)
            self.assertEqual(os.stat(p).st_dev, os.stat('/data').st_dev)
            self.assertNotEqual(os.stat(p).st_dev, os.stat('/').st_dev)
        finally:
            X.cleanup(fx)
        self.assertFalse(os.path.exists(fx.d_base))
        fx2 = X.Fx('ledger_no_d')
        try:
            with unittest.mock.patch('os.path.ismount', return_value=False):
                with self.assertRaises(unittest.SkipTest):
                    fx2.write()
            self.assertEqual([n for n in os.listdir(X.d_root()) if n.startswith('ledger_no_d')], [])
        finally:
            X.cleanup(fx2)

    def test_strict_json(self):
        for bad in (b'{"a": 1, "a": 2}', b'{"a": NaN}', b'\xef\xbb\xbf{}', b'{"a": Infinity}', b'\xff'):
            with self.assertRaises(M.LoadError):
                M.loads_strict(bad, 'x')
        for bad in (b'', b'{}', b'{}\r\n', b'{}\n\n{}\n'):
            with self.assertRaises(M.LoadError):
                M.jsonl_lines(bad, 'x')
        self.assertEqual(M.jsonl_lines(b'{}\n{"a":1}\n', 'x'), [b'{}', b'{"a":1}'])

    def test_the_stray_check_sees_only_this_runs_own_root(self):
        """Fix 2: another run's /var/tmp/l2a_* folder that appears mid-call is not this run's stray; a
        folder left in this run's own root is."""
        made = []

        def another_run():
            made.append(tempfile.mkdtemp(prefix='l2a_x_', dir='/var/tmp'))      # what a second suite would make
            return 'out'
        try:
            out, left = X.call_leaving(another_run)
        finally:
            for d in made:
                shutil.rmtree(d, ignore_errors=True)
        self.assertEqual((out, left), ('out', set()))
        own = os.path.join(X.tmp_root(), 'left_behind')
        try:
            _out, left = X.call_leaving(lambda: os.mkdir(own))
            self.assertEqual(left, {'left_behind'})
        finally:
            shutil.rmtree(own, ignore_errors=True)

    def test_each_run_has_its_own_roots_removed_at_exit(self):
        """Fix 2: a second run (a child importing the fixture) gets other folders than this run's, under the same
        parents, and they are gone when it exits."""
        code = (f'import sys; sys.path.insert(0, {HERE!r}); import l2a_fixture as X; '
                'print(X.TEST_ROOT); print(X.tmp_root())')
        r = subprocess.run([sys.executable, '-I', '-B', '-c', code], capture_output=True, text=True, timeout=300,
                           env=dict(os.environ, L2A_SKIP_PROCESSOR='1'), cwd=X.tmp_root())
        self.assertEqual(r.returncode, 0, r.stderr[-500:])
        fx_root, tmp = r.stdout.split()
        self.assertEqual(os.path.dirname(fx_root), X.TEST_TMP)
        self.assertEqual(os.path.dirname(tmp), '/var/tmp')
        self.assertTrue(os.path.basename(tmp).startswith('l2a_run'))
        self.assertNotIn(fx_root, (X.TEST_ROOT, X._RUNS.get('fx')))
        self.assertNotEqual(tmp, X.tmp_root())
        self.assertFalse(os.path.exists(fx_root))
        self.assertFalse(os.path.exists(tmp))

    def test_read_nofollow_refuses_a_symlink(self):
        d = tempfile.mkdtemp(prefix='link_', dir=X.tmp_root())
        try:
            with open(os.path.join(d, 'a'), 'w') as f:
                f.write('x')
            os.symlink(os.path.join(d, 'a'), os.path.join(d, 'b'))
            self.assertEqual(M.read_nofollow(os.path.join(d, 'a')), b'x')
            with self.assertRaises(OSError):
                M.read_nofollow(os.path.join(d, 'b'))
        finally:
            shutil.rmtree(d, ignore_errors=True)

    def test_image_set_sha(self):
        a, b = 'a' * 64, 'b' * 64
        self.assertEqual(M.image_set_sha256([b, a]), sha(f'{a}\n{b}\n'.encode()))

    def cli(self, argv):
        # main() installs the audit hook first; the hook stays for the life of a process, so it is a no-op here
        # (test_audit_hook_refuses_a_label_open_in_a_child covers the real one)
        # each caller expects a refusal: going past it (loading the deciders, writing a report) fails the test, so
        # a broken refusal never writes under /data/chargen_data/x/ whether or not the deciders are on main
        err = io.StringIO()

        def past(*_a, **_k):
            raise AssertionError('main() went past its refusal')
        with unittest.mock.patch.object(M, 'install_audit_hook', lambda: None), \
                unittest.mock.patch.object(M, 'load_deciders', past), \
                unittest.mock.patch.object(M, 'write_report', past), \
                unittest.mock.patch.object(sys, 'stderr', err):
            rc = M.main(argv)
        self.err = err.getvalue()
        return rc

    def test_cli_refuses_production_without_a_commit_or_with_a_pins_file(self):
        why = 'L2a refused: production needs --commit and takes no --pins-file'
        for extra in ([], ['--commit', '0' * 40, '--pins-file', '/x.py']):
            self.assertEqual(self.cli(['check', '--build', '/data/chargen_data/x/sft/b', '--mode', 'r3a',
                                       '--inputs', '/nonexistent'] + extra), 2)
            self.assertIn(why, self.err, extra)       # fix 2 N4: the refusal itself, not a later exit 2

    def test_cli_refuses_a_ledger_override_in_production(self):
        with unittest.mock.patch.dict(os.environ, {'CHARGEN_LEDGER': '/var/tmp/l2a_other_ledger.json'}):
            rc = self.cli(['check', '--build', '/data/chargen_data/x/sft/b', '--mode', 'r3a', '--inputs',
                           '/nonexistent', '--commit', '0' * 40])
        self.assertEqual(rc, 2)
        self.assertIn("L2a refused: production reads only this tree's ledger ($CHARGEN_LEDGER is set)", self.err)

    def test_cli_refuses_a_build_off_d(self):
        self.assertEqual(self.cli(['check', '--build', '/var/tmp/l2a_x/sft/b', '--mode', 'dry',
                                   '--inputs', '/nonexistent', '--commit', '0' * 40]), 2)
        self.assertIn('L2a refused: the build is not under', self.err)


@needs_ledger
class OnD(Base):
    """A fixture on D: with the real D_DATA (L2a's own location rule)."""

    def test_on_d_clean_passes(self):
        fx = self.make(on_d=True)
        rep = fx.check()
        self.assertTrue(rep['passed'], X.statuses(rep))

    def test_a_build_off_d_is_refused(self):
        fx = self.make()
        rep = M.Run(fx.build_dir, X.COMMIT, fx.profile, fx.deciders(), fx.inputs_path).run()
        self.assertEqual(X.failed(rep), {'files'})
        self.assertIn('/data/chargen_data', rep['checks']['files']['problems'][0])


@unittest.skipIf(os.environ.get('L2A_SKIP_PROCESSOR') == '1', 'L2A_SKIP_PROCESSOR=1')
class Processor(unittest.TestCase):
    """The real processor child (ruling 1): the LFM3 processor's count equals chat.image_tokens."""

    @needs_modules(('torch', 'torchvision', 'transformers'), 'pip install -r requirements-torch.txt')
    @needs_lfm3(LFM3_PROCESSOR_FILES)
    def test_child_counts_equal_chat_image_tokens(self):
        d = tempfile.mkdtemp(prefix='proc_', dir=X.tmp_root())
        try:
            items = {}
            for seed, size in ((1, [384, 512]), (2, [256, 256])):
                b = X.jpeg(seed, size)
                p = os.path.join(d, f'{sha(b)}.jpg')
                with open(p, 'wb') as f:
                    f.write(b)
                items[sha(b)] = p
            # fix 2: the child's folder goes in this run's own root, and only that root is checked for strays
            out, left = X.call_leaving(lambda: M.processor_counts(X.INP.model_dir(), items, tmp_root=X.tmp_root()))
            from PIL import Image
            for s, p in items.items():
                with Image.open(p) as im:
                    self.assertEqual(out['counts'][s], X.CHAT.image_tokens(*im.size))
            self.assertEqual(sorted(out['counts'].values()), sorted({X.CHAT.image_tokens(384, 512),
                                                                     X.CHAT.image_tokens(256, 256)}))
            self.assertEqual(out['model_pins'], M_child().MODEL_PINS)
            self.assertEqual(left, set())
        finally:
            shutil.rmtree(d, ignore_errors=True)

    def test_child_refuses_without_isolation(self):
        never = os.path.join(X.tmp_root(), 'never.json')
        r = subprocess.run([sys.executable, '-B', M.CHILD, '--model', X.INP.model_dir(), '--list', '/nonexistent',
                            '--out', never], capture_output=True, text=True, timeout=300,
                           env={'PATH': os.environ.get('PATH', '/usr/bin:/bin')}, cwd=X.tmp_root())
        self.assertEqual(r.returncode, 2, r.stderr[-1000:])
        self.assertIn('python -I', r.stderr)
        self.assertFalse(os.path.exists(never))

    @needs_lfm3(LFM3_PROCESSOR_FILES)
    def test_model_pins_refuse_a_changed_or_extra_file(self):
        C = M_child()
        d = tempfile.mkdtemp(prefix='pins_', dir=X.tmp_root())
        try:
            with open(os.path.join(d, 'config.json'), 'w') as f:
                f.write('{}')
            extra = ('extra.py', 'preprocessor_config.json', 'special_tokens_map.json', 'added_tokens.json',
                     'merges.txt')
            for n in extra + ('README.md', 'model.safetensors'):
                with open(os.path.join(d, n), 'w') as f:
                    f.write('')
            probs = C.model_problems(d)
            self.assertTrue(any('config.json' in p and 'sha256' in p for p in probs))
            for n in extra:
                self.assertTrue(any(p.startswith(n + ':') for p in probs), n)
            self.assertFalse(any(p.startswith(('README.md', 'model.safetensors')) for p in probs))
            self.assertTrue(any('tokenizer.json' in p and 'missing' in p for p in probs))
            self.assertEqual(C.model_problems(X.INP.model_dir()), [])
        finally:
            shutil.rmtree(d, ignore_errors=True)


def get_ledger_path(fx):
    with open(fx.inputs_path) as f:
        return json.load(f)['ledger']['path']


def M_child():
    return M._load_path('l2a_image_count_child', M.CHILD)


if __name__ == '__main__':
    unittest.main()
