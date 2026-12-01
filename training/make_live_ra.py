"""train1 Round A live batches: full builds of held-out people, taken as read-only copies of the data run's own item
lines (the scene, the photos and the task text are the record's). Nothing here is training data.
  make_live_ra.py --export DIR --batches DIR --out BATCH_DIR --run-id ID [--threads 6] [--n 10 | --people a,b,c] [--replay]
    --export   an export folder (val.jsonl) of the block, e.g. .../ra1_final/dev; '-' = none yet: the people of the batches' own full builds
    --only-in  a true-head table (.npz): only people it holds
    --batches  the block's batch folders (.../r3b/b/batches_r3b2-<name>)
    --replay   also write replay.json: every scripted cell of each record (a test without any model)
People are the first N by sha256(person id) among those with a kept full build, so the choice never looks at results."""
import argparse, glob, hashlib, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as CM


def source(batches):
    lines, base = {}, None
    for d in sorted(glob.glob(batches + '/*')):
        if not os.path.isfile(d + '/batch.json'):
            continue
        b = json.load(open(d + '/batch.json'))
        raw = [x for x in open(d + '/items.jsonl', 'rb').read().split(b'\n') if x]
        assert len(raw) == len(b['tasks']), d
        for t, ln in zip(b['tasks'], raw):
            assert hashlib.sha256(ln).hexdigest() == t['item_sha256'], (d, t['task_id'])
            lines[(os.path.basename(d), t['task_id'])] = (t, ln)
        same = lambda x: {k: v for k, v in x.items() if k not in ('tasks', 'run_id', 'k', 'expected_s')}
        assert base is None or same(b) == same(base), 'the batches differ in more than their tasks: ' + d
        base = base or b
    return lines, base


def cell_text(t):
    note = t.get('content') or ''
    return (note + '\n' if note else '') + CM.render_calls(t['calls'])


def main():
    p = argparse.ArgumentParser()
    for k in ('export', 'batches', 'out', 'run-id'):
        p.add_argument('--' + k, required=True)
    p.add_argument('--threads', type=int, default=6); p.add_argument('--n', type=int, default=10)
    p.add_argument('--people', default=''); p.add_argument('--replay', action='store_true'); p.add_argument('--only-in', default='')
    p.add_argument('--test-code-of', default='')   # TEST ONLY: a worktree whose own file hashes replace the batch's code record (a batch planned with an older tree)
    a = p.parse_args()
    lines, base = source(a.batches)
    if a.export == '-':            # no export yet (the pre-flight before the data run's records exist): the people of the batches' own full builds;
        rows = []                  # a stand-in row per build carries what the cases need (the photos are the item's reference photos)
        for (bname, tid), (t, ln) in sorted(lines.items()):
            it = json.loads(ln)
            if it['kind'] == 'full':
                rows.append({'id': tid, 'run': bname, 'person_id': it['spec']['meta']['person_id'], 'kind': 'full', 'faults': [], 'slip': None,
                             'turns': [{'role': 'user', 'content': [{'type': 'image', 'sha256': r['image_sha256']} for r in it['spec']['refs']]}]})
        assert not a.replay, 'no export: nothing to replay (use the tree\'s own scripted solver: live_job.py --scripted)'
    else:
        rows = [r for r in CM.load_jsonl(os.path.join(a.export, 'val.jsonl')) if r['kind'] == 'full']
    if a.only_in:                  # only people the true-head table holds (the gap can be measured for them)
        import numpy as np
        known = {str(x) for x in np.load(a.only_in, allow_pickle=False)['pids']}
        rows = [r for r in rows if r['person_id'] in known]
    by = {}
    for r in sorted(rows, key=lambda r: r['id']):
        by.setdefault(r['person_id'], r)
    if a.people:
        want = a.people.split(',')
        assert all(x in by for x in want), [x for x in want if x not in by]
    else:
        want = sorted(by, key=lambda x: hashlib.sha256(x.encode()).hexdigest())[:a.n]
    picked = []
    for pid in want:
        r = by[pid]
        t, ln = lines[(r['run'], r['id'])]
        it = json.loads(ln)
        assert it['kind'] == 'full' and it['spec']['meta']['person_id'] == pid, r['id']
        picked.append((r, t, ln, it))
    b = dict(base)
    b['run_id'], b['k'] = a.run_id, 1
    b['run_config'] = dict(base['run_config'], threads=a.threads, nice=19)
    b['tasks'] = [dict(t, attempt=1) for _, t, _, _ in picked]
    if a.test_code_of:
        new = {rel: hashlib.sha256(open(os.path.join(a.test_code_of, rel), 'rb').read()).hexdigest() for rel in b['code']}
        test_note = {'code_record_replaced': sorted(k for k in new if new[k] != b['code'][k]), 'tree': a.test_code_of}
        b['code'] = new
        import importlib.util
        sp = importlib.util.spec_from_file_location('r3a_dataset_job', os.path.join(a.test_code_of, 'runner', 'r3a_dataset_job.py'))
        J = importlib.util.module_from_spec(sp); sys.modules['r3a_dataset_job'] = J; sp.loader.exec_module(J)
        st = J.oracle_state(J.oracle(), J._ORACLE['TB'])
        if (st['sha256'], st['version']) != (b['oracle'].get('sha256'), b['oracle'].get('version')):
            b['oracle'] = dict(b['oracle'], sha256=st['sha256'], version=st['version']); b['model'] = J.model_of(st['sha256'])
            test_note['scripted_solver_record_replaced'] = True
        print('TEST ONLY: code record replaced for', test_note['code_record_replaced'])
    os.makedirs(a.out)
    open(os.path.join(a.out, 'items.jsonl'), 'wb').write(b'\n'.join(ln for _, _, ln, _ in picked) + b'\n')
    json.dump(b, open(os.path.join(a.out, 'batch.json'), 'w'), indent=1, sort_keys=True)
    cases = []
    for r, t, ln, it in picked:
        photos = [x for x in r['turns'][0]['content'] if x.get('type') == 'image']
        cases.append({'task_id': r['id'], 'person_id': r['person_id'], 'source_batch': r['run'], 'not_training_data': True,
                      'photo_sha256': [x['sha256'] for x in photos], 'export': os.path.abspath(a.export) if a.export != '-' else None,
                      'budget': it['spec'].get('budget'), 'max_turns': it['spec'].get('max_turns'),
                      'scripted': {'cells': sum(len(x['calls']) for x in r['turns'] if x['role'] != 'user'), 'faults': [f.get('kind') for f in r.get('faults') or []], 'slip': bool(r.get('slip'))}})
    if a.test_code_of:
        for c in cases:
            c['test_only'] = test_note
    json.dump(cases, open(os.path.join(a.out, 'cases.json'), 'w'), indent=1)
    if a.replay:
        rp = {}
        for r, *_ in picked:
            T = [x for x in r['turns'] if x['role'] != 'user']
            assert all(len(x['calls']) == 1 for x in T), r['id']
            rp[r['id']] = {'cells': [cell_text(x) for x in T], 'replies': [x['calls'][0]['result']['text'] for x in T]}
        json.dump(rp, open(os.path.join(a.out, 'replay.json'), 'w'))
    for c in cases:
        print(c['task_id'], c['person_id'], c['source_batch'], 'scripted cells', c['scripted']['cells'], c['scripted']['faults'] or '', 'slip' if c['scripted']['slip'] else '')


if __name__ == '__main__':
    main()
