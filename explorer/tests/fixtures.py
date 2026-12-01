"""A small synthetic dataset tree for the explorer's tests: made-up people, made-up bytes, nothing from D:."""
import hashlib
import json
import os

RUN = 'r3a-dry-SYNTHETIC'
JPEG = b'\xff\xd8\xff\xe0' + b'synthetic jpeg ' * 4
PNG = b'\x89PNG\r\n\x1a\n' + b'synthetic png ' * 4
SHA_A, SHA_B = 'a' * 64, 'b' * 64                     # face state names (no file needs to hash to them here)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def jl(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')


def record(task_id, person, kind='full', family='full_episode', fail=False, face_calls=()):
    ref, ren, front = sha(JPEG + b'ref' + task_id.encode()), sha(JPEG + b'ren' + task_id.encode()), \
        sha(JPEG + b'front' + task_id.encode())
    reply = ('compare_shape ref1 vs r2: d[name][key]; numbers: target_mm se_mm current_mm form\n'
             'jaw_width: 140 2 145 pair\nchin_height: 36 4 36.5 pair\n'
             'compare_colour ref1 vs r2: de2000=2.5 dL=2.21 da=-2.45 db=-1.38\n'
             'compare_colour ref1 vs r2: de2000=4.3 dL=-3.15 da=1.77 db=3.98\n'
             '[cell 2 ok; rendered in 4.0 s; renders 3 of 24 used]')
    bad = ('Traceback (your code):\n  <cell 2> line 1:\n    x = cg.measure.light(image="ref1")\n'
           'chargen.ChargenError: light: not measured in /srv/someone/secret/place\n[cell 2 failed]')
    turns = [{'role': 'user', 'content': [{'type': 'text', 'text': 'Build the person, then submit.'},
                                          {'type': 'image', 'size': [768, 1024], 'sha256': ref}]},
             {'role': 'assistant', 'content': '', 'calls': [{'name': 'python', 'args': {'code': 'p = cg.measure.camera_pose(image="ref1")\nprint(p)'},
              'result': {'text': 'camera_pose ref1: yaw_deg=-0.1 pitch_deg=None roll_deg=0\n[cell 1 ok]', 'images': [], 'ok': True}}]},
             {'role': 'assistant', 'content': '', 'calls': [{'name': 'python', 'args': {'code': 'rf = cg.render(views=["match:ref1"], tier="P2")\ncg.show(*rf)'},
              'result': {'text': bad if fail else reply, 'ok': not fail, 'images': [] if fail else [
                  {'image_id': 'r2', 'size': [768, 1024], 'view': 'match:ref1', 'tier': 'P2', 'sha256': ren}]}}]},
             {'role': 'assistant', 'content': '', 'calls': [{'name': 'submit', 'args': {},
              'result': {'text': 'submit: exported the character file; episode over.', 'images': [], 'ok': True}}]}]
    calls = [{'turn': -1, 'name': 'r3a_start_face', 'args': {'library': 'identity_v21', 'id': 'r3a_pool_mean', 'sha256': SHA_A}},
             {'turn': -1, 'name': 'skin.set_tone', 'args': {'tone': 'T2_medium'}},
             {'turn': 2, 'name': 'render', 'args': {'views': ['match:ref1'], 'tier': 'P2'}},
             {'turn': 2, 'name': 'measure.compare_shape', 'args': {'refs': ['ref1'], 'renders': ['r2']}},
             {'turn': 2, 'name': 'measure.compare_colour', 'args': {'ref': 'ref1', 'render': 'r2', 'region': 'cheeks'}},
             {'turn': 2, 'name': 'measure.compare_colour', 'args': {'ref': 'ref1', 'render': 'r2', 'region': 'sclera'}}]
    calls += [{'turn': 2, 'name': n, 'args': a} for n, a in face_calls]
    rec = {'provenance': {'model': 'oracle_r2:00000000', 'run_id': RUN + '.b1', 'seed': 1, 'world': 'real', 'licence_tag': 'test'},
           'task': {'form': 'code', 'kind': kind, 'family': family, 'recovery': None},
           'turns': turns, 'server_calls': calls, 'undo_evidence': [],
           'meta': {'person_id': person, 'block': 'blk', 'face_state_sha256': SHA_B, 'library': 'identity_v21',
                    'runner': {'task_id': task_id, 'end_reason': 'submitted', 'budget': {'used': 3, 'left': 21, 'budget': 24},
                               'timing': {'wall_s': 120.5, 'gen_s': 0.5, 'tool_s': 120.0, 'elapsed_s': 121.0},
                               'start_face': {'kind': 'pool_mean', 'sha256': SHA_A}, 'built': ['face'], 'dry_run': True,
                               'rebuild': {'status': 'ok', 'same': True}, 'final_front': {'sha256': front, 'size': [384, 512]}}}}
    return rec, {ref: JPEG + b'ref' + task_id.encode(), ren: JPEG + b'ren' + task_id.encode(),
                 front: JPEG + b'front' + task_id.encode()}


def item(task_id, person, kind='full', family='full_episode'):
    return {'task_id': task_id, 'kind': kind, 'quota_key': family, 'index': 0, 'spare': False,
            'spec': {'kind': kind, 'family': family, 'budget': 24, 'meta': {'person_id': person, 'block': 'blk', 'face_state_sha256': SHA_B},
                     'opening': [{'user': [{'type': 'text', 'text': 'Build the person, then submit.'}, {'type': 'image', 'ref': 'ref1'}]}],
                     'refs': [{'image_id': 'ref1', 'file': '/somewhere/else/ref1.png', 'size': [768, 1024]}],
                     'system': {'sha256': 'c' * 64, 'text': 'You build one head.'}},
            'start': {'face': {'id': 'r3a_pool_mean', 'library': 'identity_v21', 'sha256': SHA_A}}}


def end(task_id, outcome='written', reason=None, refusal=None, attempt=1):
    return {'attempt': attempt, 'task_id': task_id, 'outcome': outcome, 'reason': reason, 'refusal': refusal,
            'end_reason': 'submitted', 'final_front': None, 'library_hits': 0, 'record_sha256': None,
            'oracle': {'cells': 2, 'fail_kind': None, 'n_retries': 0, 'status': 'done', 'units': 3.0, 'version': 'oracle_r2 test'},
            'timing': {'wall_s': 120.5, 'gen_s': 0.5, 'tool_s': 120.0, 'elapsed_s': 121.0, 'start_s': 60.0}}


def build(tmp, ingest=True):
    """-> the config dict's path. Tasks: t_full_000 (kept), t_full_001 (refused at keep), t_full_002 (refused by the
    job, no record), t_full_003 (written with a failed cell, not ingested: a job folder), t_full_004 (started only)."""
    root, state, stage, job = (os.path.join(tmp, n) for n in ('ds', 'state', 'stage', 'job_b2'))
    tasks = [f't_full_{i:03d}' for i in range(5)]
    people = {t: f'dev9{i:04d}' for i, t in enumerate(tasks)}
    os.makedirs(root)
    with open(os.path.join(root, 'plan.json'), 'w') as f:
        json.dump({'dataset_run_id': RUN, 'dry_run': True, 'split': 'dev', 'quota': {'full_episode': 5},
                   'model': 'oracle_r2:00000000',
                   'stage': {'root': stage, 'blocks': {'blk': 'blocks/blk'}, 'pool_mean': 'pool/pool_mean_state.json'}}, f)
    jl(os.path.join(root, 'items.jsonl'), [item(t, people[t]) for t in tasks])
    for t in tasks:
        os.makedirs(os.path.join(stage, 'refs', people[t]))
        with open(os.path.join(stage, 'refs', people[t], 'ref1.png'), 'wb') as f:
            f.write(PNG)
    recs = [record(tasks[0], people[tasks[0]], face_calls=[('face.adjust_brow_height', {'delta_mm': 1.5}),
                                                           ('face.adjust_brow_height', {'delta_mm': 0.5})]),
            record(tasks[1], people[tasks[1]])]
    b1 = os.path.join(root if ingest else job, RUN + '.b1')
    os.makedirs(os.path.join(b1, 'images'))
    jl(os.path.join(b1, 'records.jsonl'), [r for r, _ in recs])
    for _, imgs in recs:
        for name, body in imgs.items():
            with open(os.path.join(b1, 'images', name + '.jpg'), 'wb') as f:
                f.write(body)
    outs = [{'attempt': 1, 'task_id': tasks[0], 'start': True}, end(tasks[0]), {'attempt': 1, 'task_id': tasks[1], 'start': True},
            end(tasks[1]), {'attempt': 1, 'task_id': tasks[2], 'start': True},
            end(tasks[2], 'refused', 'oracle_failed:cell_failed_twice',
                'Traceback (your code): <cell 2> line 1: cg.camera.set_view(yaw_deg=p1["yaw_deg"]) TypeError: \'>\' not supported '
                f'between instances of \'NoneType\' and \'float\' in /data/secret/{RUN}.b1/x [cell 2 failed]')]
    jl(os.path.join(root, 'jobs', RUN + '.b1', 'outcomes.jsonl') if ingest else os.path.join(job, 'job', 'outcomes.jsonl'), outs)
    if ingest:                                          # a second, not yet ingested batch in a job folder
        rec3, imgs3 = record(tasks[3], people[tasks[3]], fail=True)
        b2 = os.path.join(job, RUN + '.b2')
        os.makedirs(os.path.join(b2, 'images'))
        jl(os.path.join(b2, 'records.jsonl'), [rec3])
        for name, body in imgs3.items():
            with open(os.path.join(b2, 'images', name + '.jpg'), 'wb') as f:
                f.write(body)
        jl(os.path.join(job, 'job', 'outcomes.jsonl'), [{'attempt': 1, 'task_id': tasks[3], 'start': True}, end(tasks[3]),
                                                        {'attempt': 1, 'task_id': tasks[4], 'start': True}])
        with open(os.path.join(job, 'job', 'job_report.json'), 'w') as f:
            json.dump({'run_id': RUN + '.b2', 'exit': 0}, f)
    jl(os.path.join(state, RUN, 'dataset.jsonl'), [
        {'ev': 'plan'}, {'ev': 'batch', 'k': 1, 'run_id': RUN + '.b1', 'tasks': [[t, 1] for t in tasks[:3]]},
        {'ev': 'ingest', 'k': 1, 'outcomes': [[tasks[2], 1, 'oracle_rerun', 'oracle_failed:cell_failed_twice']]},
        {'ev': 'keep', 'task_id': tasks[0], 'result': 'queued', 'n_tokens': 9005, 'rules': []},
        {'ev': 'keep', 'task_id': tasks[1], 'result': 'refused:rebuild', 'n_tokens': None, 'rules': ['b']},
        {'ev': 'adult', 'results': [[tasks[0], 'kept', 0]]}] if ingest else [{'ev': 'plan'}])
    cfg = {'schema': 'chargen-explorer/1', 'title': 'Test explorer', 'cache_root': os.path.join(tmp, 'cache'),
           'datasets': [{'name': 'Synthetic set', 'dataset_root': root, 'state_root': state, 'job_folders': [job]}]}
    path = os.path.join(tmp, 'explorer.json')
    with open(path, 'w') as f:
        json.dump(cfg, f)
    return path


ENV_ID = 'quiet_kitchen_4k'                    # a made-up environment id: no answer may ever carry it
CATALOGUE = ('lobby', 'old_barn_02', 'quiet_kitchen', 'Zebra-Hall.v2')   # more made-up ids: only a search lists them


def target(env_id=ENV_ID):
    """A staged person's target.json: skin, eyes, light and two reference shots (front, profile)."""
    return {'env': {'class': 'home', 'record': {'calls': [
                {'tool': 'env.lights_clear', 'args': {}},
                {'tool': 'env.hdri', 'args': {'hdri_id': env_id, 'rotation_deg': 120.0, 'strength': 1.2}},
                {'tool': 'env.light', 'args': {'kind': 'softbox', 'azimuth_deg': 30, 'elevation_deg': 20,
                                               'power_w': 120}}]}},
            'skin': {'calls': [['skin.set_texture', {'index': 41}], ['skin.set_tone', {'tone': 'T4_deep'}],
                               ['skin.set_oiliness', {'share': 0.5}]]},
            'eyes': {'calls': [['eyes.set_sclera_brightness', {'gain': 0.92}]]},
            'shots': [{'pilot_name': 'p_front_a', 'ref': 'ref1', 'slots': {
                          'camera.set_view': {'yaw_deg': 0, 'pitch_deg': 3, 'roll_deg': 0},
                          'camera.set_lens': {'focal_mm': 85}}},
                      {'pilot_name': 'p_profile_a', 'ref': 'ref2', 'slots': {
                          'camera.set_view': {'yaw_deg': 78, 'pitch_deg': 0}}}]}


def stage_person(tmp, person, env_id=ENV_ID):
    """Give one fixture person a staged scene (blocks/blk/<person>/target.json)."""
    d = os.path.join(tmp, 'stage', 'blocks', 'blk', person)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, 'target.json'), 'w') as f:
        json.dump(target(env_id), f)


NEXT_SET = (('hair.grow_style', {'style': 'short_crop', 'length_mm': 12}), ('hair.set_colour', {'colour': 'dark_brown'}),
            ('eyes.set_iris_colour', {'hue': 0.31, 'darkness': 0.6}), ('brows.set_thickness', {'share': 0.4}))


def next_set_calls(tmp, n=2):
    """Put calls of families the viewer has no section for (the next data set's hair, brows and eye colour) into
    the first n records, in a step the model wrote."""
    p = os.path.join(tmp, 'ds', RUN + '.b1', 'records.jsonl')
    with open(p) as f:
        recs = [json.loads(ln) for ln in f if ln.strip()]
    for k, rec in enumerate(recs[:n]):
        calls = NEXT_SET if k == 0 else (('hair.grow_style', {'style': 'bob', 'length_mm': 90}), ('hair.remove', {}))
        rec['turns'][1]['calls'][0]['args']['code'] += ''.join(
            f'\ncg.{name}({", ".join(f"{a}={v!r}" for a, v in args.items())})' for name, args in calls)
        rec['server_calls'] += [{'turn': 1, 'name': name, 'args': args} for name, args in calls]
    jl(p, recs)


def name_env_in_record(tmp, env_id=ENV_ID):
    """Put the environment id into the first record's code, reply and call list, as real records carry it."""
    p = os.path.join(tmp, 'ds', RUN + '.b1', 'records.jsonl')
    with open(p) as f:
        recs = [json.loads(ln) for ln in f if ln.strip()]
    call = recs[0]['turns'][1]['calls'][0]
    call['args']['code'] += f'\ncg.env.set_hdri(hdri_id="{env_id}")'
    call['args']['code'] += '\nh = cg.find(kind="hdri", query="home")\nprint(h)'
    call['result']['text'] = (f'set_hdri: {env_id} loaded\nlisted {len(CATALOGUE) + 1}\n'
                              + ''.join(f'{n}: home HDRI (env.set_hdri)\n' for n in (env_id,) + CATALOGUE)
                              + call['result']['text'])
    recs[0]['server_calls'].append({'turn': 1, 'name': 'env.set_hdri', 'args': {'hdri_id': env_id}})
    jl(p, recs)
