"""TEST ONLY: fakes and fixtures for P26b's dataset-mode tests. Never a production entry.

Stand-ins for the interfaces not on main 744a3f9 (P24c's RunConfig(dry_run, start_face, gates) and RecordWriter.add(
final_front=), P25's FinalPlan and run_episode(final_plan=), R2g-a's families_r3a, R2i-a's keep_problems and
record_tokens), a fake oracle_r2 with its own file (the plan pins its sha256), and a staged tree: a laptop stage root
with one block folder of person state files, the pooled mean, the gate files, the target table, the eval shot and the
refs, plus a box root holding the same relative tree. Every file is synthetic bytes: no face, render or HDRI.

    FX = Fixture(tmp)          # tmp: the test's folder; FX.D is the stand-in for /data/chargen_data
"""
import copy
import hashlib
import json
import os
import re
import shutil
import types

HERE = os.path.dirname(os.path.abspath(__file__))
JPEG = b'\xff\xd8\xff'                     # keep_time.JPEG_MAGIC
LIB = 'identity_v21'
TAG = 'chargen R3b internal (MetaHuman EULA; DiffLocks hair, non-commercial research only)'   # r3a_markers.LICENCE_TAG
PREREG = '3' * 64                       # the plan's PREREG_R3A_SHA256 in the dataset tests (FakeWriter writes it)
DEV_BLOCK = 'dev30625-dev30649'   # the pin patch: R3a's v2 dev block
TRN_BLOCK = 'dev30000-dev30199'
ORACLE_VERSION = 'oracle_r2 r3a.3'


def sha(b):
    return hashlib.sha256(b).hexdigest()


def write(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'wb') as f:
        f.write(data)
    return sha(data)


# ------------------------------------------------------------------------------------------------ families_r3a
class BuildError(ValueError):
    pass


def fam_key(family, recovery, variant=None):
    return '/'.join(x for x in (family, recovery, variant) if x)


def make_families(mix, full_n):
    """A stand-in for R2g-a's families_r3a: R3A_MIX rows (family, recovery, variant, n, spare_n, n_test), mix_want
    (dev: 1 per key), FULL_SPLITS, select_kept with R2g-a's rule (per key, the first `want` kept in index order)."""
    F = types.SimpleNamespace()
    F.R3A_MIX = tuple(mix)
    F.BuildError = BuildError
    F.fam_key = fam_key
    F.mix_want = lambda split, n, nt: {'train': n, 'test': nt, 'dev': 1}[split]
    F.FULL_SPLITS = {'train': {'n': full_n['train'], 'spare_n': 1, 'block': TRN_BLOCK, 'lo': 30000, 'hi': 30199},
                     'dev': {'n': full_n['dev'], 'spare_n': 0, 'block': DEV_BLOCK, 'lo': 30625, 'hi': 30649}}
    F.SPLITS = {'train': {'block': TRN_BLOCK, 'lo': 30000, 'hi': 30199},             # N1: R2g-a's form (person numbers)
                'dev': {'block': DEV_BLOCK, 'lo': 30625, 'hi': 30649}}
    F.mix_sha256 = lambda: 'f' * 64
    F.calls = []

    def item_of(x):
        if 'spec' in x:
            return x['spec']['task_id'], 'full_episode', x['index'], x['spare'], x['split']
        return x['id'], fam_key(x['family'], x['recovery'], x.get('variant')), x['index'], x['spare'], x['split']

    def select_kept(items, outcomes):
        F.calls.append((len(items), dict(outcomes)))
        got = [item_of(x) for x in items]
        if len({g[4] for g in got}) != 1:
            raise BuildError('one split')
        split = got[0][4]
        if set(outcomes) != {g[0] for g in got}:
            raise BuildError('outcomes for exactly the items')
        for v in outcomes.values():                # R2g-a's outcome_kind (OUTCOMES + the two prefixes; M1's 'void')
            if not (v in ('kept', 'not_run', 'stopped', 'void') or (isinstance(v, str) and any(
                    v.startswith(p) and v[len(p):].strip() for p in ('refused:', 'pre_run:')))):
                raise BuildError(f'an outcome of no kind: {str(v)[:20]!r}')
        want = {fam_key(f, r, v): F.mix_want(split, n, nt) for f, r, v, n, _s, nt in F.R3A_MIX}
        want['full_episode'] = F.FULL_SPLITS[split]['n']
        take, rep = set(), {}
        for key, w in want.items():
            mine = sorted((g for g in got if g[1] == key), key=lambda g: g[2])
            if len({g[2] for g in mine}) != len(mine):
                raise BuildError(f'{key}: repeated indexes')
            ch = [g for g in mine if outcomes[g[0]] == 'kept'][:w]
            take.update(g[0] for g in ch)
            rep[key] = {'want': w, 'kept': len(ch)}
        return [x for x, g in zip(items, got) if g[0] in take], rep
    F.select_kept = select_kept
    return F


# ------------------------------------------------------------------------------------------------ oracle_r2
class FakePolicy:
    """OraclePolicy's surface: n python cells, then submit; refuses a task without '(<words> light)'."""
    script = {}                     # task text marker -> {'cells': n, 'fail_at': i}

    def __init__(self, task, frozen=None):
        text = ' '.join(x.get('text', '') for x in task if isinstance(x, dict)) if isinstance(task, list) else task
        if not re.search(r'\(\w+ light\)', text):
            raise ValueError('the task text names no light')
        self.frozen = frozen
        self.n, self.i, self.pending, self.status, self.lasts = 3, 0, None, 'running', []
        self.fail = 'FAILCELL' in text
        self.n_retries = 1 if 'RETRY' in text else 0

    def next_turn(self, last=None):
        self.lasts.append(last)
        if self.pending == 'submit':
            self.status = 'done' if (last or {}).get('ok') else 'oracle_failed'
            self.pending = None
            return None
        if self.status != 'running':
            return None
        if self.i > 0 and not (last or {}).get('ok'):
            self.status = 'oracle_failed'
            self.pending = 'submit'
            return render_calls([{'name': 'submit', 'args': {}}])
        if self.i >= self.n:
            self.pending = 'submit'
            return render_calls([{'name': 'submit', 'args': {}}])
        self.i += 1
        code = 'raise SystemExit(1)' if self.fail and self.i == 2 else f'print({self.i})'
        return render_calls([{'name': 'python', 'args': {'code': code}}])

    def close(self, last=None, stop=None):
        if self.pending == 'submit':
            self.status = 'done' if (last or {}).get('ok') and self.status == 'running' else 'oracle_failed'
        elif self.status == 'running':
            self.status = 'oracle_failed'

    def info(self):
        return {'oracle': ORACLE_VERSION, 'status': self.status, 'why': None,
                'fail_kind': None if self.status == 'done' else 'cell_failed', 'units': 0, 'cells': self.i,
                'n_retries': self.n_retries}


def render_calls(calls):
    return json.dumps(calls, sort_keys=True)


def make_oracle(folder, frozen=True, standin=False, text=b'# fake oracle_r2 for P26b tests\n'):
    """(O, TB): a fake oracle_r2 module (its own file, whose sha256 the plan pins) and oracle_tables."""
    path = os.path.join(folder, 'oracle_r2_fake.py')
    write(path, text)
    O = types.SimpleNamespace(__file__=path, VERSION=ORACLE_VERSION, OraclePolicy=FakePolicy,
                              render_calls=render_calls)
    O.frozen = frozen
    O.frozen_mode = lambda: O.frozen
    O.full_policy = lambda task, oracle, frozen=None: FakePolicy(task, frozen=frozen)     # oracle_r2.full_policy

    def small_cells(task):
        if not isinstance(task, dict) or task.get('bad'):
            raise ValueError('small_cells refuses the task')
        return list(task['cells']), {'undo_kind': None}
    O.small_cells = small_cells
    TB = types.SimpleNamespace(STANDIN=standin)
    return O, TB


# ------------------------------------------------------------------------------------------------ the runner
class FakeRunConfig:
    """P24c's RunConfig surface the job uses (dry_run a bool; an r3a-dry- id and the flag agree; shot_records required
    in r3a); made: every instance."""
    made = []

    def __init__(self, run_id, model, seed, licence_tag, mode='dev', dry_run=False, shot_records=None, **kw):
        if not isinstance(dry_run, bool) or (mode == 'r3a' and dry_run != run_id.startswith('r3a-dry-')):
            raise ValueError('dry_run and the run ID disagree')
        if mode == 'r3a' and not (isinstance(shot_records, dict) and set(shot_records) == {'path', 'sha256'}):
            raise ValueError('shot_records is required in r3a ({path, sha256})')     # P24c's form
        self.run_id, self.model, self.seed, self.licence_tag, self.mode, self.dry_run = \
            run_id, model, seed, licence_tag, mode, dry_run
        self.shot_records = shot_records
        self.kw = kw
        FakeRunConfig.made.append(self)


class FakeRunConfigNoDry:
    def __init__(self, run_id, model, seed, licence_tag, mode='dev', shot_records=None, **kw):
        self.run_id, self.model, self.seed, self.licence_tag, self.mode = run_id, model, seed, licence_tag, mode
        self.dry_run, self.shot_records = None, shot_records
        self.kw = kw


class FakeRunConfigNoShots:
    """A RunConfig without P24c's shot_records field."""

    def __init__(self, run_id, model, seed, licence_tag, mode='dev', dry_run=False, **kw):
        self.run_id, self.model, self.seed, self.licence_tag, self.mode = run_id, model, seed, licence_tag, mode
        self.dry_run = dry_run
        self.kw = kw


class FinalPlan:
    def __init__(self, eval_shot, targets=None, look_mode=None):
        self.eval_shot, self.targets = eval_shot, targets


def front_bytes(task_id, salt=''):
    return JPEG + f'\xe0 P26b fake final front {task_id}{salt}'.encode()


class FakeSession:
    def __init__(self):
        self.turn_log, self.messages = [], []


class FakeEp:
    def __init__(self):
        self.session = FakeSession()


LIB_TEXT = 'the skin library or a tint record could not be used'      # backend.skin_spec's fixed words
START_TEXT = ('r3a_start_face refused: r3a_start_face: R3aStartRefused: r3a_start_face: a start row was refused: '
              'skin.set_texture: skin.set_texture: ' + LIB_TEXT + ' for this skin (ref d1)')   # P24c's chain's text
DETAIL_MARK = 'P26B-DETAIL-MARK'


def spec_hdri(spec):
    """The first HDRI id a setup row of the spec names, else the fake result's 'hdri_trial_a'."""
    for r in spec.get('setup') or []:
        h = (r.get('args') or {}).get('hdri_id') if isinstance(r, dict) else None
        if h:
            return h
    return 'hdri_trial_a'


def detail_line(spec, n=1):
    """A backend.Details line as the episode process appends it: a path, a file name and an HDRI id the job knows."""
    return json.dumps({'ref': f'd{n}', 'where': 'skin.set_texture skin', 'type': 'SkinLibError',
                       'detail': f'{DETAIL_MARK} set i119/s0: /data/lib/i119/s0/basecolor.png near '
                                 f'{spec_hdri(spec)}', 't': 1.0})


class Behaviours:
    """{task_id: behaviour, or a list of behaviours, one per attempt (the last repeats)}: 'ok' (default), 'infra',
    'raise', 'invalid', 'nonsubmit', 'differs', 'guard', 'no_pair', 'no_front', 'cell_fail' (the env refuses the
    second cell), 'cell_lib' (the same, with the skin library's refusal text), 'start_refused' (P24c's refused start
    text, START_TEXT), 'lib_retry' (a written episode whose second turn holds a skin-library refusal the oracle rode
    over: S8), 'start_planted' / 'error_planted' / 'infra_planted' (a refused start, a harness error or a void naming a manifest id the item
    does not name: M2), 'margin', 'writer:<reason>', 'error'. A refusing behaviour ('cell_fail', 'cell_lib',
    'start_refused') appends a detail line to CHARGEN_DETAIL_LOG when it is set (env_seen: each call's value)."""

    def __init__(self):
        self.by, self.calls, self.specs, self.turn_logs, self.env_seen = {}, [], [], [], []
        self.over = {}                             # result keys replaced in every result (reward, timing tests)

    def __call__(self, spec, cfg, policy, tok, final_plan=None, clock=None, store=None, drive=None, caps=None):
        tid = spec['task_id']
        self.calls.append(tid)
        self.specs.append(copy.deepcopy(spec))
        b = self.by.get(tid, 'ok')
        if isinstance(b, list):
            b = b.pop(0) if len(b) > 1 else b[0]
        dl = os.environ.get('CHARGEN_DETAIL_LOG')
        self.env_seen.append(dl)
        if dl and b in ('cell_fail', 'cell_lib', 'start_refused', 'start_planted'):
            with open(dl, 'a') as f:
                f.write(detail_line(spec) + '\n')
                if b == 'start_planted':           # a manifest id the item never names, in the detail log too (M2)
                    f.write(json.dumps({'ref': 'd2', 'where': 'env.set_hdri', 'type': 'EnvError',
                                        'detail': f'{DETAIL_MARK} no light {PLANTED}', 't': 1.0}) + '\n')
        if b == 'raise':
            raise RuntimeError('a harness fault inside the episode')
        if b == 'start_refused':
            raise RuntimeError(START_TEXT)
        if b == 'start_planted':
            raise RuntimeError(f'{START_TEXT} (env.set_hdri {PLANTED} at /data/x/{PLANTED}.exr)')
        ep = FakeEp()
        submitted, end = False, 'turn cap'
        for turn in range(40):                     # CodeActEpisode's stops: no tool call, an accepted submit
            raw = policy(None, ep)
            if '"name"' not in raw:
                ep.session.turn_log.append({'committed': True, 'calls': []})
                policy.after_act(ep)
                end = 'no tool call'
                break
            is_submit = '"submit"' in raw
            ok = not (b in ('cell_fail', 'cell_lib') and turn == 1) and not (is_submit and b == 'nonsubmit')
            text = f'skin.set_texture: {LIB_TEXT} for this skin (ref d1)' if (b == 'cell_lib' and not ok) else \
                f'result {turn}'
            calls = [{'name': 'submit' if is_submit else 'python', 'result': {'ok': ok, 'text': text}}]
            if b == 'lib_retry' and turn == 1:     # a refused call the next call of the turn rode over
                calls.insert(0, {'name': 'python', 'result': {'ok': False, 'text': f'skin.set_texture: {LIB_TEXT}'}})
            ep.session.turn_log.append({'committed': True, 'calls': calls})
            policy.after_act(ep)
            if is_submit and ok:
                submitted, end = True, 'submitted'
                break
        self.turn_logs.append(ep.session.turn_log)
        img = front_bytes(tid)
        res = {'task_id': tid, 'error': None, 'invalid': False, 'submitted': submitted, 'same': True,
               'rebuild_ok': True, 'end_reason': end,
               'final': {'status': 'ok'}, 'reward': {'total': 0.5}, 'reward_priv': {'k': 3},
               'timing': {'wall_s': 1.0, 'gen_s': 0.1, 'tool_s': 0.5, 'elapsed_s': 1.0, 'start_s': 0.2},
               'final_front': {'bytes': img, 'sha256': sha(img), 'size': [512, 512], 'shot': 'front'},
               'server_calls': [{'turn': 1, 'name': 'env.set_hdri', 'args': {'hdri_id': 'hdri_trial_a'}},
                                {'turn': 2, 'name': 'env.set_hdri', 'args': {'hdri_id': f'hdri_pick_{tid[-1]}'}}],
               'behaviour': b, 'turn_log': copy.deepcopy(ep.session.turn_log)}
        res.update(copy.deepcopy(self.over))
        if b == 'infra':
            res.update(error='infra: the episode link failed', invalid=True, same=None, rebuild_ok=None)
        elif b == 'error':
            res.update(error='a non-infra error', invalid=True)
        elif b == 'error_planted':
            res.update(error=f'a non-infra error near {PLANTED}', invalid=True)
        elif b == 'infra_planted':                 # a void whose box text names a manifest id (final check m05)
            res.update(error=f'infra: the episode link failed near {PLANTED}', invalid=True, same=None,
                       rebuild_ok=None)
        elif b == 'invalid':
            res['invalid'] = True
        elif b == 'differs':
            res['final'] = {'status': 'differs'}
        elif b == 'guard':
            res['final'] = {'status': 'guard'}
        elif b == 'no_pair':
            res['final'] = {'status': 'no_pair'}
        elif b == 'no_front':
            res['final_front'] = None
        return res


class FakeWriter:
    """RecordWriter's surface: the run-log row at construction; add(res, spec, task, final_front) writes the record
    line, the final front image and report.json; 'margin' and 'writer:<reason>' behaviours refuse."""

    PINS = None                                # the r3a_pins module records.py would read (make_api's pins)

    def __init__(self, out_root, cfg, mode='r3a', run_log=None, system_pins=None, hdri_entries=None, mark=True,
                 rec_run_id=None, hdri_allowed=None):
        self.hdri_allowed = hdri_allowed           # 21 Nov: a box job passes the staged manifest's ids
        FakeWriter.LAST = self
        self.cfg, self.dir = cfg, os.path.join(out_root, cfg.run_id)
        os.makedirs(os.path.join(self.dir, 'images'), exist_ok=True)
        self.mark, self.rec_run_id = mark, rec_run_id        # rec_run_id: a record carrying another run ID
        with open(run_log, 'a') as f:
            f.write(json.dumps({'run_id': cfg.run_id, 'model': cfg.model, 'seed': cfg.seed, 'world': 'real',
                                'out_root': out_root, 'mode': mode}) + '\n')
        self.n = 0

    def add(self, res, spec, task, final_front=None):
        b = res.get('behaviour')
        if b == 'margin':
            return None, 'margin_render'
        if isinstance(b, str) and b.startswith('writer:'):
            return None, b.split(':', 1)[1]
        img = final_front['bytes']
        write(os.path.join(self.dir, 'images', f'{final_front["sha256"]}.jpg'), img)
        runner = {'task_id': spec['task_id'], 'end_reason': res['end_reason'], 'submitted': True,
                  'same': res['same'], 'rebuild_ok': res['rebuild_ok'],
                  'final_front': {'sha256': final_front['sha256'], 'size': [512, 512]},
                  'reward': res.get('reward'),
                  'prereg_sha256': self.PINS.PREREG_R3A_SHA256 if self.PINS is not None else PREREG}
        if self.mark:
            runner['dry_run'] = self.cfg.dry_run
        meta = dict(spec['meta'], runner=runner)
        rid = self.rec_run_id or self.cfg.run_id
        if not isinstance(task, dict) or sorted(set(task) - {'family', 'recovery', 'env'}):
            return None, 'task'
        rec = {'provenance': {'model': self.cfg.model, 'run_id': rid, 'seed': self.cfg.seed,
                              'world': 'real', 'licence_tag': self.cfg.licence_tag},
               'task': dict(copy.deepcopy(task), form='code', kind=spec['kind']),
               'turns': [], 'server_calls': res.get('server_calls', []),
               'undo_evidence': [], 'meta': meta}
        with open(os.path.join(self.dir, 'records.jsonl'), 'a') as f:
            f.write(json.dumps(rec, sort_keys=True) + '\n')
        self.n += 1
        with open(os.path.join(self.dir, 'report.json'), 'w') as f:
            json.dump({'written': self.n}, f)
        return rec, None


def make_api(J, behaviours=None, RunConfig=FakeRunConfig, FinalPlan_=FinalPlan, spec_problems=None, mark=True,
             pins=None, rec_run_id=None):
    beh = behaviours or Behaviours()

    class W(FakeWriter):
        PINS = pins

        def __init__(self, *a, **k):
            super().__init__(*a, mark=mark, rec_run_id=rec_run_id, **k)
    api = J.RunnerAPI(RunConfig=RunConfig, run_episode=beh, RecordWriter=W, FinalPlan=FinalPlan_,
                      spec_problems=spec_problems or (lambda spec: ['bad spec'] if spec.get('family') == 'BAD' else []),
                      tokenizer=lambda path: 'tok', pins=pins)
    return api, beh


# ------------------------------------------------------------------------------------------------ the staged tree
class Fixture:
    """A laptop stage tree under <tmp>/D/stage (D: the test's stand-in for /data/chargen_data) and a box copy
    under <tmp>/D/box; items and lists for one block."""

    def __init__(self, tmp, block=DEV_BLOCK, prefix='dev'):
        self.tmp = tmp
        self.D = os.path.join(tmp, 'D')
        self.L = os.path.join(self.D, 'stage')
        self.B = os.path.join(self.D, 'box')
        self.block, self.prefix = block, prefix
        self.blk_rel = 'blocks/' + prefix
        self.pool_rel = 'pool/start_0123/pool_mean_state.json'
        self.pool_sha = write(os.path.join(self.L, self.pool_rel), b'{"fake pooled mean": 1}')
        self.gates = {}
        for g in ('people', 'pool'):
            for part in ('table', 'report'):
                p = os.path.join(self.L, 'gates', f'{g}_{part}.jsonl')
                self.gates[(g, part)] = {'path': p, 'sha256': write(p, f'{g} {part}\n'.encode())}
        self.target = {'path': os.path.join(self.L, 'targets', 'table.jsonl')}
        self.target['sha256'] = write(self.target['path'], b'target table\n')
        self.eval_shot = {'path': os.path.join(self.L, 'eval', 'shot.json')}
        self.eval_shot['sha256'] = write(self.eval_shot['path'], b'{"eval": 1}')
        self.persons = {}
        self.shot_rows = {}                    # image_sha256 -> P24c's shot record row of each staged ref

    def stage(self):
        return {'root': self.L, 'blocks': {self.block: self.blk_rel}, 'pool_mean': self.pool_rel}

    def box_copy(self):
        if os.path.isdir(self.B):
            shutil.rmtree(self.B)
        shutil.copytree(self.L, self.B, symlinks=True)
        return self.B

    def person(self, n):
        lo = int(self.block.split('-')[0][len(self.prefix):]) if self.block.startswith(self.prefix + '3') else 0
        pid = f'{self.prefix}{lo + n:05d}'                # the block's own people (N1: R2g-a's lo..hi)
        if pid not in self.persons:
            p = os.path.join(self.L, self.blk_rel, pid, 'state.json')
            self.persons[pid] = (p, write(p, f'{{"face of": "{pid}"}}'.encode()))
        return pid

    def meta(self, pid):
        return {'person_id': pid, 'block': self.block, 'run': 'r3a', 'library': LIB, 'sampler': 'r3a_pool_v2',
                'face_state_sha256': self.persons[pid][1], 'recipe_sha256': sha(pid.encode()),
                'adult_table_sha256': self.gates[('people', 'table')]['sha256'],
                'adult_report_sha256': self.gates[('people', 'report')]['sha256']}

    def run_config(self):
        return {'template': 'mh:' + os.path.join(self.L, 'mh01'), 'groom_builder': 'stable_v1',
                'start_face': {'sha256': self.pool_sha, 'recipe_sha256': 'e' * 64},
                'shot_records': self.shot_records()}

    def shot_records(self, drop=()):
        """The staged shot records (P24c's form) of every ref full_entry staged so far, but those in drop."""
        p = os.path.join(self.L, 'shots', 'shot_records.jsonl')
        rows = [self.shot_rows[h] for h in sorted(self.shot_rows) if self.shot_rows[h]['shot'] not in drop]
        data = b''.join(json.dumps(r, sort_keys=True, separators=(',', ':')).encode() + b'\n' for r in rows)
        return {'path': p, 'sha256': write(p, data)}

    def gate_inputs(self):
        return {g + '_g14': {part: dict(self.gates[(g, part)]) for part in ('table', 'report')}
                for g in ('people', 'pool')}

    def rc_here(self, J, dry=True):
        rc = self.run_config()
        for g in ('people', 'pool'):
            rc[f'{g}_table'], rc[f'{g}_table_sha256'] = self.gates[(g, 'table')]['path'], \
                self.gates[(g, 'table')]['sha256']
            rc[f'{g}_report'], rc[f'{g}_report_sha256'] = self.gates[(g, 'report')]['path'], \
                self.gates[(g, 'report')]['sha256']
        return rc

    # ---- items
    def small_row(self, n, family='face_delta', recovery=None, variant=None, index=0, spare=False, split='dev'):
        pid = self.person(n)
        return {'id': f'r3a_{split}_small_{n:03d}', 'split': split, 'family': family, 'recovery': recovery,
                'variant': variant, 'index': index, 'spare': spare, 'person_id': pid, 'start_sha256': 'a' * 64,
                'version': 'fake'}

    def small_episode(self, row):
        pid = row['person_id']
        if row.get('refuse'):
            raise BuildError('the person is refused')
        spec = {'task_id': row['id'], 'kind': 'small', 'family': row['family'], 'form': 'code',
                'setup': [{'name': 'face.adjust_jaw_width', 'args': {'delta_mm': 1.0}}],
                'opening': [{'user': 'Make the jaw wider.'}], 'budget': 24, 'system': {'file': 's', 'sha256': 'b' * 64},
                'meta': self.meta(pid)}
        start = {'version': 'r3a_small_start_v1', 'person_id': pid, 'block': self.block,
                 'face': {'library': LIB, 'id': pid, 'sha256': self.persons[pid][1]},
                 'registry_entry': {pid: {'path': self.persons[pid][0], 'sha256': self.persons[pid][1],
                                          'block': self.block, 'recipe_sha256': sha(pid.encode())}},
                 'meta': self.meta(pid)}
        task = {'family': row['family'], 'recovery': row['recovery']}
        return {'spec': spec, 'task': task, 'oracle': {'cells': ['print(1)', 'print(2)']},
                'runner': {'groom_builder': 'stable_v1'}, 'start': start}

    def full_entry(self, n, index, spare=False, split='dev', light='studio', marker=''):
        pid = self.person(n)
        refs = []
        for k in (1, 2):
            p = os.path.join(self.L, 'refs', pid, f'ref{k}.png')
            h = write(p, f'ref {pid} {k}'.encode())
            refs.append({'image_id': f'{pid}_ref{k}', 'view': 'front' if k == 1 else 'side', 'size': [512, 512],
                         'file': p, 'image_sha256': h})
            self.shot_rows[h] = {'image_sha256': h, 'person_id': pid, 'shot': f'{pid}_ref{k}',
                                 'record': {'version': 'shot_m1_v1', 'of': f'{pid} ref{k}'}}
        seed = int(sha(pid.encode())[:15], 16)
        text = f'Build the person in the reference photos ({light} light). {marker}'
        spec = {'task_id': f'r3a_{split}_full_{index:03d}', 'kind': 'full', 'family': 'full_episode', 'form': 'code',
                'refs': refs, 'setup': [], 'start_seed': seed,
                'opening': [{'user': [{'type': 'text', 'text': text}] +
                             [{'type': 'image', 'ref': r['image_id']} for r in refs]}],
                'max_turns': 20, 'budget': 24, 'system': {'file': 's', 'sha256': 'b' * 64}, 'meta': self.meta(pid)}
        return {'spec': spec, 'task': {'family': 'full_episode', 'recovery': None},
                'oracle': None, 'runner': {'groom_builder': 'stable_v1'},
                'start': {'face': {'library': LIB, 'id': 'r3a_pool_mean', 'sha256': self.pool_sha}, 'seed': seed},
                'split': split, 'index': index, 'spare': spare}

    def item_of_small(self, row):
        ep = self.small_episode(row)
        return {'task_id': row['id'], 'kind': 'small', 'quota_key': fam_key(row['family'], row['recovery'],
                                                                             row['variant']),
                'index': row['index'], 'spare': row['spare'], 'seed': None, **ep}

    def item_of_full(self, e):
        return {'task_id': e['spec']['task_id'], 'kind': 'full', 'quota_key': 'full_episode', 'index': e['index'],
                'spare': e['spare'], 'seed': e['start']['seed'], 'spec': e['spec'], 'task': e['task'],
                'oracle': e['oracle'], 'runner': e['runner'], 'start': e['start']}

    def lists(self, small_rows, full_entries):
        """{full, small}: the two task lists written as JSONL, pinned."""
        out = {}
        for k, rows in (('small', small_rows), ('full', full_entries)):
            data = b''.join(json.dumps(r, sort_keys=True).encode() + b'\n' for r in rows)
            p = os.path.join(self.D, 'lists', f'{k}_{sha(data)[:16]}.jsonl')      # by content: lists never clobber
            out[k] = {'path': p, 'sha256': write(p, data)}
        return out


class FakeR2i:
    """R2i-a's keep_problems / record_tokens: rules by task id ({tid: [rules]}), tokens by task id (default 900)."""

    def __init__(self):
        self.rules, self.tokens, self.calls = {}, {}, []

    def keep_problems(self, rec):
        tid = rec['meta']['runner']['task_id']
        self.calls.append(('kp', tid))
        return [(r, f'rule {r} fails') for r in self.rules.get(tid, [])]

    def record_tokens(self, rec):
        tid = rec['meta']['runner']['task_id']
        self.calls.append(('rt', tid))
        return self.tokens.get(tid, 900)


MANIFEST_IDS = frozenset({'p26b_planted_hdri_alpha', 'p26b_planted_hdri_beta_2k'})   # a synthetic P3 manifest's ids
PLANTED = 'p26b_planted_hdri_beta_2k'          # in the manifest, in no item or spec (M2's test)


def job(J, *a, **k):
    """J.Job with the synthetic manifest's ids (M2's scrub set) unless the test names its own."""
    k.setdefault('manifest_ids', MANIFEST_IDS)
    return J.Job(*a, **k)


def mount_point(path):
    p = os.path.realpath(path)
    while not os.path.ismount(p):
        p = os.path.dirname(p)
    return p


def synthetic_d(test, mod, top):
    """Addendum 1 for synthetic fixtures: mod's D: constants point at the fixture (top, its mount point, and /proc as
    a laptop disk on another device); restored at cleanup."""
    for n, v in (('D_DATA', top), ('D_MOUNT', mount_point(top)), ('LAPTOP_DISK', '/proc')):
        test.addCleanup(setattr, mod, n, getattr(mod, n))
        setattr(mod, n, v)


def pins_file(J, folder, model, tag=TAG, prereg='a' * 64, name='r3a_pins_provisional', markers=True, **over):
    """The coordinator's provisional pins folder's form (P24c 716156e): folder/<name>/ holding a copy of
    this tree's runner/r3a_pins.py with the five constants set (over: other values, e.g. None) and a byte copy of
    runner/r3a_markers.py (markers: False leaves it out; bytes: those bytes instead). Returns its r3a_pins.py path."""
    runner = os.path.dirname(HERE)
    with open(os.path.join(runner, 'r3a_pins.py')) as f:
        src = f.read()
    vals = dict(PREREG_R3A_SHA256=prereg, LICENCE_TAG_R3A=tag, SYSTEM_PINS_R3A={'system_r3a.txt': 'b' * 64},
                ORACLE_MODEL_R3A=model, K_TABLE_R3A_SHA256=None)
    vals.update(over)
    src += '\n# provisional (test)\n' + ''.join(f'{k} = {v!r}\n' for k, v in vals.items())
    d = os.path.join(folder, name)
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, 'r3a_pins.py')
    with open(p, 'w') as f:
        f.write(src)
    if markers:
        with open(os.path.join(runner, 'r3a_markers.py'), 'rb') as f:
            data = f.read()
        with open(os.path.join(d, 'r3a_markers.py'), 'wb') as f:
            f.write(markers if isinstance(markers, bytes) else data)
    return p


def pins_module(J):
    """A fresh r3a_pins module of this tree (its values None), so a test never changes the runner's own module."""
    import importlib.util
    spec = importlib.util.spec_from_file_location('r3a_pins_test_copy', os.path.join(os.path.dirname(HERE),
                                                                                     'r3a_pins.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for k in J.PIN_FILE_NAMES:
        setattr(mod, k, None)
    return mod
