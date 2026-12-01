"""train1 live episodes (v3: --replay plays scripted cells first, for the planted-fault cases): the data run's laptop job (runner/r3a_dataset_job.py, unchanged, loaded from my worktree)
with the trained model as the policy instead of the scripted solver. Runs inside `unshare -n` (no network): each
model request goes out as a file in SPOOL (relay.py posts it to the box). Writes NO dataset record: one JSON per
episode under OUT/episodes/, the images the model saw and the final front render. Never training data.
  python -I -B live_job.py --batch DIR --out DIR --stage-root DIR --spool DIR --policy NAME"""
import argparse, importlib.util, json, os, re, subprocess, sys, time, traceback

NUM_S = re.compile(r'\d+(\.\d+)? s\b')          # timings differ from run to run

# v2: the R3b tree, read-only (-B, nothing written); the measure service's interpreter and assets come from the
# main tree through CHARGEN_MEASURE_PYTHON / CHARGEN_MEASURE_ASSETS (set by live_run_v2.sh)
WT = os.environ.get('TRAIN1_TREE') or os.path.expandvars('${CHARGEN_REPO}_wt/r3b')
MIN_MEM_GIB, MIN_GPU_FREE_MB = 10.0, 5000   # GPU guard 5,000 MB (coordinator's; unchanged). Memory: a head with hair holds about 5.8 GiB
KEEP = ('task_id', 'kind', 'family', 'world', 'error', 'end_reason', 'submitted', 'same', 'rebuild_ok', 'submit_text',
        'export_text', 'submit_errors', 'turn_log', 'messages', 'timing', 'final', 'invalid', 'recovered_faults',
        'refused_calls')


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def mem_gib():
    for ln in open('/proc/meminfo'):
        if ln.startswith('MemAvailable:'):
            return int(ln.split()[1]) / 2**20
    return 0.0


def gpu_free_mb():
    try:
        o = subprocess.run(['/usr/lib/wsl/lib/nvidia-smi', '--query-gpu=memory.total,memory.used', '--format=csv,noheader,nounits'],
                           capture_output=True, text=True, timeout=30).stdout.strip().splitlines()[0]
        tot, used = [float(x) for x in o.split(',')]
        return tot - used
    except Exception as e:                          # noqa: BLE001
        log('nvidia-smi failed:', type(e).__name__)
        return None


def wait_for_room(max_wait_s=1800):
    t0 = time.time()
    while True:
        m, g = mem_gib(), gpu_free_mb()
        if m >= MIN_MEM_GIB and g is not None and g >= MIN_GPU_FREE_MB:
            log(f'room ok: MemAvailable {m:.1f} GiB, GPU free {g:.0f} MB')
            return True
        if time.time() - t0 > max_wait_s:
            log(f'NO ROOM after {max_wait_s} s: MemAvailable {m:.1f} GiB, GPU free {g}')
            return False
        log(f'waiting for room: MemAvailable {m:.1f} GiB (need {MIN_MEM_GIB}), GPU free {g} MB (need {MIN_GPU_FREE_MB})')
        time.sleep(30)


class ModelStep:
    """run_episode's policy: the request's messages -> the spool -> the model's reply text."""

    def __init__(self, spool, tag, replay=None):
        self.spool, self.tag, self.n, self.turns = spool, tag, 0, []
        self.replay, self.replayed = list((replay or {}).get('cells') or []), []     # v3: scripted cells played first
        self.expect = list((replay or {}).get('replies') or [])
        os.makedirs(os.path.join(spool, 'images'), exist_ok=True)

    @staticmethod
    def last_tool_text(req):
        for m in reversed(req['messages']):
            if m.get('role') == 'tool':
                c = m.get('content')
                return c if isinstance(c, str) else ' '.join(x.get('text', '') for x in c if isinstance(x, dict) and x.get('type') == 'text')
            if m.get('role') == 'assistant':
                break
        return None

    def __call__(self, req, ep):
        k = len(self.replayed)
        if 0 < k <= len(self.expect):              # the live reply to the scripted cell before this one, against the record's
            got = self.last_tool_text(req)
            self.replayed[k - 1]['reply_equal'] = got is not None and NUM_S.sub('N s', got) == NUM_S.sub('N s', self.expect[k - 1])
            self.replayed[k - 1]['live_reply_tail'] = (got or '')[-400:]
        if k < len(self.replay):
            self.replayed.append({'cell': k})
            log(f'  scripted cell {k + 1} of {len(self.replay)} replayed' + ('' if k == 0 else f' (reply to the one before equal to the record: {self.replayed[k - 1].get("reply_equal")})'))
            return self.replay[k]
        self.n += 1
        shas = []
        for b, h, _im, _e in (ep.ep.images if ep.ep is not None else []):
            p = os.path.join(self.spool, 'images', h)
            if not os.path.exists(p):
                with open(p + '.tmp', 'wb') as f:
                    f.write(b)
                os.replace(p + '.tmp', p)
            shas.append(h)
        name = f'{self.tag}_{os.getpid()}_{self.n:02d}'
        body = {'messages': req['messages'], 'image_shas': sorted(set(shas)), 'max_new_tokens': int(req['max_tokens'])}
        rq = os.path.join(self.spool, f'req_{name}.json')
        with open(rq + '.tmp', 'w') as f:
            json.dump(body, f)
        os.replace(rq + '.tmp', rq)
        rp, t0 = os.path.join(self.spool, f'resp_{name}.json'), time.time()
        while not os.path.exists(rp):
            if time.time() - t0 > 900:
                raise RuntimeError('no reply from the model in 900 s')
            time.sleep(0.1)
        out = json.load(open(rp))
        if 'error' in out:
            raise RuntimeError('the model server failed: ' + str(out['error'])[:300])
        self.turns.append({k: out.get(k) for k in ('n_new', 'n_prompt', 'seconds', 'relay_s')})
        log(f'  turn {self.n}: prompt {out.get("n_prompt")} tok, wrote {out.get("n_new")} tok in {out.get("seconds")} s')
        return out['text']


def main():
    ap = argparse.ArgumentParser()
    for k in ('batch', 'out', 'stage-root', 'spool', 'policy'):
        ap.add_argument('--' + k, required=True)
    ap.add_argument('--check-only', action='store_true')
    ap.add_argument('--scripted', action='store_true')    # the tree's own scripted solver is the policy (the data run's; no model, no spool): the pre-flight
    ap.add_argument('--replay', default='')        # JSON {task_id: {cells: [assistant texts], replies: [the record's tool texts]}}
    a = ap.parse_args()
    spec_ = importlib.util.spec_from_file_location('r3a_dataset_job', os.path.join(WT, 'runner', 'r3a_dataset_job.py'))
    J = importlib.util.module_from_spec(spec_); sys.modules['r3a_dataset_job'] = J; spec_.loader.exec_module(J)
    J.install_hook()
    assert J.data_root_problem(a.out) is None, J.data_root_problem(a.out)
    job = J.Job(a.batch, a.out, a.stage_root)
    os.makedirs(job.job_dir, exist_ok=True)
    edir, idir = os.path.join(a.out, 'episodes'), os.path.join(a.out, 'images')
    os.makedirs(edir, exist_ok=True); os.makedirs(idir, exist_ok=True)
    batch, items, bsha = J.read_batch(a.batch)
    job.run_id, job.batch_sha256 = batch['run_id'], bsha
    cfg, _writer, tok, fplan, rc = job._setup(batch, items)      # the job's own set-up checks; the writer is never used
    log('set-up ok:', batch['run_id'], len(items), 'tasks; policy', a.policy, '; threads', rc.get('threads'), 'device', rc.get('device'))
    if a.check_only:
        for t, item in zip(batch['tasks'], items):
            spec = J.start_adapter(item, rc, batch['stage'], a.stage_root, batch['mode'])
            probs = job.api.spec_problems(spec)
            log('check', t['task_id'], item['kind'], 'spec problems:', probs or 'none')
        log('CHECK ONLY: no episode started'); return
    replay = json.load(open(a.replay)) if a.replay else {}
    assert not set(replay) - {t['task_id'] for t in batch['tasks']}, 'replay names tasks that are not in the batch'
    for t, item in zip(batch['tasks'], items):
        tid = t['task_id']
        if os.path.exists(os.path.join(a.out, 'STOP')):
            log('STOP file: no further episode'); break
        if not wait_for_room():
            break
        log('EPISODE', tid, item['kind'])
        row = {'task_id': tid, 'kind': item['kind'], 'policy': a.policy, 'not_training_data': True, 'started': time.strftime('%F %T %Z')}
        t0 = time.time()
        try:
            spec = J.start_adapter(item, rc, batch['stage'], a.stage_root, batch['mode'])
            probs = job.api.spec_problems(spec)
            assert not probs, probs
            tdir = os.path.join(job.job_dir, 'tasks', tid)
            os.makedirs(tdir, exist_ok=True)
            pol = J.OracleStep(item, bool(job.O.frozen_mode()), job.O) if a.scripted else ModelStep(a.spool, tid, replay.get(tid))
            with J.DetailEnv(os.path.join(tdir, 'details.raw.jsonl')):
                res = job.api.run_episode(spec, cfg, pol, tok, final_plan=fplan)
            row.update({k: res.get(k) for k in KEEP})
            if a.scripted:
                info = pol.close(res.get('end_reason'))
                row['gen_turns'], row['replayed'], row['scripted_solver'] = [], [], {k: info.get(k) for k in ('status', 'fail_kind', 'version')}
            else:
                row['gen_turns'] = pol.turns
                row['replayed'] = pol.replayed
            for h, im in (res.get('images') or {}).items():
                p = os.path.join(idir, f'{h}.{im.get("ext") or "jpg"}')
                if not os.path.exists(p):
                    open(p, 'wb').write(im['bytes'])
            ff = res.get('final_front')
            if isinstance(ff, dict) and ff.get('bytes'):
                p = os.path.join(idir, f'final_front_{tid}.jpg')
                open(p, 'wb').write(bytes(ff['bytes']))
                row['final_front'] = {'path': p, 'sha256': ff.get('sha256'), 'size': ff.get('size')}
        except BaseException as e:                  # noqa: BLE001 - one episode's failure never hides: it is written
            row['exception'] = f'{type(e).__name__}: {e}'[:2000]
            row['traceback'] = traceback.format_exc()[-4000:]
            log('EPISODE FAILED', tid, row['exception'][:300])
            if isinstance(e, KeyboardInterrupt):
                raise
        row['elapsed_s'] = round(time.time() - t0, 1)
        with open(os.path.join(edir, tid + '.json'), 'w') as f:
            json.dump(row, f, indent=1, default=lambda o: f'<{type(o).__name__}>')
        log('END', tid, json.dumps({k: row.get(k) for k in ('end_reason', 'submitted', 'same', 'rebuild_ok', 'error', 'elapsed_s')}),
            'final', json.dumps((row.get('final') or {}).get('status') if isinstance(row.get('final'), dict) else None))
    log('LIVE JOB DONE')


if __name__ == '__main__':
    main()
