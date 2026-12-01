"""train1 Round A, on the laptop: the laptop's half of each checkpoint's checks (the machine's half is ckpt_driver.py).
Every --every seconds it reads the machine's OUT/ck folder and, per checkpoint, in order:
  - when gen_done is there: pulls the next-step outputs, scores them (score_ra.py) -> eval_laptop.jsonl;
  - when serve_ready is there: opens the ssh tunnel to the model server, starts the relay, runs the live builds of the
    fixed people under the shared laptop lock (live_run_ra.sh), turns them into samples/ and 'live' rows
    (live_to_samples.py), closes relay and tunnel, and tells the machine (live_done) so it can stop the server.
Ends on a STOP_CKPT file in the run folder, or when the machine's driver has ended and nothing is left.
It never rents, stops or deletes a machine. Blender runs only inside flock on the shared lock, at nice 19.
  python3 -I ckpt_laptop.py --run NAME --batch BATCH_DIR --stage STAGE_ROOT --tree TREE --mesh MESH.npz --dev-export DIR
        [--remote-out /root/train1/out_ra] [--every 60]
  test without a machine: --local-out DIR (the driver's OUT folder on this laptop) --no-tunnel --url http://127.0.0.1:PORT/gen"""
import argparse, json, os, shutil, signal, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import telemetry as TL

HERE = os.path.dirname(os.path.abspath(__file__))
LIVE = '/data/chargen_data/agent_tmp/live/train'
WORK = '/data/chargen_data/agent_tmp/train1/live_ra'
LOCK = '${CHARGEN_GPU_LOCK}'
PY = os.path.expanduser('~/venvs/chargen-tools/bin/python')
NPY = os.path.expanduser('~/venvs/chargen-model/bin/python')
STATE = os.path.expanduser('~/.local/state/chargen/train1/vb_state.json')
KEY = os.environ.get('CHARGEN_SSH_KEY') or os.path.expanduser('~/.ssh/id_ed25519')


def log(*a):
    print(time.strftime('%F %T'), *a, flush=True)


def box(*args, timeout=300):
    return subprocess.run([PY, '-I', os.path.join(HERE, 'box.py'), *args], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout)


class Machine:
    """The driver's OUT/ck folder: on the rented machine (through box.py), or a local folder in a test."""

    def __init__(self, a):
        self.a = a

    def listing(self):
        """({step: set of marker files}, status dict) or None when the machine cannot be reached."""
        if self.a.local_out:
            ck = os.path.join(self.a.local_out, 'ck')
            steps = {int(d[5:]): set(os.listdir(os.path.join(ck, d))) for d in (os.listdir(ck) if os.path.isdir(ck) else []) if d.startswith('step_')}
            return steps, TL.read_json(os.path.join(ck, 'status.json'), {}) or {}
        cmd = f'cd {self.a.remote_out}/ck 2>/dev/null || exit 0; for d in step_*; do [ -d "$d" ] && echo "DIR $d $(ls $d | tr "\\n" " ")"; done; echo "STATUS $(cat status.json 2>/dev/null | tr -d "\\n")"'
        try:
            p = box('ssh', cmd, timeout=120)
        except subprocess.TimeoutExpired:
            return None
        if p.returncode != 0:
            return None
        steps, status = {}, {}
        for ln in p.stdout.splitlines():
            if ln.startswith('DIR step_'):
                parts = ln.split()
                steps[int(parts[1][5:])] = set(parts[2:])
            elif ln.startswith('STATUS '):
                try:
                    status = json.loads(ln[7:])
                except ValueError:
                    pass
        return steps, status

    def fetch_gen(self, step, dst):
        os.makedirs(dst, exist_ok=True)
        if self.a.local_out:
            src = os.path.join(self.a.local_out, 'ck', f'step_{step}')
            for f in os.listdir(src):
                if f.startswith('gen_tuned.') and f.endswith('.jsonl'):
                    shutil.copyfile(os.path.join(src, f), os.path.join(dst, f))
            return True
        p = box('get', '-r', f'{self.a.remote_out}/ck/step_{step}', dst, timeout=600)      # the whole small folder: every stream's file, the logs
        src = os.path.join(dst, f'step_{step}')
        if p.returncode != 0 or not os.path.isdir(src):
            return False
        for f in os.listdir(src):
            if f.startswith('gen_tuned.') and f.endswith('.jsonl'):
                shutil.copyfile(os.path.join(src, f), os.path.join(dst, f))
        return True

    def live_done(self, step):
        if self.a.local_out:
            open(os.path.join(self.a.local_out, 'ck', f'step_{step}', 'live_done'), 'w').write(TL.now() + '\n'); return True
        return box('ssh', f'echo done > {self.a.remote_out}/ck/step_{step}/live_done', timeout=120).returncode == 0


def tunnel_open(port_local=8765):
    """My own ssh tunnel to the model server (127.0.0.1:8765 on the machine). -> Popen or None."""
    st = TL.read_json(STATE, {}) or {}
    if not st.get('id') or st.get('deleted'):
        log('no machine is recorded as up: no tunnel'); return None
    p = subprocess.Popen(['ssh', '-N', '-o', 'BatchMode=yes', '-o', 'IdentityAgent=none', '-o', 'IdentitiesOnly=yes', '-o', 'StrictHostKeyChecking=no',
                          '-o', 'UserKnownHostsFile=/dev/null', '-o', 'LogLevel=ERROR', '-o', 'ExitOnForwardFailure=yes', '-o', 'ServerAliveInterval=15',
                          '-o', 'ServerAliveCountMax=8', '-i', KEY, '-p', str(st['port']), '-L', f'127.0.0.1:{port_local}:127.0.0.1:8765', f'root@{st["host"]}'],
                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    for _ in range(20):
        time.sleep(1)
        if p.poll() is not None:
            log('the tunnel did not open'); return None
        if answers(f'http://127.0.0.1:{port_local}/'):
            return p
    log('the tunnel is open but the model does not answer')
    return p


def answers(url):
    import urllib.request
    try:
        return urllib.request.urlopen(url, timeout=8).read() == b'ok'
    except Exception:                               # noqa: BLE001
        return False


def stop(p):
    if p is not None and p.poll() is None:
        try:
            os.killpg(p.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            p.wait(20)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)


def event(D, note, level='info'):
    with open(os.path.join(D, 'events_laptop.jsonl'), 'a') as f:
        f.write(json.dumps({'t': TL.now(), 'note': note, 'level': level}) + '\n')


def live(a, D, W, step):
    """The live builds of one checkpoint. True when the converter wrote the samples."""
    out = os.path.join(W, f'step_{step}')
    k = 1
    while os.path.exists(out):                      # an earlier try of this checkpoint is kept, never written over
        k += 1; out = os.path.join(W, f'step_{step}_try{k}')
    spool = os.path.join(WORK, 'spool')
    os.makedirs(spool, exist_ok=True)
    for f in os.listdir(spool):                     # my own spool: old requests, replies and a stop mark
        if f.startswith(('req_', 'resp_')) or f == 'STOP':
            os.remove(os.path.join(spool, f))
    tun = None
    if not a.no_tunnel:
        tun = tunnel_open()
        if tun is None:
            event(D, f'Checkpoint of step {step:,}: the laptop could not reach the model server; no live builds for this checkpoint.', 'warn'); return False
    base = a.url.rsplit('/', 1)[0] + '/'
    if not answers(base):
        stop(tun); event(D, f'Checkpoint of step {step:,}: the model server does not answer; no live builds for this checkpoint.', 'warn'); return False
    rl = subprocess.Popen([NPY, '-I', '-B', os.path.join(HERE, 'relay.py'), spool, a.url], stdin=subprocess.DEVNULL,
                          stdout=open(os.path.join(W, f'relay_step_{step}.log'), 'a'), stderr=subprocess.STDOUT, start_new_session=True)
    event(D, f'Checkpoint of step {step:,}: live builds start on the laptop ({a.n_people} people; they wait for the laptop if another job holds it).')
    t0 = time.time()
    env = dict(os.environ, TREE=a.tree, STAGE=a.stage)
    try:
        rc = subprocess.run(['flock', LOCK, 'bash', os.path.join(HERE, 'live_run_ra.sh'), a.batch, out, a.run + f'-step{step}'], env=env, stdin=subprocess.DEVNULL,
                            stdout=open(out + '.log', 'a'), stderr=subprocess.STDOUT, timeout=a.live_timeout_min * 60).returncode
    except subprocess.TimeoutExpired:
        rc = 'timeout'
        open(os.path.join(out, 'STOP'), 'w').close() if os.path.isdir(out) else None
    open(os.path.join(spool, 'STOP'), 'w').close()
    time.sleep(1.5)
    stop(rl); stop(tun)
    os.remove(os.path.join(spool, 'STOP'))
    log('step', step, 'live job rc', rc, 'in', round(time.time() - t0), 's')
    conv = subprocess.run([NPY, '-I', '-B', os.path.join(HERE, 'live_to_samples.py'), '--batch', a.batch, '--out', out, '--mesh', a.mesh, '--run-dir', D, '--step', str(step),
                           '--tree', a.tree, '--set', a.set_name, '--model', a.model] + (['--fake-note', a.fake_note] if a.fake_note else []), stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=1800)
    open(os.path.join(W, f'convert_step_{step}.log'), 'a').write(conv.stdout + conv.stderr)
    if conv.returncode != 0:
        event(D, f'Checkpoint of step {step:,}: the live builds ran but their results could not be written ({(conv.stderr or "").strip().splitlines()[-1][:160] if conv.stderr.strip() else "no message"}).', 'warn')
    return conv.returncode == 0


def main():
    p = argparse.ArgumentParser()
    for k in ('run', 'batch', 'stage', 'tree', 'mesh', 'dev-export'):
        p.add_argument('--' + k, required=True)
    p.add_argument('--remote-out', default='/root/train1/out_ra'); p.add_argument('--local-out', default=''); p.add_argument('--every', type=int, default=60)
    p.add_argument('--url', default='http://127.0.0.1:8765/gen'); p.add_argument('--no-tunnel', action='store_true'); p.add_argument('--shards', type=int, default=2)
    p.add_argument('--live-timeout-min', type=float, default=140); p.add_argument('--fake-note', default=''); p.add_argument('--model', default='this run')
    p.add_argument('--once-live', type=int, default=-1)          # final evaluation: only the live builds of this batch, filed under this step, then end
    p.add_argument('--set-name', default='live')                 # (the model server is started by hand: go_ra.sh serve ADAPTER)
    a = p.parse_args()
    D, W = os.path.join(LIVE, a.run), os.path.join(WORK, a.run)
    for f in (os.path.join(a.batch, 'cases.json'), a.mesh, a.stage, a.tree, a.dev_export):       # nothing is created before the inputs exist
        if not os.path.exists(f):
            raise SystemExit(f'missing: {f}')
    a.n_people = len(json.load(open(os.path.join(a.batch, 'cases.json'))))
    os.makedirs(D, exist_ok=True); os.makedirs(W, exist_ok=True)
    if a.once_live >= 0:
        W = os.path.join(W, 'final_' + a.set_name); os.makedirs(W, exist_ok=True)
        ok = live(a, D, W, a.once_live)
        log('step', a.once_live, 'set', a.set_name, 'live builds', 'written' if ok else 'NOT written'); sys.exit(0 if ok else 1)
    m, marks = Machine(a), os.path.join(W, 'marks')
    os.makedirs(marks, exist_ok=True)
    has = lambda name: os.path.exists(os.path.join(marks, name))
    mark = lambda name: open(os.path.join(marks, name), 'w').write(TL.now() + '\n')
    misses = 0
    while not os.path.exists(os.path.join(D, 'STOP_CKPT')):
        t = time.time()
        got = m.listing()
        if got is None:
            misses += 1; log('the machine did not answer', f'({misses} in a row)')
        else:
            misses = 0
            steps, status = got
            for step in sorted(steps):
                files = steps[step]
                if 'gen_done' in files and not has(f'scored_{step}'):
                    dst = os.path.join(W, f'gen_step_{step}')
                    if m.fetch_gen(step, dst):
                        gens = sorted(os.path.join(dst, f) for f in os.listdir(dst) if f.startswith('gen_tuned.') and f.endswith('.jsonl'))
                        sc = subprocess.run([sys.executable, '-I', '-B', os.path.join(HERE, 'score_ra.py'), '--export', a.dev_export, '--set', 'dev', '--step', str(step),
                                             '--model', a.model, '--table', os.path.join(a.tree, 'scene_server', 'measure', 'data', 'readout_table_v1.json'),
                                             '--append', os.path.join(D, 'eval_laptop.jsonl'), '--json', os.path.join(dst, 'scores.json')] + gens,
                                            stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=1800)
                        open(os.path.join(dst, 'score.log'), 'w').write(sc.stdout + sc.stderr)
                        if sc.returncode == 0:
                            mark(f'scored_{step}')
                            event(D, f'Checkpoint of step {step:,}: next-step tests scored.')
                            log('step', step, 'scored:', ' | '.join(sc.stdout.strip().splitlines()[:3]))
                        else:
                            log('step', step, 'scoring failed:', (sc.stderr or '').strip().splitlines()[-1:] )
                if 'serve_ready' in files and 'done' not in files and not has(f'live_{step}'):
                    ok = live(a, D, W, step)
                    mark(f'live_{step}')
                    if not m.live_done(step):
                        log('step', step, 'could not tell the machine that the live builds are over (it stops the server by its own timeout)')
                    log('step', step, 'live builds', 'written' if ok else 'NOT written')
            if status.get('phase') == 'ended' and all(has(f'scored_{s}') or 'gen_done' not in f for s, f in steps.items()) \
                    and all(has(f'live_{s}') or 'serve_ready' not in f or 'done' in f for s, f in steps.items()):
                log('the machine\'s driver has ended and nothing is left'); break
        while time.time() - t < a.every and not os.path.exists(os.path.join(D, 'STOP_CKPT')):
            time.sleep(2)
    log('checkpoint loop ended')


if __name__ == '__main__':
    main()
