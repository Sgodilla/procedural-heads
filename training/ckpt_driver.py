"""train1 Round A, on the training machine: the checks of each numbered checkpoint, beside training.
The trainer writes OUT/ckpt_ready/step_<N> when adapter_step_<N> is saved. For each, in order, this driver:
  1. writes OUT/LIVE_WINDOW (text 'small' or 'pause') and waits for the trainer's answer in OUT/live_ack
     ('small' = training goes on with checkpointing for every row; 'pause' = training waits);
  2. runs the next-step tests (evalgen.py on the fixed turns of the development block), --shards streams at once
     -> OUT/ck/step_<N>/gen_tuned.s<i>.jsonl, then the file gen_done;
  3. starts the model server with that adapter (127.0.0.1 only) and writes serve_ready;
  4. waits for the laptop's live builds to end (the laptop writes live_done) or for --live-timeout-min;
  5. stops the server (its own pid), removes LIVE_WINDOW, writes done.
OUT/ck/status.json always says where it is. A file OUT/ck/STOP ends the driver after the current checkpoint.
The driver ends by itself when training is over (OUT/done.json, or a failed/stopped state) and nothing is waiting.
Plain Python, no torch. The two commands can be replaced for a test without a GPU (--gen-cmd, --serve-cmd).
  python ckpt_driver.py --out OUT --model M --dev DEV_DIR --turns ck_turns.json [--mode small] [--shards 2]"""
import argparse, json, os, shlex, signal, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import telemetry as TL

HERE = os.path.dirname(os.path.abspath(__file__))


def log(*a):
    print(time.strftime('%F %T'), *a, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', required=True); p.add_argument('--model', default=''); p.add_argument('--dev', default=''); p.add_argument('--turns', default='')
    p.add_argument('--mode', default='small', choices=('small', 'pause')); p.add_argument('--shards', type=int, default=2)
    p.add_argument('--port', type=int, default=8765); p.add_argument('--py', default=sys.executable)
    p.add_argument('--live-timeout-min', type=float, default=150); p.add_argument('--ack-timeout-s', type=float, default=900)
    p.add_argument('--poll', type=float, default=10)
    p.add_argument('--gen-cmd', default=''); p.add_argument('--serve-cmd', default='')      # templates with {adapter} {out} {shard} {port}
    a = p.parse_args()
    ck = os.path.join(a.out, 'ck')
    os.makedirs(ck, exist_ok=True)
    tele = TL.Tele.__new__(TL.Tele); tele.dir = os.path.join(a.out, 'live')
    os.makedirs(tele.dir, exist_ok=True)
    gen_cmd = a.gen_cmd or f'{shlex.quote(a.py)} -u {HERE}/evalgen.py --data {shlex.quote(a.dev)} --model {shlex.quote(a.model)} --adapter {{adapter}} --out {{out}} --turns {shlex.quote(a.turns)} --shard {{shard}}'
    serve_cmd = a.serve_cmd or f'{shlex.quote(a.py)} -u {HERE}/serve.py --model {shlex.quote(a.model)} --adapter {{adapter}} --port {{port}} --cache {shlex.quote(os.path.join(ck, "cache"))}'
    env = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
    lw, ackf = os.path.join(a.out, 'LIVE_WINDOW'), os.path.join(a.out, 'live_ack')

    def status(**kw):
        TL.write_json(os.path.join(ck, 'status.json'), dict(kw, t=TL.now()))

    def training_over():
        if os.path.exists(os.path.join(a.out, 'done.json')):
            return True
        return (TL.read_json(os.path.join(tele.dir, 'run.json'), {}) or {}).get('state') in ('failed', 'stopped')

    def pending():
        d = os.path.join(a.out, 'ckpt_ready')
        steps = sorted(int(f[5:]) for f in (os.listdir(d) if os.path.isdir(d) else []) if f.startswith('step_') and f[5:].isdigit())
        return [s for s in steps if not os.path.exists(os.path.join(ck, f'step_{s}', 'done'))]

    status(phase='waiting', step=None)
    log('driver up; mode', a.mode)
    while True:
        todo = pending()
        if not todo:
            if os.path.exists(os.path.join(ck, 'STOP')) or training_over():
                break
            time.sleep(a.poll); continue
        step = todo[0]
        d = os.path.join(ck, f'step_{step}')
        os.makedirs(d, exist_ok=True)
        adapter = os.path.join(a.out, f'adapter_step_{step}')
        t0 = time.time()
        res = {'step': step, 'mode': a.mode, 'started': TL.now()}
        # 1. the window
        if not training_over():
            with open(lw + '.tmp', 'w') as f:
                f.write(a.mode)
            os.replace(lw + '.tmp', lw)
            while time.time() - t0 < a.ack_timeout_s and not training_over():
                try:
                    if open(ackf).read().split()[0] == a.mode:
                        break
                except (OSError, IndexError):
                    pass
                time.sleep(2)
            else:
                res['window'] = 'the trainer did not answer; the checks run anyway'
            log('step', step, 'window', a.mode, 'answered after', round(time.time() - t0), 's')
        # 2. the next-step tests
        if not os.path.exists(os.path.join(d, 'gen_done')):
            status(phase='next-step tests', step=step)
            tg = time.time()
            procs = []
            for i in range(a.shards):
                out = os.path.join(d, f'gen_tuned.s{i}.jsonl')
                cmd = gen_cmd.format(adapter=shlex.quote(adapter), out=shlex.quote(out), shard=f'{i}/{a.shards}', port=a.port)
                procs.append(subprocess.Popen(cmd, shell=True, env=env, stdout=open(os.path.join(d, f'gen.s{i}.log'), 'a'), stderr=subprocess.STDOUT))
            rcs = [q.wait() for q in procs]
            if any(rcs):                            # a stream that ran out of card memory goes on where it stopped, alone
                log('step', step, 'gen return codes', rcs, ': once more, one stream at a time')
                rcs = []
                for i in range(a.shards):
                    out = os.path.join(d, f'gen_tuned.s{i}.jsonl')
                    cmd = gen_cmd.format(adapter=shlex.quote(adapter), out=shlex.quote(out), shard=f'{i}/{a.shards}', port=a.port)
                    rcs.append(subprocess.run(cmd, shell=True, env=env, stdout=open(os.path.join(d, f'gen.s{i}.log'), 'a'), stderr=subprocess.STDOUT).returncode)
            n = 0
            for i in range(a.shards):
                try:
                    n += sum(1 for _ in open(os.path.join(d, f'gen_tuned.s{i}.jsonl')))
                except OSError:
                    pass
            res['gen'] = {'return_codes': rcs, 'turns': n, 'seconds': round(time.time() - tg)}
            TL.write_json(os.path.join(d, 'gen_done'), res['gen'])
            tele._append('events.jsonl', {'t': TL.now(), 'level': 'info' if not any(rcs) else 'warn',
                                          'note': f'Checkpoint of step {step:,}: next-step tests written ({n} turns in {round((time.time() - tg) / 60)} min)' + ('.' if not any(rcs) else '; a stream failed, the scores cover the turns that were written.')})
            log('step', step, 'gen', res['gen'])
        # 3. the model server
        status(phase='starting the model server', step=step)
        slog = os.path.join(d, 'serve.log')
        srv = subprocess.Popen(serve_cmd.format(adapter=shlex.quote(adapter), out='', shard='', port=a.port), shell=True, env=env,
                               stdout=open(slog, 'w'), stderr=subprocess.STDOUT, start_new_session=True)
        ts, ready = time.time(), False
        while time.time() - ts < 600 and srv.poll() is None:
            if 'READY' in open(slog).read():
                ready = True; break
            time.sleep(2)
        if ready:
            TL.write_json(os.path.join(d, 'serve_ready'), {'port': a.port, 't': TL.now(), 'adapter': os.path.basename(adapter)})
            status(phase='model server up, waiting for the live builds', step=step, port=a.port)
            log('step', step, 'server ready after', round(time.time() - ts), 's')
            # 4. the laptop's live builds
            while time.time() - ts < a.live_timeout_min * 60 and srv.poll() is None and not os.path.exists(os.path.join(d, 'live_done')):
                time.sleep(a.poll)
            res['live'] = 'done' if os.path.exists(os.path.join(d, 'live_done')) else ('the server died' if srv.poll() is not None else f'no word from the laptop in {a.live_timeout_min:.0f} min')
        else:
            res['live'] = 'the model server did not come up'
            tele._append('events.jsonl', {'t': TL.now(), 'level': 'warn', 'note': f'Checkpoint of step {step:,}: the model server did not come up on the training machine; no live builds for this checkpoint.'})
        if res['live'] != 'done':
            log('step', step, 'live:', res['live'])
        # 5. clean up
        if srv.poll() is None:
            try:
                os.killpg(srv.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                srv.wait(60)
            except subprocess.TimeoutExpired:
                os.killpg(srv.pid, signal.SIGKILL); srv.wait(30)
        try:
            os.remove(lw)
        except OSError:
            pass
        res.update(ended=TL.now(), seconds=round(time.time() - t0))
        TL.write_json(os.path.join(d, 'done'), res)
        status(phase='waiting', step=None, last_done=step)
        log('step', step, 'done in', res['seconds'], 's')
    status(phase='ended', step=None)
    log('driver ended')


if __name__ == '__main__':
    main()
