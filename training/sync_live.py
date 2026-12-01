"""train1 Round A: the laptop loop that keeps the live page's folder up to date while a run trains on the rented
machine. Training itself runs detached on the machine and does not need this loop: if the laptop sleeps or the line
drops, the next pull brings everything (each pull copies the machine's whole small telemetry folder, so nothing has
to be resumed in the middle).
  python3 -I sync_live.py --run NAME [--every 120] [--remote /root/train1/out_ra/live] [--source-dir DIR] [--once]
      --source-dir DIR   read a local folder instead of the machine (tests)
Folder: /data/chargen_data/agent_tmp/live/train/NAME/
  from the machine : run.json  metrics.jsonl  eval_box.jsonl  events.jsonl
  from the laptop  : eval_laptop.jsonl (scores of the checkpoint tests, the live checks)  events_laptop.jsonl
                     run_laptop.json (fields that win over the machine's: state "done", the final results, the sync block)
  what the page reads: run.json  metrics.jsonl  eval.jsonl  events.jsonl  samples/
A file STOP_SYNC in the folder ends the loop. The loop never deletes anything on the machine and never rents or stops one."""
import argparse, json, os, shutil, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import telemetry as TL

LIVE = '/data/chargen_data/agent_tmp/live/train'
BOX = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'box.py')
PY = os.path.expanduser('~/venvs/chargen-tools/bin/python')
FILES = ('run.json', 'metrics.jsonl', 'eval_box.jsonl', 'events.jsonl')


def log(*a):
    print(time.strftime('%F %T'), *a, flush=True)


def pull(a, tmp):
    """The machine's telemetry folder into tmp/live (a whole copy). True when run.json came and reads as JSON."""
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    if a.source_dir:
        try:
            shutil.copytree(a.source_dir, os.path.join(tmp, 'live'))
        except OSError as e:
            log('copy failed:', type(e).__name__); return False
    else:
        try:
            p = subprocess.run([PY, '-I', BOX, 'get', '-r', a.remote, tmp], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=240)
        except subprocess.TimeoutExpired:
            log('pull timed out'); return False
        if p.returncode != 0:
            log('pull failed:', (p.stdout + p.stderr).strip().splitlines()[-1][:160] if (p.stdout + p.stderr).strip() else p.returncode); return False
    return isinstance(TL.read_json(os.path.join(tmp, 'live', 'run.json')), dict)


def write_lines(path, rows):
    with open(path + '.tmp', 'w') as f:
        f.write(''.join(json.dumps(r) + '\n' for r in rows))
    os.replace(path + '.tmp', path)


def merge(D, got, sync):
    """Build the page's files from the machine's copy (got, may be None) and the laptop's own files."""
    box = os.path.join(D, 'box')
    if got:
        os.makedirs(box, exist_ok=True)
        for fn in FILES:
            src = os.path.join(got, fn)
            if os.path.exists(src):                # a file never gets shorter on the machine: keep the longer copy
                dst = os.path.join(box, fn)
                if fn == 'run.json' or not os.path.exists(dst) or os.path.getsize(src) >= os.path.getsize(dst):
                    shutil.copyfile(src, dst + '.tmp'); os.replace(dst + '.tmp', dst)
    run = TL.read_json(os.path.join(box, 'run.json'), {}) or {}
    over = TL.read_json(os.path.join(D, 'run_laptop.json'), {}) or {}
    for k, v in over.items():
        run[k] = dict(run[k], **v) if isinstance(v, dict) and isinstance(run.get(k), dict) else v
    run['sync'] = sync
    if run.get('state') in ('training', 'preparing', 'evaluating') and sync['seconds_since_good_pull'] is not None and sync['seconds_since_good_pull'] > 900:
        run['doing'] = 'the laptop has had no news from the training machine for %d minutes (training may well be going on)' % (sync['seconds_since_good_pull'] // 60)
    run.setdefault('state', 'preparing')
    TL.write_json(os.path.join(D, 'run.json'), run)
    m = TL.read_jsonl(os.path.join(box, 'metrics.jsonl'))
    seen, rows = set(), []
    for r in m:                                    # a restarted run writes its steps again: the later line wins
        seen.discard(r['step'])
    for r in reversed(m):
        if r['step'] not in seen:
            seen.add(r['step']); rows.append(r)
    write_lines(os.path.join(D, 'metrics.jsonl'), rows[::-1])
    ev = TL.read_jsonl(os.path.join(box, 'eval_box.jsonl')) + TL.read_jsonl(os.path.join(D, 'eval_laptop.jsonl'))
    last = {}
    for r in ev:
        last[(r['step'], r['set'], r['metric'])] = r
    write_lines(os.path.join(D, 'eval.jsonl'), sorted(last.values(), key=lambda r: (r['step'], r['t'])))
    es = TL.read_jsonl(os.path.join(box, 'events.jsonl')) + TL.read_jsonl(os.path.join(D, 'events_laptop.jsonl'))
    write_lines(os.path.join(D, 'events.jsonl'), sorted(es, key=lambda r: r['t']))
    return run, len(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', required=True); p.add_argument('--every', type=int, default=120)
    p.add_argument('--remote', default='/root/train1/out_ra/live'); p.add_argument('--source-dir', default=''); p.add_argument('--once', action='store_true')
    a = p.parse_args()
    assert a.run and '/' not in a.run and a.run != '_demo'
    D = os.path.join(LIVE, a.run)
    os.makedirs(os.path.join(D, 'samples'), exist_ok=True)
    tele = TL.Tele.__new__(TL.Tele); tele.dir = D          # only for event lines of the laptop
    tmp = os.path.join(D, 'pull_tmp')
    good, fails, n = None, 0, 0
    while not os.path.exists(os.path.join(D, 'STOP_SYNC')):
        t = time.time()
        ok = pull(a, tmp)
        if ok:
            if fails >= 3:
                tele._append('events_laptop.jsonl', {'t': TL.now(), 'note': f'The laptop reaches the training machine again after {fails} failed tries.', 'level': 'info'})
            good, fails = time.time(), 0
        else:
            fails += 1
            if fails == 3:
                tele._append('events_laptop.jsonl', {'t': TL.now(), 'note': 'The laptop could not reach the training machine three times in a row. Training runs on the machine by itself; the page shows the last numbers that came.', 'level': 'warn'})
        sync = {'last_try_at': TL.now(), 'last_pull_ok': ok, 'last_good_pull_at': TL.now(good) if good else None, 'pulls_failed_in_a_row': fails,
                'seconds_since_good_pull': round(time.time() - good) if good else None, 'every_s': a.every}
        run, steps = merge(D, os.path.join(tmp, 'live') if ok else None, sync)
        n += 1
        log(f'pull {n}:', 'ok' if ok else f'FAILED ({fails} in a row)', '| state', run.get('state'), '| steps', steps)
        if a.once or (run.get('state') in ('done', 'failed', 'stopped') and ok and n > 1 and (TL.read_json(os.path.join(D, 'run_laptop.json'), {}) or {}).get('sync_may_end')):
            break
        while time.time() - t < a.every and not os.path.exists(os.path.join(D, 'STOP_SYNC')):
            time.sleep(2)
    shutil.rmtree(tmp, ignore_errors=True)
    log('sync loop ended')


if __name__ == '__main__':
    main()
