"""A fake bench/vastbox.py for the box-round tests (L1a). No Vast, no ssh, no network: the "box" is a
folder on the laptop and `ssh CMD` runs `bash -c CMD` there. Same verbs, arguments, state keys and exit codes as
vastbox for what runner/box_round.py uses:

  create --gpu G --max-dph X --disk N --deadline-min M --label L --tries 1 --min-cpu N --min-down N --exclude-machines F
  adopt --max-wait S | ssh CMD --timeout S | put LOCAL REMOTE | get REMOTE LOCAL | status | extend N | delete | boxes
  watchdog | sweep

Like vastbox, it journals to $VASTBOX_JOURNAL (L1a fix round 1, MUST 1): a create writes the uncertain_create marker
before its "PUT", then the state, 'created' and 'uncertain_cleared'; a delete writes 'deleted' or
'delete_unconfirmed'; sweep clears every open marker (no orphan found) with 'uncertain_cleared'.

Settings come from $FAKE_VB_CONF (JSON): box (the box root), timer_root, calls (a JSONL log of every call), faults (a
JSON file read at each call), procs (a file of the pids this fake started), path (a folder put first on PATH for
ssh: a fake nvidia-smi) and dph. A create arms a fake on-box timer (timer_root/deadline_epoch, a sleeping process with
'deadline_epoch' in its command line, its pid in timer_root/selfdelete.pid) and a fake watchdog (a process running a
file named vast_watchdog.py with vastbox's arguments). delete stops both by pid. Both sleep at most an hour and end as
soon as the test process named by the conf's 'owner' ('pid:starttime') is gone (L1a patch 4 v2: a test run killed
outright never leaves them behind); the timer's command line also holds the conf's procs path (the test's check that
no fake outlives its test finds it by that). Faults (keys of the faults file):
  create_rc N         exit N, no box             create_box_rc N   a box with ssh, then exit N
  create_no_host      a box without ssh, exit 1 (a cut create: resume adopts it)
  no_watchdog         no watchdog process        no_timer          no on-box timer
  timer_skew S        deadline_epoch off by S    label L / no_account_key   what the state records
  delete_rc N         exit N; N = 3 marks delete_unconfirmed       status S   status prints S
  boxes_rc N          boxes exits N              extend_rc N       extend exits N, nothing changed
  extend_to S         extend sets the deadline to now + S seconds (whatever N was)
  put_rc N            put exits N (5: a licence refusal), nothing copied     put_corrupt N   the next N puts add a byte
  create_sleep S      create sleeps S seconds first (a create still running when its caller is interrupted)
  get_corrupt N       the next N gets write other bytes             get_rc N   get exits N
  ssh_rc N / ssh_rc_match TEXT   ssh exits N (for commands holding TEXT)
  ssh_rc_times K      with ssh_rc: only the next K matching commands fail (a blip), then the fault clears itself
  ssh_out TEXT / ssh_out_match TEXT   ssh prints TEXT and exits 0 (for commands holding TEXT): an unparseable answer
  crash_after_marker  create journals its marker, then dies by SIGKILL before the state is saved (a WSL crash)
  delete_sleep S      delete sleeps S seconds first (a delete still running when its caller is interrupted)
  sweep_rc N          sweep exits N and clears nothing
"""
import json
import os
import shutil
import subprocess
import sys
import time

CONF = json.load(open(os.environ['FAKE_VB_CONF']))
STATE = os.environ['VASTBOX_STATE']
JOURNAL = os.environ.get('VASTBOX_JOURNAL') or os.path.splitext(STATE)[0] + '_boxes.jsonl'


def journal(event, **kw):
    rec = dict(kw, event=event, at=round(time.time(), 1), when=time.strftime('%Y-%m-%d %H:%M:%S %Z'))
    with open(JOURNAL, 'a') as f:
        f.write(json.dumps(rec, sort_keys=True) + '\n')
        f.flush()
        os.fsync(f.fileno())


def faults():
    try:
        with open(CONF['faults']) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def set_fault(k, v):
    F = faults()
    if v is None:
        F.pop(k, None)
    else:
        F[k] = v
    with open(CONF['faults'], 'w') as f:
        json.dump(F, f)


def load():
    try:
        with open(STATE) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def save(st):
    with open(STATE + '.tmp', 'w') as f:
        json.dump(st, f)
    os.replace(STATE + '.tmp', STATE)


# The fake watchdog's and timer's body: sleep up to an hour, but end once the owning test process is gone.
SLEEPER = r'''import os, time
owner = os.environ.get('FAKE_VB_OWNER', '')


def owner_alive():
    if not owner:
        return True
    pid, _, start = owner.partition(':')
    try:
        with open(f'/proc/{int(pid)}/stat') as f:
            st = f.read().rsplit(')', 1)[1].split()
        return st[0] != 'Z' and st[19] == start
    except (OSError, ValueError, IndexError):
        return False


t0 = time.time()
while time.time() - t0 < 3600 and owner_alive():
    time.sleep(0.5)
'''


def spawn(argv):
    p = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         start_new_session=True, env=dict(os.environ, FAKE_VB_OWNER=str(CONF.get('owner') or '')))
    with open(CONF['procs'], 'a') as f:
        f.write(f'{p.pid}\n')
    return p.pid


def stop(pid, needle):
    """Stop our own fake process by pid, only when its command line still holds needle."""
    try:
        with open(f'/proc/{int(pid)}/cmdline', 'rb') as f:
            if needle.encode() not in f.read():
                return
        os.kill(int(pid), 15)
    except (OSError, ValueError, TypeError):
        pass


def watchdog(st):
    if st.get('watchdog_pid'):
        stop(st['watchdog_pid'], 'vast_watchdog.py')
    wd = os.path.join(os.path.dirname(CONF['faults']), 'vast_watchdog.py')
    if not os.path.exists(wd):
        with open(wd, 'w') as f:
            f.write(SLEEPER)
    st['watchdog_pid'] = spawn([sys.executable, wd, str(st['id']), str(int(st['deadline'])),
                                os.environ.get('VASTBOX_LOG', 'log'), st.get('vast_label') or ''])


def timer(st, skew=0):
    root = CONF['timer_root']
    os.makedirs(root, exist_ok=True)
    pf = os.path.join(root, 'selfdelete.pid')
    try:
        stop(int(open(pf).read().strip()), 'deadline_epoch')
    except (OSError, ValueError):
        pass
    with open(os.path.join(root, 'deadline_epoch'), 'w') as f:
        f.write(f'{int(st["deadline"] + 300 + skew)}\n')
    pid = spawn([sys.executable, '-c', SLEEPER, 'deadline_epoch', CONF['procs']])
    with open(pf, 'w') as f:
        f.write(f'{pid}\n')


def arg(args, k, default=None):
    return args[args.index(k) + 1] if k in args else default


def new_box(args, F, host=True):
    now = time.time()
    marker = {'create_call': 'c1', 'offer': 77, 'machine_id': CONF.get('machine_id', 9001),
              'label': F.get('label', arg(args, '--label')), 'why': 'pending'}
    journal('uncertain_create', **marker)                 # vastbox's write-ahead marker, before the PUT
    if F.get('crash_after_marker'):
        os.kill(os.getpid(), 9)                           # dies here: the marker only, no state
    st = {'id': 4242000 + int(now) % 1000, 'dph': CONF.get('dph', 0.42), 'dph_kind': 'live' if host else 'offer',
          'created_at': now, 'deadline': now + int(arg(args, '--deadline-min', '85')) * 60,
          'label': F.get('label', arg(args, '--label')), 'deleted': False,
          'ssh_key': os.environ.get('VASTBOX_SSH_KEY', '/nokey'), 'account_key': not F.get('no_account_key'),
          'create_call': 'c1', 'vast_label': f'{F.get("label", arg(args, "--label"))}-c1', 'offer': 77,
          'machine_id': CONF.get('machine_id', 9001), 'host_id': 31}
    if host:
        st.update(host='127.0.0.1', port=22)
    if not F.get('no_watchdog'):
        watchdog(st)
    if not F.get('no_timer'):
        timer(st, F.get('timer_skew', 0))
    save(st)
    journal('created', id=st['id'], create_call='c1', label=st['label'], machine_id=st['machine_id'])
    journal('uncertain_cleared', create_call='c1', offer=77, found=[st['id']])
    return st


def main(argv):
    verb, args = argv[0], argv[1:]
    with open(CONF['calls'], 'a') as f:
        f.write(json.dumps([verb] + args + [STATE]) + '\n')
    F = faults()
    st = load()
    if verb == 'create':
        time.sleep(F.get('create_sleep', 0))
        if 'create_rc' in F:
            return F['create_rc']
        if F.get('create_no_host'):
            new_box(args, F, host=False)
            return 1
        new_box(args, F)
        return F.get('create_box_rc', 0)
    if verb == 'adopt':
        if not st.get('id') or st.get('deleted'):
            return 1
        st.update(host='127.0.0.1', port=22, dph_kind='live')
        save(st)
        return 0
    if verb == 'ssh':
        cmd = args[0]
        if 'ssh_rc' in F and F.get('ssh_rc_match', '') in cmd:
            if 'ssh_rc_times' in F:                      # a blip: the next K matching commands fail, then none
                left = int(F['ssh_rc_times'])
                if left <= 0:
                    set_fault('ssh_rc', None)
                    set_fault('ssh_rc_times', None)
                    F = faults()
                else:
                    set_fault('ssh_rc_times', left - 1)
            if 'ssh_rc' in F:
                print('SSH_TIMEOUT' if F['ssh_rc'] == 124 else 'fake ssh failure')
                return F['ssh_rc']
        if 'ssh_out' in F and F.get('ssh_out_match', '') in cmd:
            print(F['ssh_out'])
            return 0
        env = dict(os.environ)
        if CONF.get('path'):
            env['PATH'] = CONF['path'] + os.pathsep + env.get('PATH', '')
        try:
            p = subprocess.run(['bash', '-c', cmd], cwd=CONF['box'], capture_output=True, text=True,
                               timeout=int(arg(args, '--timeout', '600')), stdin=subprocess.DEVNULL, env=env)
        except subprocess.TimeoutExpired:
            print('SSH_TIMEOUT')
            return 124
        print(p.stdout + p.stderr, end='')
        return p.returncode
    if verb == 'put':
        if 'put_rc' in F:
            print('licence guard: REFUSED (fake)', file=sys.stderr)
            return F['put_rc']
        os.makedirs(os.path.dirname(args[1]), exist_ok=True)
        shutil.copyfile(args[0], args[1])
        if F.get('put_corrupt', 0) > 0:
            with open(args[1], 'ab') as f:
                f.write(b'x')
            set_fault('put_corrupt', F['put_corrupt'] - 1)
        return 0
    if verb == 'get':
        if 'get_rc' in F:
            return F['get_rc']
        shutil.copyfile(args[0], args[1])
        if F.get('get_corrupt', 0) > 0:
            with open(args[1], 'ab') as f:
                f.write(b'x')
            set_fault('get_corrupt', F['get_corrupt'] - 1)
        return 0
    if verb == 'status':
        if not st.get('id'):
            print('no box recorded')
            return 0
        print(json.dumps({'id': st['id'], 'status': F.get('status', 'GONE' if st.get('deleted') else 'running')}))
        return 0
    if verb == 'extend':
        if 'extend_rc' in F:
            return F['extend_rc']
        st['deadline'] = time.time() + (F['extend_to'] if 'extend_to' in F else float(args[0]) * 60)
        timer(st)
        watchdog(st)
        save(st)
        return 0
    if verb == 'delete':
        if not st.get('id'):
            return 0
        time.sleep(F.get('delete_sleep', 0))
        stop(st.get('watchdog_pid'), 'vast_watchdog.py')
        try:
            stop(int(open(os.path.join(CONF['timer_root'], 'selfdelete.pid')).read().strip()), 'deadline_epoch')
        except (OSError, ValueError):
            pass
        if F.get('delete_rc'):
            if F['delete_rc'] == 3:
                st['delete_unconfirmed'] = True
                save(st)
                journal('delete_unconfirmed', id=st['id'])
            return F['delete_rc']
        mins = (time.time() - st['created_at']) / 60
        st.update(deleted=True, billed_min=round(mins, 1), billed_usd=round(st['dph'] * mins / 60, 4))
        st.pop('delete_unconfirmed', None)
        save(st)
        journal('deleted', id=st['id'], est_usd=st['billed_usd'])
        return 0
    if verb == 'boxes':
        print('1 boxes; estimated total USD 0.01')
        return F.get('boxes_rc', 0)
    if verb == 'watchdog':
        watchdog(st)
        save(st)
        return 0
    if verb == 'sweep':
        if 'sweep_rc' in F:
            return F['sweep_rc']
        marks = {}
        try:
            with open(JOURNAL) as f:
                for line in f:
                    r = json.loads(line)
                    if r.get('event') == 'uncertain_create':
                        marks[r.get('create_call')] = r
                    elif r.get('event') == 'uncertain_cleared':
                        marks.pop(r.get('create_call'), None)
        except FileNotFoundError:
            pass
        if st.get('uncertain_create'):
            marks[st['uncertain_create'].get('create_call')] = st['uncertain_create']
            st.pop('uncertain_create')
            save(st)
        for call in marks:
            journal('uncertain_cleared', create_call=call, found=[])
        print(f'swept {sorted(map(str, marks))}')
        return 0
    print(f'fake vastbox: unknown verb {verb}', file=sys.stderr)
    return 2


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
