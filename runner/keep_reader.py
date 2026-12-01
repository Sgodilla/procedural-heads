"""The adult judge reader of keep time (L1a, 16-17 Nov 2026): runner/keep_time.py's reader interface over a judge box
of runner/box_round.py (keep_time's module text; L1c v2, 16 Nov 21:05; v3 adds a pass-closed line, holds instead of
raising when an output exists, and an identical repeat of stop_hook):

  reader.clock_offset() -> box clock minus laptop clock, in seconds: one ssh session runs box_probe.py's clock echo;
                           of PINGS round trips the shortest gives the offset (box time minus the mid point); a
                           shortest round trip over 2 x MAX_HALF_RTT_S raises (the offset would not be known to
                           better than keep_time's 1 s);
  reader.launch(spec)   -> checks spec['run_id'] is the round's and spec['stage_dir'] holds exactly spec['images']
                           (name -> sha256), builds the read's bundle (data/keep/<run>/<read>/<sha>.jpg or <sha>.png:
                           the G14 shots are stripped PNGs whose sha256 is pinned, so they are never converted; patch
                           4, 17 Nov; pinned by the images' own sha256s; both guards; a licence refusal there stops
                           the run: must 4), stages it on the judge box (the box checks every sha256) and starts
                           lj_adult.py detached under the
                           judge's declared environment (box_round.declared_env), with its output at
                           <W>/keep/<run>/<read>/a<attempt>/<out_name>: each attempt has its own folder, so a lost
                           attempt that writes late is never taken for another attempt's output;
  reader.poll(spec)     -> ('done', local path) once the box output exists: the box's sha256, vastbox get, the
                           laptop's sha256, onto D: (box_round.fetch); ('running', None) while lj_adult's process
                           runs; ('lost', None) when it is dead without an output, never started, or its box is gone;
                           a view with no answer (an ssh blip) is tried again after box_round.UNKNOWN_PAUSE_S and
                           journalled; the UNKNOWN_LIMIT-th in a row raises BoxFault (patch 4: one blip never ends
                           a read), and a live box outside its session raises (ruling 1);
  reader.alive(spec)    -> False only when the attempt is known dead: no launch, its process gone, or its box's delete
                           confirmed; True when it may run (an ssh failure, an unconfirmed delete, a live box outside
                           its session, which is never contacted).
Patch 8 (the G14 read's attempt 1 ended without an output about 1-2 min after its launch and the round
journal held nothing about it): launch() journals the read in the ROUND journal too ('launch' before the box is
asked, with the entry, the argument shape, the working folder and the environment's keys; then 'launched' with the
pid, or 'launch_failed'), and a poll() or alive() that finds the attempt dead without an output journals
'attempt_tail' in the round journal before it answers (so before any teardown): the attempt's rc, its folder's file
names and sizes, and the last TAIL_BYTES of its log, with every run ID, image name and sha256 replaced (redact()).
A launch is journalled (write-ahead) in <home>/keep_reader/<run_id>.jsonl with its round, so poll() and alive() find
an attempt on the box it ran on after rebind() moved the reader to a new judge box. keep_time's stop_hook is
runner/stops.StopStore().hook (write once; an identical repeat is accepted).

A judge round (ruling 1, L1a fix round 1: every step inside the round's session(), so any exception tears the box
down): box_round.BoxRound.open(cfg, RUN_ID, 'judge'), then

    with judge_session(rnd, rent={...}, reader=reader_or_None) as reader:   # rent, check, prepare_judge
        ... keep_time dispatch and collect ...                                       # one read
    # the box is torn down here, right after the read is collected (no idle box between reads)

prepare_judge(), the reader's clock_offset() and launch(), and every box contact of poll() refuse outside a
session. open_keep() also writes a stop record's missing D: mirror at every open (review SHOULD 6).
"""
import contextlib
import hashlib
import json
import os
import re
import select
import shlex
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)


def _load(name, path):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


BR = _load('l1a_box_round_for_reader', os.path.join(HERE, 'box_round.py'))

PINGS = 8
MAX_HALF_RTT_S = 0.25
CLOCK_LIMIT_S = 60
MODELS = '/root/models'
JUDGE_FILES = ('lj_adult.py', 'lj_adult_readout.py', 'lj_judge.py', 'lj_judge2.py')
# lj_adult's environment is the judge role's declared one (box_round.JUDGE_SET; review SHOULD 4): the box's regime and
# gemm probes ran under the same.
JUDGE_CMD = ('{py} -I {code}/lj_adult.py --model {models}/qwen38 --name qwen38 --images {images} --out {out} '
             '--siglip {models}/siglip2 --batch 8')
SETUP_JOB = 'judge_setup'
# bench/vastbox.py's SSH_OPTS (a test checks they agree): the clock session runs its own ssh, with stdin open.
SSH_OPTS = ['-o', 'BatchMode=yes', '-o', 'IdentityAgent=none', '-o', 'IdentitiesOnly=yes', '-o', 'StrictHostKeyChecking=no',
            '-o', 'UserKnownHostsFile=/dev/null', '-o', 'LogLevel=ERROR', '-o', 'ConnectTimeout=20', '-o',
            'ServerAliveInterval=15', '-o', 'ServerAliveCountMax=4']
NAME_RE = re.compile(r'[A-Za-z0-9][A-Za-z0-9._-]{0,127}')
SHA_RE = re.compile(r'[0-9a-f]{64}')
IMAGE_EXTS = ('jpg', 'png')        # a keep image is <sha256>.<ext>, lower case (box_round.l1a_rules('judge') agrees)
TAIL_BYTES = 4096                  # patch 8: the end of a dead attempt's log that goes into the round journal
TAIL_MARK = '@@L1A_TAIL@@'
HEX64_RE = re.compile(r'[0-9A-Fa-f]{64}')
R3A_RUN_RE = re.compile(r'r3a-[A-Za-z0-9._-]+')
KEEP_DIR_RE = re.compile(r'/keep/[^/\s\'"]+/')


class ReaderError(RuntimeError):
    pass


def open_keep(run_id, mode, *, kt=None, stops=None, **kw):
    """The launcher's way to open a keep-time run (the coordinator's MUST with L1c v3): KeepRun(run_id, mode,
    **kw) with stop_hook = the write-once StopStore's hook (stops: a StopStore; default ~/.local/state/chargen/stops
    with its D: mirror), then record_stop() at once. keep_time's open finishes an unclosed pass but never calls the
    hook, so a run whose journal has a stop line without stop_recorded (a crash between them) gets its stop record
    here, exactly once: the hook accepts the identical repeat. kt: runner/keep_time.py loaded by path (default).
    A KeepRun whose record_stop() raises is closed before the error goes on."""
    KT = kt or _load('l1a_keep_time', os.path.join(HERE, 'keep_time.py'))
    if 'stop_hook' in kw:
        raise ReaderError('open_keep sets the stop hook itself (the write-once stop store)')
    store = stops or BR.ST.StopStore()
    kr = KT.KeepRun(run_id, mode, stop_hook=store.hook, **kw)
    try:
        kr.record_stop()
        store.mirror_missing(run_id)                  # a record written while D: was down reaches D: now
    except BaseException:
        kr.close()
        raise
    return kr


def sha256_file(path):
    return BR.sha256_file(path)


def redact(text, run_ids=()):
    """TEXT for the round journal (patch 8): each of RUN_IDS, any r3a block's run ID and the run folder under keep/
    become <run>; every 64-hex string (an image's name is its sha256) becomes <sha256>. The judge box holds no HDRI or
    scene: its bundles are L1a's tools, the judge code and the read's <sha256>.png/.jpg images (box_round's judge
    rules), so an attempt's log can name no HDRI."""
    text = str(text)
    for w in sorted({w for w in run_ids if isinstance(w, str) and w}, key=len, reverse=True):
        text = text.replace(w, '<run>')
    text = HEX64_RE.sub('<sha256>', text)
    text = R3A_RUN_RE.sub('<run>', text)
    return KEEP_DIR_RE.sub('/keep/<run>/', text)


def default_ssh_argv(st, cmd):
    return ['ssh', *SSH_OPTS, '-i', st['ssh_key'], '-p', str(st['port']), f'root@{st["host"]}', cmd]


def need_judge_code(repo):
    """A judge round stages the adults-only judge's code (mh_trial/judge/, removed from the pipeline), which this
    repository does not ship: a ReaderError names the missing files before any box is rented."""
    missing = [n for n in JUDGE_FILES if not os.path.isfile(os.path.join(repo, 'mh_trial', 'judge', n))]
    if missing:
        raise ReaderError(f'a judge round needs mh_trial/judge/ ({", ".join(missing)}: the adults-only judge, removed '
                          'from the pipeline), which this repository does not ship')


def prepare_judge(rnd, ruling, *, repo=None, wait_s=5400, poll_s=60, install=True, models=MODELS):
    """Stage L1a's tools and the adult judge's code on a checked judge box, run judge_setup.py (setup: install and
    download; install=False: verify, which only checks the models' pinned revisions) and wait for its end (tend()
    keeps the ceilings and extends only after progress). Returns the setup's result; raises on its failure. Runs only
    inside the round's session() (ruling 1: its failure tears the box down)."""
    if rnd.role != 'judge':
        raise ReaderError(f'round {rnd.round_id} is a {rnd.role} round, not a judge round')
    if not rnd.in_session():
        raise ReaderError(f'round {rnd.round_id}: prepare_judge runs inside the round\'s session() (ruling 1); use '
                          'judge_session()')
    repo = repo or rnd.cfg.repo
    need_judge_code(repo)
    out = os.path.join(rnd.data_dir, 'bundles')
    kw = dict(git_sha=rnd.cfg.git_sha, lg=rnd.cfg.lg, repo=repo)
    for name, items in (('l1a_tools', BR.tools_items(repo)),
                        ('judge_code', [(os.path.join(repo, 'mh_trial', 'judge', n), f'code/mh_trial/judge/{n}')
                                        for n in JUDGE_FILES])):
        if not rnd.has('staged', name=name):
            try:
                desc = BR.build_bundle('judge', name, items, out, **kw) if not os.path.exists(
                    os.path.join(out, f'{name}.json')) else BR.load_bundle(os.path.join(out, f'{name}.json'))
            except BR.LicenceStop as e:                  # must 4, as at launch: stop, no retry, teardown
                rnd.licence_stop(name, str(e))           # raises (LicenceStop, or the teardown's DeleteUnconfirmed)
                raise
            rnd.stage(desc, ruling)
    if not rnd.has('run', job=SETUP_JOB):
        rnd.run(SETUP_JOB, 'l1a_tools', f'code/runner/judge_setup.py:{"setup" if install else "verify"}', [models],
                ruling, records_stop=False)
    t0 = rnd.cfg.clock()
    while True:
        p = rnd.poll(SETUP_JOB)
        if p['state'] == 'done':
            return p['result']
        if p['state'] in ('crash', 'dead', 'planned'):
            raise ReaderError(f'the judge setup ended {p["state"]}: {str(p.get("stop"))[:400]}')
        if rnd.cfg.clock() - t0 > wait_s:
            raise ReaderError(f'the judge setup did not end in {wait_s} s')
        d = rnd.tend(ruling)
        if d[0] == 'stop':
            raise ReaderError(f'the judge setup was stopped: {d[1]}')
        rnd.cfg.sleep(poll_s)


@contextlib.contextmanager
def judge_session(rnd, ruling, *, reader=None, rent=None, check=None, install=True, models=MODELS, **prep):
    """Ruling 1: a judge round's box steps inside rnd.session(): rent (or resume a cut create), check, prepare_judge,
    then the reader (a new JudgeReader, or reader rebound to this round) for keep_time's dispatch and collect. Any
    exception, an interrupt or a SIGTERM in here tears the box down; leaving the block tears it down too."""
    if rnd.role != 'judge':
        raise ReaderError(f'round {rnd.round_id} is a {rnd.role} round, not a judge round')
    need_judge_code(prep.get('repo') or rnd.cfg.repo)
    with rnd.session(ruling):
        if not rnd.has('rented'):
            if rnd.has('renting'):
                rnd.resume(ruling)
            else:
                rnd.rent(ruling, **(rent or {}))
        if not rnd.has('checked'):
            rnd.check(ruling, **(check or {}))
        prepare_judge(rnd, ruling, install=install, models=models, **prep)
        if reader is None:
            reader = JudgeReader(rnd, ruling, models=models)
        else:
            reader.rebind(rnd)
        yield reader


class JudgeReader:
    """keep_time's reader over one judge round at a time (rebind() moves it to the next)."""

    def __init__(self, rnd, ruling, *, judge_cmd=JUDGE_CMD, models=MODELS):
        BR._need_ruling(ruling)
        self.ruling, self.judge_cmd, self.models = ruling, judge_cmd, models
        self.cfg = rnd.cfg
        self.rnd = None
        self.notes = set()
        self.rebind(rnd)

    # ------------------------------------------------------------------ the round
    def rebind(self, rnd):
        if rnd.role != 'judge':
            raise ReaderError(f'round {rnd.round_id} is a {rnd.role} round')
        if self.rnd is not None and rnd.run_id != self.rnd.run_id:
            raise ReaderError('a reader serves one run ID')
        self.rnd = rnd
        return rnd

    def _ready(self):
        r = self.rnd
        r._need_open()
        if not r.in_session():
            raise ReaderError(f'round {r.round_id}: the judge box is used only inside its session() (ruling 1; '
                              'judge_session)')
        if not r.has('checked'):
            raise ReaderError(f'round {r.round_id}: the judge box is not checked')
        if not r.has('job_end', job=SETUP_JOB, state='done'):
            raise ReaderError(f'round {r.round_id}: the judge box is not set up (prepare_judge)')
        r._need_live()
        return r

    # ------------------------------------------------------------------ the journal
    def _jpath(self, run_id):
        return os.path.join(self.cfg.home, 'keep_reader', f'{run_id}.jsonl')

    def _events(self, run_id):
        """The reader's journal of the run; a torn last line is dropped and reported once (box_round.read_jsonl)."""
        p = self._jpath(run_id)
        if not os.path.isfile(p):
            return []
        out, notes = BR.read_jsonl(p)
        for n in notes:
            if n not in self.notes:
                self.notes.add(n)
                print(f'!!! keep reader {run_id}: {n}', file=sys.stderr, flush=True)
        return out

    def _log(self, run_id, ev, **kw):
        p = self._jpath(run_id)
        os.makedirs(os.path.dirname(p), mode=0o700, exist_ok=True)
        rec = dict(kw, ev=ev, run_id=run_id, laptop_utc=BR.utc(self.cfg.clock()))
        BR.append_jsonl(p, rec)
        return rec

    def _find(self, spec, ev):
        k = (spec['read_id'], spec['attempt'])
        for e in reversed(self._events(spec['run_id'])):
            if e.get('ev') == ev and (e.get('read_id'), e.get('attempt')) == k:
                return e
        return None

    # ------------------------------------------------------------------ paths
    @staticmethod
    def check_spec(spec):
        if not isinstance(spec, dict):
            raise ReaderError('a spec is a dict')
        for k in ('run_id', 'read_id', 'out_name'):
            if not isinstance(spec.get(k), str) or not NAME_RE.fullmatch(spec[k]) or len(spec[k]) > 64 and k != 'run_id':
                raise ReaderError(f'spec {k} {str(spec.get(k))[:40]!r} is not a plain name')
        if spec.get('attempt') not in (1, 2):
            raise ReaderError('spec attempt is 1 or 2')
        if not spec['out_name'].endswith('.json'):
            raise ReaderError('the output name ends .json')
        imgs = spec.get('images')
        if not isinstance(imgs, dict) or not imgs:
            raise ReaderError('spec images is a non-empty {name: sha256}')
        for n, h in imgs.items():
            if not (isinstance(h, str) and SHA_RE.fullmatch(h)) or n not in tuple(f'{h}.{x}' for x in IMAGE_EXTS):
                raise ReaderError('every image is <sha256>.jpg or <sha256>.png with its own sha256')
        return spec

    def paths(self, spec):
        """Each attempt has its own folder a<attempt>/ (pid, rc, log) and writes its OUT there: a lost attempt whose
        judge still runs, or writes late, is never collected as another attempt's output (keep_time's clock window
        would hold such an output; a relaunch also never appends to an earlier attempt's OUT.partial.jsonl). A
        relaunch reads its images in full (a keep read is READ_SIZE images)."""
        W = self.rnd.cfg.box_w if self.rnd else self.cfg.box_w
        rel_dir = f'keep/{spec["run_id"]}/{spec["read_id"]}'
        rel_out = f'{rel_dir}/a{spec["attempt"]}/{spec["out_name"]}'
        return {'rel_out': rel_out, 'out': f'{W}/{rel_out}',
                'att': f'{W}/{rel_dir}/a{spec["attempt"]}', 'bundle': f'keep-{spec["read_id"]}-a{spec["attempt"]}',
                'fetch_name': f'{spec["read_id"]}-a{spec["attempt"]}-{spec["out_name"]}'}

    # ------------------------------------------------------------------ the interface
    def clock_offset(self):
        r = self._ready()
        st = r.state()
        with open(self.cfg.probe, encoding='utf-8') as f:
            src = f.read()
        cmd = ' '.join((shlex.quote(self.cfg.box_python), '-I', '-B', '-c', shlex.quote(src), 'clock'))
        why = BR.command_problem(cmd)
        if why:
            raise ReaderError(why)
        argv = (self.cfg.ssh_argv or default_ssh_argv)(st, cmd)
        p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        best, buf, t_end = None, b'', time.monotonic() + CLOCK_LIMIT_S
        try:
            for _ in range(PINGS):
                t0 = time.time()
                p.stdin.write(b'p\n')
                p.stdin.flush()
                while b'\n' not in buf:
                    left = t_end - time.monotonic()
                    if left <= 0:
                        raise ReaderError(f'the box clock did not answer in {CLOCK_LIMIT_S} s')
                    ready, _, _ = select.select([p.stdout], [], [], left)
                    if not ready:
                        continue
                    chunk = os.read(p.stdout.fileno(), 4096)
                    if not chunk:
                        raise ReaderError('the box clock session ended early')
                    buf += chunk
                t1 = time.time()
                line, buf = buf.split(b'\n', 1)
                try:
                    tb = float(line.decode().strip())
                except ValueError:
                    raise ReaderError(f'the box clock answered {line[:40]!r}') from None
                rtt = t1 - t0
                if best is None or rtt < best[0]:
                    best = (rtt, tb - (t0 + t1) / 2)
            p.stdin.write(b'q\n')
            p.stdin.flush()
        finally:
            try:
                p.stdin.close()
            except OSError:
                pass
            try:
                p.wait(10)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
            p.stdout.close()
        rtt, off = best
        r.log('clock', offset_s=round(off, 4), rtt_s=round(rtt, 4), pings=PINGS)
        if rtt / 2 > MAX_HALF_RTT_S:
            raise ReaderError(f'the shortest ssh round trip was {rtt:.3f} s: the box clock offset is not known to '
                              f'{MAX_HALF_RTT_S} s')
        return off

    def launch(self, spec):
        self.check_spec(spec)
        r = self._ready()
        if spec['run_id'] != r.run_id:
            raise ReaderError(f'spec run {spec["run_id"]!r} is not the round\'s run {r.run_id!r}')
        if self._find(spec, 'launch_begin'):
            raise ReaderError(f'{spec["read_id"]} attempt {spec["attempt"]} was launched before (once per attempt)')
        sd = spec['stage_dir']
        names = sorted(os.listdir(sd)) if os.path.isdir(sd) else None
        if names != sorted(spec['images']):
            raise ReaderError(f'{spec["read_id"]}: the stage folder does not hold exactly the read\'s images')
        for n, h in spec['images'].items():
            p = os.path.join(sd, n)
            if os.path.islink(p) or not os.path.isfile(p) or sha256_file(p) != h:
                raise ReaderError(f'{spec["read_id"]}: a staged image is not its sha256')
        P = self.paths(spec)
        box = {f'data/keep/{spec["run_id"]}/{spec["read_id"]}/{n}': h for n, h in spec['images'].items()}
        items = [(os.path.join(sd, n), f'data/keep/{spec["run_id"]}/{spec["read_id"]}/{n}')
                 for n in sorted(spec['images'])]
        self._log(spec['run_id'], 'launch_begin', read_id=spec['read_id'], attempt=spec['attempt'],
                  round_id=r.round_id, out=P['out'], att=P['att'], images=len(items))
        try:
            desc = BR.build_bundle('judge', P['bundle'], items, os.path.join(r.data_dir, 'bundles'), kind='data',
                                   pinsets={'keep': box}, lg=self.cfg.lg)
        except BR.LicenceStop as e:                      # must 4 (review SHOULD 8): stop, no retry, teardown
            r.licence_stop(P['bundle'], str(e))          # raises (LicenceStop, or the teardown's DeleteUnconfirmed)
            raise
        r.stage(desc, self.ruling)
        W = r.cfg.box_w
        images = f'{W}/b/{P["bundle"]}/data/keep/{spec["run_id"]}/{spec["read_id"]}'
        code = f'{W}/b/judge_code/code/mh_trial/judge'
        judge = self.judge_cmd.format(py=shlex.quote(r.cfg.box_python), code=code, models=self.models, images=images,
                                      out=P['out'])
        unset, sets = BR.declared_env('judge')
        env = ' '.join(f'{k}={shlex.quote(str(v))}' for k, v in sets)
        drop = ' '.join(('HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN') + tuple(unset))
        inner = (f'if [ -e /usr/lib/x86_64-linux-gnu/libcuda.so.1 ]; then export LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu'
                 f'${{LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}}; fi; export {env}; unset {drop}; '
                 f'cd {code} && {judge}; echo $? > {P["att"]}/rc')
        cmd = (f'mkdir -p {P["att"]}; [ -e {P["att"]}/pid ] && {{ echo LAUNCH_EXISTS; exit 1; }}; '
               f'setsid nohup bash -c {shlex.quote(inner)} > {P["att"]}/log 2>&1 < /dev/null & echo $! > {P["att"]}/pid; '
               f'echo LAUNCHED $(cat {P["att"]}/pid)')
        key = dict(job=P['bundle'], read_id=spec['read_id'], attempt=spec['attempt'])
        argv = shlex.split(self.judge_cmd.format(py='<python>', code='<code>', models=self.models, images='<images>',
                                                 out=f'<att>/{spec["out_name"]}'))
        entry = next((a for a in argv if a.endswith('.py')), None)
        r.log('launch', **key, entry=entry.replace('<code>', 'code/mh_trial/judge') if entry else None,
              argv=argv, python=r.cfg.box_python, cwd=code, code_bundle='judge_code', data_bundle=P['bundle'],
              images=len(items), env_set=[k for k, _ in sets], env_unset=['HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN',
                                                                             *unset],
              files=['<att>/pid', '<att>/log', '<att>/rc'], detached=True, ruling=self.ruling)   # patch 8
        rc, out = r.ssh(cmd, 120)
        m = re.search(r'LAUNCHED (\d+)', out)
        if rc != 0 or not m:
            r.log('launch_failed', **key, ssh_rc=rc, out=redact(out.strip(), (spec['run_id'], r.run_id))[-300:])
            raise ReaderError(f'{spec["read_id"]}: lj_adult did not start: {out.strip()[-300:]}')
        r.log('launched', **key, pid=int(m.group(1)))
        self._log(spec['run_id'], 'launched', read_id=spec['read_id'], attempt=spec['attempt'], round_id=r.round_id,
                  pid=int(m.group(1)))
        return int(m.group(1))

    def _round_of(self, spec):
        b = self._find(spec, 'launch_begin')
        if b is None:
            return None, None
        if self.rnd is not None and b['round_id'] == self.rnd.round_id:
            return b, self.rnd
        return b, BR.BoxRound.load(self.cfg, b['round_id'])

    @staticmethod
    def _gone(rnd):
        """The box is known not to run: its delete was confirmed (or nothing was ever recorded)."""
        st = rnd.state()
        return not st.get('id') or (st.get('deleted') is True and not st.get('delete_unconfirmed'))

    def attempt_tail(self, rnd, spec, b, why):
        """Patch 8: the dead attempt's rc, its folder's files (name and size) and the last TAIL_BYTES of its log, one
        ssh, into the round journal as 'attempt_tail' (once per attempt that answered), redacted (redact(): no run ID,
        image name or sha256). Called before poll() or alive() answers for an attempt found dead without an output,
        so it is in the journal before any teardown. Never raises: a failed fetch is journalled (ok False) and the
        read goes on as before."""
        key = dict(read_id=spec['read_id'], attempt=spec['attempt'])
        if rnd.has('attempt_tail', ok=True, **key):     # a fetch with no answer is tried again at the next dead view
            return None
        ids = (spec['run_id'], rnd.run_id)
        M = TAIL_MARK
        cmd = (f'cd {b["att"]} 2>/dev/null || {{ echo "{M} nodir"; exit 0; }}; echo "{M} rc"; '
               f'head -c 64 rc 2>/dev/null; echo; echo "{M} files"; '
               f'for f in *; do [ -f "$f" ] && echo "$(stat -c %s -- "$f") $f"; done; '
               f'echo "{M} log"; tail -c {TAIL_BYTES} log 2>/dev/null; echo; echo "{M} end"')
        try:
            rc, out = rnd.ssh(cmd, 120)
        except Exception as e:                           # noqa: BLE001 - a diagnosis never keeps a box up
            return rnd.log('attempt_tail', **key, why=why, ok=False,
                           error=redact(f'{type(e).__name__}: {e}', ids)[-300:])
        if f'{M} nodir' in out:
            return rnd.log('attempt_tail', **key, why=why, ok=True, folder=False)
        i_rc, i_files, i_log, i_end = (out.find(f'{M} rc\n'), out.find(f'\n{M} files\n'), out.find(f'\n{M} log\n'),
                                       out.rfind(f'\n{M} end'))
        if rc != 0 or min(i_rc, i_files, i_log, i_end) < 0 or not i_rc < i_files < i_log < i_end:
            return rnd.log('attempt_tail', **key, why=why, ok=False, ssh_rc=rc,
                           error=redact(out.strip(), ids)[-300:])
        rc_text = out[i_rc + len(f'{M} rc\n'):i_files].strip()
        files = []
        for ln in out[i_files + len(f'\n{M} files\n'):i_log].splitlines():
            size, _, name = ln.partition(' ')
            if size.isdigit() and name:
                files.append([redact(name, ids), int(size)])
        tail = redact(out[i_log + len(f'\n{M} log\n'):i_end], ids)[-TAIL_BYTES:]
        return rnd.log('attempt_tail', **key, why=why, ok=True, folder=True,
                       rc=int(rc_text) if re.fullmatch(r'-?\d+', rc_text) else None, files=files, log_tail=tail)

    def _box_view(self, rnd, spec, b):
        """(output exists, process alive): the pid probe FIRST, then the output check (one ssh). lj_adult writes OUT
        before it ends, so a process seen dead has its OUT visible to the later check: a read that ends between the
        two checks is never taken for a lost one (v2: v1 checked OUT first). Raises on an ssh failure."""
        out, att = b['out'], b['att']
        _, pr = rnd.probe('pid', f'{att}/pid', out, timeout=BR.PROBE_TIMEOUT_S)     # patch 4 v2, NIT 2
        rc, text = rnd.ssh(f'if [ -s {out} ]; then echo OUT_YES; else echo OUT_NO; fi', 120)
        if rc != 0 or ('OUT_YES' not in text and 'OUT_NO' not in text):
            raise ReaderError(f'{spec["read_id"]}: the box did not answer ({rc}): {text.strip()[-200:]}')
        return 'OUT_YES' in text, bool(pr.get('match'))

    def _view_retried(self, rnd, spec, b):
        """_box_view, where a view with no answer (the pid probe or the output check: an ssh blip) is unknown:
        journalled ('poll_unknown', with its count) and tried again after box_round.UNKNOWN_PAUSE_S; the
        box_round.UNKNOWN_LIMIT-th unknown in a row raises BoxFault (patch 4, v2 review SHOULD: keep_time's collect()
        never sees one blip; five end the judge session, which tears the box down)."""
        for n in range(1, BR.UNKNOWN_LIMIT + 1):
            try:
                view = self._box_view(rnd, spec, b)
            except (BR.BoxFault, ReaderError) as e:
                self._log(spec['run_id'], 'poll_unknown', read_id=spec['read_id'], attempt=spec['attempt'],
                          round_id=rnd.round_id, n=n, limit=BR.UNKNOWN_LIMIT, why=str(e)[-200:])
                if n == BR.UNKNOWN_LIMIT:
                    raise BR.BoxFault(f'{spec["read_id"]}: {BR.UNKNOWN_LIMIT} polls in a row had no answer from the '
                                      f'judge box, {BR.UNKNOWN_PAUSE_S} s apart: {str(e)[-200:]}') from None
                rnd.cfg.sleep(BR.UNKNOWN_PAUSE_S)
                continue
            if n > 1:
                self._log(spec['run_id'], 'poll_answered', read_id=spec['read_id'], attempt=spec['attempt'],
                          round_id=rnd.round_id, after_unknown=n - 1)
            return view
        raise AssertionError('unreachable')

    def poll(self, spec):
        self.check_spec(spec)
        f = self._find(spec, 'fetched')
        if f and os.path.isfile(f['local']) and sha256_file(f['local']) == f['sha256']:
            return 'done', f['local']
        b, rnd = self._round_of(spec)
        if b is None:
            return 'lost', None
        if self._gone(rnd) or not rnd.live():
            return 'lost', None
        if not rnd.in_session():
            raise ReaderError(f'{spec["read_id"]}: its box (round {rnd.round_id}) is live outside a session: poll '
                              'reaches a box only inside its session() (ruling 1); tear it down')
        has_out, alive = self._view_retried(rnd, spec, b)
        if has_out:
            if alive:
                return 'running', None                   # OUT is written last, then the process ends
            P = self.paths(spec)
            local, sha = rnd.fetch(b['out'][len(rnd.cfg.box_w) + 1:], P['fetch_name'], self.ruling)
            self._log(spec['run_id'], 'fetched', read_id=spec['read_id'], attempt=spec['attempt'],
                      round_id=rnd.round_id, local=local, sha256=sha)
            return 'done', local
        if alive:
            return 'running', None
        self.attempt_tail(rnd, spec, b, 'poll: the process ended without an output')     # patch 8: before any teardown
        return 'lost', None

    def alive(self, spec):
        self.check_spec(spec)
        b, rnd = self._round_of(spec)
        if b is None:
            return False
        if self._gone(rnd):
            return False
        if not rnd.live() or not rnd.in_session():
            return True                                  # a box not known gone (outside a session: never contacted)
        try:
            has_out, alive = self._box_view(rnd, spec, b)
        except Exception:                                # noqa: BLE001 - unknown: it may run
            return True
        if not alive and not has_out:
            self.attempt_tail(rnd, spec, b, 'alive: the process ended without an output')   # patch 8
        return alive
