"""TEST ONLY: an episode process on a Sim2 world, for runner/tests. Never a production entry.

    python -I -B runner/tests/fake_scene_proc.py --ctl <0700 dir> --template sim:<task.json> [--budget N] ...

It serves the real control protocol with scene_server/episode.py's own Episode.serve and control code, the runner's
ops attached by runner/scene_proc.attach (the S73 log, 'rcell', 'calls', 'state', 'rinfo', the 120 s kernel), on a
proto Server over r2/drive.py's Sim2 world for the task (task_world or episode_world), with the real kernel (sandbox
child), so the runner's link, session and step API run end to end without Blender. Its world is 'sim2' (scene_proc's
world rule: only scene_server's own Episode on a BlenderBackend is 'real').

Named exception (coordinator): SimEpisode.end is Server.end, not Episode.end. Episode.end holds
the commit-time checks and P6's keep of the start draw's rows at a build-script commit, which need a BlenderBackend;
drive's in-process Episode (the parity reference) has neither, so the parity test compares like with like.
m4_runner_test.TestFake.test_the_fake_bypasses_episode_end checks this.

The scene worker stand-in is a real child process (its own session, as backend.WorkerClient starts Blender): idle,
it ends when this process ends or by WORKER_LIFE_S; close() stops it. So the runner's worker identity, worker_ok and
"worker outlived its episode" checks run on a real process. SIGTERM: scene_proc.install_sigterm(), as scene_proc's main.

task.json: {'kind': 'small' | 'full', 'raw': a small task, or {'id', 'dry': a dry_specs target} (its world is
drive.dry_world, as full_example builds it), 'fault': {}}. Test faults ('fault'): die_at_cell N (the process exits
during its N-th cell), drift (the 'rcell' reply carries a wrong label), linger (the process ignores close and
stays LINGER_S),
bad_calls (the 'calls' reply is malformed), slow_cell_s S (each cell sleeps S s first), kernel_timeout S (the kernel
is attached at S s, not 120), die_at_submit (the process exits on submit), page_bytes N (pages of
the paged ops hold at most N bytes), priv [entries] (the privileged measure log's source plants these entries),
worker_dies_at_cell N (the worker stand-in is stopped before the N-th cell runs), infra_fault_at_cell N (the backend
records an infrastructure fault {kind 'measure_service'} during the N-th cell), infra_fault_at_privlog (it records one
when the privileged log is first fetched: after the last turn), infra_fault_at_close (it records one inside
Episode.close, after 'stats', as P12 v3's close-time face-ID guard does), stats_fails (Episode.stats raises, as a dead worker's
'stats' call does), rebuild 'doc_error' | 'worker_refused' | 'oserror' (the backend gets a rebuild that returns
{'error': ...}, the model's own failed rebuild; or that raises WorkerRefused, as the real rebuild pair's start does
when the worker refuses begin or load_template, its text naming rebuild_path; or an OSError naming rebuild_path, as a
start failure names its log), rebuild_path P, worker_dies_at_submit (the worker stand-in is stopped as submit starts),
close_error (Episode.close raises after it ran), exit_code N (main returns N after a clean close), worker_outlives
(close leaves the worker stand-in running, WORKER_OUTLIVE_S), group_children [pidfile, pidfile, marker] (two
children in this process's group: one ignores SIGTERM; the other writes marker on SIGTERM and exits; each writes its
pid to its pidfile; both end by GROUP_CHILD_LIFE_S), setup_uncommitted (the setup's end reports no commit, after
rolling it back), internal_error_at_cell N (the server records an internal error during the N-th cell),
privlog_error TEXT (the privlog op raises with TEXT), no_worker_ident (rinfo reports no worker), h3 [entries] (the
backend's h3_log holds these entries: P4's G26 log; without it the backend has none, as a backend before P4).
P24b: render_retry_at_cell [N, kinds, raises] (before the N-th cell runs, a stand-in backend.render, wrapped by
scene_proc.wrap_render, appends one infra_faults entry and its details item per kind, as backend.render's retry loop
does, then returns, or raises when raises is true), measure_service 'normal' | 'outlive' | 'worker' (a measure service
stand-in, backend.measures.transport.proc, starts at the first cell as P12's starts at the first measure: a real child
in its own session; 'normal' stops and reaps it at close; 'outlive' leaves it running SERVICE_OUTLIVE_S; 'worker'
makes the worker stand-in's process the service).
P24c: the template may be mh:<task.json> (the r3a template rule admits mh:<character folder>; here it names the task
file, as sim: does). --refs (scene_proc.read_refs: shot records allowed) replaces the Sim2 world's references, so the
server publishes the spec's files (pngstrip). --r3a (mode 'r3a' only; scene_proc.read_r3a's file): scene_proc.attach
runs in mode 'r3a' (face.start_from and face.fit_measured refused and counted) with its trusted op r3a_start_face over
a stand-in face surface on the Sim2 world (backend.face.load answers {library, id, sha256} for the registered faces
only: the pooled mean and a person start's face, each state file's sha256 checked; the op runs the real r3a_gate.Gate
checks of both gates; gen; update_face a no-op), so the runner's start path and
scene_proc's op run end to end. Faults: r3a_start_error TEXT (update_face raises with TEXT), claim_real (rinfo reports
world 'real': scene_proc.world_of is replaced in this process, so an r3a run config passes the world rule and the
r3a start path runs on this Sim2 world; the renders' stand-in files then fail the real world's strict sizes, so these
runs use small tasks), swap_ref {image_id: file} (the server publishes that file for that reference instead of the
spec's: a reference that is not the one the runner's gate checked), r3a_start_other (the op's reply names another
state sha256 than the one it loaded), agent_first 'call' | 'cell' | 'bad_call' (one agent call, refused so the
document stays empty, or one cell served before the runner's trusted start; 'bad_call': one call the server itself
refuses, so the document stays empty too).
P24c (P3's rebase turn): as scene_proc's main, mode 'r3a' builds scene_proc.r3a_built (backend.R3A_BUILT,
P3's); the stand-in backend's built set is that tuple (dev: backend.default_built of no template, the face only), which
rinfo reports with R3A_BUILT. Faults: built [names] (the backend builds these instead, as a backend that ignored what
it was handed: rinfo reports it; scene_proc's own serve check is not run here), r3a_built [names] (backend.R3A_BUILT
patched to these, or deleted when null, before anything reads it), r3a_start_reply {field: value} (the trusted op's
reply with these fields replaced: the runner's start-row checks).
P24c (R2g-a's R3a help overlay): in mode 'r3a' the server's library view 'r3a' (scene_proc.attach sets it) copies
fault 'r3a_lib' (a fixture tree), else proto/chargen as a stand-in (the Sim2 tasks call the full surface; R2g-a's
proto/chargen_r3a is the real process's). Fault: library_view V (rinfo reports V, as a server that kept another view).
P24c (the 17 Nov ruling): in mode 'r3a' scene_proc.attach makes the server publish references verbatim. swap_ref now
also gives the swapped reference the swapped file's image_sha256 (the process's own verbatim check passes; the runner's
gated check is what refuses); fault swap_bytes {image_id: file} swaps the file but keeps the spec's image_sha256 (the
process's verbatim check refuses); reference_publish V (the server publishes references by V instead).
P25: p25 {...} (a fake rebuild pair; make_p25 below): pair true installs a rebuild that replays the file in a fresh
Sim2 server and keeps it as the pair (runner/submit.py's protocol), with a stand-in face authority on the world (the
start face) and digests on both sides; e_start_mm and e_final_mm set the two faces' uniform offset from the target
(so e is exactly those values); start 'none' | 'raise' (the start face evaluates to None, or raises); drift
'program' | 'scene' | 'digests' | 'face_key' (the pair differs from the live scene after a same submit); nft (the
digests carry NOT_FOR_TRAINING_KEY); render 'refused' | 'infra' | 'size' | 'unregistered' (the candidate's front);
target 'refused' | 'render_refused'; post_check (the pair's character digests change at the render); look
{'self': {region: outcome}, 'pair': {region: outcome}} | 'down' (measure.compare_colour's answers: 'self' the target
against itself, 'pair' the target against the candidate; an outcome is a de2000 number, or 'few' / 'face' (that
image's own fixed refusal: the target's in 'self', the candidate's in 'pair'), 'target_few' / 'target_face' (the
target's own refusal in 'pair') or 'other' (any other refusal); a region not named reads 0.0; 'down': the service
going down); no_keep (the
rebuild returns ok but keeps no pair); pair_outlives (the pair's worker survives close, WORKER_OUTLIVE_S); recovered
N (the candidate's render recovered N retries); look_ready true | false (scene_proc's registry gate for S_look's
'measured' mode, whatever the registry says); front_garbage (text: the candidate's front file holds these bytes and
does not decode); png_size [w, h] (the candidate's front file has this size, not the
stated one); reply 'front_outside' | 'front_none' | 'own_ident' (the final step's reply is altered after run_final:
the front's path names a file outside the session root, an ok reply carries no front and no refusal, or it names
the episode process as the pair's worker: the runner's own checks); salt S (the server's reference salt is S, so
the published synthetic references, and their image sha256s, are the same in every episode of the task);
doc_differs (the rebuild's replay refuses the model's file: the model's document does not rebuild); shot_differs (the
target's shot state differs from the candidate's). reset_shot runs submit.shot_reset on the pair's Sim2 server.
P25 on P24c: with --r3a the fake pair keeps the trusted op's face surface (snapshot_start's methods join it)
and, as fork_rebuild, replays the start document's rows outside the character namespaces before the model's file and
records the live backend's load_face record (the op's face) as the face it replayed. scene_proc.attach hands the start
document to the Holder itself; on_start is this process's own test hook. Fault p25 op_log F: each control op's name is
appended to file F as it is served (the order of the trusted start, p25start and the turns).
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
RUNNER = os.path.dirname(HERE)
ROOT = os.path.dirname(RUNNER)
LINGER_S = 45.0          # 'linger': past any test's close timeout, short enough that a mutant's stray process ends soon
WORKER_LIFE_S = 600.0    # the worker stand-in's cap (it ends with this process first)
WORKER_OUTLIVE_S = 20.0  # 'worker_outlives': past the runner's 10 s wait, short enough to end by itself
GROUP_CHILD_LIFE_S = 40.0
SERVICE_OUTLIVE_S = 20.0 # 'measure_service': 'outlive': past the runner's 10 s wait
# the worker stand-in: idle; ends when its parent ends (unless told to outlive it) or at its cap
WORKER_SRC = ('import os, sys, time\np = os.getppid(); t = time.time() + float(sys.argv[1])\n'
              'while time.time() < t and (sys.argv[2] == "1" or os.getppid() == p): time.sleep(0.05)\n')
# a group child: writes its pid; 'ignore' ignores SIGTERM; 'marker' writes the marker file on SIGTERM and exits
CHILD_SRC = ('import os, signal, sys, time\nopen(sys.argv[1], "w").write(str(os.getpid()))\n'
             'if sys.argv[2] == "ignore":\n    signal.signal(signal.SIGTERM, signal.SIG_IGN)\n'
             'else:\n    signal.signal(signal.SIGTERM, lambda *a: (open(sys.argv[2], "w").write("term"), os._exit(0)))\n'
             'time.sleep(float(sys.argv[3]))\n')


def _load(name, path):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


P25_N = 64                  # the fake faces' vertex count (all of them the head, all in the face mask)


def _p25_rest(e_mm):
    """The fake rests: a fixed grid (cm) offset along x by e_mm / 10 cm, so the METRIC against the target (offset
    0) is exactly e_mm."""
    import numpy as np
    base = np.arange(P25_N * 3, dtype=np.float64).reshape(P25_N, 3) / 7.0
    return base + np.array([e_mm / 10.0, 0.0, 0.0])


def make_p25(cfg, world, ep, sp, B, S, ctl):
    """The P25 fake pair maker (see the docstring's p25 fault): returns make(b, text, B, S) -> (rb, pair)."""
    import copy
    import hashlib
    import subprocess
    import numpy as np
    SUB, _ = sp.p25_modules()
    SD = B.SD

    def digests_of(srv, extra=None):
        prog = srv.doc.program(SD.CHAR_NS)
        d = {'face_rest32': 'fk', 'meshes': hashlib.sha256(repr(prog).encode()).hexdigest()}
        if cfg.get('nft'):
            d[B.NOT_FOR_TRAINING_KEY] = 'planted'
        d.update(extra or {})
        return d

    class _Ev:
        key = 'fk'

    class _Authority:                                  # the start face: only what Holder.snapshot_start calls
        def canonical(self, doc, gen):
            return {'doc': doc}

        def evaluate(self, fs):
            if cfg.get('start') == 'raise':
                raise RuntimeError('planted: the start face cannot be evaluated')
            return None if cfg.get('start') == 'none' else _Ev()

        def rest64(self, ev):
            return _p25_rest(float(cfg.get('e_start_mm', 6.6)))

    auth = _Authority()
    face0 = getattr(world, 'face', None)
    if callable(getattr(face0, 'load', None)):        # mode 'r3a': the trusted op's face surface stays, and
        for n in ('canonical', 'evaluate', 'rest64'):  # snapshot_start's methods join it; gen is the op's
            setattr(face0, n, getattr(auth, n))
    else:
        world.face = auth
        world.gen = {}
    if cfg.get('reply'):                               # the runner's checks of the 'final' reply
        how, run_final = cfg['reply'], SUB.run_final

        def altered(*a, **k):
            r = run_final(*a, **k)
            if how == 'front_outside' and r.get('front'):
                out = os.path.join(os.path.dirname(ep.server.dirs()['root']), 'p25_outside.png')
                with open(r['front']['path'], 'rb') as fi, open(out, 'wb') as fo:
                    fo.write(fi.read())
                r['front']['path'] = out
            elif how == 'front_none':
                r.update(front=None, front_why=None)
            elif how == 'own_ident':
                r['pair_worker'] = [os.getpid(), sp.proc_start_time(os.getpid())]
            return r
        SUB.run_final = altered
    world.digests = lambda: digests_of(ep.server)

    def png(path, size):
        from PIL import Image
        Image.new('RGB', tuple(size), (180, 140, 120)).save(path)
        return path

    class _Worker:
        def __init__(self):
            out = bool(cfg.get('pair_outlives'))
            self.closed = False
            self.proc = subprocess.Popen([sys.executable, '-I', '-c', WORKER_SRC,
                                          str(WORKER_OUTLIVE_S if out else WORKER_LIFE_S), '1' if out else '0', ctl],
                                         stdin=subprocess.DEVNULL, start_new_session=True)
            self.pid = self.proc.pid

        def close(self):
            self.closed = True
            if not cfg.get('pair_outlives') and self.proc.poll() is None:
                self.proc.terminate()
                self.proc.wait(10)

    class FakePair:
        def __init__(self, srv, rb, worker, target=False):
            self.server, self.rb, self.worker, self.target = srv, rb, worker, target
            self.refused = S.Refused
            self.rows, self.rendered, self.closed = [], 0, False

        def ident(self, start_time):
            st = start_time(self.worker.pid)
            return [self.worker.pid, st] if isinstance(st, int) else None

        def program(self):
            prog = self.server.doc.program(SD.CHAR_NS)
            return prog + [('face.drift', {})] if cfg.get('drift') == 'program' else prog

        def scene_key(self):
            k = self.server.scene.key()
            return (k, 'drift') if cfg.get('drift') == 'scene' else k

        def digests(self):
            extra = {}
            if cfg.get('drift') == 'digests':
                extra['meshes'] = 'drift'
            if cfg.get('post_check') and self.rendered:
                extra['materials'] = 'changed at the render'
            return digests_of(self.server, extra)

        def face_key(self):
            return 'other' if cfg.get('drift') == 'face_key' else 'fk'

        def rest(self):
            return _p25_rest(0.0 if self.target else float(cfg.get('e_final_mm', 5.6)))

        def head_slice(self):
            return P25_N

        def face_mask(self, R, n_head):          # the real pair serves R.face_mask (the pinned set, MUST 2)
            assert n_head == P25_N
            return np.ones(n_head, bool)

        def apply_rows(self, rows, label):
            for r in rows:
                if not (r['name'].startswith('env.') or r['name'].startswith('camera.')):
                    raise SUB.HarnessFault(f'{label}_row_refused')
            self.rows.append((label, copy.deepcopy(rows)))

        def reset_shot(self):                         # the real shot_reset on this pair's proto server
            self.rows.append(('reset_shot', None))
            SUB.shot_reset(self.server)

        def shot_state(self):                         # shot_differs: the target's backend spec is another env
            spec = {'fake': 'the target saw another env'} if self.target and cfg.get('shot_differs') else {'fake': True}
            return SUB.shot_state(self.server, spec, {'fake': 'camera'})

        def render_front(self, record=None):
            self.rendered += 1
            how = cfg.get('target_render' if self.target else 'render', 'ok')
            if self.target and cfg.get('target') == 'render_refused':
                raise S.Refused('planted: the target render was refused')
            if not self.target:
                if how == 'refused':
                    raise S.Refused('planted: the render was refused')
                if how == 'infra':
                    raise SUB.FinalFault('render_infra')
            size = [100, 100] if (how == 'size' and not self.target) else list(SUB.FRONT_SIZE)
            d = ep.server.dirs()['work']
            f = png(os.path.join(d, f'p25_{"target" if self.target else "cand"}_{self.rendered}.png'),
                    cfg.get('png_size') or size)              # png_size: the file is not its stated size
            if 'front_garbage' in cfg and not self.target:       # a front file that does not decode (NIT 2)
                with open(f, 'wb') as fh:
                    fh.write(cfg['front_garbage'].encode('latin-1'))
            shot = {'version': 'fake', 'replayed': record, 'who': 'target' if self.target else 'cand'}
            return f, size, shot, 0 if self.target else int(cfg.get('recovered', 0))

        def build_target(self, target, ep_, r3a):
            if cfg.get('target') == 'refused':
                raise SUB.HarnessFault('target_face_refused')
            if SUB.target_problems(target):
                raise SUB.HarnessFault('target_shape')
            t = FakePair(self.server, None, self.worker, target=True)
            t.shared = True
            t.target_bundle = copy.deepcopy(target)
            return t

        def compare(self, ep_, images, ref_id, render_id, region):
            lk = cfg.get('look')
            if lk == 'down':
                raise SUB.FinalFault('measure_service')
            if ref_id not in images or render_id not in images or images[ref_id].get('tier') != SUB.EVAL_TIER:
                raise AssertionError('compare: an image the final step did not render')
            self.rows.append(('compare', (ref_id, render_id, region)))
            side = 'self' if render_id == ref_id else 'pair'
            o = ((lk if isinstance(lk, dict) else {}).get(side) or {}).get(region, 0.0)
            if isinstance(o, (int, float)):
                return 'ok', float(o)
            name = SUB.LOOK_MEASURE.split('.', 1)[1]
            iid = ref_id if (side == 'self' or o.startswith('target_')) else render_id
            kind = o[len('target_'):] if o.startswith('target_') else o
            if kind == 'face':
                return 'refused', SUB.LOOK_TEXT_NO_FACE.format(name=name, iid=iid)
            if kind == 'few':
                return 'refused', (SUB.LOOK_TEXT_SCLERA.format(name=name, iid=iid) if region == 'sclera' else
                                   SUB.LOOK_TEXT_FEW.format(name=name, region=region, iid=iid))
            return 'refused', f'{name}: the {region} reading was refused for another reason'

        def close(self):
            if self.closed:
                return
            self.closed = True
            if not getattr(self, 'shared', False):
                self.worker.close()

    def make(b, text, B_, S_, start=None):
        if cfg.get('doc_differs'):                    # the model's document does not rebuild (a replay refusal)
            return {'error': 'replay refused call 1 (planted)'}, None
        calls = SD.parse_program(text)
        w = world.fork()
        w.__dict__.pop('rebuild', None)               # the copy is a Sim2 world again (proto.real_backend: no rebuild)
        fresh = S.Server(w, budget=0, publish=False, replay=False)
        tok = fresh.attach('replay')
        fresh.begin('replay', client=tok)
        for sr in SUB.start_replay_rows(start, SD.CHAR_NS):     # as fork_rebuild: the start's rows outside the
            if 'error' in fresh.handle(sr['name'], copy.deepcopy(sr['args']), client=tok):   # character namespaces
                fresh.end(False)
                raise SUB.StartReplayFault('start_row_refused')
        for i, (n, kw) in enumerate(calls):
            r = fresh.handle(n, kw, client=tok)
            if 'error' in r:
                fresh.end(False)
                return {'error': f'replay refused call {i + 1} ({n}): {r["error"]}'}, None
        fresh.end(True)
        rb = {'program': fresh.doc.program(SD.CHAR_NS), 'scene_key': fresh.scene.key(),
              'digests': digests_of(fresh), 'calls': len(calls)}
        if cfg.get('no_keep'):
            return rb, None
        pair = FakePair(fresh, rb, _Worker())
        # the start-rows ruling: as fork_rebuild, the live backend's load_face record (the trusted op's face,
        # through load_face; P24c) and the start document's rows
        pair.start_replay = SUB.start_replayed(world.gen.get('load_face'), start)
        return rb, pair
    return make


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(prog='fake_scene_proc.py')
    ap.add_argument('--ctl', required=True)
    ap.add_argument('--template', required=True)
    ap.add_argument('--refs', default=None)
    ap.add_argument('--budget', type=int, default=None)
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--device', default='CPU')
    ap.add_argument('--nice', type=int, default=None)
    ap.add_argument('--label', default='episode')
    ap.add_argument('--mode', default='r3a')
    ap.add_argument('--r3a', default=None)
    a = ap.parse_args(argv)
    if os.environ.get('CHARGEN_LAPTOP') != '1':
        raise SystemExit('fake_scene_proc is a laptop test process (CHARGEN_LAPTOP=1)')
    kind, _, path = a.template.partition(':')
    if kind not in ('sim', 'mh'):
        raise SystemExit('fake_scene_proc serves sim:<task.json> (or mh:<task.json>: the r3a rule\'s form) only')
    with open(path) as f:
        task = json.load(f)
    fault = task.get('fault') or {}
    sp = _load('runner_scene_proc', os.path.join(RUNNER, 'scene_proc.py'))
    # r2's drive first (its r2_inputs activation sets sys.path), then the scene server's modules
    r2 = os.path.join(ROOT, 'design', 'primitives', 'r2')
    import importlib.util
    spec = importlib.util.spec_from_file_location('r2', os.path.join(r2, '__init__.py'), submodule_search_locations=[r2])
    m = importlib.util.module_from_spec(spec)
    sys.modules['r2'] = m
    spec.loader.exec_module(m)
    import importlib
    D = importlib.import_module('r2.drive')
    sp.install_sigterm()
    EP, B, K, S = sp._import_scene()
    if 'r3a_built' in fault:                          # P24c: a backend.R3A_BUILT that is not P3's (or none)
        if fault['r3a_built'] is None:
            del B.R3A_BUILT
        else:
            B.R3A_BUILT = tuple(fault['r3a_built'])
    built = sp.r3a_built(a.mode, B)                   # P24c: as scene_proc's main, before any worker
    import subprocess
    raw = task['raw']
    world = D.task_world(raw) if task['kind'] == 'small' else D.dry_world(raw['dry'])
    budget = a.budget or raw.get('budget') or D.BUDGET

    class _FakeWorker:
        """The worker stand-in: a real idle child in its own session (backend.WorkerClient's shape: proc, closed)."""
        hello = {'fake': True}

        def __init__(self):
            self.closed = False
            self.proc = subprocess.Popen(
                [sys.executable, '-I', '-c', WORKER_SRC,
                 str(WORKER_OUTLIVE_S if fault.get('worker_outlives') else WORKER_LIFE_S),
                 '1' if fault.get('worker_outlives') else '0', a.ctl],     # ctl: names the test's folder (strays)
                stdin=subprocess.DEVNULL, start_new_session=True)

        @property
        def pid(self):
            return None if fault.get('no_worker_ident') else self.proc.pid

        def call(self, op, **kw):
            if self.closed or self.proc.poll() is not None:
                raise B.WorkerError('the scene worker is closed')
            return {'fake': True}

        def stop(self):
            if self.proc.poll() is None:
                self.proc.terminate()
                self.proc.wait(10)

        def close(self):
            self.closed = True
            if not fault.get('worker_outlives'):
                self.stop()

    class SimEpisode(EP.Episode):
        """Episode's control and serve code on a Sim2 world: no worker, no BlenderBackend (see the docstring)."""

        def __init__(self):
            self.label, self.unpinned = 'episode', []
            self.worker = _FakeWorker()
            self.timing = {'worker_start_s': 0.0}
            self.backend = world
            self.template_info = {'kind': 'sim2', 'task': raw.get('id')}
            self.server = S.Server(world, budget=budget)
            self._end = self.server.end
            self.kernel = None
            self.tok = self.server.attach('control')
            self.closed = False

        def end(self, ok, abnormal=None):           # the named exception: Server.end, not Episode.end
            return self._end(ok, abnormal)

        def stats(self):
            if fault.get('stats_fails'):
                raise B.WorkerError('the scene worker failed stats (planted)')
            w = self.worker.call('stats')             # as Episode.stats: a dead worker raises
            return {'worker': w, 'episode_maxrss_kb': None, 'worker_pid': self.worker.pid,
                    'details': {'n': 0, 'items': []}, 'infra_faults': list(world.infra_faults)}

        def close(self):
            if self.closed:
                return
            self.closed = True
            try:
                self.server.close()
            finally:
                self.worker.close()
            if fault.get('infra_fault_at_close'):      # P12 v3: the measure service's face-ID guard at close
                world.infra_faults.append({'ref': 'planted', 'kind': 'measure_service', 'attempt': 1})
            m = getattr(world, 'measures', None)          # P12's client closes its service in Backend.close
            if m is not None and fault.get('measure_service') == 'normal':
                m.transport.proc.terminate()
                m.transport.proc.wait(10)
            if fault.get('close_error'):
                raise RuntimeError('planted close failure')

    world.infra_faults = []                           # backend.BlenderBackend's list ({'ref', 'kind', 'attempt'})
    world.built = set(fault['built'] if 'built' in fault else built if built is not None else B.default_built(None))
    if a.refs:                                        # P24c: the spec's references (shot records kept, unpublished)
        spec_refs = sp.read_refs(a.refs)
        import hashlib
        for r in spec_refs:
            swap = (fault.get('swap_ref') or {}).get(r['image_id'])
            if swap is not None:                      # another file, self-consistent: its own image_sha256
                r['file'] = swap
                with open(swap, 'rb') as f:
                    r['image_sha256'] = hashlib.sha256(f.read()).hexdigest()
            r['file'] = (fault.get('swap_bytes') or {}).get(r['image_id'], r['file'])    # the pin kept
        world.refs = lambda: [dict(r) for r in spec_refs]
    if fault.get('claim_real'):
        sp.world_of = lambda *args: 'real'
    r3a = None
    if a.r3a:
        if a.mode != 'r3a':
            raise SystemExit("fake_scene_proc: --r3a is mode 'r3a''s only")
        import types
        conf = sp.read_r3a(a.r3a)
        G = _load('fake_r3a_gate', os.path.join(RUNNER, 'r3a_gate.py'))
        gates = {kind: G.Gate(g['table'], g['table_sha256'], g['report'], g['report_sha256'])
                 for kind, g in (('pool_mean', conf['pool_gate']), ('person', conf['people_gate']))}
        F = types.SimpleNamespace(LIBRARY_NAME='identity_v21', POOL_MEAN_FACE='r3a_pool_mean')
        st, pe = conf['start'], conf['person']
        registry = {F.POOL_MEAN_FACE: {'path': st['state'], 'sha256': st['sha256'],
                                       'recipe_sha256': st['recipe_sha256']}}
        if pe is not None:
            registry[pe['id']] = {'path': pe['state'], 'sha256': pe['sha256'], 'recipe_sha256': pe['recipe_sha256'],
                                  'block': pe['block']}

        class _Face:
            """The trusted op's face surface: the registered faces only (each state file's sha256 is checked)."""

            def load(self, library, face_id, replay=False, sha256=None):
                import hashlib
                ent = registry.get(face_id)
                if library != F.LIBRARY_NAME or ent is None or sha256 != ent['sha256']:
                    raise ValueError('fake face: not a registered R3a face')
                with open(ent['path'], 'rb') as f:
                    if hashlib.sha256(f.read()).hexdigest() != sha256:
                        raise ValueError('fake face: the state file is not its sha256')
                return types.SimpleNamespace(ref={'library': library, 'id': face_id, 'sha256': sha256})
        world.face, world.gen, world.live, world.mode = _Face(), {}, None, 'agent'

        def update_face():
            if fault.get('r3a_start_error'):
                raise RuntimeError(fault['r3a_start_error'])
            world.live = types.SimpleNamespace(key=('fake', world.gen['load_face']['sha256']))
        world.update_face = update_face

        def load_face(face_id, library=None, sha256=None, replay=False):
            """BlenderBackend.load_face's steps: generator or rebuild mode only, the authority's load,
            gen['load_face'], update_face (undone if it raises)."""
            if world.mode not in ('generator', 'rebuild'):
                raise RuntimeError('doc.load_face is not available to the agent')
            lf = world.face.load(library, face_id, replay=bool(replay) or world.mode == 'rebuild', sha256=sha256)
            old = world.gen.get('load_face')
            world.gen['load_face'] = dict(lf.ref)
            try:
                world.update_face()
            except Exception:
                if old is None:
                    world.gen.pop('load_face', None)
                else:
                    world.gen['load_face'] = old
                raise
            return {'face': lf.ref['id'], 'library': lf.ref['library'], 'sha256': lf.ref['sha256']}
        world.load_face = load_face
        r3a = {'registry': registry, 'gates': gates, 'faces': F, 'start_rows': conf['start_rows']}
    if fault.get('h3') is not None:
        world.h3_log = list(fault['h3'])              # P4 G26's BlenderBackend.h3_log
    rebuild_kind = fault.get('rebuild')
    if rebuild_kind:
        def rebuild(text):
            if rebuild_kind == 'doc_error':           # the document's own outcome: a return value, never a raise
                return {'error': 'the replayed file failed at line 3 (planted)'}
            if rebuild_kind == 'worker_refused':      # the rebuild pair's start refused (template, begin): infra
                raise B.WorkerRefused(f'load_template refused (planted): see {fault.get("rebuild_path")}',
                                      agent_text='planted refusal')
            raise OSError(f'cannot start the rebuild pair: see {fault.get("rebuild_path")}')
        world.rebuild = rebuild
    rr = fault.get('render_retry_at_cell')
    if rr:
        import types
        world.details = types.SimpleNamespace(items=[])

        def render(views, tier, *args, **kw):         # backend.render's retry loop, as backend.py:1724-1734 records
            for attempt, kind in enumerate(rr[1]):
                ref = f'd{len(world.details.items) + 1}'
                world.details.items.append({'ref': ref, 'where': 'render', 'type': 'WorkerInfraError',
                                            'detail': 'planted', 'infra': kind, 'attempt': attempt})
                world.infra_faults.append({'ref': ref, 'kind': kind, 'attempt': attempt})
            if rr[2]:
                raise RuntimeError('planted: the renderer hit an infrastructure fault every time')
            return [{'file': None}]
        world.render = render

    class _Measures:
        """P12's MeasureClient stand-in: only transport.proc, which scene_proc.service_ident reads. Sim2's submit
        deep-copies its world for the fresh rebuild; the copy shares this one service (a Popen cannot be copied)."""

        def __init__(self, proc):
            import types
            self.transport = types.SimpleNamespace(proc=proc)

        def __deepcopy__(self, memo):
            return self

    def start_service():
        if getattr(world, 'measures', None) is not None:
            return
        import types
        if fault['measure_service'] == 'worker':
            proc = ep.worker.proc
        else:
            out = fault['measure_service'] == 'outlive'
            proc = subprocess.Popen([sys.executable, '-I', '-c', WORKER_SRC,
                                     str(SERVICE_OUTLIVE_S if out else WORKER_LIFE_S), '1' if out else '0', a.ctl],
                                    stdin=subprocess.DEVNULL, start_new_session=True)
        world.measures = _Measures(proc)
    children = []
    if fault.get('group_children'):
        f_ign, f_mark, marker = fault['group_children']
        for pidfile, mode in ((f_ign, 'ignore'), (f_mark, marker)):
            children.append(subprocess.Popen([sys.executable, '-I', '-c', CHILD_SRC, pidfile, mode,
                                              str(GROUP_CHILD_LIFE_S)], stdin=subprocess.DEVNULL))
            t_end = time.time() + 10
            while not os.path.exists(pidfile) and time.time() < t_end:
                time.sleep(0.02)
    S.LIBRARY_VIEWS['r3a'] = fault.get('r3a_lib') or S.LIBRARY_VIEWS['full']    # P24c: a fixture or the stand-in
    ep = SimEpisode()
    if (fault.get('p25') or {}).get('salt'):          # P25: deterministic synthetic references (refs_sha256 lookups)
        ep.server.salt = str(fault['p25']['salt'])
    p25_make = make_p25(fault.get('p25') or {}, world, ep, sp, B, S, a.ctl) if (fault.get('p25') or {}).get('pair') \
        else None
    if 'look_ready' in (fault.get('p25') or {}):       # P25: the registry gate for 'measured' set (whatever it says)
        sp.look_ready = lambda name, v=bool(fault['p25']['look_ready']): v
    priv = fault.get('priv')
    if fault.get('page_bytes'):
        sp.PAGE_BYTES = int(fault['page_bytes'])
    def on_start(face, rows, rows_sha256):             # 17 Nov: P25's hook (Holder.set_start), written out for the test
        if fault.get('on_start_error'):
            raise ValueError(fault['on_start_error'])
        if fault.get('start_doc_out'):
            with open(fault['start_doc_out'], 'a', encoding='utf-8') as f:
                f.write(json.dumps({'face': face, 'rows': rows, 'rows_sha256': rows_sha256,
                                    'gen_load_face': ep.backend.gen.get('load_face'), 'mode': ep.backend.mode,
                                    'version': ep.server.version, 'tx_open': ep.server.tx is not None}) + '\n')
    sp.attach(ep, EP, B, K, S, kernel_timeout=float(fault.get('kernel_timeout', sp.CELL_TIMEOUT_S)),
              priv_source=(lambda: priv) if priv is not None else None, p25_make=p25_make,
              mode='r3a' if r3a is not None else 'dev', r3a=r3a, on_start=on_start if r3a is not None else None)
    try:
        sp.refuse_unwired(a.mode, ep)                  # as scene_proc's main: r3a needs priv_source ('priv' here)
    except SystemExit:
        ep.close()
        raise
    if fault.get('agent_first') == 'call':             # P24c: a call served before the runner's trusted start
        ep.server.handle('face.start_from', {})     # (refused in r3a: the document stays empty)
    elif fault.get('agent_first') == 'cell':
        ep.control({'op': 'rcell', 'code': 'x = 1'})
    elif fault.get('agent_first') == 'bad_call':       # P24c: an agent call the server refuses (not R3A_REFUSED's)
        ep.server.handle('skin.set_tone', {'tone': 'not_a_tone'})
    if 'library_view' in fault:                        # P24c: a server that reports another view than attach's
        ep.server.library_view = fault['library_view']
    if 'reference_publish' in fault:                   # P24c: a server that publishes references another way
        ep.server.reference_publish = fault['reference_publish']
    ctl = ep.control
    n_cells = [0]

    def control(msg):
        op = msg.get('op')
        if (fault.get('p25') or {}).get('op_log'):     # P25: the control ops in the order they are served
            with open(fault['p25']['op_log'], 'a', encoding='utf-8') as f:
                f.write(str(op) + '\n')
        if op == 'rcell':
            n_cells[0] += 1
            if fault.get('slow_cell_s'):
                time.sleep(float(fault['slow_cell_s']))
            if fault.get('die_at_cell') == n_cells[0]:
                os._exit(3)
            if fault.get('worker_dies_at_cell') == n_cells[0]:
                ep.worker.stop()
            if fault.get('measure_service'):
                start_service()
            if rr and rr[0] == n_cells[0]:
                try:
                    ep.backend.render(['front'], 'P1')    # through scene_proc's wrap (an instance attribute)
                except RuntimeError:
                    pass
            if fault.get('infra_fault_at_cell') == n_cells[0]:
                world.infra_faults.append({'ref': 'planted', 'kind': 'measure_service', 'attempt': 1})
            if fault.get('internal_error_at_cell') == n_cells[0]:
                ep.server.internal_errors.append('planted: RuntimeError: an internal error')
            r = ctl(msg)
            if fault.get('drift'):
                r = dict(r, label='cell 99')
            return r
        if op == 'r3a_start_face' and fault.get('r3a_start_other'):
            return dict(ctl(msg), sha256='0' * 64)
        if op == 'r3a_start_face' and fault.get('r3a_start_reply'):    # P24c: other start-row fields
            return dict(ctl(msg), **fault['r3a_start_reply'])
        if op == 'submit' and fault.get('die_at_submit'):
            os._exit(3)
        if op == 'submit' and fault.get('worker_dies_at_submit'):
            ep.worker.stop()
        if op == 'calls' and fault.get('bad_calls'):
            return {'accepted': 'not a list'}
        if op == 'privlog':
            if fault.get('privlog_error'):
                raise RuntimeError(fault['privlog_error'])
            if fault.get('infra_fault_at_privlog') and not world.infra_faults:
                world.infra_faults.append({'ref': 'planted', 'kind': 'measure_service', 'attempt': 1})
        if op == 'end' and fault.get('setup_uncommitted') and (ep.server.tx or {}).get('label') == 'setup':
            ctl({'op': 'end', 'id': msg.get('id'), 'ok': False})
            return {'ok': False, 'notes': ['planted: the setup did not commit']}
        if op == 'close' and fault.get('linger'):
            return {'bye': True}
        return ctl(msg)
    ep.control = control
    try:
        EP.Episode.serve(ep, a.ctl)
    finally:
        try:
            ep.close()
        except RuntimeError:                         # close_error: already reported in the close reply
            pass
    if fault.get('linger'):
        time.sleep(LINGER_S)
    return int(fault.get('exit_code', 0))


if __name__ == '__main__':
    sys.exit(main())
