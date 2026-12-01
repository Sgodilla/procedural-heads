"""The episode process: the scene server's authority (BUILD_PLAN 1.1, M0). chargen scene_server, 12 Nov 2026.

One per episode, never reused (S30). It hosts the proto Server (agent + control endpoints, unchanged but for the
four seam edits), the harness side of proto/sandbox.py (the agent's kernel), and a BlenderBackend whose scene
worker is a fresh Blender process. The box runner drives it through the control endpoint: a Unix socket in a 0700
directory (S35), wire.py frames, one connection from our own uid.

    python -I -B scene_server/episode.py --ctl <0700 dir> --template topo:L2_1048 [--mode agent|generator]
        [--budget 24] [--threads 2] [--device CPU|GPU] [--no-kernel] [--nice 19]
    template: topo:<L2 id> (laptop: real LOD0 topology, no rig) or mh:<character folder> (box: converter import)

Control operations ({'op', 'id', ...} -> {'id', 'ok'} / {'id', 'error'}):
  info                 references, budget, worker hello
  cell {code}          one python cell through the kernel (the agent's tool)
  begin {label} / call {name, kw} / end {ok}     a trusted local driver (generator mode, tests)
  load_face {face_id, library, sha256?, replay?}  generator only (doc.load_face; M1: library-qualified faces,
                       replay=true with the record's state sha256 replays a record's face)
  start {seed, episode_id, calls?}   the start document (P6, R2 ruling "P6 Q16 stop"): start_calls'
                       rows in ONE silent transaction before the first cell; that transaction is the undo floor (ruling
                       4 of 17:5x): doc.undo cannot go past it. The rows, in this order, each drawn or default row only
                       where the task's calls do not set its call: the task's start calls; when skin is built,
                       skin.set_texture and skin.set_tone from the registered draw and skin.set_tone_offset at its api
                       default (prim/skin.skin_start; P6b); when the eyes are built, eyes.set_sclera_brightness at its
                       api default (P5, the 12:59 must for R3a; never an iris row); when env is built and the task
                       sets no env.* row, the studio rig's 4 rows LAST (P3). The reply is start_calls' record ('drawn';
                       'defaults': every row set at its api default; 'explicit'; 'skipped' without skin; 'env' with
                       env) plus version and n_calls. A later build script keeps the start rows it does not set
                       (START_DRAWS; env whole or not at all). R3a contract: the R3a runner's trusted
                       start op calls start_calls(start_seed, task_id, calls, built) and a rebuild replays it, so its
                       output is a pure function of those four inputs
  set_eye_occlusion {top_strength?, bottom_strength?}  generator only (world.set_eye_occlusion, P5 phase 2 Q1: kept
                       in gen['eye_occlusion'], refused out of range, never clamped; a rebuild replays it)
  shot_record {record} generator only (P4; api.json generator_only shot.record): the next render uses the record's
                       camera, EV and white balance (no framing, no metering); refused on another env
  digests | stats | budget | submit | close

Commit-time checks (REVIEW1 must-fix 3, second route): a check that needs Blender (mh_env's light check) cannot run at
call time. For the namespaces in backend.commit_checks, Server.end(ok=True) first materializes the changed parts; a
worker refusal turns the commit into end(False), so the cell changes nothing. M0 builds no such part (the set is
empty); M1 adds 'env'.
"""
import os
import sys

for _k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):      # one BLAS thread (S55), ALWAYS:
    os.environ[_k] = '1'                       # a caller's value must not win (M0 review: 4 threads changed W's bytes)
os.environ['NUMPY_MADVISE_HUGEPAGE'] = '0'     # before numpy loads; backend.pin_problems() checks the loaded OpenBLAS

import json  # noqa: E402
import resource  # noqa: E402
import time  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import backend as B  # noqa: E402
import wire  # noqa: E402
import server as S  # noqa: E402   (proto/server.py, on the path through backend)
from prim import env as ENV  # noqa: E402    (pure; P3)
from prim import eyes as EYES  # noqa: E402   (pure; P5)
from prim import skin as SKIN  # noqa: E402   (pure)

VERSION = 'episode_m1_v5'                      # v1: the start document (P6); v2: the eyes' start row and its carry
#                                                (P5); v3: the env's start rows and their carry (P3); v4: P6b (the
#                                                per-call carry, the default tone-offset row, one 'defaults' form);
#                                                v5: P22 S33 slot session and box-start hook;
#                                                each later diff bumps it by one
SKIN_START = ('skin.set_texture', 'skin.set_tone', 'skin.set_tone_offset')   # the last at its api default (P6b)
EYES_START = EYES.START_DEFAULT_ROWS            # P5: eyes.set_sclera_brightness, set at its api default (12:59 must)
ENV_START = tuple(dict.fromkeys(n for n, _ in ENV.START_CALLS))  # P3 Q6: the studio rig (set_grey_world, add_light x3)
# The start rows a build script keeps (MUST 1 of the phase-2 review, ruled (a), 16 Nov 2026 09:0x; per call since
# P6b's SHOULD 1, ruled (ii), 15:0x): a script cell starts from a fresh Document (proto/server.py), so at its commit
# the Episode re-applies, inside the same cell, each start-document row named here whose call the script's document
# does not set; no document loses its start (ruling 4 of 17:50), and a script that sets some of a part's start calls
# keeps the others, so it never commits a document the backend cannot build. {namespace: the start's call names}.
# Face is not here: a script calls face.start_from itself.
START_DRAWS = {'skin': SKIN_START, 'eyes': EYES_START, 'env': ENV_START}
# The namespaces a script keeps whole or not at all (P6b option A): env, as P3 built it. Its two
# world rows share one slot (Q7: a carried set_grey_world would replace the script's set_hdri, the later call wins),
# and env.add_light is one call with a slot per light; so a script with any env.* row owns the env and keeps none of
# the rig, and one with none keeps all 4 rows. clear_lights and remove_light leave no row: a script whose only env
# calls they are keeps the rig.
CARRY_WHOLE = ('env',)


# S55/S67: the pin and its check live in backend.py (FaceAuthority applies them too); re-exported here.
AUTHORITY_PIN = B.AUTHORITY_PIN
pin_problems = B.pin_problems


def start_calls(seed, episode_id, calls=(), *, built):
    """The start document's calls: `calls` ((name, kwargs) pairs, the task's own start) plus, for each of
    skin.set_texture and skin.set_tone that `calls` does not set, the registered draw's call for (seed, episode_id)
    (prim/skin.skin_draw), then each prim/skin.START_DEFAULTS row (skin.set_tone_offset) that `calls` does not set,
    at its api default (P6b). Returns (calls, record): the record says which skin calls were drawn and from what,
    which rows were set at their api defaults, and which the task set itself.

    The record (one form since P6b): {'skin': the draw's record or None, 'drawn': skin's drawn call names,
    'defaults': every start row set at its api default, in row order (skin.set_tone_offset when skin is built, then
    eyes.set_sclera_brightness when the eyes are built), 'explicit': the start rows' calls the task set itself (skin's,
    then the eyes' when they are built), 'skipped': ['skin'] when skin is not built, and 'env' when env is built
    (P3's own form, below; env's rows are never in 'defaults')}.

    built: the namespaces the episode's backend builds. Skin's draw runs only when 'skin' is in it (ruling N5, 15 Nov
    20:5x): a start document never holds a row the backend refuses, so a face-only episode (the topo template, or any
    explicit built without skin) starts without skin rows; its record has skin None and skipped ['skin']. The draw is
    a pure function of (seed, episode_id, counter) with no shared stream, so a skip consumes nothing and moves no
    other call; the inputs are still checked.

    Eyes (P5, the 12:59 must for R3a): when 'eyes' is in built, eyes.set_sclera_brightness at its api default
    (prim/eyes.start_defaults; not drawn) for each such row `calls` does not set, after skin's rows, and never an iris
    row; the row is listed in 'defaults' after skin's, and a task's own sclera row in 'explicit'. Without eyes,
    no eye row and no eye name in the record.

    Env (P3 draft 2 section 7.3): when 'env' is in built and `calls` hold no env.* call, the studio rig's 4
    rows (prim/env.start_calls: set_grey_world, then the key, fill and rim lights, each named) go LAST, after skin's
    and the eyes' rows, so no earlier row moves; the record then has 'env': {'rig': 'studio', 'explicit': []}. With an
    env.* call in `calls` the task owns the env: no rig row, and 'env': {'rig': None, 'explicit': [its env call
    names]}. Without env (N5), calls and record are as before (no row, no 'env' key).

    R3a contract: the R3a runner's trusted start op calls start_calls(start_seed, task_id, calls, built),
    and P25's rebuild replays it, so calls and record are a pure function of (seed, episode_id, calls, built): the
    draw is keyed on (seed, episode_id) alone, the defaults and the rig are constants, nothing reads a clock, a file,
    a shared random stream or the hash seed, and built is read as a set (its order and type never matter)."""
    out = [(str(n), dict(kw)) for n, kw in calls]
    have = {n for n, _ in out}
    if 'skin' not in set(built):
        SKIN._start_inputs(seed, episode_id)           # the draw's own input checks; no draw is made
        rec = {'skin': None, 'drawn': [], 'defaults': [], 'explicit': [n for n in SKIN_START if n in have],
               'skipped': ['skin']}
    else:
        added = [(n, kw) for n, kw in SKIN.skin_start(seed, episode_id) if n not in have]
        dflt = {n for n, _ in SKIN.START_DEFAULTS}
        rec = {'skin': SKIN.episode_start_record(seed, episode_id), 'drawn': [n for n, _ in added if n not in dflt],
               'defaults': [n for n, _ in added if n in dflt], 'explicit': [n for n in SKIN_START if n in have]}
        out = out + added
    return _env_start(*_eyes_start(out, rec, have, built), have, built)


def _eyes_start(out, rec, have, built):
    """start_calls' eye rows (P5; P6b's one record form): when the eyes are built, out plus the eyes' default rows the
    task did not set, and rec with them added to 'defaults' (after skin's) and the eyes' start calls the task set
    added to 'explicit'; (out, rec) unchanged otherwise (N5: no row, nothing recorded)."""
    rows = EYES.start_defaults(frozenset(built))
    if not rows:
        return out, rec
    add = [(n, dict(kw)) for n, kw in rows if n not in have]
    return out + add, dict(rec, defaults=rec['defaults'] + [n for n, _ in add],
                           explicit=rec['explicit'] + [n for n in EYES_START if n in have])


def _env_start(out, rec, have, built):
    """start_calls' env rows (P3, section 7.3): (out plus the studio rig's 4 rows, rec with 'env') when env is built
    and `calls` set no env.* call; the task's own env otherwise; (out, rec) unchanged without env (N5)."""
    if 'env' not in set(built):
        return out, rec
    mine = sorted(n for n in have if n.startswith('env.'))
    if mine:
        return out, dict(rec, env={'rig': None, 'explicit': mine})
    return out + ENV.start_calls(), dict(rec, env={'rig': 'studio', 'explicit': []})


def _and(names):
    """'a', 'a and b', 'a, b and c'."""
    names = list(names)
    return names[0] if len(names) == 1 else f'{", ".join(names[:-1])} and {names[-1]}'


def _were(rows):
    return 'were' if len(rows) > 1 else 'was'


def _kw_text(kw):
    """A row's arguments as the agent writes them: index=82, tone='T2_medium' (at most 120 characters)."""
    t = ', '.join(f'{a}={v!r}' for a, v in kw.items())
    return t if len(t) <= 120 else t[:117] + '...'


def parse_template(t):
    kind, _, arg = str(t).partition(':')
    if kind == 'topo':
        return {'kind': 'topo', 'face': arg or 'L2_1048', 'id': f'topo:{arg or "L2_1048"}'}
    if kind == 'mh':
        return {'kind': 'mh', 'char': arg, 'id': f'mh:{os.path.basename(arg.rstrip("/"))}'}
    raise ValueError(f'template {t!r}: topo:<L2 id> or mh:<character folder>')


class Episode:
    def __init__(self, template, mode='agent', budget=24, threads=2, device='CPU', kernel=False, label='episode',
                 nice=None, worker_env=None, refs=(), face=None, ev=None, persistent_data=None,
                 allow_unpinned=False, slot_session=None, built=None):
        # built: the namespaces the backend builds (None: default_built(template), unchanged, so pinned start
        # documents don't move). P24c: the runner's mode 'r3a' passes R3A_BUILT (env built; P3's rebase turn).
        self.label = label
        pins = pin_problems()                          # S55/S67: refuse an unpinned authority (before any worker)
        if pins and not allow_unpinned:
            raise B.unpinned_error(pins)
        self.unpinned = pins
        tpl = parse_template(template) if isinstance(template, str) else dict(template)
        if ev is not None:
            tpl['ev'] = float(ev)
        wargs = ['--device', device, '--lib', B.MH_LIB]

        def start_worker():
            return B.WorkerClient.start(threads=threads, nice=nice, env=worker_env, extra_args=wargs)
        t0 = time.time()
        self.worker = start_worker()
        self.timing = {'worker_start_s': round(time.time() - t0, 2)}
        self.worker.call('begin', episode=label)
        self.backend = B.BlenderBackend(worker=self.worker, template=tpl, mode=mode, worker_factory=start_worker,
                                        refs=refs, face=face, allow_unpinned=allow_unpinned, built=built)
        probs = self.backend.self_test()               # catalogue.backend_problems + face data: refuse to serve
        if probs:
            self.backend.close()
            raise RuntimeError(f'the backend failed its self-test ({len(probs)} problems): ' + '; '.join(probs[:6]))
        t0 = time.time()
        self.template_info = self.backend.load_template()
        self.timing['template_s'] = round(time.time() - t0, 2)
        if persistent_data is not None:
            self.worker.call('configure', persistent_data=bool(persistent_data))
        self.server = S.Server(self.backend, budget=budget)
        self.server.slot_session = slot_session        # P22: S33 mode (None elsewhere); sandbox.Child reads it
        self.backend.bind(self.server)
        self._end = self.server.end
        self.server.end = self.end                     # the commit-time checks wrap Server.end (no server.py edit)
        self.kernel = None
        if kernel:
            import kernel as K
            self.kernel = K.Kernel(self.server)
        self.tok = self.server.attach('control')
        self.closed = False
        self.start_info = None
        self.start_rows = []

    # ---- the start document (P6; the Q16 stop ruling)
    def start(self, seed, episode_id, calls=()):
        """Write the start document in one silent transaction before any cell, then make it the undo floor (the
        undo history is emptied, so doc.undo refuses to go past the start). A refused call undoes the whole start
        and raises. Returns the start record."""
        if self.start_info is not None:
            raise RuntimeError('this episode has its start document already')
        if self.server.tx is not None or self.server.version != 0:
            raise RuntimeError('the start document goes first, before any cell')
        todo, rec = start_calls(seed, episode_id, calls, built=self.backend.built)
        self.begin('start')
        for n, kw in todo:
            r = self.call(n, **kw)
            if isinstance(r, dict) and 'error' in r:
                self.end(False)
                raise RuntimeError(f'start call refused: {n}: {str(r["error"])[:300]}')
        out = self.end(True)
        if not (isinstance(out, dict) and out.get('ok') is True):
            raise RuntimeError(f'the start transaction did not commit: {str((out or {}).get("status"))[:200]}')
        self.server.undo_stack = []                    # the undo floor
        self.start_rows = [(n, dict(kw)) for n, kw in self.server.doc.program(tuple(START_DRAWS))
                           if n in START_DRAWS[n.split('.', 1)[0]]]
        self.start_info = dict(rec, version=self.server.version, n_calls=len(todo))
        return self.start_info

    def _keep_start(self, t):
        """A build script's commit (MUST 1; per call since P6b SHOULD 1, ruled (ii)): re-apply each start row
        (START_DRAWS) whose call the script's fresh document does not set, as a call of the same cell (the call
        checks run as for any call). A script that sets set_tone only keeps the drawn set_texture, and so on, so the
        committed document is always one the backend builds. A CARRY_WHOLE namespace (env) is kept whole or not at
        all: a script with any row of it keeps none of its start rows (option A). Each kept row is recorded with the
        slot it wrote (env.add_light writes one slot per light). Returns ([(name, kwargs) kept], None) or (kept so
        far, the refusal text)."""
        slots = self.server.doc.slots
        have = {k[0] for k in slots}
        owned = {k[0].split('.', 1)[0] for k in slots} & set(CARRY_WHOLE)
        kept = []
        for n, kw in getattr(self, 'start_rows', ()):
            if n in have or n.split('.', 1)[0] in owned:
                continue
            s0 = dict(self.server.doc.slots)
            r = self.server.handle(n, dict(kw), client=t['client'])
            if isinstance(r, dict) and 'error' in r:
                return kept, f'{n} could not be kept: {str(r["error"])[:300]}'
            new = [dict(v) for k, v in self.server.doc.slots.items() if k[0] == n and s0.get(k) != v]
            kept.append((n, new[0] if len(new) == 1 else dict(kw)))
        return kept, None

    @staticmethod
    def _kept_notes(kept, before):
        """One note per namespace for the rows a script kept (P6b NIT 1), each call named once (P3): "were kept" when
        they equal the character's rows before the cell (of the kept calls; of the whole namespace for CARRY_WHOLE);
        else the part is back to the start's rows, and the earlier rows they replace are named as dropped. The reason
        names the kept rows ("them"/"it"), or for CARRY_WHOLE the namespace (P3's wording: "did not set env")."""
        notes, by_ns = [], {}
        for n, kw in kept:
            by_ns.setdefault(n.split('.', 1)[0], []).append((n, kw))
        for ns, rows in by_ns.items():
            names = list(dict.fromkeys(n for n, _ in rows))
            whole = ns in CARRY_WHOLE
            prev = None if before is None else [(k[0], dict(v)) for k, v in before.slots.items()
                                                if (k[0].split('.', 1)[0] == ns if whole else k[0] in names)]
            rest, same, back = list(prev or ()), [], []
            for n, kw in rows:                                         # a multiset match: lights are many slots
                if prev is None or (n, kw) in rest:
                    same.append((n, kw))
                    if prev is not None:
                        rest.remove((n, kw))
                else:
                    back.append((n, kw))
            why = f'(the script did not set {ns if whole else ("them" if len(names) > 1 else "it")})'
            if not back and not rest:
                notes.append(f"the start's {_and(dict.fromkeys(n for n, _ in same))} {_were(same)} kept {why}")
                continue
            note = f"{ns} is back to the start's rows"
            if back:
                note += ': ' + ', '.join(f'{n}({_kw_text(kw)})' for n, kw in back)
            if rest:
                note += f"; the previous {_and([f'{n}({_kw_text(kw)})' for n, kw in rest])} {_were(rest)} dropped"
            if same:
                note += f"; the start's {_and(dict.fromkeys(n for n, _ in same))} {_were(same)} kept"
            notes.append(f'{note} {why}')
        return notes

    @staticmethod
    def _status_with_kept(status, kept):
        """The status line with the kept start rows counted apart from the script's own calls (P6b NIT 2)."""
        if not kept or not (isinstance(status, str) and status.startswith('[') and status.endswith(']')):
            return status
        by_ns = {}
        for n, _ in kept:
            by_ns[n.split('.', 1)[0]] = by_ns.get(n.split('.', 1)[0], 0) + 1
        seg = (f'{len(kept)} start row{"s" if len(kept) != 1 else ""} kept '
               f'({", ".join(f"{k} {v}" for k, v in by_ns.items())})')
        parts = status[1:-1].split('; ')
        i = next((j + 1 for j, x in enumerate(parts) if ' logged (' in x), 1)
        return '[' + '; '.join(parts[:i] + [seg] + parts[i:]) + ']'

    # ---- transactions with commit-time checks
    def end(self, ok, abnormal=None):
        t = self.server.tx
        kept = []
        if ok and t is not None and t['script'] and t['fresh']:          # a build script: keep the start's rows
            kept, err = self._keep_start(t)
            if err:
                r = self._end(False, abnormal='refused')
                r['notes'].append(f'the cell was undone at commit: the start\'s {err}')
                return r
            names = [n for n, _ in kept]
            if names and t['calls'][-len(names):] == names:            # NIT 2: the status counts the script's calls
                del t['calls'][-len(names):]
        checks = getattr(self.backend, 'commit_checks', ())
        if ok and t is not None and checks:
            need = sorted(S.changed_ns(t['doc0'], self.server.doc) & set(checks))
            if need:
                try:
                    self.backend.materialize()
                except S.Refused as e:
                    r = self._end(False, abnormal='refused')
                    r['notes'].append(f'the cell was undone at commit: {str(e)[:300]}')
                    return r
        before = t.get('dropped') if t is not None else None
        r = self._end(ok, abnormal)
        if kept and r.get('ok'):
            r['notes'].extend(self._kept_notes(kept, before))
            r['status'] = self._status_with_kept(r.get('status'), kept)
        return r

    # ---- trusted local driver (generator mode, tests)
    def begin(self, label='cell', source=None):
        self.server.begin(label, client=self.tok, source=source)

    def call(self, name, /, **kw):
        """One primitive call. `name` is positional-only (M0 review SHOULD): env.add_light, env.remove_light,
        top.set_colour, expr.set_preset and expr.set_control take an argument called name."""
        return self.server.handle(name, kw, client=self.tok)

    def cell(self, calls, ok=True, label='cell'):
        self.begin(label)
        out = [self.call(n, **kw) for n, kw in calls]
        return out, self.end(ok)

    def load_face(self, face_id, library=None, sha256=None, replay=False):
        """doc.load_face(face_id, library) (M1 item 1): a library-qualified face; replay with the record's sha256."""
        return self.backend.load_face(face_id, library, sha256=sha256, replay=replay)

    def set_eye_occlusion(self, kw):
        """world.set_eye_occlusion (generator only): the lid-shadow strengths into gen (BlenderBackend.set_eye_occlusion)."""
        return self.backend.set_eye_occlusion(kw)

    def run_cell(self, code):
        if self.kernel is None:
            raise RuntimeError('this episode has no kernel')
        return self.kernel.run(code)

    def stats(self):
        """The runner's view (control endpoint only, never the agent's): worker RSS, the refusal details behind the
        agents' fixed texts, and the retried infrastructure faults."""
        w = self.worker.call('stats')
        ru = resource.getrusage(resource.RUSAGE_SELF)
        return {'worker': w, 'episode_maxrss_kb': ru.ru_maxrss, 'worker_pid': self.worker.pid,
                'details': {'n': self.backend.details.n, 'items': self.backend.details.items[-32:]},
                'infra_faults': list(self.backend.infra_faults)}

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            self.server.close()
        finally:
            self.backend.close()

    # ---- control endpoint
    def control(self, msg):
        op = msg.get('op')
        if op == 'info':
            return {'refs': self.server.connect_info()['refs'], 'budget': self.server._s_budget(),
                    'worker': self.worker.hello, 'template': self.template_info, 'timing': self.timing}
        if op == 'cell':
            return self.run_cell(msg.get('code'))
        if op == 'begin':
            self.begin(str(msg.get('label', 'cell'))[:80])
            return None
        if op == 'call':
            kw = msg.get('kw')
            return self.call(str(msg.get('name')), **(kw if isinstance(kw, dict) else {}))
        if op == 'end':
            return self.end(bool(msg.get('ok')))
        if op == 'start':
            c = msg.get('calls') or []
            if not isinstance(c, list) or not all(isinstance(x, dict) and isinstance(x.get('name'), str) and
                                                  isinstance(x.get('kw', {}), dict) for x in c):
                raise ValueError('start: calls is a list of {name, kw}')
            return self.start(msg.get('seed'), msg.get('episode_id'), [(x['name'], x.get('kw', {})) for x in c])
        if op == 'load_face':
            return self.load_face(msg.get('face_id'), msg.get('library'), sha256=msg.get('sha256'),
                                  replay=msg.get('replay') is True)
        if op == 'set_eye_occlusion':
            return self.set_eye_occlusion({k: msg[k] for k in msg if k not in ('op', 'id')})
        if op == 'shot_record':
            return self.backend.replay_shot(msg.get('record'))
        if op == 'digests':
            return self.backend.digests()
        if op == 'stats':
            return self.stats()
        if op == 'budget':
            return self.server._s_budget()
        if op == 'submit':
            text, same, note = self.server.submit()
            return {'text': text, 'same': same, 'note': note}
        if op == 'close':
            self.close()
            return {'bye': True}
        raise ValueError(f'unknown control op {str(op)[:40]!r}')

    def serve(self, ctl_dir):
        lsock, path = wire.listen_unix(ctl_dir, 'control.sock')
        print('@@EPISODE_LISTEN@@', path, flush=True)
        try:
            s, _ = lsock.accept()
        finally:
            lsock.close()
            os.unlink(path)
        uid = wire.peer_uid(s)
        if uid is None or uid != os.getuid():          # P22: a peer uid that cannot be read is refused (fail closed)
            s.close()
            raise SystemExit(f'control peer uid {uid} is not ours')
        conn = wire.Conn(s)
        while not self.closed:
            try:
                msg, _ = conn.recv()
            except EOFError:
                break
            except wire.WireError as e:
                try:
                    conn.send({'id': None, 'error': f'bad frame: {str(e)[:200]}', 'wire': True,
                               'framing': bool(e.framing)})
                except wire.WireError:
                    break
                if e.framing:
                    break
                continue
            mid = msg.get('id') if isinstance(msg.get('id'), int) and not isinstance(msg.get('id'), bool) else None
            try:
                rep = {'id': mid, 'ok': json.loads(json.dumps(self.control(msg), default=str))}
            except Exception as e:
                rep = {'id': mid, 'error': f'{type(e).__name__}: {str(e)[:600]}'}
            try:
                conn.send(rep)
            except wire.WireError as e:                    # a reply that is not plain JSON (NaN): say so, go on
                try:
                    conn.send({'id': mid, 'error': f'the reply could not be sent ({str(e)[:200]})'})
                except wire.WireError:
                    break
        conn.close()
        self.close()


def _box_start():
    """P22 (Q1 and Q3): dumpable 0, the inherited-fd scan, the S33 slot session (box/slots.py)."""
    box = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'box')
    if box not in sys.path:
        sys.path.append(box)
    import slots
    return slots.episode_start(os.environ)


def main(argv=None):
    slot_session = _box_start()                        # first: before any argument, template or worker
    import argparse
    ap = argparse.ArgumentParser(prog='episode.py')
    ap.add_argument('--ctl', required=True)
    ap.add_argument('--template', required=True)
    ap.add_argument('--mode', default='agent', choices=('agent', 'generator'))
    ap.add_argument('--budget', type=int, default=24)
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--device', default='CPU', choices=('CPU', 'GPU'))
    ap.add_argument('--no-kernel', action='store_true')
    ap.add_argument('--nice', type=int, default=None)
    ap.add_argument('--label', default='episode')
    a = ap.parse_args(argv)
    ep = Episode(a.template, mode=a.mode, budget=a.budget, threads=a.threads, device=a.device,
                 kernel=not a.no_kernel, label=a.label, nice=a.nice, slot_session=slot_session)
    try:
        ep.serve(a.ctl)
    finally:
        ep.close()
    return 0


if __name__ == '__main__':
    sys.exit(main())
