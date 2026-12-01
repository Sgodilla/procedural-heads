"""The episode process the runner starts (BUILD_PLAN 1.1/1.7, SPEC S30, S73).

    python -I -B runner/scene_proc.py --ctl <0700 dir> --template mh:<char>|topo:<L2 id> [--refs refs.json]
        [--budget 24] [--threads 2] [--device CPU|GPU] [--nice 19] [--label episode] [--mode r3a|dev]
        [--r3a r3a.json]

It builds scene_server/episode.py's Episode exactly as that file's main() does (agent mode; its fresh scene worker;
the authority pin check), with no kernel of its own, then attaches the runner's ops to that unchanged Episode by
instance attributes (as Episode itself wraps Server.end, and BlenderBackend.bind wraps Server.handle; no edit to
scene_server/*.py, so no worker VERSION bump):
  - the agent's kernel at the registered 120 s per cell (api.json harness limits "120 s wall time per cell";
    r2/drive.py CELL_TIMEOUT_S; coordinator ruling Q6, 16 Nov 09:09). Episode's own kernel takes Kernel's 60 s default;
  - S73's call log: every call the server ACCEPTED (a primitive, a measure, a state call or render), with the label of
    the cell it ran in, recorded at the outermost handle boundary by r2/drive.py E7Server's rule (the doc.* calls the
    server's own log leaves out included). The setup's cell is labelled 'setup' (turn -1). A measure's entry also
    carries the value the server replied with (S59's undo evidence: drive.undo_evidence reads them as a world's
    measure_log);
  - control ops: 'privlog' (the server-only privileged measure log, P12's ctx.log channel; a stand-in returning no
    entries until P12 lands; never merged into 'calls'), 'h3log' (the backend's h3_log, P4 G26: the agent's margin
    views, which for match: views hold the reference's camera yaw and pitch; privileged like 'privlog', ruled 16 Nov;
    a stand-in returning no entries while the backend has no h3_log), 'rcell' (one cell; the reply carries the
    kernel's own label
    for it), 'calls' (part 'accepted': the accepted-call log; part 'log': the render entries of the server's call log,
    which drive's model_renders reads). 'calls', 'privlog' and 'h3log' are paged by offset (page(): whole entries, at most
    PAGE_BYTES of JSON a reply, as one reply is one wire frame of at most 1 MiB), 'rinfo' (the world, this
    process's and its worker's identities, the published
    references with their files, the session root, the kernel's timeout, the backend's infra_faults) and 'state'
    (renders made, budget used, closed, worker_ok, infra_faults, the server's internal_errors, rebuild_faults).
    'rcell' replies also carry worker_ok and infra_faults, and 'submit' replies rebuild_faults, so the runner ends a
    turn whose worker died or whose backend recorded an infrastructure fault as infra at that turn (review MUST 1).
    The 'close' reply carries the backend's infra_faults read after Episode.close() (P12 v3: the measure service's
    face-ID guard runs at close, after 'stats'; any new entry makes the episode infra).
    Episode's own ops (info, cell, begin/call/end, stats, close, ...) are otherwise unchanged;
  - the backend's rebuild (submit's fresh rebuild pair), wrapped as an instance attribute (review MUST 2, re-ruled 16
    Nov 14:0x after the final check): every exception from the rebuild is infrastructure, WorkerRefused included. On
    the real backend a raw WorkerRefused comes only from the rebuild pair's own start (hello, begin, load_template,
    digests); the document's own outcomes never raise (rb['error'], or a program, scene or digest difference: the
    model's same=False). The exception's type is recorded for the runner (rebuild_faults) and the same class is
    raised again with a fixed message, so no worker text, path or log reaches the submit note.
Unwired (16 Nov ruling): in mode 'r3a' (the default: --mode dev must be asked for) the process refuses to start when
no priv_source is wired (P12's measure service: p24a_p12_wiring.diff, committed after P12), so an unwired runner
never makes r3a episodes with an empty privileged log; 'dev' may run unwired. rinfo reports the wiring as priv_wired.
SIGTERM: main() turns it into sys.exit(143), so a forced stop still runs Episode.close (the worker, the kernel, the
session folders) before the runner's SIGKILL step. P24b: a SIGTERM that lands while the Episode is being built
is deferred (build_episode) and acted on once it exists (run_built: exit 143 after Episode.close()), so the window
between the handler and the first close cannot leave a worker behind.
P24b follow-ups (no backend change): wrap_render logs a render retry whose later attempt succeeded (an
infra_faults entry exactly {ref, kind, attempt} with its details item, render_retry) as recovered; infra_faults()
leaves recovered entries out of the health fields, and 'state' carries recovered_faults. service_ident reads the
measure service's process (backend.measures.transport.proc) as (pid, start time); 'rcell', 'submit', 'state',
'rinfo' and 'close' replies list every service identity seen (measure_services), for the runner's registration and
its wait after close.
P25 (16 Nov rulings 1-9; runner/submit.py, runner/reward.py): install_p25 (in attach, before wrap_rebuild) puts
runner/submit.py's fork of backend.rebuild on a real BlenderBackend after its source pin check (REBUILD_SOURCE_SHA256;
main() checks it before the Episode is built, so a changed rebuild refuses the process), and keeps the rebuild pair
(its server and worker) after a same submit instead of closing it; a world without a backend keeps its own rebuild.
Two ops: 'p25start' (once, after the opening and before the model's first turn: the live face evaluated by the
episode's authority, e_start's face; the reply says only whether it was taken; mode 'r3a' refuses it before P24c's
r3a_start_face, and every mode once an agent cell has been served: NIT 1, 17 Nov. The opening's context cells are
the runner's, sent with opening=True, and are refused after p25start or after an agent cell) and 'final' (once, after submit: the recheck, the guard, the pinned eval shot's front at P1 on the
kept pair and, for kind 'full', the target built on the pair's worker with e_start, e_final and S_look; S_look's
'measured' mode is refused as harness unless P13's measure.compare_colour is 'built' in the registry in the form
look_compare reads: look_ready). The trusted start op hands its start document to the Holder (Holder.set_start, P25's
rebase on P24c, 17 Nov): every kept rebuild replays its face (gen['load_face']) and its rows outside the character
namespaces, and 'final' checks the runner's start record against it. The pair's worker is closed by 'final', or by
Episode.close when 'final' never ran. 'rinfo' carries p25 {version, pair, rebuild_source_sha256}. Determinism:
byte-equal only within one host regime (runner/reward.py).
The world: 'real' only for scene_server's own Episode class on a BlenderBackend whose server runs in real mode and
names no sim world; a sim world's record_meta() names its world ('sim2'); anything else is 'test'. The runner refuses
a world other than the one its run requires (M4 exit 10's source).

shape_problems(): the Episode names and signatures these ops rely on. It runs at start (the process refuses to serve on
any problem) and in runner/tests, so a later episode.py change that breaks the wrap fails loudly, not silently.

P24c (the P26a design note's Q2, Q3 and section 4, as ruled; items 1-10 of the P24c brief):
  - references may carry 'shot' (P4's shot_m1_v1 record, which match:<ref> replays; in mode 'r3a' the runner puts
    the record from the run's pinned shot_records there, p24c_f1). The episode's server keeps it and
    publishes only {image_id, view, size, tier, version, path} (proto Server._pub), so the agent never sees it;
  - mode 'r3a' refuses face.start_from (it would bring a document start pool back: Q3) and face.fit_measured, each with a
    fixed text and a normal refusal reply, at the outermost handle boundary, so setup calls, cells and build scripts
    all meet it; each refusal is counted ('state' reply: refused_calls);
  - mode 'r3a' takes --r3a <json> {start {state, sha256, recipe_sha256}, pool_gate {table, table_sha256, report,
    report_sha256}}: the episode's face authority is P26a's R3aFaceAuthority (runner/r3a_faces.py, loaded by path),
    registered with the pooled mean only and built with its gate (r3a_gate.Gate of the pooled mean's sha-pinned table
    and report); its template is mh:<char> (no face state; P24c item 10, and as ruled 17 Nov counted R3a is mh-only:
    any topo template, topo:r3a_pool_mean included, is refused; topo stays for dev and tests);
  - the trusted control op 'r3a_start_face' {ref} (r3a only; the agent's endpoint has no such call): on an empty
    document, before the setup, it checks the pooled mean's gate (Gate.check('pool_mean')), then places the face
    through backend.load_face (17 Nov, P25: the authority's load at the state sha256 and, again, its gate;
    gen['load_face']; update_face, undone if it raises). The episode's backend is mode 'agent', where doc.load_face
    refuses, so the op runs that one call in the generator mode and restores the mode. It is logged in the S73 log at
    turn -1 ({'tx': 'setup', 'name': 'r3a_start_face', 'kwargs': the ref}); the rebuild replays gen['load_face']
    (BlenderBackend.rebuild), so submit's same holds. backend_shape_problems() pins the backend surface this relies on
    (gen, mode, load_face's gate and gen record, update_face, the rebuild's replay of gen['load_face'],
    load_template's library);
  - (agreed with R2g-a) the trusted start is the whole R3a start: after the face, the op applies the start rows
    as one trusted transaction labelled 'start' (Episode.start's body for the given rows: the undo floor, start_rows,
    start_info; shape_problems pins that body), before the model's first turn and never as an agent call. The rows
    (--r3a 'start_rows'): a pooled-mean start's are the draws Episode.start_calls(seed, episode_id, calls, built)
    returns after the calls (the spec's start_seed, task_id and setup rows: the draws the setup leaves; the setup rows
    themselves run after the op, as the setup);
    a person start's are its released state as the runner read them from the block folder
    (r3a_target.character_rows + env_rows + camera_rows), checked against their rows_sha256. The S73 log's turn -1
    holds, in order, the r3a_start_face row, the start rows exactly ({'tx': 'start'}), then the spec's setup rows.
    The op runs under the label-free audit (r3a_reach.label_open: presets_meta, u9_labels, identities/PR states,
    pool_cache, the quarantine, a library state file): any such open refuses the start. Its reply adds source,
    rows_sha256 (R2g-a's canonical setup_sha256 form), n_rows and the start document: 'ref' (the face
    ref as loaded) and 'rows' (the start rows exactly as applied, [{name, args}]); start_document(reply) is P25's
    Holder.set_start(face, rows, rows_sha256): attach hands it to the episode's Holder, then to on_start= when given,
    once, after the start committed;
  - (R2g-a's R3a help overlay) mode 'r3a' serves proto Server's library view 'r3a' (proto/chargen_r3a as
    lib/chargen; attach sets it before the session directories exist; a missing tree stops main before any worker);
    every other mode keeps 'full', byte for byte. rinfo reports the view;
  - (the 17 Nov ruling) mode 'r3a' publishes references verbatim (proto Server 'verbatim': pngstrip.publish_verbatim,
    no re-strip or re-encode, after checking each file against its image_sha256 and strip()'s chunks); every other
    mode re-strips as before. A reference may carry image_sha256 (the target table's sha256 of its file). rinfo
    reports 'reference_publish';
  - (P3's rebase turn) mode 'r3a' builds scene_server/backend.R3A_BUILT (P3: default_built of the mh
    template plus 'env'; read once the scene modules load, refused when missing or without env: R3A_BUILT_TEXT) and
    hands it to Episode(built=...), so its backend builds env; the served backend must hold exactly that set
    (R3A_SERVED_TEXT). Dev passes none (default_built stays unchanged, so pinned start documents don't move). rinfo
    reports the backend's own built set and R3A_BUILT, each sorted; the runner checks them against each other.
"""
import copy
import hashlib
import inspect
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SCENE_SERVER = os.path.join(ROOT, 'scene_server')
CELL_TIMEOUT_S = 120.0                 # api.json harness limits: 120 s wall time per cell
LOG_NAMES = ('prims', 'meas', 'state')
PAGE_BYTES = 768 * 1024                # 'calls' and 'privlog' pages: one reply is one wire frame (at most 1 MiB)
REBUILD_FAULT_TEXT = 'the rebuild could not run'
UNWIRED_TEXT = ("scene_proc: mode 'r3a' refuses to start: no privileged measure log is wired (priv_source: P12's measure "
                "service, p24a_p12_wiring.diff)")
MODES = ('r3a', 'dev')
H3_STANDIN = "stand-in: this backend keeps no h3_log (no P4 G26 log; main has it since 53ed006); no entries"
PRIV_STANDIN = ("stand-in: P12's measure service (its server-only ctx.log channel, S59) has not landed; no entries")

# The Episode surface the runner ops use: (name, kind, required parameters in order). Checked by shape_problems().
RELIES_ON = (
    ('__init__', 'method', ('self', 'template', 'mode', 'budget', 'threads', 'device', 'kernel', 'label', 'nice',
                            'worker_env', 'refs', 'face')),
    ('control', 'method', ('self', 'msg')),
    ('serve', 'method', ('self', 'ctl_dir')),
    ('run_cell', 'method', ('self', 'code')),
    ('end', 'method', ('self', 'ok', 'abnormal')),
    ('begin', 'method', ('self', 'label')),            # P24c: apply_start's transaction
    ('call', 'method', ('self', 'name')),
    ('start', 'method', ('self', 'seed', 'episode_id', 'calls')),
    ('stats', 'method', ('self',)),
    ('close', 'method', ('self',)),
)
INIT_ATTRS = ('server', 'backend', 'worker', 'kernel', 'closed', 'template_info', 'timing', 'tok',
              'start_info', 'start_rows')          # P24c: apply_start sets the last two as Episode.start
OWN_ATTRS = ('runner_priv_wired', 'runner_p25')   # set by attach on the Episode (names episode.py never uses)
# P24c: the BlenderBackend surface r3a_start_face relies on: (name, kind, parameters) and the source each must hold
BACKEND_RELIES_ON = (
    ('__init__', 'method', ('self', 'worker', 'face', 'refs', 'mode', 'template', 'worker_factory', 'built',
                            'patterns_dir', 'gen')),
    ('update_face', 'method', ('self',)),
    ('load_face', 'method', ('self', 'face_id', 'library', 'sha256', 'replay')),      # 17 Nov: the start's load
    ('rebuild', 'method', ('self', 'text')),
    ('load_template', 'method', ('self', 'worker')),
)
BACKEND_INIT_ATTRS = ('gen', 'face', 'server', 'live', 'built', 'mode')     # built: start_calls'; mode: load_face's
BACKEND_SOURCE = (('load_face', "if self.mode not in ('generator', 'rebuild'):"),     # 17 Nov: the op's load
                  ('load_face', "self.gen['load_face'] = dict(lf.ref)"),
                  ('rebuild', "ref = self.gen.get('load_face')"),
                  ('rebuild', "b.load_face(ref['id'], ref['library'], sha256=ref['sha256'], replay=True)"),
                  ('update_face', 'self.face.canonical(doc, self.gen)'),
                  ('load_template', "library = t.pop('library', 'identity_v1')"),
                  ('load_template', 'lf = self.face.load(library, face)'))
# P24c: what mode 'r3a' refuses at the handle boundary, with a normal refusal reply (fixed texts; P13's for
# fit_measured)
R3A_REFUSED = {'face.start_from': 'face.start_from is not available in this run; use the face.adjust_* edits',
               'face.fit_measured': 'face.fit_measured is not available in this run; use the face.adjust_* edits'}
R3A_START_OP = 'r3a_start_face'
R3A_TEMPLATE_TEXT = ("scene_proc: mode 'r3a' runs on mh:<character folder> (no face state) only; any topo template, "
                     "topo:r3a_pool_mean included, is refused (counted R3a is mh-only, 17 Nov)")
# P24c: the start rows' sources (a pooled-mean start: start_calls; a person start: its released state), and
# Episode.start's body, which r3a_start_face's apply_start reproduces for given rows (shape_problems pins it)
START_SOURCES = {'pool_mean': 'start_calls', 'person': 'person'}
START_SEED_END = 2 ** 64
EPISODE_START_SOURCE = ("self.begin('start')", 'r = self.call(n, **kw)', 'self.end(False)', 'out = self.end(True)',
                        'self.server.undo_stack = []',
                        'self.start_rows = [(n, dict(kw)) for n, kw in self.server.doc.program(tuple(START_DRAWS))',
                        'self.start_info = dict(rec, version=self.server.version, n_calls=len(todo))',
                        'todo, rec = start_calls(seed, episode_id, calls, built=self.backend.built)')
LABEL_OPEN_TEXT = ("r3a_start_face opened a label file (R-1: presets_meta, u9_labels, identities/PR states; the "
                   "label-free start, 17 Nov); refused")
_LABEL_GUARD = {'armed': 0, 'hits': 0, 'rule': None}
R3A_CONFIG_TEXT = ("scene_proc: mode 'r3a' needs --r3a {start, pool_gate, people_gate, person} (the faces its "
                   "R3aFaceAuthority registers and their gates)")
R3A_GATE_TEXT = "scene_proc: mode 'r3a': an R3a gate (the pooled mean's or the people's) refused (r3a_gate)"
# P24c (P3's rebase turn): mode 'r3a' builds env: scene_proc hands scene_server/backend.R3A_BUILT (P3's) to
# the Episode's backend, and rinfo reports the backend's own set and R3A_BUILT, sorted.
R3A_BUILT_TEXT = ("scene_proc: scene_server/backend.R3A_BUILT is missing or not a set of distinct part names with "
                  "'env' among them; mode 'r3a' refuses to start (P3's rebase ruling, 17 Nov)")
R3A_SERVED_TEXT = "scene_proc: mode 'r3a': the episode's backend does not build backend.R3A_BUILT; refused"
EPISODE_BUILT_TEXT = ("Episode.__init__ no longer takes built and passes it to its BlenderBackend (built=built; P24c: "
                      "mode 'r3a' hands the backend R3A_BUILT)")
NAME_RE = re.compile(r'[a-z][a-z0-9_]*\Z')     # a part name (R3A_BUILT's)
# P24c (R2g-a's R3a help overlay, approved 17 Nov): mode 'r3a' serves the library view 'r3a' (proto Server's
# LIBRARY_VIEWS: proto/chargen_r3a, copied as lib/chargen), set in attach before the session directories exist; every
# other mode keeps 'full' (proto/chargen, byte for byte as before). rinfo reports the server's view.
R3A_LIBRARY_VIEW = 'r3a'
R3A_LIBRARY_TEXT = ("scene_proc: mode 'r3a' serves the library view 'r3a' (proto/chargen_r3a: R2g-a's R3a help "
                    "overlay), and its tree is missing")


class R3aStartRefused(RuntimeError):
    """r3a_start_face refused: not r3a; not a face ref, not an R3a library, a face the episode's R3aFaceAuthority
    has not registered or another sha256 than the registered one; not an empty document, already run, or after the
    setup or the agent's first call."""


def _import_scene():
    if SCENE_SERVER not in sys.path:
        sys.path.insert(0, SCENE_SERVER)
    import episode as EP               # sets the BLAS variables before numpy loads (S55)
    if os.path.realpath(EP.__file__) != os.path.realpath(os.path.join(SCENE_SERVER, 'episode.py')):
        raise RuntimeError(f'"episode" resolved to {EP.__file__}, not scene_server/episode.py')
    import backend as B
    import kernel as K
    import server as S
    return EP, B, K, S


def _load_own(name, fname):
    """A runner module loaded by path (this script runs under python -I: runner/ is not a package here)."""
    import importlib.util
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, fname))
        m = importlib.util.module_from_spec(spec)
        sys.modules[name] = m
        try:
            spec.loader.exec_module(m)
        except BaseException:
            sys.modules.pop(name, None)
            raise
    return sys.modules[name]


def p25_modules():
    """(runner/submit.py, runner/reward.py), loaded by path once."""
    return _load_own('runner_submit', 'submit.py'), _load_own('runner_reward', 'reward.py')


def proc_start_time(pid):
    try:
        with open(f'/proc/{int(pid)}/stat', 'rb') as f:
            s = f.read().decode('ascii', 'replace')
    except (OSError, TypeError, ValueError):
        return None
    rest = s[s.rfind(')') + 2:].split()
    try:
        return int(rest[19])
    except (IndexError, ValueError):
        return None


def shape_problems(EP):
    """The names, kinds and parameter lists of scene_server Episode that the runner ops rely on; [] when they hold.
    The instance attributes are read from __init__'s source (self.<name> = ...): an instance needs Blender."""
    import ast
    import textwrap
    out = []
    cls = getattr(EP, 'Episode', None)
    if cls is None:
        return ['scene_server/episode.py has no Episode']
    for name, kind, params in RELIES_ON:
        fn = getattr(cls, name, None)
        if not callable(fn):
            out.append(f'Episode.{name} is missing')
            continue
        got = tuple(inspect.signature(fn).parameters)
        if got[:len(params)] != params:
            out.append(f'Episode.{name}{got} no longer starts with {params}')
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(cls.__init__)))
    except (OSError, TypeError, SyntaxError) as e:
        return out + [f'Episode.__init__ source: {e}']
    have = {t.attr for n in ast.walk(tree) if isinstance(n, (ast.Assign, ast.AnnAssign))
            for tg in (n.targets if isinstance(n, ast.Assign) else [n.target])
            for t in (tg.elts if isinstance(tg, ast.Tuple) else [tg])
            if isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == 'self'}
    out += [f'Episode.__init__ no longer sets self.{a}' for a in INIT_ATTRS if a not in have]
    if 'built' not in inspect.signature(cls.__init__).parameters or 'built=built' not in ast.unparse(tree):
        out.append(EPISODE_BUILT_TEXT)       # P24c (P3's rebase turn): mode 'r3a' hands the backend its built set
    try:                                     # P24c: apply_start reproduces Episode.start for given rows
        start_src = inspect.getsource(cls.start)
    except (OSError, TypeError, AttributeError) as e:
        start_src = f'<{e}>'
    out += [f'Episode.start no longer holds {line!r} (apply_start reproduces it)' for line in EPISODE_START_SOURCE
            if line not in start_src]
    for fname, needle in (('run_cell', 'self.kernel.run('), ('serve', 'self.control(')):
        try:
            src = inspect.getsource(getattr(cls, fname))
        except (AttributeError, OSError, TypeError):
            src = ''
        if needle not in src:
            out.append(f'Episode.{fname} no longer calls {needle[:-1]}')
    return out


def backend_shape_problems(B):
    """P24c: the BlenderBackend names, parameter lists, instance attributes and source lines r3a_start_face relies on
    (BACKEND_RELIES_ON, BACKEND_INIT_ATTRS, BACKEND_SOURCE); [] when they hold. Like shape_problems, it runs at start
    and in runner/tests, so a backend change that would make the trusted start silently wrong fails loudly."""
    import ast
    import textwrap
    out = []
    cls = getattr(B, 'BlenderBackend', None)
    if cls is None:
        return ['scene_server/backend.py has no BlenderBackend']
    for name, kind, params in BACKEND_RELIES_ON:
        fn = getattr(cls, name, None)
        if not callable(fn):
            out.append(f'BlenderBackend.{name} is missing')
            continue
        got = tuple(inspect.signature(fn).parameters)
        if got[:len(params)] != params:
            out.append(f'BlenderBackend.{name}{got} no longer starts with {params}')
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(cls.__init__)))
    except (OSError, TypeError, SyntaxError) as e:
        return out + [f'BlenderBackend.__init__ source: {e}']
    have = {t.attr for n in ast.walk(tree) if isinstance(n, (ast.Assign, ast.AnnAssign))
            for tg in (n.targets if isinstance(n, ast.Assign) else [n.target])
            for t in (tg.elts if isinstance(tg, ast.Tuple) else [tg])
            if isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == 'self'}
    out += [f'BlenderBackend.__init__ no longer sets self.{a}' for a in BACKEND_INIT_ATTRS if a not in have]
    for fname, needle in BACKEND_SOURCE:
        try:
            src = inspect.getsource(getattr(cls, fname))
        except (AttributeError, OSError, TypeError):
            src = ''
        if needle not in src:
            out.append(f'BlenderBackend.{fname} no longer holds {needle!r}')
    return out


def world_of(ep, EP, B):
    srv = ep.server
    meta = srv.record_meta() if callable(getattr(srv, 'record_meta', None)) else None
    if type(ep) is EP.Episode and isinstance(ep.backend, B.BlenderBackend) and bool(getattr(srv, 'real', False)) \
            and meta is None:
        return 'real'
    if isinstance(meta, dict) and meta.get('world') == 'sim2':
        return 'sim2'
    return 'test'


def _json(x):
    return json.loads(json.dumps(x, default=str))


def _strict(x):
    """x as plain JSON values; anything JSON cannot carry raises (the call log is never stringified)."""
    return json.loads(json.dumps(x, allow_nan=False))


def page(items, offset, budget=None):
    """items[offset:] cut to one reply: (the entries as plain JSON, the next offset or None). Entries are never split
    and a page always takes its first entry (an entry over the frame fails its reply: an infra error at the runner)."""
    budget = PAGE_BYTES if budget is None else budget
    if not isinstance(offset, int) or isinstance(offset, bool) or not 0 <= offset <= len(items):
        raise ValueError(f'offset {offset!r} is outside 0..{len(items)}')
    out, size, i = [], 0, offset
    while i < len(items):
        txt = json.dumps(items[i], allow_nan=False)
        if out and size + len(txt) + 2 > budget:
            break
        out.append(json.loads(txt))
        size += len(txt) + 2
        i += 1
    return out, (i if i < len(items) else None)


def worker_ok(ep):
    """The episode's scene worker is up: not closed and its process not exited (the review's rule)."""
    w = getattr(ep, 'worker', None)
    if w is None or getattr(w, 'closed', False):
        return False
    proc = getattr(w, 'proc', None)
    return proc is None or proc.poll() is None


def infra_faults(ep, recovered=()):
    """The backend's recorded infrastructure faults ({'ref', 'kind', 'attempt'}; P12 adds kind 'measure_service'),
    less the render retries that recovered (P24b, ruled 16 Nov Q5: a retry followed by a render that returned is
    counted apart, never an infra fault; recovered holds their entries)."""
    f = getattr(getattr(ep, 'backend', None), 'infra_faults', None)
    refs = {e.get('ref') for e in recovered if isinstance(e, dict)}
    return _json([e for e in f if not (isinstance(e, dict) and e.get('ref') in refs)]) if f else []


def render_retry(b, e, retries):
    """True when e is an entry backend.render's retry loop appended (backend.py: {'ref', 'kind', 'attempt'}, its details
    item where='render' with the same infra kind and attempt) for an attempt that was tried again (attempt < retries).
    Anything else (another op's fault, a details item dropped by the cap, a malformed entry) is not a render retry:
    it stays an infrastructure fault (fail closed)."""
    if not (isinstance(e, dict) and set(e) == {'ref', 'kind', 'attempt'} and type(e['attempt']) is int
            and isinstance(retries, int) and 0 <= e['attempt'] < retries):
        return False
    items = getattr(getattr(b, 'details', None), 'items', None)
    item = next((x for x in items or [] if isinstance(x, dict) and x.get('ref') == e['ref']), None)
    return (item is not None and item.get('where') == 'render' and item.get('infra') == e['kind']
            and item.get('attempt') == e['attempt'])


def wrap_render(ep, recovered, retries):
    """backend.render as an instance attribute (P24b; the P24a final check's note, ruled 16 Nov Q5: runner side, no
    backend patch; backend.py:1455 stays). The entries render's retry loop appends during a call that then RETURNS
    are render retries that recovered: they go into recovered and leave infra_faults(). A render that raises keeps
    every entry it appended (infra, as before)."""
    b = getattr(ep, 'backend', None)
    inner = getattr(b, 'render', None)
    if not callable(inner):
        return False

    def render(*args, **kw):
        f = getattr(b, 'infra_faults', None)
        n0 = len(f) if isinstance(f, list) else None
        out = inner(*args, **kw)
        f = getattr(b, 'infra_faults', None)
        if n0 is not None and isinstance(f, list):
            recovered.extend(copy.deepcopy(e) for e in f[n0:] if render_retry(b, e, retries))
        return out
    b.render = render
    return True


def service_ident(ep):
    """(pid, /proc start time) of the episode's measure service process (P12's ProcessTransport, started at the first
    measure that needs it, in its own session), or None while none runs. P24a's final check follow-up: the
    runner registers it and waits for it to go after close, as for the worker; it never signals it."""
    t = getattr(getattr(getattr(ep, 'backend', None), 'measures', None), 'transport', None)
    pid = getattr(getattr(t, 'proc', None), 'pid', None)
    if not isinstance(pid, int) or isinstance(pid, bool):
        return None
    st = proc_start_time(pid)
    return None if st is None else (pid, st)


def _fixed(e):
    """e's class with the fixed text (a class that cannot take one message gets a same-named RuntimeError)."""
    try:
        new = type(e)(REBUILD_FAULT_TEXT)
        if str(new) == REBUILD_FAULT_TEXT:
            return new
    except Exception:                              # noqa: BLE001 - a class with another constructor
        pass
    return type(type(e).__name__, (RuntimeError,), {})(REBUILD_FAULT_TEXT)


def wrap_rebuild(ep, faults):
    """backend.rebuild as an instance attribute (re-ruled 16 Nov 14:0x): every Exception from the rebuild,
    WorkerRefused included, is infrastructure: its type goes into faults and the same class is raised again with
    REBUILD_FAULT_TEXT (no worker text reaches the note). The model's own outcomes are return values (rb['error'], or
    a differing program, scene or digest), which pass unchanged."""
    b = getattr(ep, 'backend', None)
    inner = getattr(b, 'rebuild', None)
    if not callable(inner):
        return False

    def rebuild(text):
        try:
            return inner(text)
        except Exception as e:
            faults.append(type(e).__name__)
            raise _fixed(e) from None
    b.rebuild = rebuild
    return True


def rows_sha256(rows):
    """[{name, args}] in R2g-a's canonical form (r3a_target.setup_sha256): sorted keys, compact separators, UTF-8."""
    return hashlib.sha256(json.dumps(rows, sort_keys=True, separators=(',', ':'), ensure_ascii=False,
                                     allow_nan=False).encode('utf-8')).hexdigest()


def label_open_rule():
    """runner/r3a_reach.label_open by path (the reachability count's R-1 rule: one list of label paths), cached."""
    if _LABEL_GUARD['rule'] is None:
        import importlib.util
        spec = importlib.util.spec_from_file_location('r3a_reach_rule', os.path.join(HERE, 'r3a_reach.py'))
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        _LABEL_GUARD['rule'] = m.label_open

        def hook(event, args):             # one hook per process (hooks cannot be removed); counts while armed only
            if not (_LABEL_GUARD['armed'] and event == 'open' and args):
                return
            p = os.fspath(args[0]) if isinstance(args[0], os.PathLike) else args[0]
            if isinstance(p, (str, bytes)) and _LABEL_GUARD['rule'](os.path.abspath(os.fsdecode(p))):
                _LABEL_GUARD['hits'] += 1          # a path object or a relative path counts as its absolute path
        sys.addaudithook(hook)
    return _LABEL_GUARD['rule']


def apply_start(ep, rows, info, draws):
    """Episode.start's body (scene_server/episode.py; EPISODE_START_SOURCE pins it) for the given rows: one silent
    transaction labelled 'start', then the undo floor, start_rows (what a build script keeps) and start_info. A refused
    row undoes the transaction and raises R3aStartRefused. draws: scene_server/episode.START_DRAWS."""
    srv = ep.server
    if getattr(ep, 'start_info', None) is not None or srv.tx is not None or srv.version != 0:
        raise R3aStartRefused(f'{R3A_START_OP}: the start rows go first, on an empty document')
    ep.begin('start')
    for n, kw in rows:
        r = ep.call(n, **kw)
        if isinstance(r, dict) and 'error' in r:
            ep.end(False)
            raise R3aStartRefused(f'{R3A_START_OP}: a start row was refused: {n}: {str(r["error"])[:200]}')
    out = ep.end(True)
    if not (isinstance(out, dict) and out.get('ok') is True):
        raise R3aStartRefused(f'{R3A_START_OP}: the start rows did not commit: {str((out or {}).get("status"))[:200]}')
    srv.undo_stack = []                                # the undo floor
    ep.start_rows = [(n, dict(kw)) for n, kw in srv.doc.program(tuple(draws)) if n in draws[n.split('.', 1)[0]]]
    ep.start_info = dict(info, version=srv.version, n_calls=len(rows))


def r3a_start_face(ep, ref, r3a, accepted, served, EP):
    """P24c: the trusted start (control endpoint only, never an agent call; mode 'r3a'): the episode's start face,
    the pooled mean (T-START) or the task's own person face (P26a's small_start). ref is a face ref {library
    identity_v21, id, sha256} the episode's R3aFaceAuthority has registered (r3a['registry']: its {id: {path, sha256,
    recipe_sha256[, block]}}), at the registered sha256; anything else is refused (R3aStartRefused), as is a document
    that is not empty (a transaction, version > 0, a face start or edit, a load, an accepted call) or any call or cell
    already served (served['n']: before the setup and before the agent). Then the face's gate (Gate.check('pool_mean')
    or Gate.check('person'), raising GateRefused), the load through the authority (the state's sha256 and its gate
    again), gen['load_face'] and update_face (undone if it raises). Then the start rows (r3a['start_rows'],
    whose source must be the face's: start_calls for the pooled mean, person for a person) as one trusted transaction
    (apply_start), the whole op under the label-free audit. Logged at turn -1: this op's row, then the rows exactly.
    EP: scene_server/episode (start_calls, START_DRAWS). Returns {face, library, sha256, kind, key, source, rows_sha256,
    n_rows, ref, rows}: ref the face ref as loaded (gen['load_face']), rows the start rows exactly as applied ([{name,
    args}]), rows_sha256 theirs: the start document (start_document; P25's Holder.set_start)."""
    registry, gates, F, conf = r3a['registry'], r3a['gates'], r3a['faces'], r3a['start_rows']
    b, srv = ep.backend, ep.server
    if not (isinstance(ref, dict) and set(ref) == {'library', 'id', 'sha256'}):
        raise R3aStartRefused(f'{R3A_START_OP}: the ref is a face ref {{library, id, sha256}}')
    if ref['library'] != F.LIBRARY_NAME:
        raise R3aStartRefused(f'{R3A_START_OP}: the ref\'s library is not {F.LIBRARY_NAME} (an R3a face)')
    ent = registry.get(ref['id']) if isinstance(ref['id'], str) else None
    if not isinstance(ent, dict):
        raise R3aStartRefused(f'{R3A_START_OP}: the ref names a face the episode\'s R3aFaceAuthority has not '
                              f'registered')
    if ref['sha256'] != ent['sha256']:
        raise R3aStartRefused(f'{R3A_START_OP}: the ref\'s sha256 is not the registered face\'s')
    doc = srv.doc
    if served['n'] or srv.tx is not None or srv.version != 0 or doc.face_start is not None or doc.n_face_edits() \
            or accepted or (getattr(b, 'gen', None) or {}).get('load_face') is not None:
        raise R3aStartRefused(f'{R3A_START_OP} runs once, on an empty document, before the setup and the agent')
    kind = 'pool_mean' if ref['id'] == F.POOL_MEAN_FACE else 'person'
    if not isinstance(conf, dict) or conf.get('source') != START_SOURCES[kind]:
        raise R3aStartRefused(f'{R3A_START_OP}: a {kind} start applies {START_SOURCES[kind]} rows, not '
                              f'{str((conf or {}).get("source"))[:20]!r}')
    rule = label_open_rule()
    hits0 = _LABEL_GUARD['hits']
    _LABEL_GUARD['armed'] += 1
    try:
        out = _start(ep, ref, ent, kind, gates, conf, served, EP)
    finally:
        _LABEL_GUARD['armed'] -= 1
    if rule is None or _LABEL_GUARD['hits'] != hits0:
        raise R3aStartRefused(LABEL_OPEN_TEXT)
    accepted.append({'tx': 'setup', 'name': R3A_START_OP, 'kwargs': dict(out['ref'])})
    accepted.extend({'tx': 'start', 'name': r['name'], 'kwargs': copy.deepcopy(r['args'])} for r in out['rows'])
    return out


def start_document(reply):
    """The trusted start's document from r3a_start_face's reply, as P25's Holder.set_start(face, rows, rows_sha256)
    takes it: (the face ref as loaded, the start rows exactly as applied [{name, args}], their rows_sha256)."""
    return copy.deepcopy(reply['ref']), copy.deepcopy(reply['rows']), reply['rows_sha256']


def _start(ep, ref, ent, kind, gates, conf, served, EP):
    """r3a_start_face's body under the audit: the gate, the face (through backend.load_face), then the rows. Returns
    the reply, with the start document ('ref', 'rows', 'rows_sha256')."""
    b = ep.backend
    subject = {'face_sha256': ent['sha256'], 'recipe_sha256': ent['recipe_sha256'], 'image_sha256': []}
    if kind == 'person':
        subject.update(person_id=ref['id'], block=ent['block'])
    gate = gates.get(kind)
    if gate is None:
        raise R3aStartRefused(f'{R3A_START_OP}: no {kind} gate for this episode')
    gate.check(kind, subject)
    want = dict(ref)
    mode = b.mode                   # 17 Nov: through backend.load_face, so gen['load_face'] records the face as
    b.mode = 'generator'            # the rebuild replays it; doc.load_face refuses the agent's backend, and this
    try:                            # trusted op is the harness's: the generator mode for this one call only
        b.load_face(ref['id'], ref['library'], sha256=ref['sha256'])
    finally:
        b.mode = mode
    loaded = b.gen.get('load_face')
    if loaded != want:
        b.gen.pop('load_face', None)
        raise R3aStartRefused(f'{R3A_START_OP}: the authority loaded another face than the ref')
    if conf['source'] == 'start_calls':                # the pooled mean: the registered start draws for the task
        calls = [(c['name'], dict(c['args'])) for c in conf['calls']]
        todo, info = EP.start_calls(conf['seed'], conf['episode_id'], calls, built=b.built)
        todo = [(str(n), dict(kw)) for n, kw in todo]
        why = EP.SKIN.start_look_problem(todo) if 'skin' in set(b.built) else None    # R3b, 22 Nov: the start head is
        if why:                                        # shown only in a start look the adult check read and passed
            raise R3aStartRefused(f'{R3A_START_OP}: {why}')
        if todo[:len(calls)] != calls:                 # start_calls' contract: the task's calls first, then the draws
            raise R3aStartRefused(f"{R3A_START_OP}: start_calls did not return the task's calls first")
        rows = todo[len(calls):]                       # the draws the calls leave (the setup rows run after, as setup)
        info = dict(info, source='start_calls')
    else:                                              # a person: its released state, as the runner read it
        rows = [(r['name'], dict(r['args'])) for r in conf['rows']]
        info = {'source': 'person'}
    h = rows_sha256([{'name': n, 'args': kw} for n, kw in rows])
    if conf['source'] == 'person' and h != conf['rows_sha256']:     # before any row is applied
        raise R3aStartRefused(f'{R3A_START_OP}: the person rows are not their rows_sha256')
    served['trusted'] = True                           # the start rows are the harness's: not served, logged below
    try:
        apply_start(ep, rows, info, EP.START_DRAWS)
    finally:
        served['trusted'] = False
    return {'face': loaded['id'], 'library': loaded['library'], 'sha256': loaded['sha256'], 'kind': kind,
            'key': getattr(b.live, 'key', None), 'source': conf['source'], 'rows_sha256': h, 'n_rows': len(rows),
            'ref': dict(loaded), 'rows': [{'name': n, 'args': copy.deepcopy(kw)} for n, kw in rows]}


def install_p25(ep, B, S, make=None):
    """P25: the kept rebuild pair and the final step's state on the Episode (before wrap_rebuild). On a real
    BlenderBackend the fork of backend.rebuild is installed after its source pin check (runner/submit.py
    REBUILD_SOURCE_SHA256: a changed rebuild refuses the process); make= installs a test's pair maker instead. A
    world without either keeps its own rebuild (or none) and has no pair. Returns the Holder; holder.need_pair is
    True when a pair was installed (the 'final' op then treats a missing pair after a same submit as infra)."""
    SUB, _ = p25_modules()
    holder = SUB.Holder()
    b = getattr(ep, 'backend', None)
    holder.need_pair = False
    if make is None and isinstance(b, B.BlenderBackend):
        why = SUB.rebuild_source_problem(os.path.join(SCENE_SERVER, 'backend.py'))
        if why:
            raise RuntimeError(f'scene_proc: {why}')
        make = SUB.fork_rebuild
    if make is not None:
        if not SUB.keep_rebuild(ep, holder, B, S, make):
            raise RuntimeError('scene_proc: the backend has no rebuild to keep a pair from')
        holder.need_pair = True
    inner = ep.close

    def close():                                       # the pair's worker goes with the episode if 'final' never ran
        try:
            holder.close()
        finally:
            inner()
    ep.close = close
    ep.runner_p25 = holder
    return holder


def look_ready(name):
    """True when the measure registry serves `name` (status 'built') in the form runner/submit.py's look_compare
    reads: layout SUB.LOOK_LAYOUT, a 'region' argument, SUB.LOOK_KEY among its keys and not deferred. S_look's
    'measured' mode needs it (P13 built compare_colour on d48b2de); otherwise 'measured' is refused (look_not_built)."""
    from measure import registry
    SUB = p25_modules()[0]
    sp = registry.spec(name)
    return sp is not None and sp['status'] == 'built' and sp.get('layout') == SUB.LOOK_LAYOUT and \
        'region' in (sp.get('args') or ()) and SUB.LOOK_KEY in (sp.get('keys') or ()) and \
        SUB.LOOK_KEY not in (sp.get('deferred') or ())


def attach(ep, EP, B, K, S, kernel_timeout=CELL_TIMEOUT_S, priv_source=None, mode='dev', r3a=None, on_start=None,
           p25_make=None):
    """The runner ops on an Episode (or a test stand-in with the same surface). Returns the accepted-call log.
    priv_source() -> the server-only privileged measure log's entries (P12's ctx.log channel; ruled 16 Nov 09:3x): kept
    apart from the S73 log, whose measure values are the agent-visible reply values only. None: the stand-in ([]).
    mode 'r3a': R3A_REFUSED's calls are refused and counted; r3a {'registry', 'gates', 'faces'} (the faces the
    episode's R3aFaceAuthority registers, its r3a_gate.Gates by kind, runner/r3a_faces) serves the trusted op
    r3a_start_face, until the first call or cell is served. After the start committed, its document (start_document)
    goes once to P25's Holder.set_start (the holder install_p25 puts on the Episode: every kept rebuild replays it),
    then to on_start(face, rows, rows_sha256) when given; if either raises, the op fails and the runner
    refuses the episode. p25_make: a test's rebuild-pair maker (install_p25); production passes None."""
    if getattr(ep, 'kernel', None) is not None:
        raise RuntimeError('the episode already has a kernel: scene_proc makes it, at the registered cell timeout')
    if mode not in MODES:
        raise ValueError(f'attach: mode is one of {MODES}, not {mode!r}')
    ep.runner_priv_wired = priv_source is not None
    srv = ep.server
    if mode == 'r3a':                                  # P24c: R2g-a's R3a tree as lib/chargen (before any dirs())
        srv.set_library_view(R3A_LIBRARY_VIEW)
        srv.set_reference_publish('verbatim')          # P24c: the laptop's stripped bytes, checked, as is
    accepted = []
    refused = {}                                       # P24c: {call name: n} refused in mode 'r3a'
    served = {'n': 0}                                  # P24c: calls and cells served (the trusted start runs before)
    agent_cells = {'n': 0}                             # P25 NIT 1: cells served that are not the opening's
    inner = srv.handle
    names = [getattr(S.LANG, n) for n in LOG_NAMES]

    def handle(name, kw, client=None, basis=None):
        if mode == 'r3a' and isinstance(name, str) and name in R3A_REFUSED:     # P24c: a normal refusal, counted
            served['n'] += 1
            refused[name] = refused.get(name, 0) + 1
            return {'error': R3A_REFUSED[name]}
        if served.get('trusted'):                      # 17 Nov: the trusted start's rows (r3a_start_face logs them)
            return inner(name, kw, client=client, basis=basis)
        served['n'] += 1
        label = srv.tx['label'] if srv.tx else None
        kwc = copy.deepcopy(kw) if isinstance(kw, dict) else {}
        r = inner(name, kw, client=client, basis=basis)
        if isinstance(r, dict) and 'error' not in r and isinstance(name, str) and (
                any(name in n for n in names) or name == 'render'):
            e = {'tx': label, 'name': name, 'kwargs': kwc}
            if name in S.LANG.meas:                    # S59's undo evidence reads the measure values (exit 3):
                ok = r.get('ok')                       # the value in the reply handed back to the agent's client,
                e['value'] = copy.deepcopy(ok.get('value')) if isinstance(ok, dict) else None   # nothing else
            accepted.append(e)
        return r
    srv.handle = handle
    holder = install_p25(ep, B, S, p25_make)          # P25: before wrap_rebuild, so every raise is still infra
    SUB, RW = p25_modules()
    rebuild_faults = []
    wrap_rebuild(ep, rebuild_faults)
    recovered = []                                     # render retries that recovered: counted, never infra
    wrap_render(ep, recovered, getattr(B, 'RENDER_RETRIES', None))
    services = []                                      # every measure service identity seen, in order

    def seen_services():
        i = service_ident(ep)
        if i is not None and list(i) not in services:
            services.append(list(i))
        return copy.deepcopy(services)

    def faults():
        return infra_faults(ep, recovered)
    ep.kernel = K.Kernel(srv, timeout=kernel_timeout)
    base = ep.control

    def control(msg):
        op = msg.get('op')
        if op == 'rcell':
            if msg.get('opening') is True:             # P25 NIT 1: the opening's context cells (the runner's, before
                if holder.started or agent_cells['n']:     # the model's first turn): never after p25start or an
                    raise RuntimeError('rcell: an opening cell after p25start or after an agent cell')   # agent cell
            else:
                agent_cells['n'] += 1
            served['n'] += 1
            k = ep.kernel
            want = f'cell {k.n + 1}'
            r = ep.run_cell(msg.get('code'))
            got = f'cell {k.n}'
            if got != want:
                raise RuntimeError(f'the kernel labelled the cell {got!r}, not {want!r}')
            return dict(r, label=got, worker_ok=worker_ok(ep), infra_faults=faults(), measure_services=seen_services())
        if op == 'close':                              # P12 v3: faults the backend records AT close (the measure
            svc = seen_services()                      # service's face-ID guard, from BlenderBackend.close) come
            r = base(msg)                              # after stats(): the reply reads them after ep.close(); the
            return dict(r, infra_faults=faults(), measure_services=svc)    # service is read before close drops it
        if op == 'submit':
            r = base(msg)
            return dict(r, rebuild_faults=list(rebuild_faults), worker_ok=worker_ok(ep), infra_faults=faults(),
                        measure_services=seen_services())
        if op == 'p25start':                           # P25: the start face, after the opening, before turn 0
            if mode == 'r3a' and holder.start_doc is None:     # SHOULD 5: after P24c's trusted start, never before
                raise RuntimeError(f'p25start: mode \'r3a\' takes the start face after {R3A_START_OP} only')
            if agent_cells['n']:                       # NIT 1: e_start's face is the one before the model's
                raise RuntimeError('p25start: refused after an agent cell has been served (e_start is the face '
                                   'before the model\'s first turn)')     # first turn: no agent cell (and so no
            return holder.snapshot_start(ep)           # agent call: those run in cells) may come before it
        if op == 'final':                              # P25: once, after submit (runner/submit.py run_final)
            if msg.get('look_mode') == 'measured' and not look_ready(SUB.LOOK_MEASURE):
                holder.final = r = {'version': SUB.VERSION, 'status': 'harness', 'fault': 'look_not_built'}
                holder.close()
            else:
                r = SUB.run_final(ep, holder, msg, B, S, RW, proc_start_time, holder.need_pair)
            return dict(_strict(r), worker_ok=worker_ok(ep), infra_faults=faults(), measure_services=seen_services())
        if op == 'calls':                              # paged: 'accepted' (S73) or 'log' (the server's render entries)
            part = msg.get('part')
            if part == 'accepted':
                items = accepted
            elif part == 'log':
                items = [e for e in srv.log if e.get('name') == 'render']
            else:
                raise ValueError(f"calls: part is 'accepted' or 'log', not {part!r}")
            got, nxt = page(items, msg.get('offset', 0))
            return {'part': part, 'items': got, 'total': len(items), 'next': nxt}
        if op == 'privlog':                            # server-only: never merged into 'calls'; paged
            entries = [] if priv_source is None else priv_source()
            if not isinstance(entries, list):
                raise TypeError('the privileged measure log is a list')
            got, nxt = page(entries, msg.get('offset', 0))
            return {'privileged': True, 'standin': PRIV_STANDIN if priv_source is None else None,
                    'entries': got, 'total': len(entries), 'next': nxt}
        if op == 'h3log':                              # privileged (P4 G26): the runner's view only
            h3 = getattr(getattr(ep, 'backend', None), 'h3_log', None)
            if h3 is not None and not isinstance(h3, list):
                raise TypeError('the backend\'s h3_log is a list')
            entries = _json(list(h3)) if h3 else []
            got, nxt = page(entries, msg.get('offset', 0))
            return {'privileged': True, 'standin': H3_STANDIN if h3 is None else None,
                    'entries': got, 'total': len(entries), 'next': nxt}
        if op == 'state':
            return {'n_render': srv.n_render, 'used': srv.used, 'closed': bool(srv.closed), 'version': srv.version,
                    'worker_ok': worker_ok(ep), 'infra_faults': faults(),
                    'internal_errors': _json(list(getattr(srv, 'internal_errors', None) or [])),
                    'rebuild_faults': list(rebuild_faults), 'recovered_faults': _json(recovered),
                    'measure_services': seen_services(), 'refused_calls': dict(refused)}
        if op == R3A_START_OP:                         # P24c: the trusted start (r3a only; never the agent's)
            if mode != 'r3a' or r3a is None:
                raise R3aStartRefused(f'{R3A_START_OP} runs in mode \'r3a\' with its start configured only')
            out = r3a_start_face(ep, msg.get('ref'), r3a, accepted, served, EP)
            holder.set_start(*start_document(out))     # P25: once, after commit; the kept rebuild replays it
            if on_start is not None:                   # a caller's hook (tests), after the holder's
                on_start(*start_document(out))
            return out
        if op == 'rinfo':
            w = getattr(ep, 'worker', None)
            wpid = getattr(w, 'pid', None)
            root = srv.dirs()['root']                  # made on first need; publishes every reference's file
            refs = srv.connect_info()['refs']          # published: stripped, re-encoded, random names (S32)
            return {'world': world_of(ep, EP, B), 'pid': os.getpid(), 'start_time': proc_start_time(os.getpid()),
                    'worker_pid': wpid, 'worker_start_time': proc_start_time(wpid) if wpid else None,
                    'session_root': root, 'refs': refs, 'kernel_timeout': ep.kernel.timeout,
                    'template': _json(getattr(ep, 'template_info', None)), 'timing': _json(getattr(ep, 'timing', {})),
                    'budget': srv._s_budget(), 'episode_class': f'{type(ep).__module__}.{type(ep).__name__}',
                    'infra_faults': faults(), 'priv_wired': bool(getattr(ep, 'runner_priv_wired', False)),
                    'measure_services': seen_services(),
                    'built': sorted(map(str, ep.backend.built)),   # P24c: the parts the backend builds (P3)
                    'r3a_built': sorted(map(str, getattr(B, 'R3A_BUILT', ()))),   # P24c: backend.R3A_BUILT
                    'library_view': srv.library_view,               # P24c: R2g-a's R3a help overlay or 'full'
                    'reference_publish': srv.reference_publish,     # P24c: 'verbatim' in r3a, 'strip' otherwise
                    'p25': {'version': SUB.VERSION, 'pair': bool(holder.need_pair),
                            'rebuild_source_sha256': SUB.REBUILD_SOURCE_SHA256}}
        return base(msg)
    ep.control = control
    return accepted


def refuse_unwired(mode, ep):
    """Mode 'r3a' with no privileged measure log wired: refuse to start (SystemExit with UNWIRED_TEXT, before serving)."""
    if mode not in MODES:
        raise SystemExit(f'scene_proc: mode is one of {MODES}, not {mode!r}')
    if mode == 'r3a' and not getattr(ep, 'runner_priv_wired', False):
        raise SystemExit(UNWIRED_TEXT)


_TERM = {'defer': False, 'pending': False}


def _on_sigterm(*_):
    if _TERM['defer']:                     # from Episode(...) until run_built's try: nothing could close what the
        _TERM['pending'] = True            # constructor started (the worker); run_built acts on it inside its try
        return
    sys.exit(143)


def install_sigterm():
    """SIGTERM -> sys.exit(143) (review 4b): the runner's forced stop (SIGTERM to this process's group) still runs
    main()'s finally, so Episode.close stops the worker and the kernel and removes the session folders. P24a's final
    check follow-up: from the Episode's construction (build_episode) until run_built's try the signal is
    held; inside the try, run_built releases it, the episode is closed and the process exits 143 (P24b fix round S1:
    the hold no longer ends in build_episode, so no SIGTERM can land between the release and the try)."""
    import signal
    _TERM['defer'] = _TERM['pending'] = False
    signal.signal(signal.SIGTERM, _on_sigterm)


def build_episode(make):
    """make() -> the Episode, with SIGTERM held while it runs (install_sigterm). Returns (episode, pending): pending is
    True when a SIGTERM arrived meanwhile. The hold stays on after make() returns (fix round S1): run_built releases
    it inside its try, so a SIGTERM in between is held too and the episode is still closed. When make() raises there
    is no episode to close: the hold ends and the error propagates."""
    _TERM['defer'], _TERM['pending'] = True, False
    try:
        ep = make()
    except BaseException:
        _TERM['defer'] = False
        raise
    return ep, _TERM['pending']


REF_KEYS = ('image_id', 'view', 'size', 'file')
REF_PRIVATE = ('shot',)                # P24c: the worker's shot record (match:<ref>, S57); never published
REF_OPTIONAL = ('image_sha256',        # P24c: the target table's sha256 of the file (verbatim publish, r3a)
                'light_noted')         # Round A: False on a photo whose task notes give no light


def read_refs(path):
    """The target's reference images ({image_id, view, size [w, h], file} and, P24c, an optional shot: P4's shot record,
    an object; and an optional image_sha256, the target table's sha256 of the file), checked; [] without a file."""
    if not path:
        return []
    with open(path, encoding='utf-8') as f:
        refs = json.load(f)
    out = []
    for r in refs:
        allowed = set(REF_KEYS + REF_PRIVATE + REF_OPTIONAL)
        if not isinstance(r, dict) or not set(REF_KEYS) <= set(r) or set(r) - allowed:
            raise ValueError('a reference is {image_id, view, size, file} and an optional shot and image_sha256 (keys '
                             f'{sorted(str(k)[:20] for k in r)[:8] if isinstance(r, dict) else type(r).__name__})')
        if 'image_sha256' in r and not (isinstance(r['image_sha256'], str) and re.fullmatch(r'[0-9a-f]{64}',
                                                                                             r['image_sha256'])):
            raise ValueError(f'reference {r["image_id"]}: image_sha256 is a sha256 (64 lowercase hex)')
        if 'light_noted' in r and r['light_noted'] is not False:
            raise ValueError(f'reference {r["image_id"]}: light_noted is False or absent')
        if 'shot' in r and not isinstance(r['shot'], dict):
            raise ValueError(f'reference {r["image_id"]}: shot is P4\'s shot record (an object)')
        if not (isinstance(r['size'], list) and len(r['size']) == 2 and all(isinstance(x, int) for x in r['size'])):
            raise ValueError(f'reference {r["image_id"]}: size is [w, h] in pixels')
        if not os.path.isfile(r['file']) or os.path.islink(r['file']):
            raise ValueError(f'reference {r["image_id"]}: no regular file')
        out.append(dict(r))
    return out


def r3a_template(template, F):
    """P24c item 10, as ruled 17 Nov: mode 'r3a''s template is mh:<character folder> as given (a converter import: no
    face state). Anything else, any topo template (topo:r3a_pool_mean included: counted R3a is mh-only) or no face,
    raises SystemExit(R3A_TEMPLATE_TEXT). F (r3a_faces) is unused here; kept for the caller's signature."""
    kind, sep, arg = str(template).partition(':')
    if kind == 'mh' and sep and arg.strip():
        return template
    raise SystemExit(R3A_TEMPLATE_TEXT)


def load_r3a_faces():
    """runner/r3a_faces.py by path (P26a part 2; it loads r3a_markers and r3a_gate by path), after _import_scene():
    R3aFaceAuthority subclasses scene_server/backend.FaceAuthority. Cached in sys.modules as 'r3a_faces'."""
    import importlib.util
    m = sys.modules.get('r3a_faces')
    if m is not None:
        return m
    spec = importlib.util.spec_from_file_location('r3a_faces', os.path.join(HERE, 'r3a_faces.py'))
    m = importlib.util.module_from_spec(spec)
    sys.modules['r3a_faces'] = m
    try:
        spec.loader.exec_module(m)
    except BaseException:
        del sys.modules['r3a_faces']
        raise
    return m


def read_r3a(path):
    """The --r3a file: {'start': the run's pooled mean {state, sha256, recipe_sha256}, 'pool_gate' and 'people_gate':
    {table, table_sha256, report, report_sha256}, 'person': None or the task's person start face {id, state, sha256,
    recipe_sha256, block}, 'start_rows': the rows the trusted start applies after the face, {source
    'start_calls', seed, episode_id, calls [{name, args}]} with no person, {source 'person', rows [{name, args}],
    rows_sha256 (theirs)} with
    one}, checked for shape (the gates and the authority check the files against their pins)."""
    with open(path, encoding='utf-8') as f:
        c = json.load(f)
    sha = lambda v: isinstance(v, str) and len(v) == 64 and all(ch in '0123456789abcdef' for ch in v)   # noqa: E731
    text = lambda v: isinstance(v, str) and bool(v)                                                       # noqa: E731

    def gate_ok(g):
        return isinstance(g, dict) and set(g) == {'table', 'table_sha256', 'report', 'report_sha256'} and \
            text(g['table']) and text(g['report']) and sha(g['table_sha256']) and sha(g['report_sha256'])
    ok = isinstance(c, dict) and set(c) == {'start', 'pool_gate', 'people_gate', 'person', 'start_rows'}
    st, pe = (c['start'], c['person']) if ok else (None, None)
    ok = ok and isinstance(st, dict) and set(st) == {'state', 'sha256', 'recipe_sha256'} and text(st['state']) \
        and sha(st['sha256']) and sha(st['recipe_sha256']) and gate_ok(c['pool_gate']) and gate_ok(c['people_gate'])
    ok = ok and (pe is None or (isinstance(pe, dict) and set(pe) == {'id', 'state', 'sha256', 'recipe_sha256', 'block'}
                                and text(pe['id']) and text(pe['state']) and sha(pe['sha256'])
                                and sha(pe['recipe_sha256']) and text(pe['block'])))
    if not ok:
        raise ValueError('--r3a is {start {state, sha256, recipe_sha256}, pool_gate and people_gate {table, '
                         'table_sha256, report, report_sha256}, person None or {id, state, sha256, recipe_sha256, '
                         'block}, start_rows}')
    r = c['start_rows']                                 # 17 Nov: the rows the trusted start applies
    if pe is None:
        calls = r.get('calls') if isinstance(r, dict) else None
        ok = isinstance(r, dict) and set(r) == {'source', 'seed', 'episode_id', 'calls'} and \
            r['source'] == 'start_calls' and type(r['seed']) is int and 0 <= r['seed'] < START_SEED_END and \
            text(r['episode_id']) and isinstance(calls, list) and \
            all(isinstance(x, dict) and set(x) == {'name', 'args'} and text(x['name']) and isinstance(x['args'], dict)
                for x in calls)
    else:
        rows = r.get('rows') if isinstance(r, dict) else None
        ok = isinstance(r, dict) and set(r) == {'source', 'rows', 'rows_sha256'} and r['source'] == 'person' and \
            isinstance(rows, list) and all(isinstance(x, dict) and set(x) == {'name', 'args'} and text(x['name'])
                                           and isinstance(x['args'], dict) for x in rows) and \
            sha(r['rows_sha256']) and rows_sha256(rows) == r['rows_sha256']
    if not ok:
        raise ValueError("--r3a: start_rows is {source 'start_calls', seed (an int in 0..2^64-1), episode_id, calls "
                         "[{name, args}]} for a pooled-mean start, or {source 'person', rows [{name, args}], "
                         "rows_sha256} for a person start")
    return c


def r3a_setup(path, template):
    """Mode 'r3a''s face authority: (template, R3aFaceAuthority, {'registry', 'gates', 'faces', 'start_rows'})
    from the --r3a file. The authority registers the run's pooled mean and, for a person start, the task's person face,
    and holds both gates (built here: a refusal exits with R3A_GATE_TEXT, before any worker)."""
    if not path:
        raise SystemExit(R3A_CONFIG_TEXT)
    c = read_r3a(path)
    F = load_r3a_faces()
    tpl = r3a_template(template, F)
    G = sys.modules['r3a_gate']
    st, pe = c['start'], c['person']
    gates = {}
    try:
        for kind, g in (('pool_mean', c['pool_gate']), ('person', c['people_gate'])):
            gates[kind] = G.Gate(g['table'], g['table_sha256'], g['report'], g['report_sha256'])
    except G.GateRefused:
        raise SystemExit(R3A_GATE_TEXT) from None
    registry = {F.POOL_MEAN_FACE: {'path': st['state'], 'sha256': st['sha256'], 'recipe_sha256': st['recipe_sha256']}}
    if pe is not None:
        if pe['id'] in registry:
            raise ValueError('--r3a: the person start face is not the pooled mean')
        registry[pe['id']] = {'path': pe['state'], 'sha256': pe['sha256'], 'recipe_sha256': pe['recipe_sha256'],
                              'block': pe['block']}
    auth = F.authority_class()(copy.deepcopy(registry), gates=dict(gates))
    return tpl, auth, {'registry': registry, 'gates': gates, 'faces': F, 'start_rows': c['start_rows']}


def r3a_built(mode, B):
    """P24c (P3's rebase turn): the parts mode 'r3a''s backend builds: scene_server/backend.R3A_BUILT as a
    tuple (required: a tuple of distinct part names, 'env' among them; else SystemExit(R3A_BUILT_TEXT)); None in dev
    (the backend's default_built)."""
    if mode != 'r3a':
        return None
    names = getattr(B, 'R3A_BUILT', None)
    if not (isinstance(names, tuple) and names and len(set(names)) == len(names) and
            all(isinstance(n, str) and NAME_RE.match(n) for n in names) and 'env' in names):
        raise SystemExit(R3A_BUILT_TEXT)
    return tuple(names)


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(prog='scene_proc.py')
    ap.add_argument('--ctl', required=True)
    ap.add_argument('--template', required=True)
    ap.add_argument('--refs', default=None)
    ap.add_argument('--budget', type=int, default=24)
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--device', default='CPU', choices=('CPU', 'GPU'))
    ap.add_argument('--nice', type=int, default=None)
    ap.add_argument('--label', default='episode')
    ap.add_argument('--mode', default='r3a', choices=MODES)
    ap.add_argument('--r3a', default=None)
    a = ap.parse_args(argv)
    install_sigterm()
    EP, B, K, S = _import_scene()
    probs = shape_problems(EP) + backend_shape_problems(B)
    if probs:
        raise SystemExit('scene_proc: scene_server Episode changed shape: ' + '; '.join(probs))
    built = r3a_built(a.mode, B)                # P24c: backend.R3A_BUILT in r3a, before any worker
    if a.mode == 'r3a' and S.library_view_problem(R3A_LIBRARY_VIEW):   # P24c: before any worker starts
        raise SystemExit(R3A_LIBRARY_TEXT)
    SUB, _ = p25_modules()
    why = SUB.rebuild_source_problem(os.path.join(SCENE_SERVER, 'backend.py'))
    if why:                                    # P25 ruling 1: before any worker starts
        raise SystemExit(f'scene_proc: {why}')
    refs = read_refs(a.refs)
    template, face, r3a = a.template, None, None
    if a.mode == 'r3a':                         # P24c: the pooled mean's authority, gate and template (items 2, 10)
        template, face, r3a = r3a_setup(a.r3a, a.template)
    elif a.r3a:
        raise SystemExit("scene_proc: --r3a is mode 'r3a''s only")
    ep, pending = build_episode(lambda: EP.Episode(template, mode='agent', budget=a.budget, threads=a.threads,
                                                   device=a.device, kernel=False, label=a.label, nice=a.nice,
                                                   refs=refs, face=face, built=built))

    def serve(ep):
        if built is not None and sorted(map(str, ep.backend.built)) != sorted(built):
            raise SystemExit(R3A_SERVED_TEXT)   # P24c: the backend built what it was handed (run_built closes ep)
        from measure import client as MC        # after _import_scene(): scene_server is first on sys.path
        attach(ep, EP, B, K, S, priv_source=lambda: MC.priv_entries(ep.backend), mode=a.mode, r3a=r3a)
        refuse_unwired(a.mode, ep)
        ep.serve(a.ctl)
    return run_built(ep, pending, serve)


def run_built(ep, pending, serve):
    """serve(ep), then ep.close() whatever happens. Inside the try the SIGTERM hold ends (fix round S1); then a held
    SIGTERM (pending from build_episode, or one that arrived after it returned) closes the episode and exits 143
    without serving, and a later one exits 143 at once (still through the finally)."""
    try:
        _TERM['defer'] = False
        if pending or _TERM['pending']:
            raise SystemExit(143)
        serve(ep)
    finally:
        ep.close()
    return 0


if __name__ == '__main__':
    sys.exit(main())
