"""R3a dataset mode's job: one batch of episodes, oracle_r2 as the policy, on the real server.

The job runs where an episode can run: on a server box through L1a's box_job (role 'server', N = 1 per container,
R-10) or on the laptop inside a slot hold (the dry run). It takes one batch folder that the laptop side
(runner/r3a_dataset.py) wrote and runs its episodes one at a time, each in a fresh episode process (runner/episode.py
run_episode). It never plans, never chooses, never re-runs and never keeps anything: the laptop decides from its
outputs.

    python3 -I -B runner/r3a_dataset_job.py --batch DIR --out DIR --stage-root DIR [--budget-s S] [--tokenizer PATH]

The batch folder: batch.json (BATCH_KEYS; pinned by its sha256 in the dataset journal) and items.jsonl (one task per
line, each line's sha256 named in batch.json). An item is r3a_dataset.ITEM_KEYS: R2g-a's {spec, task, oracle, runner,
start} of the task plus {task_id, kind, quota_key, index, spare, seed}.

Staged files (the coordinator's ruling for boxes). Every file an episode opens by path (the block folders'
face states, the pooled-mean start, the refs, the gate tables, the eval shot, the target table, the template
character) lies under the plan's stage root on the laptop (batch.json 'stage': {root, blocks {block id: relative
folder}, pool_mean: relative file}). A box gets the same relative tree under its own --stage-root; the job moves the
laptop root to --stage-root and then refuses any path that is not under --stage-root (a laptop path on a box). The two
start paths P24c takes are built here from --stage-root and the relative layout, never from a laptop path:
start_adapter() (the one place R2g-a's item['start'] becomes P24c's spec keys) and run_config() (cfg.start_face's
state). Every file is checked against its sha256 (here for the starts; by the runner for the rest), so staging can
move a file but never change one.

The policy (OracleStep). Full episodes: oracle_r2.OraclePolicy over the task content the model reads (the opening's
user turn); after each turn it reads the turn's last tool result as oracle_ports.last_result does (the call's ok, the
turn's committed, the text the model was shown); after the episode, close(last, end_reason) settles the submit, as
oracle_ports.run_oracle does. Small tasks: oracle_r2.small_cells(item['oracle']), one python cell per turn, then
submit; 'done' needs every cell run ok, the submit accepted and every planned cell sent (oracle_ports.run_small's
rule). When the oracle has no further turn while the episode still asks for one (a refused submit, a policy that
stopped), OracleStep answers END_TEXT, a turn with no tool call, which ends the episode ('no tool call'), as
oracle_ports.run_oracle breaks its loop; such an episode is never a kept one (no accepted submit). The oracle sees
nothing privileged: no target, no table, no reward, no measure log.

What the job writes under --out (all of it fetched to the laptop, byte for byte):
  <out>/<run_id>/records.jsonl, images/, report.json    P24b's RecordWriter (one run ID per batch: '<run>.b<k>')
  <out>/job/run_log.jsonl                                the writer's own run-log row (the box's)
  <out>/job/outcomes.jsonl                               per attempt: a 'start' line before the episode (START_KEYS,
                                                         with batch.json's sha256: S3), then one end line
                                                         (OUTCOME_KEYS, with library_hits: S8)
  <out>/job/job_report.json                              {version, run_id, batch_sha256, exit, harness, counts,
                                                         files {path: sha256}, ...}
  <out>/job/tasks/<task>.a<n>/details.jsonl              the episode process's refusal details (CHARGEN_DETAIL_LOG,
                                                         set per episode), scrubbed after the episode (DETAIL_LOG
                                                         below); never in a record, a report or a message

Each attempt's class, in this order (the design note section 1; the coordinator's rulings 7 and 8):
  harness   any exception out of run_episode or the policy, result 'invalid' without an error (validity faults:
            ruling 8), a submitted r3a episode without P25's final step or with a status P26b has no class for, a
            record writer reason other than margin_render, a written record whose dry-run marker is not the batch's,
            a start the adapter refuses: the job writes job_report.harness and stops at once (no further episode);
  void      result['error'] is an infrastructure error ('infra: ...'): the laptop re-runs it at the same seed and spec;
            and (ruled 17 Nov 17:5x) a refused start: run_episode raised P24c's fixed 'r3a_start_face refused: ...'
            (scene_proc.apply_start's refused start row through Session.start_face), reason 'start_refused', the
            refusal text (scrubbed) in 'refusal';
  refused   the oracle's own status is not 'done' (oracle_failed:<kind>), no submit, the rebuild differs or failed,
            the guard, no final front, margin_render (P4 POLICY): counted drops. An oracle_failed episode in which a
            call returned ok False carries that call's text (scrubbed) in 'refusal': the laptop re-runs such a task
            once before it counts the drop (r3a_dataset: 'oracle_rerun', ruled 17 Nov 17:5x);
  written   RecordWriter.add wrote the record (its line's sha256 and the final front's {sha256, size} are recorded).
The job sets no reward and reads none (dataset mode never scores; meta.runner.reward stays None).

DETAIL_LOG (ruled 17 Nov 17:5x). Each episode runs with CHARGEN_DETAIL_LOG set (in this process's environment, which
SceneLink copies to the episode process; the job refuses a RunConfig.env of its own) to details.raw.jsonl in the
attempt's own folder, where scene_server/backend.Details appends each refusal detail. After the episode the job
rewrites it as details.jsonl, every field scrubbed (scrub_text: the episode's HDRI ids, longest first, then paths and
file names, one line, DETAIL_CHARS at most), and removes the raw file; only the scrubbed file is listed in the job
report and fetched. The folder lies under --out, which main() keeps outside the repository; records.jsonl, the images
and report.json never read it.

The fix round of 18 Nov. Every free text a job writes (a void or harness reason, a harness why, a refusal) is scrubbed
here with scrub_text over every id of the pinned P3 manifest (r3a_light.manifest(); set-up refuses without it) plus
the episode's own ids and paths (M2). A laptop job writes only on D: (its --out and detail logs: data_root_problem,
which the driver shares; M3). The batch pins this tree's CODE_FILES sha256s and set-up refuses another tree (S6). The
job installs the R-1 audit hook in Job.run, main and box_entry (S7; r3a_dataset reuses it).

Exit codes (L1a's box_job: 0 done, 10 planned stop, 11 crash): 0 every task attempted; 10 a planned stop before an
episode started (the stop file <out>/job/STOP, or --budget-s cannot fit the next episode's expected time): the
unstarted tasks stay unstarted; 12 a harness stop (job_report.harness). box_entry() returns normally on a harness stop
(job_report.harness says so; box_job knows 0, 10 and 11 only). Any other exception is a crash (11): the started
attempt has no end line and the laptop rules it a void (a hold cut is free: r3a_dataset ingest --cut).
"""
import argparse
import copy
import hashlib
import importlib
import importlib.util
import inspect
import json
import os
import re
import shutil
import signal
import stat
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
R2_DIR = os.path.join(ROOT, 'design', 'primitives', 'r2')
ORACLE_PATH = os.path.join(R2_DIR, 'oracle_r2.py')
DEFAULT_TOKENIZER = os.path.expanduser('~/models/lfm3-vl-2b/tokenizer.json')

VERSION = 'r3a_dataset_job v1'
BATCH_NAME, ITEMS_NAME = 'batch.json', 'items.jsonl'
JOB_DIR, OUTCOMES, JOB_REPORT, JOB_RUN_LOG, STOP_FILE = 'job', 'outcomes.jsonl', 'job_report.json', 'run_log.jsonl', \
    'STOP'
BATCH_KEYS = ('code', 'dataset_run_id', 'dry_run', 'expected_s', 'final_plan', 'k', 'licence_tag', 'mode', 'model',
              'oracle', 'pins_file', 'plan_sha256', 'run_config', 'run_id', 'seed', 'stage', 'tasks', 'version')
CODE_FILES = ('runner/r3a_dataset_job.py', 'runner/r3a_dataset.py', 'runner/r3a_dataset_prep.py', 'runner/r3a_light.py',
              'runner/episode.py', 'runner/records.py', 'runner/r3a_pins.py', 'runner/r3a_markers.py')   # S6
D_DATA = '/data/chargen_data'
D_MOUNT = '/data'                                       # addendum 1: real data on D:'s device only
LAPTOP_DISK = os.path.expanduser('~')                    # keep_time's: per-person data never on the laptop's disk
LABEL_KINDS = ('presets_meta', 'u9_labels', '/identities/PR', 'pool_cache', 'quarantine')   # r3a_render.LABEL_KINDS
BLOCKED = []
PINS_DIR = '/data/chargen_data/agent_tmp/coordinator/pins'     # the coordinator's provisional pins
PIN_FILE_NAMES = ('PREREG_R3A_SHA256', 'LICENCE_TAG_R3A', 'SYSTEM_PINS_R3A', 'ORACLE_MODEL_R3A', 'K_TABLE_R3A_SHA256')
PINS_FILE, MARKERS_FILE = 'r3a_pins.py', 'r3a_markers.py'      # the pins folder's two files (P24c 716156e)
PINS_PIN_KEYS = ('markers_sha256', 'path', 'sha256')            # plan.json's pins_file
MODEL_RE = re.compile(r'^oracle_r2:[0-9a-f]{8}$')                 # model_of's form
STAGE_KEYS = ('blocks', 'pool_mean', 'root')
OUTCOME_KEYS = ('attempt', 'end_reason', 'final_front', 'item_sha256', 'library_hits', 'oracle', 'outcome', 'reason',
                'record_sha256', 'refusal', 'task_id', 'timing')
START_KEYS = ('attempt', 'batch_sha256', 'item_sha256', 'start', 'task_id')      # a start line (S3: the batch's sha256)
OUTCOMES_ALL = ('written', 'void', 'refused', 'harness')
EXIT_DONE, EXIT_PLANNED, EXIT_CRASH, EXIT_HARNESS = 0, 10, 11, 12
FINAL_OK = 'ok'
FINAL_REFUSED = {'differs': 'rebuild_differs', 'guard': 'guard'}     # P25's model outcomes (R_FAIL classes)
SOFT_STOP_AFTER = 4                                                   # soft(): faults in a row that stop a job
WRITER_DROPS = ('margin_render',)                                     # P4 POLICY: counted, never a harness fault
LIBRARY = 'identity_v21'                  # r3a_faces.F.LIBRARY_NAME (a test checks it)
POOL_MEAN_FACE = 'r3a_pool_mean'          # r3a_faces.POOL_MEAN_FACE (a test checks it)
SEED_MAX = 2 ** 64 - 1
DRY_PREFIX = 'r3a-dry-'
PATH_SCHEMES = ('mh:', 'sim:')            # RunConfig.template's path forms
BOX_TEMPLATE_ENV = 'CHARGEN_BOX_TEMPLATE'  # a box's MetaHuman template, mh:<absolute folder> (L1a patch 5)
SHA_RE = re.compile(r'^[0-9a-f]{64}$')
END_TEXT = 'No further step.'             # the oracle's end turn: no tool call, so CodeActEpisode stops
START_REFUSED = 'r3a_start_face refused:'  # runner/episode.py Session.start_face's fixed text: a void here
START_VOID = 'start_refused'               # the void's reason (its text goes in 'refusal')
LIBRARY_REFUSAL = 'the skin library or a tint record could not be used'   # backend.skin_spec's fixed words
REFUSAL_CHARS = 400
DETAIL_ENV = 'CHARGEN_DETAIL_LOG'          # scene_server/backend.Details' file (DETAIL_LOG in the docstring)
TASKS_DIR, DETAILS_NAME, DETAILS_RAW = 'tasks', 'details.jsonl', 'details.raw.jsonl'
DETAIL_CHARS = 300                         # r3a_render.DETAIL_CHARS (a test checks the three agree)
DETAIL_PATH = re.compile(r'(?:/[\w.\-@+~]+)+/?')
DETAIL_FILE = re.compile(r'[\w.\-]+\.(?:png|exr|tiff?|jpe?g|jsonl?|npy|npz|dna|hdr|blend|txt|py|log)\b', re.I)
SAFE_NAME = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$')


class JobError(RuntimeError):
    """The batch cannot run as given (a malformed batch, a changed item, a missing runner part, a refused start): a
    harness stop."""


class PlannedStop(Exception):
    """L1a box_job's planned stop (exit 10): kind 'planned', not a RuntimeError."""
    kind = 'planned'


# ------------------------------------------------------------------------------------------------ R-1 (S7: one place)
def label_kind(path):
    for k in LABEL_KINDS:
        if k in path:
            return k
    if '/identities/' in path and path.endswith('state.json'):
        return 'library_state'
    return None


def _hook(event, args):
    if event == 'open' and args and isinstance(args[0], (str, bytes, os.PathLike)):
        k = label_kind(os.fsdecode(os.fspath(args[0])))
        if k:
            BLOCKED.append(k)
            raise PermissionError(f'blocked label open ({k}; R-1)')


def install_hook():
    """R-1: this process never opens a preset label, u9_labels, a PR state, the pool cache or the quarantine (the plan,
    the job and the ingest all install it; r3a_dataset reuses this one)."""
    if not getattr(install_hook, 'done', False):
        sys.addaudithook(_hook)
        install_hook.done = True


def data_root_problem(path):
    """None when path's real path is strictly under D_DATA on D:'s device (D_MOUNT a mount point, and the nearest
    existing folder of the path on its st_dev and not on LAPTOP_DISK's: keep_time.data_root_problem's rule, shared
    rules addendum 1, no fallback when D: is absent), else why. Synthetic tests set the three constants. The driver
    and a laptop job (its --out and detail logs; M3) both use this one."""
    rp, d = os.path.realpath(path), os.path.realpath(D_DATA)
    if not rp.startswith(d.rstrip(os.sep) + os.sep):
        return f'{path}: per-person data lives strictly under {D_DATA}'
    if not os.path.ismount(D_MOUNT):
        return f'D: is not mounted at {D_MOUNT} (per-person data has no fallback)'
    near = rp
    while not os.path.exists(near):
        near = os.path.dirname(near)
    dev = os.stat(near).st_dev
    if dev != os.stat(D_MOUNT).st_dev or dev == os.stat(LAPTOP_DISK).st_dev:
        return f'{path}: not on D:\'s device'
    return None


def code_shas(root=None):
    """{CODE_FILES path: sha256} of this tree (S6: plan.json pins them; a job re-hashes its own tree)."""
    root = ROOT if root is None else root
    return {rel: sha256_file(os.path.join(root, rel)) for rel in CODE_FILES}


def library_hits(res=None, err=None):
    """S8: the refused calls of the whole turn log whose full text holds LIBRARY_REFUSAL, plus one when the
    episode's error (a refused start) holds it; matched before any cut."""
    n = 0
    for rec in ((res or {}).get('turn_log') or []) if isinstance(res, dict) else []:
        for c in (rec.get('calls') or []) if isinstance(rec, dict) else []:
            r = c.get('result') if isinstance(c, dict) else None
            if isinstance(r, dict) and r.get('ok') is False and LIBRARY_REFUSAL in str(r.get('text') or ''):
                n += 1
    if err is not None and LIBRARY_REFUSAL in str(err):
        n += 1
    return n


def manifest_ids():
    """Every id of the pinned P3 manifest (r3a_light.manifest(): prim/env's folder and pin), for the job's scrub."""
    return frozenset(runner_mod('r3a_light').manifest().ids)


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_file(path):
    with open(path, 'rb') as f:
        return sha256_bytes(f.read())


def canon(obj):
    """The canonical JSON text every pinned object of dataset mode is hashed in (families_r3a.canon's form)."""
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False)


def sha_of(obj):
    return sha256_bytes(canon(obj).encode('utf-8'))


def load_pins_file(path):
    """The coordinator's provisional pins, dry runs only (folder form after P24c's 716156e): path is
    <PINS_DIR>/<folder>/r3a_pins.py, a folder directly in PINS_DIR holding r3a_pins.py (a copy of the build's
    runner/r3a_pins.py with the five PIN_FILE_NAMES set) and r3a_markers.py (byte-equal to this tree's
    runner/r3a_markers.py: r3a_pins.py loads it from its own folder and fails closed without it). Neither the folder
    nor a file is a link; neither file may change while r3a_pins.py loads (by path, importlib); checked with its own
    pin_problems() and ORACLE_MODEL_R3A's form. Returns ({name: value}, {path (realpath), sha256, markers_sha256}).
    Never derives a pin."""
    folder = os.path.dirname(path) if isinstance(path, str) else ''
    if not (isinstance(path, str) and os.path.isabs(path) and os.path.basename(path) == PINS_FILE) or \
            os.path.islink(folder) or os.path.dirname(os.path.realpath(folder)) != os.path.realpath(PINS_DIR):
        raise JobError(f'the pins file is <folder>/{PINS_FILE} in a folder directly in {PINS_DIR}')
    markers = os.path.join(folder, MARKERS_FILE)
    for p, what in ((path, PINS_FILE), (markers, MARKERS_FILE)):
        if os.path.islink(p) or not os.path.isfile(p):
            raise JobError(f'the pins folder holds no regular {what} (not a link)')
    with open(os.path.join(HERE, MARKERS_FILE), 'rb') as f:
        own = sha256_bytes(f.read())
    before = (sha256_file(path), sha256_file(markers))
    if before[1] != own:
        raise JobError(f'the pins folder\'s {MARKERS_FILE} is not this tree\'s runner/{MARKERS_FILE}')
    try:
        spec = importlib.util.spec_from_file_location(f'r3a_dataset_pins_{before[0][:12]}', path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        probs = [str(x) for x in mod.pin_problems()]
    except Exception as e:                        # noqa: BLE001 - a file that cannot load or check refuses
        raise JobError(f'the pins file does not load or check ({type(e).__name__})') from None
    if (sha256_file(path), sha256_file(markers)) != before:
        raise JobError('the pins folder changed while it loaded')
    if probs:
        raise JobError('the pins file: ' + '; '.join(probs[:3]))
    vals = {k: copy.deepcopy(getattr(mod, k, None)) for k in PIN_FILE_NAMES}
    if not (isinstance(vals['ORACLE_MODEL_R3A'], str) and MODEL_RE.fullmatch(vals['ORACLE_MODEL_R3A'])):
        raise JobError('the pins file\'s ORACLE_MODEL_R3A is not oracle_r2:<sha8>')
    return vals, {'path': os.path.realpath(path), 'sha256': before[0], 'markers_sha256': before[1]}


def install_pins(pins_file, mod):
    """A dry batch's pins: the plan's pins file re-loaded at the plan's sha256s (r3a_pins.py and its
    r3a_markers.py), its five values copied into mod (this process's runner.r3a_pins) before anything reads them, and
    checked there with mod.pin_problems. Returns the values set."""
    if not (isinstance(pins_file, dict) and set(pins_file) == set(PINS_PIN_KEYS)):
        raise JobError(f'the batch\'s pins_file is {{{", ".join(PINS_PIN_KEYS)}}}')
    vals, pin = load_pins_file(pins_file['path'])
    if pin != pins_file:
        raise JobError('the pins file is not at the plan\'s path and sha256s')
    for k, v in vals.items():
        setattr(mod, k, copy.deepcopy(v))
    probs = list(mod.pin_problems())
    if probs:
        raise JobError('the r3a pins after the pins file: ' + '; '.join(str(x) for x in probs[:3]))
    return vals


def model_of(oracle_sha256):
    """provenance.model of every dataset-mode record: 'oracle_r2:<sha8 of oracle_r2.py>' (r3a_pins.ORACLE_MODEL_R3A)."""
    return f'oracle_r2:{oracle_sha256[:8]}'


def runner_mod(name):
    """runner.<name> (the runner package; ROOT goes on sys.path when this file runs as a script)."""
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    return importlib.import_module(f'runner.{name}')


# ------------------------------------------------------------------------------------------------ the oracle
_ORACLE = {}


def oracle():
    """r2/oracle_r2 through runner.episode's r2 package (load_r2: r2_inputs active, its e7 guard run)."""
    if 'O' not in _ORACLE:
        runner_mod('episode').load_r2()
        _ORACLE['O'] = importlib.import_module('r2.oracle_r2')
        _ORACLE['TB'] = importlib.import_module('r2.oracle_tables')
    return _ORACLE['O']


def oracle_state(O=None, TB=None):
    """{version, sha256, frozen, tables_standin} of the oracle_r2 this process loaded (its own file's sha256): what the
    plan pins and the job re-checks."""
    if O is None:
        O, TB = oracle(), _ORACLE['TB']
    path = getattr(O, '__file__', None)
    if not (isinstance(path, str) and os.path.isfile(path)):
        raise JobError('oracle_r2 was not loaded from a file')
    return {'version': O.VERSION, 'sha256': sha256_file(path), 'frozen': bool(O.frozen_mode()),
            'tables_standin': bool(getattr(TB, 'STANDIN', True))}


def full_task_content(spec):
    """The task content a full episode's model reads first: the opening's first user step (text and image items)."""
    for step in spec.get('opening') or []:
        if isinstance(step, dict) and 'user' in step:
            return copy.deepcopy(step['user'])
    raise JobError('a full spec without a user turn in its opening')


# ------------------------------------------------------------------------------------------------ refusals and details
def scrub_text(text, hdri=(), cap=DETAIL_CHARS):
    """r3a_render.scrub_detail's rule: the HDRI ids (longest first), then paths and file names replaced, whitespace
    folded to one line, at most cap characters."""
    t = str(text)
    for h in sorted({h for h in hdri if isinstance(h, str) and h}, key=len, reverse=True):
        t = t.replace(h, '<hdri id>')
    t = DETAIL_FILE.sub('<file>', DETAIL_PATH.sub('<path>', t))
    return ' '.join(t.split())[:cap]


def hdri_ids(*objs):
    """Every string an 'hdri_id' key holds anywhere in objs (the item, the spec, the result's server calls)."""
    out, todo = set(), list(objs)
    while todo:
        o = todo.pop()
        if isinstance(o, dict):
            for k, v in o.items():
                if k == 'hdri_id' and isinstance(v, str) and v:
                    out.add(v)
                else:
                    todo.append(v)
        elif isinstance(o, (list, tuple)):
            todo.extend(o)
    return out


def refused_call(res):
    """The text of the first call in the result's turn log that returned ok False (a refused or failed call), or None."""
    for rec in res.get('turn_log') or []:
        for c in (rec.get('calls') or []) if isinstance(rec, dict) else []:
            r = c.get('result') if isinstance(c, dict) else None
            if isinstance(r, dict) and r.get('ok') is False:
                return str(r.get('text') or '(no text)')
    return None


def task_dir_name(t):
    """The attempt's own folder under job/tasks/: <task_id>.a<attempt> (a task ID that is not a plain name: its
    sha256's first 16 hex)."""
    tid = t['task_id']
    name = tid if isinstance(tid, str) and SAFE_NAME.fullmatch(tid) else sha256_bytes(str(tid).encode())[:16]
    return f'{name}.a{int(t["attempt"])}'


class DetailEnv:
    """CHARGEN_DETAIL_LOG=path in this process's environment for one episode (the episode process inherits it), the
    previous value restored after."""

    def __init__(self, path):
        self.path, self.old = path, None

    def __enter__(self):
        self.old = os.environ.get(DETAIL_ENV)
        os.environ[DETAIL_ENV] = self.path
        return self

    def __exit__(self, *exc):
        if self.old is None:
            os.environ.pop(DETAIL_ENV, None)
        else:
            os.environ[DETAIL_ENV] = self.old
        return False


def scrub_details(raw, out, hdri):
    """details.raw.jsonl (backend.Details' lines) -> details.jsonl: each line's ref, where, type and detail scrubbed
    (scrub_text), a line that is not a JSON object kept as {'unparsed': scrubbed text}; the raw file removed. Returns
    the number of lines (0: no raw file, nothing written)."""
    if not os.path.lexists(raw):
        return 0
    if os.path.islink(raw) or not os.path.isfile(raw):
        raise JobError('the detail log is a link or not a file')
    with open(raw, 'rb') as f:
        lines = f.read().decode('utf-8', 'replace').splitlines()
    rows = []
    for ln in lines:
        if not ln.strip():
            continue
        try:
            it = json.loads(ln)
        except ValueError:
            it = None
        if isinstance(it, dict):
            rows.append({k: scrub_text(it.get(k), hdri) for k in ('ref', 'where', 'type', 'detail')})
        else:
            rows.append({'unparsed': scrub_text(ln, hdri)})
    data = ''.join(canon(r) + '\n' for r in rows).encode('utf-8')
    fd = os.open(out, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, 'O_NOFOLLOW', 0), 0o600)
    with os.fdopen(fd, 'wb') as f:
        f.write(data)
    os.unlink(raw)
    return len(rows)


def last_result(ep):
    """{'ok', 'text'} of the turn just taken, as oracle_ports.last_result reads a turn: the last call's result ok and
    the turn's committed, and the text the model was shown."""
    s = getattr(ep, 'session', None)
    log = getattr(s, 'turn_log', None) if s is not None else None
    if not log:
        return {'ok': False, 'text': ''}
    rec = log[-1]
    if not rec.get('calls'):
        return {'ok': False, 'text': ''}
    r = rec['calls'][-1].get('result') or {}
    return {'ok': bool(r.get('ok')) and rec.get('committed') is not False, 'text': r.get('text') or ''}


class OracleStep:
    """oracle_r2 as run_episode's policy: policy(req, ep) -> the raw assistant text; after_act(ep) reads the turn's
    last tool result; close(end_reason) settles the status and returns the oracle's info (counts only)."""

    def __init__(self, item, frozen, O):
        self.O = O
        self.kind = item['spec']['kind']
        self.last, self.n_turns, self.closed, self.ended = None, 0, None, False
        if self.kind == 'full':
            # R3b: the policy from the task list's oracle entry (the truth rows; reactive from 22 Nov)
            self.policy = O.full_policy(full_task_content(item['spec']), item.get('oracle'), frozen=frozen)
        else:
            self.cells, self.small_info = O.small_cells(item['oracle'])
            self.sent, self.cell_ok, self.submitted, self.submit_ok = 0, [], False, None

    def __call__(self, req, ep):
        if self.ended:
            raise JobError('the episode asked for a turn after the oracle\'s end turn')
        if self.kind == 'full':
            raw = self.policy.next_turn(self.last)
            if raw is not None:
                return raw
        elif self.sent < len(self.cells):
            self.sent += 1
            return self.O.render_calls([{'name': 'python', 'args': {'code': self.cells[self.sent - 1]}}])
        elif not self.submitted:
            self.submitted = True
            note = self.small_info.get('note') if isinstance(self.small_info, dict) else None
            # R3b: a one-sentence answer before the submit (a request, or a part of one, outside the tools)
            return (note + '\n' if note else '') + self.O.render_calls([{'name': 'submit', 'args': {}}])
        self.ended = True                         # the oracle has nothing more (run_oracle's break): a turn without a
        return END_TEXT                           # tool call ends the episode ('no tool call'); never a kept record

    def after_act(self, ep):
        if self.ended:                            # the end turn: the oracle closes on the last real result
            return
        self.last = last_result(ep)
        self.n_turns += 1
        if self.kind == 'small':
            if self.submitted and self.submit_ok is None:
                self.submit_ok = self.last['ok']
            else:
                self.cell_ok.append(self.last['ok'])

    def close(self, end_reason):
        if self.closed is not None:
            return self.closed
        if self.kind == 'full':
            self.policy.close(self.last, end_reason)
            i = self.policy.info()
            out = {'status': i['status'], 'fail_kind': i['fail_kind'], 'n_retries': i['n_retries'],
                   'cells': i['cells'], 'units': i['units'], 'version': i['oracle'],
                   'slip': i.get('slip'),             # R3b: the wrong step's cell number and its repair, or None
                   'faults': i.get('faults'),         # R3b check-and-fix: the planted faults as they ran
                   'wrong_cells': i.get('wrong_cells'),   # ... and every python cell that gets no loss for them
                   'reactive': i.get('reactive')}     # R3b reactive builds: the gaps read and the fixes made
        else:
            ok_cells = len(self.cell_ok) == len(self.cells) and all(self.cell_ok)
            done = self.sent == len(self.cells) and ok_cells and self.submitted and self.submit_ok is True
            out = {'status': 'done' if done else 'oracle_failed',
                   'fail_kind': None if done else ('cell_failed' if not all(self.cell_ok) else
                                                   'stopped_without_submit' if not ok_cells or self.submit_ok is None
                                                   else 'submit_refused'),
                   'n_retries': 0, 'cells': self.sent, 'units': 0, 'version': self.O.VERSION,
                   'undo_kind': self.small_info.get('undo_kind') if isinstance(self.small_info, dict) else None}
        self.closed = out
        return out


# ------------------------------------------------------------------------------------------------ the runner API
def _params(fn):
    try:
        return set(inspect.signature(fn).parameters)
    except (TypeError, ValueError):
        return set()


def _lfm3_tok(path):
    runner_mod('episode')                 # r1_codeact on sys.path
    import chat as C
    from tokenizers import Tokenizer
    return C.Tok(Tokenizer.from_file(path))


class RunnerAPI:
    """The runner parts a job calls (tests inject fakes of P24c's and P25's while they are not on main): RunConfig,
    run_episode, RecordWriter, FinalPlan (None on a tree without P25), spec_problems, tokenizer(path); writer_kw:
    RecordWriter's other keywords (a dev-mode test's system_pins; none in r3a)."""

    def __init__(self, RunConfig=None, run_episode=None, RecordWriter=None, FinalPlan=None, spec_problems=None,
                 tokenizer=None, writer_kw=None, pins=None):
        if RunConfig is None:
            E, R = runner_mod('episode'), runner_mod('records')
            RunConfig, run_episode, RecordWriter = E.RunConfig, E.run_episode, R.RecordWriter
            FinalPlan, spec_problems = getattr(E, 'FinalPlan', None), E.spec_problems
        self.RunConfig, self.run_episode, self.RecordWriter = RunConfig, run_episode, RecordWriter
        self.FinalPlan, self.spec_problems = FinalPlan, spec_problems
        self.tokenizer = tokenizer or _lfm3_tok
        self.writer_kw = dict(writer_kw or {})
        self._pins = pins                         # the r3a_pins module records.py reads (tests: a module of their own)

    @property
    def pins(self):
        if self._pins is None:
            self._pins = runner_mod('r3a_pins')
        return self._pins

    def problems(self, mode):
        """What this tree lacks for mode 'r3a' (P25's final step, P24c's final front, dry-run marker and shot
        records): [] when nothing."""
        if mode != 'r3a':
            return []
        out = []
        if self.FinalPlan is None or 'final_plan' not in _params(self.run_episode):
            out.append('the runner has no P25 final step (FinalPlan, run_episode(final_plan=))')
        if 'final_front' not in _params(self.RecordWriter.add):
            out.append('the record writer takes no final front (P24c: RecordWriter.add(final_front=))')
        if 'dry_run' not in _params(self.RunConfig):
            out.append('the run config takes no dry-run marker (P24c: RunConfig(dry_run=))')
        if 'shot_records' not in _params(self.RunConfig):
            out.append('the run config takes no shot records (P24c: RunConfig(shot_records=), ruled 17 Nov)')
        return out


# ------------------------------------------------------------------------------------------------ staged paths
def _path_part(s):
    """(prefix, path) of a path-like string: '/abs' -> ('', '/abs'); 'mh:/abs' -> ('mh:', '/abs'); else None."""
    if not isinstance(s, str):
        return None
    for p in ('',) + PATH_SCHEMES:
        if s.startswith(p + '/'):
            return p, s[len(p):]
    return None


def _under(path, root):
    rp, rr = os.path.realpath(path), os.path.realpath(root)
    return rp == rr or rp.startswith(rr.rstrip(os.sep) + os.sep)


def map_paths(obj, old_root, new_root):
    """obj with every path-like string under old_root moved to new_root (the same relative path)."""
    if isinstance(obj, str):
        pp = _path_part(obj)
        if pp is not None and old_root != new_root:
            pre, p = pp
            o = old_root.rstrip('/')
            if p == o or p.startswith(o + '/'):
                return pre + new_root.rstrip('/') + p[len(o):]
        return obj
    if isinstance(obj, list):
        return [map_paths(v, old_root, new_root) for v in obj]
    if isinstance(obj, dict):
        return {k: map_paths(v, old_root, new_root) for k, v in obj.items()}
    return obj


def path_problems(obj, root, where):
    """Each path-like string in obj that does not lie under root (a laptop path on a box, a stray file)."""
    out = []

    def walk(x, at):
        if isinstance(x, dict):
            for k, v in x.items():
                walk(v, f'{at}.{k}')
        elif isinstance(x, list):
            for i, v in enumerate(x):
                walk(v, f'{at}[{i}]')
        else:
            pp = _path_part(x)
            if pp is not None and not _under(pp[1], root):
                out.append(f'{at}: a path outside the stage root')
    walk(obj, where)
    return out


def staged_file(path, root, sha256, what):
    """A staged file: under root (real path), a regular file and not a link, no link on its path, at sha256."""
    if not _under(path, root):
        raise JobError(f'{what}: not under the stage root')
    try:
        st = os.lstat(path)
    except OSError:
        raise JobError(f'{what}: not staged (no such file)') from None
    if not stat.S_ISREG(st.st_mode):
        raise JobError(f'{what}: not a regular file (a link or a folder)')
    if os.path.realpath(path) != os.path.abspath(path):
        raise JobError(f'{what}: a folder on its path is a link')
    if sha256_file(path) != sha256:
        raise JobError(f'{what}: not at its sha256')
    return path


def rel_ok(rel):
    return isinstance(rel, str) and bool(rel) and not os.path.isabs(rel) and '..' not in rel.split('/') and \
        '\\' not in rel and rel == os.path.normpath(rel)


def check_stage(stage):
    if not (isinstance(stage, dict) and tuple(sorted(stage)) == STAGE_KEYS):
        raise JobError(f'the batch\'s stage is exactly {STAGE_KEYS}')
    if not (isinstance(stage['root'], str) and os.path.isabs(stage['root'])):
        raise JobError('stage.root is the laptop\'s absolute stage root')
    if not (isinstance(stage['blocks'], dict) and all(isinstance(b, str) and b and rel_ok(r)
                                                      for b, r in stage['blocks'].items())):
        raise JobError('stage.blocks is {block id: a relative folder}')
    if not rel_ok(stage['pool_mean']):
        raise JobError('stage.pool_mean is a relative file')


def box_template(env=None):
    """A box job's RunConfig.template (coordinator 17 Nov): env[CHARGEN_BOX_TEMPLATE], which L1a's patch 5 sets on R3a
    server and eval boxes after its converter and template-load check: 'mh:' and an absolute normalized folder path.
    No default: unset or empty refuses."""
    t = (os.environ if env is None else env).get(BOX_TEMPLATE_ENV)
    if not t:
        raise JobError(f'{BOX_TEMPLATE_ENV} is not set: a box job takes its template from it (no default)')
    p = t[len('mh:'):] if isinstance(t, str) and t.startswith('mh:') else ''
    if not (os.path.isabs(p) and os.path.normpath(p) == p):
        raise JobError(f'{BOX_TEMPLATE_ENV} is mh:<absolute folder>')
    return t


def run_config(batch, stage_root, box=False, env=None):
    """The RunConfig keywords of the batch on this machine: the laptop stage root moved to stage_root, cfg.start_face's
    state built from stage_root and the pooled mean's relative path (checked at its sha256), cfg.shot_records (r3a:
    P24c's {path, sha256} of the staged released refs' shot records, checked at its sha256; ruled 17 Nov), the dry-run
    marker the batch's flag. Every path must lie under stage_root, but a box job's template: box (box_entry, the L1a
    box path) takes RunConfig.template from env[CHARGEN_BOX_TEMPLATE] (box_template; never the staged copy); a laptop
    job keeps the plan's explicit mh: path and refuses when that variable is set here."""
    stage = batch['stage']
    env = os.environ if env is None else env
    if not box and env.get(BOX_TEMPLATE_ENV) is not None:
        raise JobError(f'{BOX_TEMPLATE_ENV} is set on this machine: a box job runs through box_entry')
    rc = map_paths(copy.deepcopy(batch['run_config']), stage['root'], stage_root)
    if not isinstance(rc, dict) or 'dry_run' in rc:
        raise JobError('the run config is a dict, and its dry_run is the batch\'s flag, never a run-config entry')
    sf = rc.get('start_face')
    if batch['mode'] == 'r3a':
        if not (isinstance(sf, dict) and set(sf) == {'sha256', 'recipe_sha256'}
                and all(isinstance(sf[k], str) and SHA_RE.fullmatch(sf[k]) for k in sf)):
            raise JobError('the run config\'s start_face is {sha256, recipe_sha256}: its state is staged, not named')
        state = os.path.join(stage_root, stage['pool_mean'])
        staged_file(state, stage_root, sf['sha256'], 'the pooled-mean start')
        rc['start_face'] = {'state': state, 'sha256': sf['sha256'], 'recipe_sha256': sf['recipe_sha256']}
        sr = rc.get('shot_records')
        if not (isinstance(sr, dict) and set(sr) == {'path', 'sha256'} and isinstance(sr['path'], str)
                and isinstance(sr['sha256'], str) and SHA_RE.fullmatch(sr['sha256'])):
            raise JobError('the run config\'s shot_records is {path, sha256} (P24c: required in r3a)')
        staged_file(sr['path'], stage_root, sr['sha256'], 'the shot records')
    if box:
        rc['template'] = box_template(env)
    probs = path_problems({k: v for k, v in rc.items() if not (box and k == 'template')}, stage_root, 'run_config')
    if probs:
        raise JobError('; '.join(probs[:3]))
    rc['dry_run'] = batch['dry_run']
    return rc


def start_adapter(item, rc, stage, stage_root, mode):
    """THE one place R2g-a's item['start'] becomes what P24c's runner takes (ruled 17 Nov: P24c's runner API is
    authoritative; its form relayed 17 Nov): the spec to run, with the start IN it. rc: run_config()'s keywords.
      small: start_face = item['start']['face'] (exactly {library identity_v21, id = meta.person_id, sha256 = the
             block record's face_state_sha256}); start_state =
             <stage_root>/<the block's folder>/<person dir>/state.json,
             a regular file at that sha256; no refs, no start_seed;
      full:  start_face = item['start']['face'] (the pooled mean: id r3a_pool_mean, sha256 = cfg.start_face's);
             start_seed = item['start']['seed'] (an int in 0 .. 2**64 - 1, equal to the spec's); refs; no start_state;
      both:  meta.adult_table_sha256 / adult_report_sha256 equal the run config's people-gate pins.
    The laptop paths in the item's spec (its refs) are moved to stage_root first, and every path must then lie under
    it. Mode 'dev' (tests on the fake scene process) returns the spec unchanged but for that move."""
    spec = map_paths(copy.deepcopy(item['spec']), stage['root'], stage_root)
    if mode != 'r3a':
        return spec
    start, meta = item.get('start'), spec.get('meta')
    if not isinstance(start, dict) or not isinstance(meta, dict):
        raise JobError('an r3a item carries its start and its spec meta')
    face = start.get('face')
    if not (isinstance(face, dict) and set(face) == {'library', 'id', 'sha256'} and face['library'] == LIBRARY
            and isinstance(face['sha256'], str) and SHA_RE.fullmatch(face['sha256'])):
        raise JobError(f'the start face is a face ref {{library {LIBRARY}, id, sha256}}')
    for k in ('start_face', 'start_state'):
        if k in spec:
            raise JobError(f'R2g-a\'s spec carries {k}; the adapter alone sets it')
    if meta.get('adult_table_sha256') != rc.get('people_table_sha256') or \
            meta.get('adult_report_sha256') != rc.get('people_report_sha256'):
        raise JobError('the spec meta\'s adult table and report are not the run config\'s people-gate pins')
    if spec.get('kind') == 'small':
        pid = meta.get('person_id')
        if face['id'] != pid or face['sha256'] != meta.get('face_state_sha256'):
            raise JobError('the small start face is not the person\'s own face at the block record\'s sha256')
        if 'refs' in spec or 'start_seed' in spec:
            raise JobError('a small spec carries no refs and no start_seed')
        blk = start.get('block')
        if blk != meta.get('block') or blk not in stage['blocks']:
            raise JobError('the small start\'s block is not the spec\'s, or is not staged')
        reg = start.get('registry_entry')
        reg = reg.get(pid) if isinstance(reg, dict) else None
        laptop_blk = os.path.join(stage['root'], stage['blocks'][blk])
        p = reg.get('path') if isinstance(reg, dict) else None
        if not (isinstance(p, str) and os.path.dirname(os.path.dirname(p)) == laptop_blk
                and os.path.basename(p) == 'state.json' and reg.get('sha256') == face['sha256']):
            raise JobError('the small start\'s state is not <block folder>/<person dir>/state.json at its sha256')
        state = os.path.join(stage_root, stage['blocks'][blk], os.path.basename(os.path.dirname(p)), 'state.json')
        spec['start_face'] = copy.deepcopy(face)
        spec['start_state'] = staged_file(state, stage_root, face['sha256'], 'a small task\'s start state')
    elif spec.get('kind') == 'full':
        if face['id'] != POOL_MEAN_FACE or face['sha256'] != (rc.get('start_face') or {}).get('sha256'):
            raise JobError('the full start face is not the run\'s pooled mean')
        seed = start.get('seed')
        if set(start) != {'face', 'seed'} or type(seed) is not int or not 0 <= seed <= SEED_MAX or \
                spec.get('start_seed') != seed or type(spec.get('start_seed')) is not int:
            raise JobError('the full start is {face, seed}: seed an int in 0 .. 2**64 - 1, the spec\'s start_seed')
        if not spec.get('refs'):
            raise JobError('a full spec carries its refs')
        spec['start_face'] = copy.deepcopy(face)
    else:
        raise JobError('a spec kind is small or full')
    probs = path_problems(spec, stage_root, 'spec')
    if probs:
        raise JobError('; '.join(probs[:3]))
    return spec


# ------------------------------------------------------------------------------------------------ the batch
def read_batch(batch_dir):
    """(batch, items in batch order, batch.json sha256): batch.json's keys exactly, every item line at its sha256."""
    with open(os.path.join(batch_dir, BATCH_NAME), 'rb') as f:
        braw = f.read()
    batch = json.loads(braw)
    if not isinstance(batch, dict) or tuple(sorted(batch)) != BATCH_KEYS:
        raise JobError(f'batch.json holds exactly {BATCH_KEYS}')
    if batch['version'] != VERSION:
        raise JobError(f'batch.json is of version {str(batch["version"])[:40]!r}, not {VERSION!r}')
    if not isinstance(batch['dry_run'], bool):
        raise JobError('the batch\'s dry_run is a bool')
    if batch['mode'] == 'r3a' and batch['dry_run'] != batch['run_id'].startswith(DRY_PREFIX):
        raise JobError('the batch\'s dry-run flag and its run ID disagree (a dry run is r3a-dry-, and only it)')
    check_stage(batch['stage'])
    with open(os.path.join(batch_dir, ITEMS_NAME), 'rb') as f:
        lines = [ln for ln in f.read().split(b'\n') if ln]
    tasks = batch['tasks']
    if not isinstance(tasks, list) or len(tasks) != len(lines) or not tasks:
        raise JobError('items.jsonl holds one line per batch task, in order')
    items = []
    for t, ln in zip(tasks, lines):
        if not (isinstance(t, dict) and set(t) == {'task_id', 'attempt', 'item_sha256'}):
            raise JobError('a batch task is {task_id, attempt, item_sha256}')
        if sha256_bytes(ln) != t['item_sha256']:
            raise JobError(f'item {str(t["task_id"])[:40]}: its line is not at the batch\'s sha256')
        it = json.loads(ln)
        if it.get('task_id') != t['task_id']:
            raise JobError(f'item {str(t["task_id"])[:40]}: the line is another task\'s')
        items.append(it)
    if len({t['task_id'] for t in tasks}) != len(tasks):
        raise JobError('a task is in the batch twice')
    return batch, items, sha256_bytes(braw)


def classify(res, oracle_info, mode):
    """(class, reason) of one episode before the writer (the module docstring's order): ('harness', why), ('void',
    why), ('refused', reason) or ('write', None)."""
    err = res.get('error')
    if err is not None:
        if isinstance(err, str) and err.startswith('infra: '):
            return 'void', err[:200]
        return 'harness', f'a non-infrastructure episode error ({str(err)[:120]})'
    if res.get('invalid') is not False:
        return 'harness', 'the result is invalid (validity faults; ruling 8: a harness stop)'
    if oracle_info['status'] != 'done':
        return 'refused', f'oracle_failed:{oracle_info.get("fail_kind") or "unknown"}'
    if res.get('submitted') is not True:
        return 'refused', 'no_submit'
    final = res.get('final')
    if mode == 'r3a' and not isinstance(final, dict):
        return 'harness', 'no final step result (P25) on a submitted r3a episode'
    if isinstance(final, dict):
        st = final.get('status')
        if st in FINAL_REFUSED:
            return 'refused', FINAL_REFUSED[st]
        if st != FINAL_OK:
            return 'harness', f'the final step reported status {str(st)[:20]!r}, which has no dataset class'
    if res.get('same') is not True:
        return 'refused', 'rebuild_differs'
    if res.get('rebuild_ok') is not True:
        return 'refused', 'rebuild_failed'
    ff = res.get('final_front')
    if mode == 'r3a' and not (isinstance(ff, dict) and isinstance(ff.get('bytes'), (bytes, bytearray))
                              and isinstance(ff.get('sha256'), str) and SHA_RE.fullmatch(ff['sha256'])):
        return 'refused', 'final_front'
    return 'write', None


def final_front_arg(res):
    """P24c's RecordWriter.add final_front: exactly {'bytes', 'sha256'} of P25's result['final_front']."""
    ff = res.get('final_front')
    if not isinstance(ff, dict):
        return None
    return {'bytes': bytes(ff['bytes']), 'sha256': ff['sha256']}


class Job:
    """One batch (see the module docstring). stage_root: where this machine holds the staged tree (the laptop: the
    batch's stage.root). oracle_mod: (oracle_r2, oracle_tables) for tests; None loads the tree's."""

    def __init__(self, batch_dir, out_dir, stage_root, api=None, budget_s=None, tokenizer=DEFAULT_TOKENIZER,
                 clock=None, oracle_mod=None, box=False, manifest_ids=None):
        self.ids_all = None if manifest_ids is None else frozenset(manifest_ids)   # M2: the scrub's P3 manifest ids
        self.batch_sha256 = None
        self.box = box                             # box_entry: the template from CHARGEN_BOX_TEMPLATE (run_config)
        self.template = None                       # the RunConfig.template this job ran with (its report)
        self.batch_dir, self.out_dir = os.path.abspath(batch_dir), os.path.abspath(out_dir)
        self.stage_root = os.path.abspath(stage_root)
        self.api = api or RunnerAPI()
        self.budget_s, self.tokenizer_path = budget_s, tokenizer
        self.clock = clock or time.monotonic
        self.O, self.TB = oracle_mod if oracle_mod is not None else (None, None)
        self.job_dir = os.path.join(self.out_dir, JOB_DIR)
        self.pins_set = None                       # the pins file's values this job set (dry only)
        self.counts = {'attempted': 0, 'written': 0, 'void': 0, 'start_void': 0, 'refused': {}, 'harness': 0,
                       'unstarted': 0, 'details': 0}
        self.harness, self.run_id = None, None

    # ---- output
    def _line(self, obj):
        with open(os.path.join(self.job_dir, OUTCOMES), 'a', encoding='utf-8') as f:
            f.write(canon(obj) + '\n')
            f.flush()
            os.fsync(f.fileno())

    def _report(self, code):
        files = {}
        for base, _dirs, names in os.walk(self.out_dir):
            for n in sorted(names):
                p = os.path.join(base, n)
                rel = os.path.relpath(p, self.out_dir)
                if rel in (os.path.join(JOB_DIR, JOB_REPORT), os.path.join(JOB_DIR, STOP_FILE)) or \
                        n.startswith(JOB_REPORT + '.tmp') or os.path.islink(p):
                    continue
                files[rel] = sha256_file(p)
        rep = {'version': VERSION, 'run_id': self.run_id, 'exit': code, 'harness': self.harness,
               'counts': self.counts, 'files': dict(sorted(files.items())), 'pins_set': self.pins_set,
               'template': self.template, 'batch_sha256': self.batch_sha256}
        tmp = os.path.join(self.job_dir, JOB_REPORT + f'.tmp{os.getpid()}')
        with open(tmp, 'w', encoding='utf-8') as f:
            f.write(json.dumps(rep, indent=1, sort_keys=True))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, os.path.join(self.job_dir, JOB_REPORT))
        return rep

    def _scrub(self, text, extra=(), cap=DETAIL_CHARS):
        """M2: every free text the job writes, scrubbed: the P3 manifest's ids (all of them, once loaded) and
        extra, then paths and file names (scrub_text)."""
        return scrub_text(text, set(self.ids_all or ()) | set(extra or ()), cap)

    def _stop(self, kind, why):
        self.harness = {'kind': kind, 'why': self._scrub(why, cap=300)}
        self.counts['harness'] += 1
        return EXIT_HARNESS

    # ---- the run
    def run(self):
        """Run the batch; returns the exit code (job_report.json written in every case but a crash). A laptop job
        refuses an output folder that is not on D: before it writes anything (M3)."""
        install_hook()
        if not self.box:
            why = data_root_problem(self.out_dir)
            if why:
                raise JobError(f'a laptop job\'s output folder: {why}')
        os.makedirs(self.job_dir, exist_ok=True)
        if os.path.exists(os.path.join(self.job_dir, OUTCOMES)):
            raise JobError('this output folder holds another job\'s outcomes (a batch runs once per folder)')
        try:
            batch, items, bsha = read_batch(self.batch_dir)
        except (JobError, OSError, ValueError, KeyError, TypeError, AttributeError) as e:
            return self._report(self._stop('batch', f'{type(e).__name__}: {e}'))['exit']
        self.run_id, self.batch_sha256 = batch['run_id'], bsha
        try:
            cfg, writer, tok, fplan, rc = self._setup(batch, items)
        except Exception as e:                     # noqa: BLE001 - every set-up refusal stops the run (harness)
            return self._report(self._stop('setup', f'{type(e).__name__}: {e}'))['exit']
        t0 = self.clock()
        code = EXIT_DONE
        for i, (t, item) in enumerate(zip(batch['tasks'], items)):
            planned = os.path.exists(os.path.join(self.job_dir, STOP_FILE)) or (
                self.budget_s is not None and (self.clock() - t0) + float(batch['expected_s'][item['kind']])
                > self.budget_s)
            free = mem_available_gib()             # R3b: before every episode, not only at the start
            if not planned and free is not None and free < min_free_gib():
                print(json.dumps({'stopped_before': i, 'why': f'MemAvailable {free:.1f} GiB is under '
                                                              f'{min_free_gib():g} GiB'}), flush=True)
                planned = True
            if planned:
                code = EXIT_PLANNED
                self.counts['unstarted'] = len(items) - i
                break
            code = self._episode(t, item, batch, cfg, writer, tok, fplan, rc)
            if code == EXIT_HARNESS:
                break
        return self._report(code)['exit']

    def _setup(self, batch, items):
        mode = batch['mode']
        self.pins_set = None
        if self.ids_all is None:
            try:
                self.ids_all = manifest_ids()
            except Exception as e:                 # noqa: BLE001 - no scrub set, no episode (fail closed)
                raise JobError(f'the pinned P3 manifest cannot be read here (the scrub needs its ids): '
                               f'{type(e).__name__}') from None
        code = batch['code']
        if not (isinstance(code, dict) and set(code) == set(CODE_FILES)):
            raise JobError(f'the batch\'s code pins are exactly {CODE_FILES}')
        for i, rel in enumerate(CODE_FILES):        # S6: this tree is the plan's
            try:
                here = sha256_file(os.path.join(ROOT, rel))
            except OSError:
                here = None
            if here != code[rel]:                   # named by index: the stop's scrub cuts file names
                raise JobError(f'CODE_FILES[{i}] here is not at the plan\'s sha256 (S6: the job runs the planned '
                               f'code)')
        if batch['pins_file'] is not None:            # ruled 17 Nov: dry batches only, before anything reads a pin
            if not batch['dry_run'] or mode != 'r3a':
                raise JobError('only a dry r3a batch takes a pins file (production reads main\'s r3a_pins.py)')
            vals = install_pins(batch['pins_file'], self.api.pins)
            if (vals['LICENCE_TAG_R3A'], vals['ORACLE_MODEL_R3A']) != (batch['licence_tag'], batch['model']):
                raise JobError('the pins file\'s licence tag or model is not the batch\'s')
            self.pins_set = vals
            print('job pins set (provisional, dry): ' + json.dumps(vals, sort_keys=True), flush=True)
        probs = self.api.problems(mode)
        if probs:
            raise JobError('; '.join(probs))
        if self.O is None:
            self.O = oracle()
            self.TB = _ORACLE['TB']
        st = oracle_state(self.O, self.TB)
        if st['sha256'] != batch['oracle'].get('sha256') or st['version'] != batch['oracle'].get('version'):
            raise JobError('oracle_r2 here is not the plan\'s (its sha256 or version)')
        if batch['model'] != model_of(st['sha256']):
            raise JobError('the batch\'s model is not oracle_r2:<sha8 of the oracle_r2.py loaded here>')
        if batch['oracle'].get('frozen_required') and (not st['frozen'] or st['tables_standin']):
            raise JobError('the plan needs oracle_r2 frozen with tables that are not stand-ins (production)')
        rc = run_config(batch, self.stage_root, box=self.box)
        self.template = {'value': rc.get('template'), 'from': BOX_TEMPLATE_ENV if self.box else 'plan'}
        if 'shot_records' in rc and 'shot_records' not in _params(self.api.RunConfig):
            raise JobError('the runner\'s RunConfig takes no shot_records (P24c)')
        if 'dry_run' not in _params(self.api.RunConfig):
            if batch['dry_run'] or mode == 'r3a':
                raise JobError('the runner\'s RunConfig takes no dry_run (P24c)')
            rc.pop('dry_run')
        for it in items:                           # the plan's checks again, here: every start and every full policy
            start_adapter(it, rc, batch['stage'], self.stage_root, mode)
            if it['kind'] == 'full':
                OracleStep(it, st['frozen'], self.O)
        cfg = self.api.RunConfig(batch['run_id'], batch['model'], batch['seed'], batch['licence_tag'], mode=mode,
                                 **rc)
        if getattr(cfg, 'env', None) is not None:     # DETAIL_LOG rides in os.environ, which SceneLink copies
            raise JobError('the run config carries an env of its own (the detail log needs the process environment)')
        fplan = None
        if batch['final_plan'] is not None:
            fp = map_paths(copy.deepcopy(batch['final_plan']), batch['stage']['root'], self.stage_root)
            probs = path_problems(fp, self.stage_root, 'final_plan')
            if probs:
                raise JobError('; '.join(probs[:3]))
            if self.api.FinalPlan is None:
                raise JobError('the batch names a final plan; this runner has none (P25)')
            fplan = self.api.FinalPlan(tuple(fp['eval_shot']), tuple(fp['targets']) if fp.get('targets') else None)
        elif mode == 'r3a':
            raise JobError('mode r3a needs P25\'s final plan (the eval shot, the target table)')
        kw = dict(self.api.writer_kw)
        if self.box and mode == 'r3a':             # 21 Nov: a box cannot run hdri_rule.drawable() (records.hdris_in_manifest)
            kw['hdri_allowed'] = frozenset(self.ids_all)
        writer = self.api.RecordWriter(self.out_dir, cfg, mode=mode, run_log=os.path.join(self.job_dir, JOB_RUN_LOG),
                                       **kw)
        tok = self.api.tokenizer(self.tokenizer_path)
        return cfg, writer, tok, fplan, rc

    def _episode(self, t, item, batch, cfg, writer, tok, fplan, rc):
        mode = batch['mode']
        base = {'task_id': t['task_id'], 'attempt': t['attempt'], 'item_sha256': t['item_sha256']}
        self._line(dict(base, start=True, batch_sha256=self.batch_sha256))
        self.counts['attempted'] += 1
        out = dict(base, outcome='harness', reason=None, record_sha256=None, final_front=None, oracle=None,
                   end_reason=None, timing=None, refusal=None, library_hits=0)
        hdri = set(self.ids_all or ())

        def harness(kind, why):
            out['reason'] = self._scrub(why, hdri, 240)
            self._line(out)
            return self._stop(kind, out['reason'])

        def soft(kind, why):
            # R3b (the coordinator's ruling after the first box batch): a record the writer refuses, a writer
            # fault or an episode error costs that ONE example (outcome 'refused', reason 'job_<kind>: ...') and the
            # job goes on. SOFT_STOP_AFTER such faults in a row with no written record between them still stop the
            # job (a dead Blender must not burn the rest of the batch).
            out.update(outcome='refused', reason=self._scrub(f'job_{kind}: {why}', hdri, 240))
            k = 'job_' + kind
            self.counts['refused'][k] = self.counts['refused'].get(k, 0) + 1
            self._line(out)
            self.soft_run = getattr(self, 'soft_run', 0) + 1
            if self.soft_run >= SOFT_STOP_AFTER:
                return self._stop(kind, f'{self.soft_run} faults in a row; the last: {out["reason"]}')
            return EXIT_DONE
        try:
            spec = start_adapter(item, rc, batch['stage'], self.stage_root, mode)
        except JobError as e:
            return harness('start', e)
        probs = self.api.spec_problems(spec)
        if probs:                                 # the plan checked it: a spec refused here is a harness fault
            return harness('spec', 'the spec is refused here: ' + '; '.join(probs))
        tdir = os.path.join(self.job_dir, TASKS_DIR, task_dir_name(t))
        if os.path.realpath(tdir).startswith(os.path.realpath(ROOT) + os.sep):
            return harness('details', 'the detail log would lie inside the repository')
        if not self.box and data_root_problem(tdir):         # M3: a laptop job's detail log lives on D: only
            return harness('details', 'a laptop job\'s detail log would not lie on D:')
        try:
            os.makedirs(tdir)
        except OSError as e:
            return harness('details', f'the attempt\'s folder: {type(e).__name__}')
        hdri |= hdri_ids(item, spec)
        res = None
        try:
            pol = OracleStep(item, bool(self.O.frozen_mode()), self.O)
            with DetailEnv(os.path.join(tdir, DETAILS_RAW)):
                res = self.api.run_episode(spec, cfg, pol, tok, **({'final_plan': fplan} if fplan is not None else {}))
            info = pol.close(res.get('end_reason'))
        except Exception as e:                    # noqa: BLE001 - not infrastructure: a harness fault (but a start)
            err = e
        else:
            err = None
        try:
            self.counts['details'] += scrub_details(os.path.join(tdir, DETAILS_RAW), os.path.join(tdir, DETAILS_NAME),
                                                    hdri | hdri_ids(res.get('server_calls') if res else None))
        except (JobError, OSError) as e:
            return harness('details', f'the detail log: {type(e).__name__}: {e}')
        out['library_hits'] = library_hits(res, err)      # S8: the whole turn log and the start, every outcome
        if err is not None:
            if isinstance(err, RuntimeError) and str(err).startswith(START_REFUSED):     # ruled 17 Nov 17:5x
                out.update(outcome='void', reason=START_VOID, refusal=self._scrub(err, hdri, REFUSAL_CHARS))
                self.counts['void'] += 1
                self.counts['start_void'] += 1
                self._line(out)
                return EXIT_DONE
            return soft('episode', f'{type(err).__name__}: {err}')
        tm = res.get('timing') if isinstance(res.get('timing'), dict) else {}
        out.update(oracle=info, end_reason=res.get('end_reason'),
                   timing={k: tm.get(k) for k in ('wall_s', 'gen_s', 'tool_s', 'elapsed_s', 'start_s')})
        cls, why = classify(res, info, mode)
        if cls == 'refused' and why.startswith('oracle_failed:'):
            rc_text = refused_call(res)
            if rc_text is not None:               # the laptop re-runs it once (r3a_dataset 'oracle_rerun')
                out['refusal'] = self._scrub(rc_text, hdri | hdri_ids(res.get('server_calls')), REFUSAL_CHARS)
        if cls == 'write':
            try:
                kw = {'final_front': final_front_arg(res)} if 'final_front' in _params(writer.add) else {}
                rec, reason = writer.add(res, spec, item['task'], **kw)
            except Exception as e:                # noqa: BLE001 - a writer fault (RecordError) stops the run
                return soft('writer', f'the writer: {type(e).__name__}: {e}')
            if rec is None:
                if reason not in WRITER_DROPS:
                    return soft('writer', f'the writer refused the record: {reason}')
                cls, why = 'refused', reason
            else:
                runner = (rec.get('meta') or {}).get('runner') or {}
                pv = rec.get('provenance') if isinstance(rec.get('provenance'), dict) else {}
                if mode == 'r3a' and runner.get('dry_run') is not batch['dry_run']:
                    return harness('marker', 'the written record\'s dry-run marker is not the batch\'s')
                if mode == 'r3a' and pv.get('run_id') != batch['run_id']:     # its r3a-dry- ID: the second marker
                    return harness('marker', 'the written record\'s run ID is not the batch\'s')
                if self.pins_set is not None:             # ruled 17 Nov: the records carry the set values exactly
                    got = (pv.get('licence_tag'), pv.get('model'), runner.get('prereg_sha256'))
                    want = tuple(self.pins_set[k] for k in ('LICENCE_TAG_R3A', 'ORACLE_MODEL_R3A', 'PREREG_R3A_SHA256'))
                    if got != want:
                        return harness('pins', 'the written record does not carry the pins file\'s values')
                try:
                    rsha = self._record_sha(rec)
                except JobError as e:
                    return harness('writer', e)
                out.update(outcome='written', record_sha256=rsha, final_front=runner.get('final_front'))
                self.soft_run = 0
                self.counts['written'] += 1
                self._line(out)
                return EXIT_DONE
        if cls == 'void':
            out.update(outcome='void', reason=self._scrub(why, hdri | hdri_ids(res.get('server_calls')), 200))
            self.counts['void'] += 1
            self._line(out)
            return EXIT_DONE
        if cls == 'refused':
            out.update(outcome='refused', reason=self._scrub(why, hdri, 200))
            k = why.split(':', 1)[0]
            self.counts['refused'][k] = self.counts['refused'].get(k, 0) + 1
            self._line(out)
            return EXIT_DONE
        return harness('result', why)

    def _record_sha(self, rec):
        """The sha256 of the line the writer just wrote (keep_time's record_sha256: the line without its newline),
        checked to be this record's."""
        with open(os.path.join(self.out_dir, self.run_id, 'records.jsonl'), 'rb') as f:
            data = f.read()
        last = data.rstrip(b'\n').rsplit(b'\n', 1)[-1]
        if json.loads(last) != json.loads(json.dumps(rec)):
            raise JobError('the last line of records.jsonl is not the record the writer returned')
        return sha256_bytes(last)


MIN_FREE_ENV = 'CHARGEN_JOB_MIN_FREE_GIB'   # a planned stop (not a failure) before an episode under this much memory


def min_free_gib():
    try:
        return float(os.environ.get(MIN_FREE_ENV, '4'))
    except ValueError:
        return 4.0


def mem_available_gib():
    try:
        with open('/proc/meminfo') as f:
            return int(next(x for x in f if x.startswith('MemAvailable')).split()[1]) / 1048576
    except (OSError, StopIteration, ValueError, IndexError):
        return None


def child_pids(pid):
    out = []
    for d in os.listdir('/proc'):
        if d.isdigit():
            try:
                with open(f'/proc/{d}/stat') as f:
                    if int(f.read().rsplit(')', 1)[1].split()[1]) == pid:
                        out.append(int(d))
            except (OSError, ValueError, IndexError):
                pass
    return out


def pool_shutdown(pool):
    """Stop the batch's pooled scene workers (backend.pool_shutdown's rule, without importing the backend here): each
    entry's process is signalled only while it is the same process (pid and /proc start time), then its folder goes."""
    if not pool or pool.lower() in ('0', 'off') or not os.path.isdir(pool):
        return 0
    n = 0
    for name in sorted(os.listdir(pool)):
        d = os.path.join(pool, name)
        try:
            with open(os.path.join(d, 'pid.json')) as f:
                ent = json.load(f)
            with open(f'/proc/{int(ent["pid"])}/stat') as f:
                st = int(f.read().rsplit(')', 1)[1].split()[19])
            if st == ent['start_time']:
                os.killpg(int(ent['pid']), signal.SIGTERM)
                n += 1
        except (OSError, ValueError, KeyError, IndexError):
            pass
        shutil.rmtree(d, ignore_errors=True)
    return n


def main(argv=None, box=False):
    """The CLI (laptop runs: the plan's explicit template). box: box_entry's call (the template from
    CHARGEN_BOX_TEMPLATE)."""
    ap = argparse.ArgumentParser(prog='r3a_dataset_job.py')
    ap.add_argument('--batch', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--stage-root', required=True, help='this machine\'s stage root (the laptop: the plan\'s)')
    ap.add_argument('--budget-s', type=float, default=None)
    ap.add_argument('--tokenizer', default=DEFAULT_TOKENIZER)
    a = ap.parse_args(argv)
    install_hook()                                 # S7: R-1 in the job process too
    if _under(a.out, ROOT):
        raise SystemExit('--out lies outside the repository (records are per-person data)')
    if not box:                                    # M3: a laptop job writes records, images, logs on D: only
        why = data_root_problem(a.out)
        if why:
            raise SystemExit(f'--out: {why}')
    if not os.path.isabs(a.stage_root):
        raise SystemExit('--stage-root is an absolute path')
    # R3b pool: one Blender for the whole batch unless CHARGEN_WORKER_POOL=off (scene_server/backend.py
    # POOL_ENV); the job's own folder by default, stopped when the batch ends.
    base = os.environ.get('CHARGEN_SESSION_BASE') or tempfile.gettempdir()
    pool = os.environ.get('CHARGEN_WORKER_POOL')
    if pool is None:
        pool = os.environ['CHARGEN_WORKER_POOL'] = tempfile.mkdtemp(prefix='cg-pool-', dir=base)
    # R3b (the coordinator's ruling): the one-episode lock is per job, not per container, so N jobs run side
    # by side on one box, each with its own Blender, session base and output folder. The lock file is this job's own
    # (the sandbox reads CHARGEN_BOX_LOCK when the scene process imports it). CHARGEN_JOB_LOCK=container keeps the
    # container-wide lock of the environment.
    if os.environ.get('CHARGEN_JOB_LOCK') != 'container':
        os.environ['CHARGEN_BOX_LOCK'] = os.path.join(tempfile.mkdtemp(prefix='cg-job-', dir=base), 'episode.lock')
    job = Job(a.batch, a.out, a.stage_root, budget_s=a.budget_s, tokenizer=a.tokenizer, box=box)

    def _term(signum, _frame):                     # TERM stops the job now: its pooled Blender, its children, itself
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        try:
            pool_shutdown(pool)
            for c in child_pids(os.getpid()):
                try:
                    os.kill(c, signal.SIGTERM)
                except OSError:
                    pass
        finally:
            os._exit(128 + signum)
    signal.signal(signal.SIGTERM, _term)
    try:
        code = job.run()
    finally:
        pool_shutdown(pool)
    print(json.dumps({'exit': code, 'counts': job.counts, 'harness': (job.harness or {}).get('kind')}))
    return code


def box_entry(argv=None):
    """L1a box_job's entry, called as box_job calls it: entry(list(ARGS)) (one list). Exit 0 also for a harness stop
    (job_report.harness says so); a planned stop raises PlannedStop (box_job's exit 10). A box job: RunConfig.template
    is env[CHARGEN_BOX_TEMPLATE] (L1a patch 5; no default, unset refuses)."""
    if not (isinstance(argv, list) and all(isinstance(x, str) for x in argv)):
        raise TypeError('box_job calls the entry with one list of str arguments')
    install_hook()
    code = main(list(argv), box=True)
    if code == EXIT_PLANNED:
        raise PlannedStop('the batch stopped before an episode (stop file or hold budget)')
    return {'exit': code}


if __name__ == '__main__':
    sys.exit(main())
