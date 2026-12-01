"""R3a dataset mode, the laptop side: the 250 arm's plan, schedule, ingest, keep chain, stops and
manifests. The design note p26b_design_1136 as ruled 17 Nov (F1-F7, Q1-Q11, the light words, rule 'e', the dry-run
markers, ORACLE_MODEL_R3A, P24c's start form, L2a's names); R3a rulings R-1, R-2, R-5, R-10; PREREG_R3a sections 3, 5,
7, 8 and 11.

What it does. The plan pins every input (R2g-a's two task lists, the people and pool G14 gates, the target table, the
eval shot, the staged tree, the R3a pins with each one's provisional flag, oracle_r2 and its model string, the class
weights) and builds every episode's item on the laptop, once: R2g-a's families_r3a.episode for a small row, a full
slot as generate_full listed it. Every item goes through the job's own start adapter and spec check and every policy is
built (OraclePolicy for each full task) before any box time (fail closed). next_batch hands out about 12 tasks for a
box (or the laptop's dry run); runner/r3a_dataset_job.py runs them with oracle_r2 as the policy on the real server.
ingest takes a batch's fetched output back byte for byte and keep_chain runs the keep chain on each written record, in
this order (the adult read last, so it is spent only on a record that would otherwise be kept):

    the job's classes (harness, void, refused, written) -> R2i-a's keep_problems rules a, b, c (refused:failed_turn,
    refused:rebuild, refused:export) -> n_tokens = R2i-a's record_tokens -> KeepRun.offer (C13 sees rule 'e':
    refused:c13) -> dispatch, collect, run_pass (the adult read; L1c) -> admitted() = kept

Nothing here reads a reward, a k, a gain, a timing or a label (the job sets no reward; a test changes every reward and
timing value and finds the same decisions). No curation: a record is never edited, re-serialized, re-ordered,
filtered or chosen; rows drop only for the enumerated reasons; only a void re-runs, at the same seed and spec (at
most VOID_RERUNS times; a third void holds the run and ends the task 'void:cap': it never runs again, select_kept
sees it as 'void', its slot falls to a spare, and a release acknowledges it and the void level; M1, 18 Nov). One hold
caps every pending task over the cap in that ingest, runnable() never returns one whatever the holds say, and a
journal line that cannot apply leaves memory as the journal (M1-bis, final check 18 Nov).

Re-runs (ruled 17 Nov 17:5x). A refused start (the job's void with reason 'start_refused') is a void: re-run like any,
counted in the void rate. An oracle_failed attempt whose outcome line carries a refusal (a call returned ok False) is
re-run once as 'oracle_rerun' before a second failure counts the drop as now; oracle re-runs count toward a task's
VOID_RERUNS cap but stay out of the pooled void rate (reported on their own line). More than LIBRARY_STOP
skin-library refusals in one run stop it ('library': a disk or library fault, not a blip): each outcome line carries
the job's library_hits, its count of LIBRARY_REFUSAL over the attempt's whole turn log and start, matched on the full
texts (S8). The manifest and the dry report count 'start_voids' and 'oracle_reruns', each with how the next attempt ended.
The jobs' detail logs (jobs/<run>.b<k>/tasks/<task>.a<n>/details.jsonl, scrubbed on the box) are copied with the
job's files and never read into a record or a report. No nested 2,500 prefixes: the plan refuses an arm other than 250
and a split other than the plan kind's (train; dev for the dry run).

Quotas and spares (PREREG section 3; R2g-a's mix; select_kept is the one owner of the keep rule): one quota key per
R3A_MIX row (families_r3a.fam_key, want mix_want(split)) plus 'full_episode' (FULL_SPLITS[split]['n']). A key's rows
run in index order (its listed rows, then its spares); a task starts only while kept + in flight < want (in flight:
batched and not ingested, written and not offered, or queued for the adult read), so a key never overshoots; a dropped
row frees the key's next row; a key whose rows run out stops alone (reported short). At close the kept set must equal
families_r3a.select_kept(the pinned lists, outcomes) (else a harness stop).

Outcomes (select_kept's vocabulary): kept | refused:<reason> | void (its last attempt was void and it never ran
again) | pre_run:<reason> (refused at plan time: a person or start R2g-a's episode() refuses) | not_run (its key
filled first) | stopped (its key or the run stopped first). keep rate = kept / tasks that ended non-void.

Stops and holds. Every path stops on a harness fault (PREREG section 5): the job's report, a record that disagrees
with its outcome line, a changed input, a KeepError, a keep_time hold or stop, a journal line that does not replay, a
fetched file not at its sha256, a dry-run marker on a production record or none on a dry-run record, a rule-'e'
record that offer() still queues. A stop is write-once (journal, then <root>/stop.json); every entry point checks it
first. A hold (the C13 latch: ruling 6; a third void of a task: ruling 7; a pooled void rate over 5 %) refuses
next_batch, ingest and the keep chain until release(dated ruling). A release of a void-rate hold acknowledges the
counted voids at that moment, and only a new void holds again; a dry run reports the rate only below
DRY_REPORT_ONLY_N written episodes (S4). The per-stratum Fisher flag is reported only.

Storage (L2a's names). The journal is append-only JSONL on ext4 (<state_root>/<dataset_run_id>/dataset.jsonl:
ids, sha256s, counts, outcome classes and fixed reason codes; never a record, an image, a judge number or a box's
words: M2, 18 Nov, a box text rides there only as its sha256, and the texts live in the D: copies of the jobs'
outcomes; a stop prints its kind, the laptop's words and the text's sha256). The dataset root on D:
(strictly under /data/chargen_data) holds: plan.json, items.jsonl, run_log.jsonl (one row per run ID {run_id, model,
seed, world, mode, out_root = the root}; keep_time's run log), batches/<run>.b<k>/, <run>.b<k>/ (records.jsonl,
images/, report.json: byte-equal to the fetch), jobs/<run>.b<k>/ (the job's outcomes and report), box_run_log/,
keep/ (keep_time's data root), outcome_log.jsonl and kept_manifest.json (write-once, at close), dry_report.json (dry
runs), stop.json.

Shot records (P24c's form). run_config.shot_records is {path, sha256} of the stage's
shots/shot_records.jsonl (r3a_dataset_prep: the released refs' rows from their render folders); the plan checks it at
its sha256 under the stage root, refuses a line that is not P24c's row form or an image twice, and refuses a full task
whose ref has no row (its image_sha256 and image_id); the box bundle carries it and the job hands it to RunConfig. The
records name HDRIs: never printed.

Run IDs. A production dataset run is 'r3a-ds250-<name>', the dry run 'r3a-dry-<name>'; a box batch's records carry
'<run>.b<k>' (keep_time's Q3 form). The ledger's claim run ID of a block is never one of them and never reaches a
batch, a record or a log.

Dry run: an 'r3a-dry-' run ID, every spec's meta.block the r3a_dev block, RunConfig(dry_run=True) so
every record carries meta.runner.dry_run True; not_for_training on plan.json, kept_manifest.json and dry_report.json,
never on a record. A production plan refuses all three markers, a provisional pin and an unfrozen oracle.
"""
import argparse
import collections
import copy
import datetime
import json
import math
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if __package__:
    from . import r3a_dataset_job as J
else:                                                    # the CLI by path
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    import runner.r3a_dataset_job as J

VERSION = 'r3a_dataset v1'
ARM = 250
FULL_KEY = 'full_episode'
R3A_DEV_BLOCK = 'dev30625-dev30649'   # the pin patch: the v2 dev block (was dev30600-dev30624)
PLAN_SPLIT = {False: 'train', True: 'dev'}
BATCH_SIZE = 12
VOID_RERUNS = 2
VOID_STOP_RATE = 0.05
VOID_MIN_N = 20                    # below it, a second counted void holds (C13's small-n form)
DRY_REPORT_ONLY_N = 20             # S4: a dry run's void-rate hold is report-only below this many written
VOID_CAP = 'void:cap'              # M1: a task over the cap ends final, class void (select_kept sees 'void')
LIBRARY_STOP = 3                   # more library-type refusals than this in one run stop it (ruled 17 Nov 17:5x)
RERUN = 'oracle_rerun'             # an oracle task's one re-run after a refused call (an attempt class)
FAILED_TURN_MAX = 0.05             # the dry run's failed_turn rate: over it the coordinator rules on masking (reported)
RETRY_SHARE_MAX = 0.05             # written episodes with oracle retries: over it, stop and report (reported)
FISHER_POINTS, FISHER_P = 0.02, 0.01
TOKEN_BOUND = 16_000               # C13's bound (oracle_r2.C13Counter; R2i-a's rule e)
SHOT_ROW_KEYS = ('image_sha256', 'person_id', 'record', 'shot')          # P24c's shot_records row (r3a_render's)
TASK_IN_KEYS = ('family', 'recovery', 'env')                             # runner/records.py TASK_IN_KEYS
SYNTHETIC_MARK = 'SYNTHETIC'              # a synthetic test list's name holds it (test_list_pin)
RUN_RE = {False: re.compile(r'^r3a-ds250-[A-Za-z0-9][A-Za-z0-9._-]{0,90}$'),
          True: re.compile(r'^r3a-dry-[A-Za-z0-9][A-Za-z0-9._-]{0,90}$')}
ITEM_KEYS = ('index', 'kind', 'oracle', 'quota_key', 'runner', 'seed', 'spare', 'spec', 'start', 'task', 'task_id')
FULL_ENTRY_KEYS = ('index', 'oracle', 'runner', 'spare', 'spec', 'split', 'start', 'task')   # generate_full's
PIN_NAMES = ('PREREG_R3A_SHA256', 'LICENCE_TAG_R3A', 'SYSTEM_PINS_R3A', 'ORACLE_MODEL_R3A')  # may be provisional (dry)
PIN_RECORDED = PIN_NAMES + ('K_TABLE_R3A_SHA256', 'EVAL_SHOT_R3A_SHA256')
INPUT_KEYS = ('arm', 'avoid', 'class_weights', 'dataset_run_id', 'dry_run', 'eval_shot', 'expected_s', 'extra_pins',
              'keep', 'people_g14', 'pool_g14', 'provisional', 'root', 'run_config', 'seed', 'source', 'split', 'stage',
              'target_table', 'task_lists')
AVOID_KEYS = ('n', 'path', 'sha256')               # lists.json's avoid pin (S5: the test list must be it)
PID_RE = re.compile(r'^dev(\d{5})$')
SOURCE_KEYS = ('ledger_path', 'runid_file')          # R2g-a's small-row source (P26a's Ledger reads the run ID file)
KEEP_INPUT_KEYS = ('generator_pin', 'ledger_path', 'mirror_root', 'pins', 'state_root')
KEEP_RULES = {'a': 'failed_turn', 'b': 'rebuild', 'c': 'export'}      # rule 'e' goes through offer()
NOT_FOR_TRAINING = 'dry run: not for training (ruled 17 Nov; its records carry the dry-run markers, never a stamp)'
PLAN, ITEMS, RUN_LOG, OUTCOME_LOG, MANIFEST, STOP, DRY_REPORT = 'plan.json', 'items.jsonl', 'run_log.jsonl', \
    'outcome_log.jsonl', 'kept_manifest.json', 'stop.json', 'dry_report.json'
JOURNAL = 'dataset.jsonl'
CLASS_WEIGHTS_FILE = os.path.join(HERE, 'data', 'r3a_class_weights.json')   # ruling Q9's assertion pin
WEIGHT_NAMES = ('CLASS_WEIGHTS', 'STUDIO_HDRI_P', 'STUDIO_RIGS')            # mh_env/env_draw's env draw weights
WEIGHTS_VERSION = 'r3a_class_weights v1'
EVENTS = ('plan', 'batch', 'ingest', 'keep', 'adult', 'hold', 'release', 'stop', 'close')


class DatasetError(RuntimeError):
    """Refused: nothing changed (a malformed input, a missing pin, a refused call order)."""


class HarnessStop(RuntimeError):
    """The dataset run is stopped (harness fault); the stop record is written."""


def now_utc():
    return datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0).isoformat()


canon, sha_of, sha256_bytes, sha256_file = J.canon, J.sha_of, J.sha256_bytes, J.sha256_file


# ------------------------------------------------------------------------------------------------ R-1
LABEL_KINDS, BLOCKED, label_kind, install_hook = J.LABEL_KINDS, J.BLOCKED, J.label_kind, J.install_hook   # S7


REASON_CODES = ('no_submit', 'rebuild_differs', 'rebuild_failed', 'final_front', 'guard') + J.WRITER_DROPS
ORACLE_FAILED_RE = re.compile(r'^oracle_failed:[a-z0-9_]{1,40}$')
ENDED_INSIDE = 'the job ended inside the episode'          # the laptop's own void text (no box text)
KIND_RE = re.compile(r'^[a-z_]{1,24}$')                    # a job report's harness kind (S2)


def report_problem(rep):
    """S2: None when a fetched job report has the job's form (checked before anything reads it), else why."""
    if not isinstance(rep, dict):
        return 'not an object'
    ex, h, files = rep.get('exit'), rep.get('harness'), rep.get('files')
    if type(ex) is not int or ex not in (J.EXIT_DONE, J.EXIT_PLANNED, J.EXIT_HARNESS):
        return 'its exit is not 0, 10 or 12'
    if h is not None and not (isinstance(h, dict) and set(h) == {'kind', 'why'} and isinstance(h['kind'], str)
                              and KIND_RE.fullmatch(h['kind']) and isinstance(h['why'], str)):
        return 'its harness is not None or {kind, why} (strings)'
    if (ex == J.EXIT_HARNESS) != (h is not None):
        return 'exit 12 and a harness entry go together'
    if not (isinstance(files, dict) and all(isinstance(k, str) and isinstance(v, str) and J.SHA_RE.fullmatch(v)
                                            for k, v in files.items())):
        return 'its files are not {path: sha256}'
    return None


def shown_name(rel, run_id, tasks=()):
    """A fetched name in a refusal or stop text (coordinator 18 Nov, after M2): a name the job writes for this batch
    plain, any other only as its sha256[:12] and its length (a box could name a file after anything)."""
    jd = J.JOB_DIR
    fixed = {'.', jd, run_id, os.path.join(jd, J.OUTCOMES), os.path.join(jd, J.JOB_RUN_LOG), os.path.join(jd, J.JOB_REPORT),
             os.path.join(jd, J.STOP_FILE), os.path.join(jd, J.TASKS_DIR), os.path.join(run_id, 'records.jsonl'),
             os.path.join(run_id, 'report.json'), os.path.join(run_id, 'images')}
    for tid, att in tasks:
        td = os.path.join(jd, J.TASKS_DIR, J.task_dir_name({'task_id': tid, 'attempt': att}))
        fixed |= {td, os.path.join(td, J.DETAILS_NAME), os.path.join(td, J.DETAILS_RAW)}
    if rel in fixed:
        return rel
    return f'<a fetched name: sha256 {sha256_bytes(os.fsencode(rel))[:12]}, {len(rel)} characters>'


def reason_code(cls, reason):
    """M2: the fixed code the ext4 journal keeps for an attempt's reason (the text stays on D:)."""
    if cls in ('written', 'unstarted') or reason is None:
        return None
    if cls in ('void', 'cut'):
        return J.START_VOID if reason == J.START_VOID else 'infra' if reason.startswith('infra: ') else \
            'ended_inside' if reason == ENDED_INSIDE else 'void'
    if cls in ('refused', RERUN):
        return reason if reason in REASON_CODES or ORACLE_FAILED_RE.fullmatch(reason) else 'other'
    return 'harness'


def front_form_ok(ff):
    """A written outcome's final_front before it is journalled (final check NIT): exactly {sha256, size [w, h]}."""
    return (isinstance(ff, dict) and set(ff) == {'sha256', 'size'} and isinstance(ff['sha256'], str)
            and bool(J.SHA_RE.fullmatch(ff['sha256'])) and isinstance(ff['size'], list) and len(ff['size']) == 2
            and all(type(x) is int and x > 0 for x in ff['size']))


def text_sha(reason, refusal):
    """The sha256 of an attempt's box texts ({reason, refusal}, canonical), or None when it has none."""
    if reason is None and refusal is None:
        return None
    return sha256_bytes(canon({'reason': reason, 'refusal': refusal}).encode('utf-8'))


LABEL_KEYS = ('age',)            # R-1: a person label key; no R3a face record carries one


def label_key_hits(obj, depth=0):
    """Keys in LABEL_KEYS at any depth (R-1: no R3a face record carries one); a nesting past 64 counts as one."""
    if depth > 64:
        return 1
    if isinstance(obj, dict):
        return sum((k in LABEL_KEYS) + label_key_hits(v, depth + 1) for k, v in obj.items())
    if isinstance(obj, list):
        return sum(label_key_hits(v, depth + 1) for v in obj)
    return 0


# ------------------------------------------------------------------------------------------------ files
def write_once(path, data):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644)
    with os.fdopen(fd, 'wb') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


def append_line(path, obj):
    with open(path, 'a', encoding='utf-8') as f:
        f.write(canon(obj) + '\n')
        f.flush()
        os.fsync(f.fileno())


data_root_problem = J.data_root_problem          # M3: one rule for the driver and a laptop job (J's D: constants)


def state_root_problem(path):
    rp = os.path.realpath(path)
    if not os.path.isabs(path) or rp.startswith('/mnt/') or rp.startswith(os.path.realpath(ROOT) + os.sep):
        return 'the dataset journal is on the laptop\'s ext4 disk, outside the repository'
    return None


def read_lines(path):
    """The lines of a JSONL file without their newlines (a torn last line refuses)."""
    with open(path, 'rb') as f:
        data = f.read()
    if data and not data.endswith(b'\n'):
        raise DatasetError(f'{os.path.basename(path)}: the last line is torn')
    return [ln for ln in data.split(b'\n') if ln]


def file_pin(pin, what, under=None):
    """{path, sha256} of a pinned regular file (not a link), checked at its sha256 (and under a root when given)."""
    if not (isinstance(pin, dict) and set(pin) == {'path', 'sha256'} and isinstance(pin['path'], str)
            and os.path.isabs(pin['path']) and isinstance(pin['sha256'], str) and J.SHA_RE.fullmatch(pin['sha256'])):
        raise DatasetError(f'{what}: {{path (absolute), sha256}}')
    p = pin['path']
    if os.path.islink(p) or not os.path.isfile(p):
        raise DatasetError(f'{what}: not a regular file')
    if sha256_file(p) != pin['sha256']:
        raise DatasetError(f'{what}: not at its pinned sha256')
    if under is not None and not J._under(p, under):
        raise DatasetError(f'{what}: an episode opens it, so it lies under the stage root')
    return {'path': p, 'sha256': pin['sha256']}


# ------------------------------------------------------------------------------------------------ class weights
def draw_weights():
    """The env draw's own weights now ({name: value} of WEIGHT_NAMES), read from mh_env/env_draw.py as the draw loads
    it (r3a_target.dep): the code the draw runs, never a copy."""
    ED = J.runner_mod('r3a_target').dep('env_draw')
    return {k: copy.deepcopy(getattr(ED, k)) for k in WEIGHT_NAMES}


def weights_problem(path, now):
    """None when the class-weights pin file holds exactly the draw code's weights (now: draw_weights()), else why
    (ruling Q9: an assertion pin; the draw code is never edited, so the draws stay byte-identical)."""
    try:
        with open(path, 'rb') as f:
            d = json.loads(f.read())
    except (OSError, ValueError):
        return 'the class-weights pin does not read as JSON'
    if not (isinstance(d, dict) and d.get('version') == WEIGHTS_VERSION and d.get('source') == 'mh_env/env_draw.py'
            and isinstance(d.get('weights'), dict) and tuple(sorted(d['weights'])) == WEIGHT_NAMES):
        return f'the class-weights pin is {WEIGHTS_VERSION} of mh_env/env_draw.py with exactly {WEIGHT_NAMES}'
    if json.dumps(d['weights'], sort_keys=True) != json.dumps(now, sort_keys=True):
        return 'the env draw\'s weights are not the pinned class weights (ruling Q9: the draw code changed)'
    return None


# ------------------------------------------------------------------------------------------------ quotas and items
def quota_of(F, split, kinds):
    """{quota key: want}: R3A_MIX's mix_want per small key and FULL_SPLITS' n for the full key (the kinds present)."""
    q = {}
    if 'full' in kinds:
        q[FULL_KEY] = F.FULL_SPLITS[split]['n']
    if 'small' in kinds:
        for f, r, v, n, _sp, nt in F.R3A_MIX:
            q[F.fam_key(f, r, v)] = F.mix_want(split, n, nt)
    return q


def build_items(F, split, small_rows, full_entries, episode_fn, refused_types=()):
    """(items in task-list order: the full slots, then the small rows; pre_run {task_id: reason}). episode_fn(row) ->
    R2g-a's {spec, task, oracle, runner, start} (families_r3a.episode bound to its source); a row whose person or
    start it refuses (refused_types) is a pre-run drop with its item's spec None."""
    items, pre = [], {}
    for e in full_entries:
        if not isinstance(e, dict) or tuple(sorted(e)) != FULL_ENTRY_KEYS:
            raise DatasetError(f'a full slot holds exactly {FULL_ENTRY_KEYS} (generate_full)')
        if e['split'] != split:
            raise DatasetError(f'a full slot of split {str(e["split"])[:12]!r} in a {split} plan')
        start = e['start']
        items.append({'task_id': e['spec']['task_id'], 'kind': 'full', 'quota_key': FULL_KEY, 'index': e['index'],
                      'spare': e['spare'], 'seed': start.get('seed') if isinstance(start, dict) else None,
                      'spec': e['spec'], 'task': e['task'], 'oracle': e['oracle'], 'runner': e['runner'],
                      'start': start})
    for row in small_rows:
        if not isinstance(row, dict) or 'spec' in row or row.get('split') != split:
            raise DatasetError(f'a small row (generate) of split {split}')
        try:
            ep = episode_fn(row)
        except tuple(refused_types) as e:
            pre[row['id']] = f'pre_run:{type(e).__name__}'
            ep = {'spec': None, 'task': None, 'oracle': None, 'runner': None, 'start': None}
        items.append({'task_id': row['id'], 'kind': 'small',
                      'quota_key': F.fam_key(row['family'], row['recovery'], row.get('variant')),
                      'index': row['index'], 'spare': row['spare'], 'seed': None, 'spec': ep['spec'],
                      'task': ep['task'], 'oracle': ep['oracle'], 'runner': ep['runner'], 'start': ep['start']})
    ids = [it['task_id'] for it in items]
    if len(set(ids)) != len(ids):
        raise DatasetError('a task is listed twice')
    return items, pre


def split_blocks(F, split):
    """N1: {kind: (block, lo, hi)} of split in R2g-a's tables (small: F.SPLITS, full: F.FULL_SPLITS); a table
    without them refuses (fail closed)."""
    out = {}
    for kind, name in (('small', 'SPLITS'), ('full', 'FULL_SPLITS')):
        tab = getattr(F, name, None)
        e = tab.get(split) if isinstance(tab, dict) else None
        if not (isinstance(e, dict) and isinstance(e.get('block'), str) and type(e.get('lo')) is int
                and type(e.get('hi')) is int):
            raise DatasetError(f'families_r3a.{name}[{split!r}] gives no block, lo and hi (N1: fail closed)')
        out[kind] = (e['block'], e['lo'], e['hi'])
    return out


def item_problems(it, rc, stage, dry, O, api, blocks=None):
    """Why an item may not run under this plan: the job's own start adapter and the runner's spec check on the spec it
    would run, the dry-run block rule, a production item's split block and person (N1; blocks: split_blocks), R-1, and
    the policy (OraclePolicy built; small_cells)."""
    out = []
    spec = it['spec']
    if spec is None:
        return out
    if label_key_hits(it):
        out.append('R-1: a label key')
    if spec.get('task_id') != it['task_id'] or spec.get('kind') != it['kind']:
        out.append('the spec is not the item\'s task or kind')
    blk = (spec.get('meta') or {}).get('block') if isinstance(spec.get('meta'), dict) else None
    if dry and blk != R3A_DEV_BLOCK:
        out.append('a dry-run item\'s meta.block is the r3a_dev block')
    if not dry and blk == R3A_DEV_BLOCK:
        out.append('a production item of the r3a_dev block (a dry-run marker)')
    if not dry:
        want = (blocks or {}).get(it['kind'])
        pid = (spec.get('meta') or {}).get('person_id') if isinstance(spec.get('meta'), dict) else None
        m = PID_RE.fullmatch(pid) if isinstance(pid, str) else None
        if want is None or blk != want[0]:
            out.append(f'a production {it["kind"]} item\'s meta.block is not its split\'s block (N1)')
        elif m is None or not want[1] <= int(m.group(1)) <= want[2]:
            out.append('a production item\'s person is not of its meta.block (N1)')
    if not isinstance(it['task'], dict) or it['task'].get('family') != spec.get('family') or \
            sorted(set(it['task']) - set(TASK_IN_KEYS)):
        out.append(f'the record task is not the spec\'s family on {TASK_IN_KEYS}')
    try:
        run_spec = J.start_adapter(it, rc, stage, stage['root'], 'r3a')
        out += [f'spec: {p}' for p in api.spec_problems(run_spec)]
    except J.JobError as e:
        out.append(f'start: {e}')
    try:
        J.OracleStep(it, bool(O.frozen_mode()), O)
    except Exception as e:                        # noqa: BLE001 - the policy refuses the task: the plan refuses it
        out.append(f'oracle_r2 refuses the task ({type(e).__name__}: {str(e)[:120]})')
    return out


def lists_items(task_lists):
    """R2g-a's pinned list items (the small rows, then the full entries), read at their sha256s."""
    out = []
    for k in ('small', 'full'):
        out += [json.loads(x) for x in read_lines(file_pin(task_lists[k], f'the {k} task list')['path'])]
    return out


# ------------------------------------------------------------------------------------------------ the plan
def shot_keys(path):
    """{(image_sha256, shot)} of the staged shot records (P24c's row form: exactly image_sha256, person_id, record,
    shot; canonical compact lines; image_sha256 unique). Raises DatasetError."""
    keys, shas = set(), set()
    for ln in read_lines(path):
        try:
            r = json.loads(ln)
        except ValueError:
            raise DatasetError('the shot records: a line is not JSON') from None
        if not isinstance(r, dict) or tuple(sorted(r)) != SHOT_ROW_KEYS or \
                json.dumps(r, sort_keys=True, separators=(',', ':')).encode('utf-8') != ln:
            raise DatasetError('the shot records: a line is not P24c\'s row form')
        if r['image_sha256'] in shas:
            raise DatasetError('the shot records hold an image sha256 twice')
        shas.add(r['image_sha256'])
        keys.add((r['image_sha256'], r['shot']))
    return keys


def test_list_pin(path, dry):
    """plan.json's test_list (R2i-a's TESTP pin): {path (absolute), sha256} of R2g-a's test-split small
    list, hashed from the bytes read here. A production plan requires one and refuses a synthetic list. A dry plan
    leaves the key out (None) unless it is given a list marked synthetic: SYNTHETIC in its file name and a non-empty
    'synthetic' string in every row."""
    if path is None:
        if not dry:
            raise DatasetError('a production plan pins R2g-a\'s test-split small list (--test-list; TESTP)')
        return None
    if not (isinstance(path, str) and os.path.isabs(path)) or os.path.islink(path) or not os.path.isfile(path):
        raise DatasetError('the test list is an absolute path to a regular file (not a link)')
    with open(path, 'rb') as f:
        data = f.read()
    try:
        rows = [json.loads(x) for x in data.split(b'\n') if x.strip()]
    except ValueError:
        raise DatasetError('the test list: a line is not JSON') from None
    if not rows or not all(isinstance(r, dict) for r in rows):
        raise DatasetError('the test list is a non-empty JSONL of objects')
    if any(r.get('split') != 'test' for r in rows):
        raise DatasetError('every test-list row is of split \'test\' (S5)')
    named = SYNTHETIC_MARK in os.path.basename(path)
    marked = [isinstance(r.get('synthetic'), str) and bool(r['synthetic'].strip()) for r in rows]
    if dry and not (named and all(marked)):
        raise DatasetError('a dry plan takes a test list only when it is marked synthetic (its name and every row)')
    if not dry and (named or any('synthetic' in r for r in rows)):
        raise DatasetError('a production plan takes no synthetic test list')
    return {'path': os.path.realpath(path), 'sha256': sha256_bytes(data)}


def make_plan(inp, F, O, TB, api, episode_fn, refused_types=(), pins=None, clock=now_utc, weights_now=None,
              pins_file=None, test_list=None):
    """(plan, items): the plan dict (not yet written) and its items. inp: the plan inputs (INPUT_KEYS; main()'s
    plan_inputs.json). pins: r3a_pins' values by name (PIN_RECORDED). pins_file (dry only): the
    coordinator's provisional pins folder's r3a_pins.py (r3a_dataset_job.load_pins_file); its five values replace
    pins, every PIN_NAMES entry must be listed provisional, and plan.json records {path, sha256, markers_sha256}.
    test_list: R2g-a's test-split small list's path (test_list_pin). weights_now: the env draw's weights (tests;
    default draw_weights()). Raises DatasetError (nothing written)."""
    install_hook()
    if not isinstance(inp, dict) or tuple(sorted(inp)) != INPUT_KEYS:
        raise DatasetError(f'the plan inputs are exactly {INPUT_KEYS}')
    dry = inp['dry_run']
    if not isinstance(dry, bool):
        raise DatasetError('dry_run is a bool')
    run = inp['dataset_run_id']
    if not (isinstance(run, str) and RUN_RE[dry].fullmatch(run)):
        raise DatasetError(f'a {"dry" if dry else "production"} dataset run ID is '
                           f'{"r3a-dry-" if dry else "r3a-ds250-"}<name> (and never a block claim run ID)')
    if inp['arm'] != ARM:
        raise DatasetError(f'arm {inp["arm"]}: dataset mode builds the {ARM} arm only (no nested 2,500)')
    split = PLAN_SPLIT[dry]
    if inp['split'] != split:
        raise DatasetError(f'a {"dry" if dry else "production"} plan runs split {split!r}, not {inp["split"]!r}')
    pins = dict(pins or {})
    prov = inp['provisional']
    if not (isinstance(prov, list) and set(prov) <= set(PIN_NAMES) and len(set(prov)) == len(prov)):
        raise DatasetError(f'provisional is a list of distinct names among {PIN_NAMES}')
    if prov and not dry:
        raise DatasetError('a production plan takes no provisional pin')
    tlp = test_list_pin(test_list, dry)
    pf = None
    if pins_file is not None:
        if not dry:
            raise DatasetError('a production plan takes no pins file (main\'s r3a_pins.py only)')
        if set(prov) != set(PIN_NAMES):
            raise DatasetError('a plan with a pins file lists every one of PIN_NAMES as provisional')
        try:
            vals, pf = J.load_pins_file(pins_file)
        except J.JobError as e:
            raise DatasetError(str(e)) from None
        pins = dict(pins, **vals)
    for k in PIN_NAMES:
        if pins.get(k) is None:
            raise DatasetError(f'r3a_pins.{k} is not pinned: mode r3a cannot run')
    if not dry:                                    # S6: main's own pin rules, before any box time
        probs = api.pins.pin_problems(dict(pins))
        if probs:
            raise DatasetError(f'r3a_pins.pin_problems: {"; ".join(probs)[:300]}')
    av = inp['avoid']
    if not (av is None or (isinstance(av, dict) and tuple(sorted(av)) == AVOID_KEYS
                           and isinstance(av['sha256'], str) and J.SHA_RE.fullmatch(av['sha256']))):
        raise DatasetError(f'avoid is None or lists.json\'s {{{", ".join(AVOID_KEYS)}}}')
    if not dry and av is None:
        raise DatasetError('a production plan\'s lists were built with --avoid (S5)')
    if av is not None and tlp is not None and tlp['sha256'] != av['sha256']:
        raise DatasetError('the test list is not the list its task lists avoided (lists.json\'s avoid sha256; S5)')
    ost = J.oracle_state(O, TB)
    model = J.model_of(ost['sha256'])
    if pins['ORACLE_MODEL_R3A'] != model:
        raise DatasetError('r3a_pins.ORACLE_MODEL_R3A is not oracle_r2:<sha8 of the oracle_r2.py loaded here>')
    if not dry and (not ost['frozen'] or ost['tables_standin']):
        raise DatasetError('a production plan needs oracle_r2 frozen with tables that are not stand-ins')
    root = inp['root']
    if not (isinstance(root, str) and os.path.isabs(root)):
        raise DatasetError('root is an absolute path')
    why = data_root_problem(root)
    if why:
        raise DatasetError(why)
    stage = copy.deepcopy(inp['stage'])
    try:
        J.check_stage(stage)
    except J.JobError as e:
        raise DatasetError(str(e)) from None
    if data_root_problem(os.path.join(stage['root'], 'x')):
        raise DatasetError(f'the stage root is {J.D_DATA} or a folder under it (the staged files are per-person data)')
    sroot = stage['root']
    tl = {k: file_pin(inp['task_lists'].get(k), f'the {k} task list') for k in ('full', 'small')} \
        if isinstance(inp['task_lists'], dict) and set(inp['task_lists']) == {'full', 'small'} else None
    if tl is None:
        raise DatasetError('task_lists is {full, small}')
    gates = {}
    for g in ('people_g14', 'pool_g14'):
        v = inp[g]
        if not (isinstance(v, dict) and set(v) == {'table', 'report'}):
            raise DatasetError(f'{g} is {{table, report}}')
        gates[g] = {k: file_pin(v[k], f'{g}.{k}', under=sroot) for k in ('table', 'report')}
    target_table = file_pin(inp['target_table'], 'the target table', under=sroot)
    eval_shot = file_pin(inp['eval_shot'], 'the eval shot', under=sroot)
    class_weights = file_pin(inp['class_weights'], 'the class-weights file')
    why = weights_problem(class_weights['path'], (weights_now or draw_weights)())
    if why:
        raise DatasetError(why)
    extra = {k: file_pin(v, f'extra pin {k}') for k, v in sorted((inp['extra_pins'] or {}).items())}
    rc = copy.deepcopy(inp['run_config'])
    if not isinstance(rc, dict) or {'dry_run', 'people_table', 'pool_table'} & set(rc):
        raise DatasetError('run_config never names dry_run (the plan\'s flag) or the gates (people_g14, pool_g14)')
    for p, g in (('people', 'people_g14'), ('pool', 'pool_g14')):
        rc[f'{p}_table'], rc[f'{p}_table_sha256'] = gates[g]['table']['path'], gates[g]['table']['sha256']
        rc[f'{p}_report'], rc[f'{p}_report_sha256'] = gates[g]['report']['path'], gates[g]['report']['sha256']
    try:
        rc_here = J.run_config({'run_config': rc, 'stage': stage, 'mode': 'r3a', 'dry_run': dry}, sroot)
    except J.JobError as e:
        raise DatasetError(f'the run config: {e}') from None
    if not (isinstance(inp['expected_s'], dict) and set(inp['expected_s']) == {'full', 'small'}
            and all(isinstance(v, (int, float)) and v > 0 for v in inp['expected_s'].values())):
        raise DatasetError('expected_s is {full, small} seconds')
    keep = inp['keep']
    if not (isinstance(keep, dict) and tuple(sorted(keep)) == KEEP_INPUT_KEYS):
        raise DatasetError(f'keep is exactly {KEEP_INPUT_KEYS}')
    src = inp['source']
    if not (isinstance(src, dict) and tuple(sorted(src)) == SOURCE_KEYS):
        raise DatasetError(f'source is exactly {SOURCE_KEYS}')
    ledgers = {}                                         # ruled 17 Nov: the block ledger's sha256 in plan.json
    for what, lp in (('source', src['ledger_path']), ('keep', keep['ledger_path'])):
        if not (isinstance(lp, str) and os.path.isabs(lp)):
            raise DatasetError(f'the {what} ledger_path is an absolute path')
        try:
            ledgers[what] = {'path': lp, 'sha256': sha256_file(lp)}
        except OSError:
            raise DatasetError(f'the {what} ledger cannot be read') from None
    try:
        code = J.code_shas()                       # S6: the job re-hashes its tree against these
    except OSError as e:
        raise DatasetError(f'a code file cannot be read ({type(e).__name__})') from None
    small_rows = [json.loads(x) for x in read_lines(tl['small']['path'])]
    full_entries = [json.loads(x) for x in read_lines(tl['full']['path'])]
    items, pre = build_items(F, split, small_rows, full_entries, episode_fn, refused_types)
    kinds = {it['kind'] for it in items}
    blocks = split_blocks(F, split)
    if set(stage['blocks']) - {blocks[k][0] for k in kinds}:
        raise DatasetError('a staged block is no block of the plan\'s split (N1)')
    quota = quota_of(F, split, kinds)
    if {it['quota_key'] for it in items} - set(quota) or set(quota) - {it['quota_key'] for it in items}:
        raise DatasetError('the task lists do not hold exactly the quota keys')
    try:                                          # R2g-a's own checks of the lists (spare marks, people, indexes)
        F.select_kept(small_rows + full_entries, {(r['id'] if 'spec' not in r else r['spec']['task_id']): 'not_run'
                                                  for r in small_rows + full_entries})
    except Exception as e:                        # noqa: BLE001 - BuildError: the lists are not R2g-a's
        raise DatasetError(f'select_kept refuses the lists: {type(e).__name__}: {str(e)[:200]}') from None
    bad = {}
    keys = shot_keys(rc_here['shot_records']['path'])
    for it in items:
        p = item_problems(it, rc_here, stage, dry, O, api, blocks)
        p += [f'ref {r.get("image_id")}: no shot record of its image (P24c\'s match and compare need it)'
              for r in (it.get('spec') or {}).get('refs') or []
              if not isinstance(r, dict) or (r.get('image_sha256'), r.get('image_id')) not in keys]
        if p:
            bad[it['task_id']] = p
    if bad:
        first = sorted(bad)[0]
        raise DatasetError(f'{len(bad)} task(s) refused by the plan checks; {first[:40]}: '
                           f'{"; ".join(bad[first])[:300]}')
    plan = {'version': VERSION, 'dataset_run_id': run, 'arm': ARM, 'split': split, 'dry_run': dry,
            'created_utc': clock(), 'root': root, 'model': model, 'seed': inp['seed'], 'mode': 'r3a',
            'licence_tag': pins['LICENCE_TAG_R3A'],
            'pins': {k: {'value': pins.get(k), 'provisional': k in prov or (pf is not None and k in J.PIN_FILE_NAMES)}
                     for k in PIN_RECORDED},
            'provisional': sorted(prov), 'pins_file': pf,
            'oracle': {'version': ost['version'], 'sha256': ost['sha256'], 'frozen': ost['frozen'],
                       'tables_standin': ost['tables_standin'], 'frozen_required': not dry},
            'task_lists': tl, 'people_g14': gates['people_g14'], 'pool_g14': gates['pool_g14'],
            'target_table': target_table, 'eval_shot': eval_shot, 'class_weights': class_weights,
            'extra_pins': extra, 'mix_sha256': F.mix_sha256(), 'stage': stage, 'run_config': rc, 'ledger': ledgers,
            'final_plan': {'eval_shot': [eval_shot['path'], eval_shot['sha256']],
                           'targets': [target_table['path'], target_table['sha256']]},
            'expected_s': dict(inp['expected_s']), 'keep': copy.deepcopy(keep), 'quota': quota, 'pre_run': pre,
            'tasks': [{'task_id': it['task_id'], 'kind': it['kind'], 'quota_key': it['quota_key'],
                       'index': it['index'], 'spare': it['spare'], 'item_sha256': sha_of(it)} for it in items],
            'blocked_label_opens': len(BLOCKED), 'avoid': copy.deepcopy(av), 'code': code}
    if tlp is not None:                               # R2i-a reads it; a dry plan without one leaves it out
        plan['test_list'] = tlp
    if dry:
        plan['not_for_training'] = NOT_FOR_TRAINING
    return plan, items


def write_plan(plan, items, state_root):
    """<root>/items.jsonl, then <root>/plan.json (write-once), then the journal's plan line. Returns plan.json's
    path."""
    root = plan['root']
    for why in (data_root_problem(root), state_root_problem(state_root)):
        if why:
            raise DatasetError(why)
    jdir = os.path.join(state_root, plan['dataset_run_id'])
    if os.path.lexists(os.path.join(jdir, JOURNAL)):
        raise DatasetError('the dataset run has a journal already (a dataset run ID is used once)')
    os.makedirs(root, exist_ok=True)
    lines = b''.join(canon(it).encode('utf-8') + b'\n' for it in items)
    write_once(os.path.join(root, ITEMS), lines)
    plan = dict(plan, items={'path': os.path.join(root, ITEMS), 'sha256': sha256_bytes(lines)})
    raw = json.dumps(plan, indent=1, sort_keys=True).encode('utf-8')
    write_once(os.path.join(root, PLAN), raw)
    os.makedirs(jdir, exist_ok=True)
    write_once(os.path.join(jdir, JOURNAL), (canon({'ev': 'plan', 'plan_sha256': sha256_bytes(raw),
                                                    'utc': now_utc()}) + '\n').encode('utf-8'))
    return os.path.join(root, PLAN)


# ------------------------------------------------------------------------------------------------ statistics
def fisher_p(a, b, c, d):
    """Two-sided Fisher exact p of [[a, b], [c, d]]: the tables at most as likely as the observed one, summed in
    order."""
    n1, n2, k = a + b, c + d, a + c
    n = n1 + n2
    if n == 0:
        return 1.0

    def pr(x):
        return math.comb(n1, x) * math.comb(n2, k - x) / math.comb(n, k)
    p0 = pr(a)
    total = 0.0
    for x in range(max(0, k - n2), min(k, n1) + 1):
        px = pr(x)
        if px <= p0 * (1 + 1e-9):
            total = total + px
    return min(1.0, total)


# ------------------------------------------------------------------------------------------------ the dataset run
class Dataset:
    """One dataset run: plan.json at its journal's pinned sha256, its items, its journal (replayed on open).
    r2i: R2i-a's {keep_problems(record) -> [(rule, why)], record_tokens(record) -> int} (loss_labels_r3a)."""

    def __init__(self, root, state_root, r2i=None):
        install_hook()
        self.root = os.path.abspath(root)
        for why in (data_root_problem(self.root), state_root_problem(state_root)):
            if why:
                raise DatasetError(why)
        with open(os.path.join(self.root, PLAN), 'rb') as f:
            raw = f.read()
        self.plan = json.loads(raw)
        self.plan_sha256 = sha256_bytes(raw)
        if self.plan.get('version') != VERSION or os.path.abspath(self.plan.get('root', '')) != self.root:
            raise DatasetError('plan.json is not this version\'s plan of this root')
        self.run = self.plan['dataset_run_id']
        self.dry = self.plan['dry_run']
        self.r2i = r2i
        self.jpath = os.path.join(state_root, self.run, JOURNAL)
        lines = read_lines(os.path.join(self.root, ITEMS))
        if sha256_bytes(b''.join(x + b'\n' for x in lines)) != self.plan['items']['sha256'] or \
                len(lines) != len(self.plan['tasks']):
            raise DatasetError('items.jsonl is not at the plan\'s sha256')
        self.items, self.pt = {}, {}
        for ln, t in zip(lines, self.plan['tasks']):
            if sha256_bytes(ln) != t['item_sha256']:
                raise DatasetError(f'item {t["task_id"][:40]} is not at the plan\'s sha256')
            self.items[t['task_id']] = json.loads(ln)
            self.pt[t['task_id']] = t
        self.order = [t['task_id'] for t in self.plan['tasks']]
        self._replay()
        if self.closed is None and self.stopped is None:
            self._check_ledgers('open')
            self._finish_batch()

    def _check_ledgers(self, when):
        """N3 (ruling 18:04 S3): the block ledgers are at plan.json's sha256s, at open and at close (else a stop)."""
        for what, led in sorted((self.plan.get('ledger') or {}).items()):
            try:
                h = sha256_file(led['path'])
            except OSError:
                h = None
            if h != led['sha256']:
                self.stop('ledger', f'the {what} ledger is not at the plan\'s sha256 ({when}; ruling 18:04 S3)')

    # ---- state
    def _reset(self):
        self.tasks = {tid: {'attempts': [], 'state': 'pending', 'outcome': None, 'record': None, 'offer': None,
                            'free': 0} for tid in self.order}
        for tid, why in self.plan['pre_run'].items():
            self.tasks[tid].update(state='final', outcome=why)
        self.batches, self.held, self.stopped, self.closed, self.stopped_keys = {}, None, None, None, {}
        self.latched_ack = set()                 # C13-latched strata a dated release acknowledged (ruling 6)
        self.cap_ack = set()                     # M1: void-capped tasks a dated release acknowledged
        self.void_ack = 0                        # S4: the counted voids a release of a void_rate hold acknowledged

    def _replay(self):
        self._reset()
        with open(self.jpath, 'rb') as f:
            data = f.read()
        if not data.endswith(b'\n'):
            raise HarnessStop('the dataset journal\'s last line is torn (fail closed)')
        for i, ln in enumerate(data.split(b'\n')[:-1], 1):
            try:
                self._apply(json.loads(ln), i)
            except HarnessStop:
                raise
            except Exception as e:                # noqa: BLE001 - a line that does not replay stops the run
                raise HarnessStop(f'journal line {i} does not replay ({type(e).__name__}: {str(e)[:120]})') from None

    def _apply(self, ev, i):
        kind = ev.get('ev')
        if kind not in EVENTS:
            raise DatasetError('an event of no known kind')
        if i == 1:
            if kind != 'plan' or ev.get('plan_sha256') != self.plan_sha256:
                raise HarnessStop('the journal\'s plan line is not plan.json\'s sha256 (a changed plan)')
            return
        if kind == 'plan':
            raise DatasetError('a second plan line')
        if self.closed is not None:
            raise DatasetError('an event after close')
        getattr(self, f'_ev_{kind}')(ev)

    def _ev_batch(self, ev):
        k = ev['k']
        if k in self.batches or k != len(self.batches) + 1 or ev['run_id'] != f'{self.run}.b{k}':
            raise DatasetError('batches are numbered 1, 2, ... once each, as <run>.b<k>')
        self.batches[k] = {'run_id': ev['run_id'], 'tasks': [tuple(x) for x in ev['tasks']], 'status': 'out',
                           'batch_sha256': ev['batch_sha256'], 'exit': None}
        for tid, att in ev['tasks']:
            t = self.tasks[tid]
            if t['state'] != 'pending' or att != len(t['attempts']) + 1:
                raise DatasetError(f'task {tid[:40]} batched out of turn')
            t['state'] = 'batched'
            t['attempts'].append({'k': k, 'class': None, 'reason': None, 'text_sha256': None, 'library': False,
                                  'library_hits': 0})

    def _ev_ingest(self, ev):
        b = self.batches[ev['k']]
        if b['status'] != 'out':
            raise DatasetError('a batch ingested twice')
        b['status'], b['exit'] = 'in', ev['exit']
        if [tuple(o[:2]) for o in ev['outcomes']] != b['tasks']:
            raise DatasetError('an ingest line that is not its batch\'s tasks')
        for tid, att, cls, reason, rsha, ff, tsha, hits in ev['outcomes']:
            t = self.tasks[tid]
            if type(hits) is not int or hits < 0:
                raise DatasetError('an outcome without its library_hits count')
            t['attempts'][att - 1].update({'class': cls, 'reason': reason, 'text_sha256': tsha, 'library': hits > 0,
                                           'library_hits': hits})
            if cls in ('unstarted', 'cut'):
                t['attempts'].pop()
                t['free'] += cls == 'cut'
                t['state'] = 'pending'
            elif cls in ('void', RERUN):
                t['state'] = 'pending'
            elif cls == 'refused':
                t['state'], t['outcome'] = 'final', f'refused:{reason}'
            elif cls == 'harness':
                t['state'], t['outcome'] = 'final', 'stopped'
            elif cls == 'written':
                nr = ev['retries'][tid]
                if type(nr) is not int or nr < 0:
                    raise DatasetError('a written outcome without its n_retries')
                t['state'] = 'written'
                t['record'] = {'run_id': b['run_id'], 'record_sha256': rsha, 'final_front': ff, 'n_retries': nr}
            else:
                raise DatasetError(f'an outcome class {str(cls)[:20]!r}')

    def _ev_keep(self, ev):
        t = self.tasks[ev['task_id']]
        if t['state'] != 'written':
            raise DatasetError('a keep line for a task with no written record')
        res = ev['result']
        t['offer'] = {'n_tokens': ev['n_tokens'], 'n': None, 'rules': ev.get('rules', [])}
        if res.startswith('refused:') or res == 'stopped':
            t['state'], t['outcome'] = 'final', res
        elif res == 'queued':
            t['state'] = 'queued'
        else:
            raise DatasetError(f'a keep result {res[:30]!r}')

    def _ev_adult(self, ev):
        for tid, res, n in ev['results']:
            t = self.tasks[tid]
            if t['state'] != 'queued' or res not in ('kept', 'refused:adult', 'stopped'):
                raise DatasetError('an adult result for a task not queued, or of no known kind')
            t['state'], t['outcome'] = 'final', res
            t['offer']['n'] = n

    def _ev_hold(self, ev):
        if self.held is not None:
            raise DatasetError('a hold while held')
        ids = []
        if ev['kind'] == 'void_cap':                   # M1: the capped tasks end final; spares take over
            ids = ev.get('task_ids')                   # M1-bis: every over-cap task of the ingest, checked before any
            if not (isinstance(ids, list) and ids and len(set(ids)) == len(ids)   # change (memory = journal)
                    and all(isinstance(x, str) and x in self.tasks for x in ids)):
                raise DatasetError('a void cap names its tasks (task_ids: distinct task ids)')
            if any(self.tasks[x]['state'] != 'pending' for x in ids):
                raise DatasetError('a void cap on a task that is not pending')
        self.held = {'kind': ev['kind'], 'why': ev['why'], 'strata': list(ev.get('strata') or []), 'task_ids': ids}
        for tid in ids:
            self.tasks[tid]['state'], self.tasks[tid]['outcome'] = 'final', VOID_CAP

    def _ev_release(self, ev):
        if self.held is None:
            raise DatasetError('a release with no hold')
        self.latched_ack |= set(self.held['strata'])
        if self.held['kind'] == 'void_cap':
            self.cap_ack |= set(self.held['task_ids'])
        if self.held['kind'] in ('void_rate', 'void_cap'):   # S4: this void level is acknowledged (a cap's too, final
            self.void_ack = self.void_counts()[0]            # check NIT); only a new void re-holds
        self.held = None
        for key in ev.get('stop_keys', []):
            self.stopped_keys[key] = ev['ruling'][:80]

    def _ev_stop(self, ev):
        if self.stopped is not None:
            raise DatasetError('a second stop line')
        self.stopped = {'kind': ev['kind'], 'why': ev['why'], 'text_sha256': ev.get('text_sha256')}

    def _ev_close(self, ev):
        self.closed = ev

    def _commit(self, ev):
        ev = dict(ev, utc=now_utc())
        n = len(read_lines(self.jpath)) + 1
        try:
            self._apply(json.loads(canon(ev)), n)   # applied first: a line that does not apply is never written
            append_line(self.jpath, ev)
        except BaseException:
            self._replay()                          # M1-bis: memory is the journal again (a half-applied line undone)
            raise

    # ---- stops and holds
    def stop(self, kind, why, text=None):
        """The dataset run's write-once stop (every path ends here on a harness fault): journal, then stop.json. why
        is the laptop's own words; text (a box's words: a job's harness why, an exception's text) goes nowhere but its
        sha256 (M2, 18 Nov: the journal, stop.json, HarnessStop and status carry the kind and the sha)."""
        tsha = None if text is None else sha256_bytes(str(text).encode('utf-8'))
        if self.stopped is None:
            self._commit({'ev': 'stop', 'kind': kind, 'why': str(why)[:300], 'text_sha256': tsha})
        p = os.path.join(self.root, STOP)
        if not os.path.lexists(p):
            write_once(p, json.dumps({'dataset_run_id': self.run, **self.stopped}, sort_keys=True).encode('utf-8'))
        raise HarnessStop(f'{kind}: {str(why)[:200]}' + (f' (text sha256 {tsha})' if tsha else ''))

    def hold(self, kind, why, strata=None, task_ids=None):
        if self.held is None and self.stopped is None:
            ev = {'ev': 'hold', 'kind': kind, 'why': str(why)[:300]}
            if strata:
                ev['strata'] = sorted(strata)
            if task_ids is not None:
                ev['task_ids'] = list(task_ids)
            self._commit(ev)

    def release(self, ruling, stop_keys=()):
        """A dated coordinator ruling releases a hold; stop_keys (quota keys) stop with it (a C13 latch's stratum)."""
        self._usable('release', allow_held=True)
        if not (isinstance(ruling, str) and re.search(r'20\d\d-\d\d-\d\d', ruling)):
            raise DatasetError('a release names a dated ruling (YYYY-MM-DD ...)')
        if self.held is None:
            raise DatasetError('nothing is held')
        if set(stop_keys) - set(self.plan['quota']):
            raise DatasetError('stop_keys are quota keys')
        self._commit({'ev': 'release', 'ruling': ruling, 'stop_keys': sorted(stop_keys)})

    def _usable(self, what, allow_held=False):
        if self.stopped is not None:
            raise HarnessStop(f'{what}: the dataset run is stopped ({self.stopped["kind"]})')
        if os.path.lexists(os.path.join(self.root, STOP)):
            raise HarnessStop(f'{what}: stop.json exists')
        if self.closed is not None:
            raise DatasetError(f'{what}: the dataset run is closed')
        if self.held is not None and not allow_held:
            raise DatasetError(f'{what}: the dataset run is held ({self.held["kind"]}); release(ruling) first')

    # ---- the schedule
    def key_counts(self):
        """{key: {want, kept, in_flight, pending}} (in flight: batched, written or queued)."""
        out = {k: {'want': n, 'kept': 0, 'in_flight': 0, 'pending': 0} for k, n in self.plan['quota'].items()}
        for tid in self.order:
            t, c = self.tasks[tid], out[self.pt[tid]['quota_key']]
            if t['outcome'] == 'kept':
                c['kept'] += 1
            elif t['state'] in ('batched', 'written', 'queued'):
                c['in_flight'] += 1
            elif t['state'] == 'pending':
                c['pending'] += 1
        return out

    def over_cap(self, tid):
        """M1: the task has had more than VOID_RERUNS voids and oracle re-runs (it never runs again)."""
        return sum(1 for a in self.tasks[tid]['attempts'] if a['class'] in ('void', RERUN)) > VOID_RERUNS

    def runnable(self):
        """The tasks that may start now, key by key in the plan's quota order, each key's pending rows in index order
        (a void is its key's earliest pending row), never past want - kept - in flight, and never a task over the void
        cap (M1-bis: fail closed, whatever the journal's holds say)."""
        cnt = self.key_counts()
        out = []
        for key in self.plan['quota']:
            if key in self.stopped_keys:
                continue
            c = cnt[key]
            room = c['want'] - c['kept'] - c['in_flight']
            rows = sorted((self.pt[tid] for tid in self.order if self.pt[tid]['quota_key'] == key
                           and self.tasks[tid]['state'] == 'pending' and not self.over_cap(tid)),
                          key=lambda r: r['index'])
            out += [r['task_id'] for r in rows[:max(0, room)]]
        return out

    def next_batch(self, size=BATCH_SIZE):
        """Write the next batch folder (batches/<run>.b<k>/: batch.json, items.jsonl) and journal it; None when no
        task can start now. Full tasks go first (they are the longest), then small, each in runnable() order."""
        self._usable('next_batch')
        run = self.runnable()
        todo = ([t for t in run if self.pt[t]['kind'] == 'full'] + [t for t in run if self.pt[t]['kind'] == 'small'])
        todo = todo[:size]
        if not todo:
            return None
        k = len(self.batches) + 1
        run_id = f'{self.run}.b{k}'
        d = os.path.join(self.root, 'batches', run_id)
        if os.path.lexists(d):
            raise DatasetError(f'{run_id}: its batch folder exists but the journal has no batch {k}')
        tmp = self._batch_tmp(run_id)
        if os.path.lexists(tmp):                    # N4: an orphan of a crash before its journal line: removed by name
            if os.path.islink(tmp) or not os.path.isdir(tmp) or set(os.listdir(tmp)) - {J.ITEMS_NAME, J.BATCH_NAME}:
                raise DatasetError(f'{run_id}: the orphan batch folder holds something else (not removed)')
            for n in (J.ITEMS_NAME, J.BATCH_NAME):
                if os.path.lexists(os.path.join(tmp, n)):
                    os.remove(os.path.join(tmp, n))
            os.rmdir(tmp)
        os.makedirs(tmp)
        tasks, lines = [], []
        for tid in todo:
            ln = canon(self.items[tid]).encode('utf-8')
            tasks.append({'task_id': tid, 'attempt': len(self.tasks[tid]['attempts']) + 1,
                          'item_sha256': sha256_bytes(ln)})
            lines.append(ln + b'\n')
        p = self.plan
        batch = {'version': J.VERSION, 'dataset_run_id': self.run, 'run_id': run_id, 'k': k, 'mode': p['mode'],
                 'dry_run': p['dry_run'], 'model': p['model'], 'seed': p['seed'], 'licence_tag': p['licence_tag'],
                 'plan_sha256': self.plan_sha256,
                 'oracle': {'version': p['oracle']['version'], 'sha256': p['oracle']['sha256'],
                            'frozen_required': p['oracle']['frozen_required']},
                 'run_config': p['run_config'], 'final_plan': p['final_plan'], 'stage': p['stage'], 'tasks': tasks,
                 'expected_s': p['expected_s'], 'pins_file': p['pins_file'], 'code': p['code']}
        raw = json.dumps(batch, indent=1, sort_keys=True).encode('utf-8')
        write_once(os.path.join(tmp, J.ITEMS_NAME), b''.join(lines))
        write_once(os.path.join(tmp, J.BATCH_NAME), raw)
        self._commit({'ev': 'batch', 'k': k, 'run_id': run_id, 'batch_sha256': sha256_bytes(raw),
                      'tasks': [[t['task_id'], t['attempt']] for t in tasks]})
        os.rename(tmp, d)
        return d

    def _batch_tmp(self, run_id):
        return os.path.join(self.root, 'batches', f'.{run_id}.part')

    def _finish_batch(self):
        """N4: a crash between the last batch's journal line and its rename leaves its folder under the temp name:
        renamed now when batch.json is at the journal's sha256 (else the run stops)."""
        if not self.batches:
            return
        b = self.batches[len(self.batches)]
        d, tmp = os.path.join(self.root, 'batches', b['run_id']), self._batch_tmp(b['run_id'])
        if os.path.lexists(d) or not os.path.lexists(tmp):
            return
        try:
            ok = not os.path.islink(tmp) and sha256_file(os.path.join(tmp, J.BATCH_NAME)) == b['batch_sha256']
        except OSError:
            ok = False
        if not ok:
            self.stop('batch', f'{b["run_id"]}: its batch folder is not at the journal\'s sha256')
        os.rename(tmp, d)

    def stage_list(self, k):
        """The files batch k opens by path on a box: [(laptop path, path relative to the stage root, sha256)] (the
        coordinator's bundle list; the job re-checks every one)."""
        b = self.batches[k]
        sroot = self.plan['stage']['root']
        out = {}

        def add(p, sha):
            if not J._under(p, sroot):
                raise DatasetError('a staged file outside the stage root')
            out[p] = (os.path.relpath(p, sroot), sha)
        rc = self.plan['run_config']
        for g in ('people', 'pool'):
            add(rc[f'{g}_table'], rc[f'{g}_table_sha256'])
            add(rc[f'{g}_report'], rc[f'{g}_report_sha256'])
        add(os.path.join(sroot, self.plan['stage']['pool_mean']), rc['start_face']['sha256'])
        add(rc['shot_records']['path'], rc['shot_records']['sha256'])
        for key in ('eval_shot', 'targets'):
            add(*self.plan['final_plan'][key])
        for tid, _att in b['tasks']:
            it = self.items[tid]
            for r in it['spec'].get('refs') or []:
                add(r['file'], r['image_sha256'])
            if it['kind'] == 'small':
                reg = it['start']['registry_entry'][it['spec']['meta']['person_id']]
                add(reg['path'], reg['sha256'])
        return sorted((p, rel, sha) for p, (rel, sha) in out.items())

    # ---- ingest
    def ingest(self, k, fetched, cut=False):
        """Batch k's fetched job output (the job's --out folder) back: check it, copy it under the root byte for byte,
        write the laptop run-log row, journal the outcomes. cut: the hold or the box ended inside an episode (a hold
        cut or a D: drop: the started attempt is free, not a void)."""
        self._usable('ingest')
        b = self.batches.get(k)
        if b is None or b['status'] != 'out':
            raise DatasetError(f'batch {k} is not out')
        fetched = os.path.abspath(fetched)
        try:                                      # S2: every check before the commit; anything raised stops the run
            outcomes, rep, files = self._check_fetch(b, fetched, cut)
            for o in outcomes:
                if o[2] == 'written':
                    self._record_matches(o[0], b['run_id'], o[6], o[5])
                if o[2] == 'refused' and o[3].startswith('oracle_failed:') and o[8] is not None and \
                        not any(a['class'] == RERUN for a in self.tasks[o[0]]['attempts']):
                    o[2] = RERUN                  # ruled 17 Nov 17:5x: one re-run before the drop counts
            self._copy_fetch(b['run_id'], fetched, files)
            self._run_log_row(b['run_id'], fetched)
        except HarnessStop:
            raise
        except DatasetError as e:
            self.stop('fetch', f'batch {k}: DatasetError: {e}')
        except Exception as e:                    # noqa: BLE001 - its text may be the box's: the sha only (M2)
            self.stop('fetch', f'batch {k}: {type(e).__name__}', text=str(e))
        self._commit({'ev': 'ingest', 'k': k, 'exit': (rep or {}).get('exit'),       # M2: codes, shas and counts only
                      'outcomes': [[o[0], o[1], o[2], reason_code(o[2], o[3]), o[4], o[5],
                                    None if o[3] == ENDED_INSIDE else text_sha(o[3], o[8]), o[9]] for o in outcomes],
                      'retries': {o[0]: o[7] for o in outcomes if o[2] == 'written'}})
        harness = [o for o in outcomes if o[2] == 'harness']
        if (rep or {}).get('harness') or harness:
            h = (rep or {}).get('harness') or {'kind': 'outcome', 'why': harness[0][3]}
            self.stop(f'job:{h["kind"]}', f'batch {k}: the job stopped (its words stay in jobs/{b["run_id"]}/ on D:)',
                      text=h['why'])
        n_lib = self.rerun_stats()['library_hits']
        if n_lib > LIBRARY_STOP:
            self.stop('library', f'{n_lib} skin-library refusals in this run\'s turn logs and starts (over '
                                 f'{LIBRARY_STOP}): a disk or library fault, not a blip')
        self._void_checks()

    def _check_fetch(self, b, fetched, cut):
        """[[task_id, attempt, class, reason, record_sha256, final_front, record, n_retries, refusal, library_hits]]
        after every check, the job report (None after a crash) and {relative path: sha256} of the fetched files. The job's files:
        outcomes, its run log and each attempt's scrubbed detail log (after a crash, no report: also a raw one, never
        copied)."""
        jd = os.path.join(fetched, J.JOB_DIR)
        rep_path = os.path.join(jd, J.JOB_REPORT)
        for p in (fetched, jd, os.path.join(fetched, b['run_id'])):      # S1: no linked folder is followed
            if os.path.islink(p):
                raise DatasetError(f'{os.path.relpath(p, fetched)}: a linked folder')
        have = {}
        for base, dirs, names in os.walk(fetched):
            for n in dirs:
                if os.path.islink(os.path.join(base, n)):
                    name = shown_name(os.path.relpath(os.path.join(base, n), fetched), b['run_id'], b['tasks'])
                    raise DatasetError(f'{name}: a linked folder')
            for n in names:
                p = os.path.join(base, n)
                rel = os.path.relpath(p, fetched)
                if os.path.islink(p) or not os.path.isfile(p):
                    raise DatasetError(f'{shown_name(rel, b["run_id"], b["tasks"])}: a link or not a file')
                if rel not in (os.path.join(J.JOB_DIR, J.JOB_REPORT), os.path.join(J.JOB_DIR, J.STOP_FILE)):
                    have[rel] = sha256_file(p)
        rep = None
        if os.path.isfile(rep_path):
            with open(rep_path, 'rb') as f:
                rep = json.loads(f.read())
            why = report_problem(rep)
            if why:
                raise DatasetError(f'the job report: {why}')
            if rep.get('run_id') != b['run_id'] or rep.get('version') != J.VERSION:
                raise DatasetError('the job report is another batch\'s or another version\'s')
            if rep.get('batch_sha256') != b['batch_sha256']:
                raise DatasetError('the job report is of another batch.json (its batch sha256; S3)')
            if rep['files'] != have:
                raise DatasetError('the fetched files are not the job report\'s (a file changed, is missing or extra)')
        details = {os.path.join(J.JOB_DIR, J.TASKS_DIR, J.task_dir_name({'task_id': tid, 'attempt': att}), n)
                   for tid, att in b['tasks'] for n in ((J.DETAILS_NAME,) if rep is not None else
                                                        (J.DETAILS_NAME, J.DETAILS_RAW))}
        for rel in have:
            top = rel.split(os.sep)[0]
            if top not in (b['run_id'], J.JOB_DIR) or (top == J.JOB_DIR and rel not in (
                    os.path.join(J.JOB_DIR, J.OUTCOMES), os.path.join(J.JOB_DIR, J.JOB_RUN_LOG)) and rel not in details):
                raise DatasetError(f'{shown_name(rel, b["run_id"], b["tasks"])}: not a file a job writes')
        op = os.path.join(jd, J.OUTCOMES)
        lines = [json.loads(x) for x in read_lines(op)] if os.path.isfile(op) else []
        want = dict(b['tasks'])
        started, ended = {}, {}
        for ln in lines:
            tid = ln.get('task_id') if isinstance(ln, dict) else None
            if tid not in want or type(ln.get('attempt')) is not int or ln.get('attempt') != want[tid] or \
                    ln.get('item_sha256') != sha256_bytes(canon(self.items[tid]).encode('utf-8')):
                raise DatasetError('an outcome line of another task, attempt or item')
            if ln.get('start') is True and tuple(sorted(ln)) == J.START_KEYS:
                if ln['batch_sha256'] != b['batch_sha256']:
                    raise DatasetError('a start line of another batch.json (its batch sha256; S3)')
                if tid in started:
                    raise DatasetError('a task started twice')
                started[tid] = ln
            else:
                if tuple(sorted(ln)) != J.OUTCOME_KEYS or ln['outcome'] not in J.OUTCOMES_ALL or tid in ended \
                        or tid not in started:
                    raise DatasetError('a malformed end line')
                if type(ln['library_hits']) is not int or ln['library_hits'] < 0:
                    raise DatasetError('an end line without its library_hits count (S8)')
                ended[tid] = ln
        order = [tid for tid, _a in b['tasks']]
        seen = [tid for tid in order if tid in started]
        if seen != order[:len(seen)]:
            raise DatasetError('the job started tasks out of the batch\'s order')
        recs = {}
        rp = os.path.join(fetched, b['run_id'], 'records.jsonl')
        if os.path.isfile(rp):
            for ln in read_lines(rp):
                recs[sha256_bytes(ln)] = ln
        used, out = set(), []
        for tid, att in b['tasks']:
            if tid in ended:
                e = ended[tid]
                rec = None
                if e['outcome'] == 'written':
                    if e['record_sha256'] not in recs or e['record_sha256'] in used:
                        raise DatasetError(f'{tid[:40]}: its written record is not in records.jsonl')
                    used.add(e['record_sha256'])
                    rec = json.loads(recs[e['record_sha256']])
                    nr = (e.get('oracle') or {}).get('n_retries') if isinstance(e.get('oracle'), dict) else None
                    if type(nr) is not int or nr < 0:
                        raise DatasetError(f'{tid[:40]}: a written line without the oracle\'s n_retries')
                    if e['refusal'] is not None:
                        raise DatasetError(f'{tid[:40]}: a written line with a refusal')
                    out.append([tid, att, 'written', None, e['record_sha256'], e['final_front'], rec, nr, None,
                                e['library_hits']])
                else:
                    if not isinstance(e['reason'], str) or not e['reason']:
                        raise DatasetError(f'{tid[:40]}: a {e["outcome"]} line without its reason')
                    rf = e['refusal']
                    start = e['outcome'] == 'void' and e['reason'] == J.START_VOID
                    if (start or (e['outcome'] == 'refused' and e['reason'].startswith('oracle_failed:'))) and \
                            rf is not None:
                        if not isinstance(rf, str) or not rf or len(rf) > J.REFUSAL_CHARS:
                            raise DatasetError(f'{tid[:40]}: a refusal that is not a text of at most '
                                               f'{J.REFUSAL_CHARS} characters')
                    elif rf is not None or start:
                        raise DatasetError(f'{tid[:40]}: a refusal only on a refused start (with its text) or an '
                                           f'oracle_failed drop')
                    out.append([tid, att, e['outcome'], e['reason'], None, None, None, None, rf, e['library_hits']])
            elif tid in started:
                out.append([tid, att, 'cut' if cut else 'void', ENDED_INSIDE, None, None, None, None, None, 0])
            else:
                out.append([tid, att, 'unstarted', None, None, None, None, None, None, 0])
        if set(recs) - used:
            raise DatasetError('records.jsonl holds a record no outcome line names')
        if rep is None and not cut and not lines:
            raise DatasetError('no job report and no outcome line (a job that never ran: ingest it with --cut)')
        if rep is not None and len(ended) != len(started):
            raise DatasetError('the job report exists but an episode has no end line')
        return out, rep, have

    def _record_matches(self, tid, run_id, rec, ff):
        """A written record must be its outcome line's (task, batch, submit, rebuild, final front), the plan's model
        and seed, with the plan's dry-run markers, and R-1 clean; anything else is a harness fault."""
        meta = rec.get('meta') if isinstance(rec, dict) else None
        runner = meta.get('runner') if isinstance(meta, dict) else None
        pv = rec.get('provenance') if isinstance(rec, dict) else None
        why = None
        if not isinstance(runner, dict) or not isinstance(pv, dict):
            why = 'no meta.runner or provenance'
        elif runner.get('task_id') != tid or pv.get('run_id') != run_id:
            why = 'the record is another task\'s or another batch\'s'
        elif not isinstance(meta, dict) or \
                (meta.get('person_id'), meta.get('block')) != ((self.items[tid]['spec'] or {}).get('meta', {}).get(
                    'person_id'), (self.items[tid]['spec'] or {}).get('meta', {}).get('block')):
            why = 'the record\'s person or block is not its item\'s spec\'s (N1)'
        elif runner.get('submitted') is not True:
            why = 'the record is not a submitted episode'
        elif runner.get('final_front') != ff or not front_form_ok(ff):
            why = 'the record\'s final front is not the outcome line\'s, or not {sha256, size [w, h]}'
        elif pv.get('model') != self.plan['model'] or pv.get('seed') != self.plan['seed']:
            why = 'the record\'s model or seed is not the plan\'s'
        elif pv.get('licence_tag') != self.plan['licence_tag']:
            why = 'the record\'s licence tag is not the plan\'s (exact string)'
        elif runner.get('prereg_sha256') != self.plan['pins']['PREREG_R3A_SHA256']['value']:
            why = 'the record\'s prereg sha256 is not the plan\'s pin'
        elif runner.get('dry_run') is not self.dry:
            why = 'the record\'s dry-run marker is not the plan\'s'
        elif (meta.get('block') == R3A_DEV_BLOCK) != self.dry:
            why = 'the record\'s block is not the plan\'s (dry: the r3a_dev block, and only then)'
        elif label_key_hits(rec):
            why = 'R-1: a label key in the record'
        elif 'not_for_training' in json.dumps(rec):
            why = 'a record carries a not_for_training stamp (exportable() refuses stamps; ruled 17 Nov)'
        if why:
            self.stop('record', f'{tid[:40]}: {why}')

    def _copy_fetch(self, run_id, fetched, files):
        """<root>/<run_id>/ (records, images, report: byte-equal), jobs/<run_id>/ and box_run_log/<run_id>.jsonl."""
        tasks = next((b['tasks'] for b in self.batches.values() if b['run_id'] == run_id), ())
        for rel, h in sorted(files.items()):
            parts = rel.split(os.sep)
            if parts[-1] == J.DETAILS_RAW:            # a crashed job's unscrubbed detail log stays in the fetch
                continue
            if parts[0] == run_id:
                dst = os.path.join(self.root, *parts)
            elif rel == os.path.join(J.JOB_DIR, J.JOB_RUN_LOG):
                dst = os.path.join(self.root, 'box_run_log', f'{run_id}.jsonl')
            else:
                dst = os.path.join(self.root, 'jobs', run_id, *parts[1:])
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            with open(os.path.join(fetched, rel), 'rb') as f:
                data = f.read()
            if sha256_bytes(data) != h:
                self.stop('fetch', f'{shown_name(rel, run_id, tasks)}: changed while it was copied')
            if os.path.lexists(dst):
                if sha256_file(dst) != h:
                    self.stop('fetch', f'{shown_name(rel, run_id, tasks)}: another file is already in its place')
                continue
            write_once(dst, data)
        rp = os.path.join(fetched, J.JOB_DIR, J.JOB_REPORT)
        if os.path.isfile(rp):
            dst = os.path.join(self.root, 'jobs', run_id, J.JOB_REPORT)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            with open(rp, 'rb') as f:
                data = f.read()
            if not os.path.lexists(dst):
                write_once(dst, data)

    def run_log_row(self, run_id):
        return {'run_id': run_id, 'model': self.plan['model'], 'seed': self.plan['seed'], 'world': 'real',
                'out_root': self.root, 'mode': self.plan['mode']}

    def _run_log_row(self, run_id, fetched):
        """The laptop's one row per run ID in <root>/run_log.jsonl (out_root = the root; R2i-a (b)), equal to the box's
        own row but for out_root."""
        row = self.run_log_row(run_id)
        bp = os.path.join(fetched, J.JOB_DIR, J.JOB_RUN_LOG)
        if os.path.isfile(bp):
            boxes = [json.loads(x) for x in read_lines(bp)]
            if len(boxes) != 1 or {k: v for k, v in boxes[0].items() if k != 'out_root'} != \
                    {k: v for k, v in row.items() if k != 'out_root'}:
                self.stop('run_log', f'{run_id}: the box\'s run-log row is not this run\'s (but for out_root)')
        rl = os.path.join(self.root, RUN_LOG)
        have = [json.loads(x) for x in read_lines(rl)] if os.path.isfile(rl) else []
        mine = [r for r in have if r.get('run_id') == run_id]
        if mine:
            if mine != [row]:
                self.stop('run_log', f'{run_id}: the run log holds another row for this run ID')
            return
        append_line(rl, row)

    # ---- voids
    def stratum(self, tid):
        """keep_time.stratum_of's (task.kind, task.family) of a task, as 'kind/family' (the one C13 stratum)."""
        task = self.items[tid]['task'] or {}
        return f'{task.get("kind", self.pt[tid]["kind"])}/{task.get("family", "?")}'

    def void_counts(self):
        """(counted voids, finished counted attempts, {stratum: [voids, attempts]}); cut and unstarted attempts are
        free and not listed."""
        v = n = 0
        per = {}
        for tid in self.order:
            st = self.stratum(tid)
            for a in self.tasks[tid]['attempts']:
                if a['class'] in ('void', 'written', 'refused', 'harness'):
                    n += 1
                    c = per.setdefault(st, [0, 0])
                    c[1] += 1
                    if a['class'] == 'void':
                        v += 1
                        c[0] += 1
        return v, n, per

    def rerun_stats(self):
        """'start_voids' and 'oracle_reruns' (ruled 17 Nov 17:5x): each such attempt's count and how the task's next
        attempt ended ({class: n}; 'pending' while none has come back), and library_hits (S8): the jobs' counts
        of the job's LIBRARY_REFUSAL over each attempt's whole turn log and start, summed over every outcome."""
        out = {'start_voids': {'n': 0, 'next': {}}, 'oracle_reruns': {'n': 0, 'next': {}}, 'library_hits': 0}
        for tid in self.order:
            atts = self.tasks[tid]['attempts']
            for i, a in enumerate(atts):
                out['library_hits'] += a.get('library_hits') or 0
                key = 'start_voids' if (a['class'], a['reason']) == ('void', J.START_VOID) else \
                    'oracle_reruns' if a['class'] == RERUN else None
                if key is None:
                    continue
                nxt = atts[i + 1]['class'] if i + 1 < len(atts) and atts[i + 1]['class'] is not None else 'pending'
                out[key]['n'] += 1
                out[key]['next'][nxt] = out[key]['next'].get(nxt, 0) + 1
        return out

    def n_written(self):
        return sum(1 for tid in self.order for a in self.tasks[tid]['attempts'] if a['class'] == 'written')

    def _void_checks(self):
        capped = [tid for tid in self.order if self.tasks[tid]['state'] == 'pending' and self.over_cap(tid)]
        if capped:                                # M1-bis: every pending task over the cap, in one hold; they end
            self.hold('void_cap', f'{len(capped)} task(s) at a third void or oracle re-run (ruling 7: two re-runs, '
                                  f'then a hold; each ends {VOID_CAP}): {", ".join(t[:40] for t in capped[:5])}',
                      task_ids=capped)            # 'void:cap'; a release acknowledges them
            return
        v, n, _ = self.void_counts()
        if v <= self.void_ack:                    # S4: a release acknowledged this level; only a new void re-holds
            return
        if self.dry and self.n_written() < DRY_REPORT_ONLY_N:
            return                                # S4 (ruling 14:11): report-only in a dry run below 20 written
        if (n >= VOID_MIN_N and v > VOID_STOP_RATE * n) or (n < VOID_MIN_N and v >= 2):
            self.hold('void_rate', f'{v} counted voids in {n} finished attempts (PREREG section 8: over 5 %)')

    def fisher_flags(self):
        v, n, per = self.void_counts()
        out = {}
        for st, (a, m) in sorted(per.items()):
            c, o = v - a, n - m
            if m == 0 or o == 0:
                continue
            p = fisher_p(a, m - a, c, o - c)
            out[st] = {'voids': a, 'attempts': m, 'rate': round(a / m, 4), 'rest_rate': round(c / o, 4),
                       'p': round(p, 6), 'flag': abs(a / m - c / o) >= FISHER_POINTS and p < FISHER_P}
        return out

    # ---- the keep chain
    def keep_chain(self, kr):
        """Each written record, in task-list order: R2i-a's rules a, b, c, then the count and offer() (rule 'e'
        reaches C13 there). kr: the run's open KeepRun (r3a, run ID = the dataset run)."""
        self._usable('keep_chain')
        if kr.run_id != self.run or kr.mode != 'r3a':
            raise DatasetError('the KeepRun is not this dataset run\'s (r3a)')
        if self.r2i is None:
            raise DatasetError('the keep chain needs R2i-a\'s keep_problems and record_tokens')
        for tid in self.order:
            t = self.tasks[tid]
            if t['state'] != 'written':
                continue
            line = self._record_line(t['record'])
            rec = json.loads(line)
            probs = self.r2i.keep_problems(rec)
            if not isinstance(probs, list) or any(not (isinstance(p, (list, tuple)) and len(p) == 2) for p in probs):
                self.stop('keep_problems', f'{tid[:40]}: keep_problems did not give [(rule, why)]')
            rules = sorted({p[0] for p in probs})
            if set(rules) - set(KEEP_RULES) - {'e'}:
                self.stop('keep_problems', f'{tid[:40]}: an unknown keep rule')
            drop = next((KEEP_RULES[x] for x in ('a', 'b', 'c') if x in rules), None)
            if drop:
                self._commit({'ev': 'keep', 'task_id': tid, 'result': f'refused:{drop}', 'n_tokens': None,
                              'rules': rules})
                continue
            try:
                n = self.r2i.record_tokens(rec)
            except Exception as e:                    # noqa: BLE001 - a record the one count cannot count
                self.stop('record_tokens', f'{tid[:40]}: record_tokens raised {type(e).__name__}')
            if type(n) is not int or n < 0:
                self.stop('record_tokens', f'{tid[:40]}: record_tokens did not give a count')
            front = os.path.join(self.root, t['record']['run_id'], 'images',
                                 f'{t["record"]["final_front"]["sha256"]}.jpg')
            try:
                got = kr.offer(line.decode('utf-8'), front, n)
            except Exception as e:                    # noqa: BLE001 - a KeepError stops the run (every path stops)
                self.stop('offer', f'{tid[:40]}: {type(e).__name__}: {str(e)[:160]}')
            res = {'queued': 'queued', 'c13_refused': 'refused:c13', 'duplicate_render': 'refused:duplicate_render',
                   'stratum_stopped': 'stopped'}.get(got)
            if res is None:
                self.stop('offer', f'{tid[:40]}: an offer outcome {str(got)[:30]!r}')
            self._commit({'ev': 'keep', 'task_id': tid, 'result': res, 'n_tokens': n, 'rules': rules})
            if res == 'queued' and ('e' in rules or n > TOKEN_BOUND):
                self.stop('c13', f'{tid[:40]}: offer() queued a record over the token bound (rule e or n > '
                                 f'{TOKEN_BOUND}): the two counts disagree')
            new = {'/'.join(x) for x in getattr(kr.counter, 'latched', ())} - self.latched_ack
            if new:                                    # a newly latched stratum holds the whole run (ruling 6); a
                self.hold('c13_latch', 'C13 latched a stratum (ruling 6: the whole run holds)', new)   # dated release
                return                                 # acknowledges it (and may stop its keys)

    def _record_line(self, r):
        try:
            lines = read_lines(os.path.join(self.root, r['run_id'], 'records.jsonl'))
        except OSError as e:                      # S1: a missing or unreadable copy stops the run
            self.stop('record', f'a written record\'s records.jsonl cannot be read ({type(e).__name__})')
        for ln in lines:
            if sha256_bytes(ln) == r['record_sha256']:
                return ln
        self.stop('record', 'a written record is gone from its records.jsonl')

    def queued(self):
        return [tid for tid in self.order if self.tasks[tid]['state'] == 'queued']

    def adult_results(self, kr):
        """After kr.run_pass(): each queued task's result (admitted: kept; the latest table's 'dropped':
        refused:adult; a stop outcome: stopped), journalled. A keep_time hold or stop stops the dataset run."""
        self._usable('adult_results')
        st = kr.status()
        admitted = {a['task_id']: a['n'] for a in kr.admitted()}
        n_of = {c['task_id']: n for n, c in enumerate(kr.chars)}
        table = {}
        lt = kr.latest_table()
        if lt is not None:
            with open(lt[0], 'rb') as f:
                data = f.read()
            if sha256_bytes(data) != lt[1]:
                self.stop('keep_table', 'the latest keep-time table is not at its pin')
            for x in data.decode('utf-8').splitlines():
                if x.strip():
                    row = json.loads(x)
                    table[row.get('person_id')] = (row.get('action') or {}).get('outcome')
        results = []
        for tid in self.queued():
            n = n_of.get(tid)
            if tid in admitted:
                results.append([tid, 'kept', admitted[tid]])
            elif n is not None:
                o = table.get(f'submitted:{self.run}:{n}')
                if o == 'dropped':
                    results.append([tid, 'refused:adult', n])
                elif o in ('not_kept_run_stopped', 'not_kept_pass_stopped') or st == 'stopped':
                    results.append([tid, 'stopped', n])
        if results:
            self._commit({'ev': 'adult', 'results': results})
        if st in ('held', 'stopped'):
            self.stop(f'keep_{st}', f'keep_time is {st}')

    def written_stats(self):
        """Over the written episodes (a record came back): failed_turn = keep rule (a)'s refusals (refused:failed_turn;
        an oracle retry leaves a loss turn, so rule (a) refuses it), retries = episodes whose oracle info had
        n_retries > 0 (the coordinator's 17 Nov check: over RETRY_SHARE_MAX of the written ones, stop and report)."""
        written = [t for t in self.order if self.tasks[t]['record'] is not None]
        ft = sum(1 for t in written if self.tasks[t]['outcome'] == 'refused:failed_turn')
        rt = sum(1 for t in written if self.tasks[t]['record']['n_retries'] > 0)
        n = len(written)
        return {'failed_turn': {'refused': ft, 'of_written': n, 'rate': round(ft / n, 6) if n else None,
                                'over_5pct': bool(n) and ft > FAILED_TURN_MAX * n},
                'retries': {'with_retries': rt, 'of_written': n, 'share': round(rt / n, 6) if n else None,
                            'over_5pct': bool(n) and rt > RETRY_SHARE_MAX * n}}

    # ---- close
    def outcomes(self):
        """{task_id: outcome} of every task (select_kept's vocabulary)."""
        out = {}
        cnt = self.key_counts()
        for tid in self.order:
            t, key = self.tasks[tid], self.pt[tid]['quota_key']
            if t['outcome'] is not None:
                out[tid] = t['outcome']
            elif t['attempts'] and t['attempts'][-1]['class'] in ('void', RERUN):
                out[tid] = 'void'
            elif self.stopped is None and key not in self.stopped_keys and cnt[key]['kept'] >= cnt[key]['want']:
                out[tid] = 'not_run'
            else:
                out[tid] = 'stopped'
        return out

    def can_close(self):
        if any(self.tasks[tid]['state'] in ('batched', 'written', 'queued') for tid in self.order):
            return False, 'a task is in flight (batched, written or queued)'
        if self.stopped is None and self.held is None and self.runnable():
            return False, 'tasks can still run'
        if self.held is not None:
            return False, 'the run is held: release(ruling) or stop first'
        return True, ''

    def offered(self):
        """{record_sha256: n_tokens} of every record offered to KeepRun, kept or not, at record_tokens' count (the
        kept manifest's 'offered', ruled 17 Nov); a record rules a, b or c dropped never reached offer()."""
        return {self.tasks[t]['record']['record_sha256']: self.tasks[t]['offer']['n_tokens'] for t in self.order
                if self.tasks[t]['offer'] and self.tasks[t]['offer']['n_tokens'] is not None}

    def close(self, select_kept, admitted, hdri_coverage=None):
        """Write outcome_log.jsonl and kept_manifest.json (write-once), and dry_report.json on a dry run, then the
        journal's close line. select_kept: families_r3a.select_kept (the kept set must be its); admitted: the KeepRun's
        admitted() (as is). Returns the manifest."""
        if self.closed is not None:
            raise DatasetError('close: the dataset run is closed')
        ok, why = self.can_close()
        if not ok:
            raise DatasetError(f'close: {why}')
        self._check_ledgers('close')
        outs = self.outcomes()
        lists = lists_items(self.plan['task_lists'])
        ids = [x['spec']['task_id'] if 'spec' in x else x['id'] for x in lists]
        if sorted(ids) != sorted(self.order):
            self.stop('select_kept', 'the pinned lists are not the plan\'s tasks')
        kept_rows, sel = select_kept(lists, {t: 'void' if o == VOID_CAP else o for t, o in outs.items()})   # M1
        sel_ids = {x['spec']['task_id'] if 'spec' in x else x['id'] for x in kept_rows}
        mine = [tid for tid in self.order if outs[tid] == 'kept']
        if sel_ids != set(mine):
            self.stop('select_kept', 'R2g-a\'s select_kept does not give the kept set')
        adm = {a['task_id']: a for a in admitted}
        if set(adm) != set(mine) or any(adm[t]['record_sha256'] != self.tasks[t]['record']['record_sha256']
                                        for t in mine):
            self.stop('admitted', 'keep_time\'s admitted() is not the kept set')
        texts = self._attempt_texts()
        log = []
        for tid in self.order:
            pt = self.pt[tid]
            atts = []
            for i, a in enumerate(self.tasks[tid]['attempts'], 1):
                txt = None
                if a['text_sha256'] is not None:          # M2: the box texts come from the D: copies, at their sha256
                    txt = texts.get((tid, i))
                    if txt is None or text_sha(txt['reason'], txt['refusal']) != a['text_sha256']:
                        self.stop('outcome_log', f'{tid[:40]}: attempt {i}\'s text is not in its job\'s outcomes '
                                                 f'at its sha256')
                atts.append({'k': a['k'], 'class': a['class'], 'reason': a['reason'], 'text_sha256': a['text_sha256'],
                             'library_hits': a['library_hits'], 'text': txt})
            log.append(canon({'task_id': tid, 'quota_key': pt['quota_key'], 'index': pt['index'],
                              'spare': pt['spare'], 'outcome': outs[tid], 'attempts': atts}))
        log_raw = ('\n'.join(log) + '\n').encode('utf-8')
        records = [{'record_sha256': self.tasks[t]['record']['record_sha256'], 'task_id': t,
                    'quota_key': self.pt[t]['quota_key'], 'n_tokens': self.tasks[t]['offer']['n_tokens'],
                    'front_sha256': self.tasks[t]['record']['final_front']['sha256']} for t in mine]
        offered = self.offered()
        v, n, _ = self.void_counts()
        ended = [t for t in self.order if self.tasks[t]['attempts'] and outs[t] not in ('void', VOID_CAP, 'stopped',
                                                                                         'not_run')
                 and not outs[t].startswith('pre_run:')]
        reasons = collections.Counter(o for o in outs.values())
        rr = self.rerun_stats()
        mfst = {'version': VERSION, 'dataset_run_id': self.run, 'plan_sha256': self.plan_sha256,
               'admitted': list(admitted), 'records': records, 'dry_run': self.dry, 'arm': ARM,
               'split': self.plan['split'], 'provisional': self.plan['provisional'],
               'order': 'records: full first, then small, in task-list order',
               'quota': self.key_counts(), 'select_kept': sel, 'outcomes': dict(sorted(reasons.items())),
               'keep_rate': {'kept': len(mine), 'ended_non_void': len(ended),
                             'rate': round(len(mine) / len(ended), 6) if ended else None},
               'failed_turn': self.written_stats()['failed_turn'], 'retries': self.written_stats()['retries'],
               'pre_run': len(self.plan['pre_run']), 'voids': {'counted': v, 'attempts': n},
               'fisher': self.fisher_flags(), 'stopped': self.stopped, 'stopped_keys': self.stopped_keys,
               'outcome_log_sha256': sha256_bytes(log_raw), 'hdri_coverage': hdri_coverage,
               'offered': offered, 'counts': {'kept': len(mine), 'offered': len(offered)},   # ruled 17 Nov (one form)
               'start_voids': rr['start_voids'], 'oracle_reruns': rr['oracle_reruns'],     # ruled 17 Nov 17:5x
               'library_hits': rr['library_hits']}
        if self.dry:
            mfst['not_for_training'] = NOT_FOR_TRAINING
        write_once(os.path.join(self.root, OUTCOME_LOG), log_raw)
        raw = json.dumps(mfst, indent=1, sort_keys=True).encode('utf-8')
        write_once(os.path.join(self.root, MANIFEST), raw)
        if self.dry:
            rep = {'dataset_run_id': self.run, 'not_for_training': NOT_FOR_TRAINING, 'kept': len(mine),
                   'keep_rate': mfst['keep_rate'], 'failed_turn': mfst['failed_turn'], 'retries': mfst['retries'],
                   'outcomes': mfst['outcomes'],
                   'voids': mfst['voids'], 'hdri_coverage': hdri_coverage, 'manifest_sha256': sha256_bytes(raw),
                   'start_voids': rr['start_voids'], 'oracle_reruns': rr['oracle_reruns'],
                   'library_hits': rr['library_hits']}
            write_once(os.path.join(self.root, DRY_REPORT), json.dumps(rep, indent=1, sort_keys=True).encode())
        self._commit({'ev': 'close', 'manifest_sha256': sha256_bytes(raw), 'outcome_log_sha256': sha256_bytes(log_raw)})
        return mfst

    def _attempt_texts(self):
        """{(task_id, attempt): {'reason', 'refusal'}} of every end line in the D: copies of the jobs' outcomes
        (jobs/<run>.b<k>/outcomes.jsonl): M2's one home of the box texts."""
        out = {}
        for _k, b in sorted(self.batches.items()):
            p = os.path.join(self.root, 'jobs', b['run_id'], J.OUTCOMES)
            if b['status'] != 'in' or not os.path.isfile(p):
                continue
            for x in read_lines(p):
                ln = json.loads(x)
                if ln.get('start') is not True:
                    out[(ln['task_id'], ln['attempt'])] = {'reason': ln['reason'], 'refusal': ln['refusal']}
        return out

    def hdri_coverage(self, manifest_rows):
        """{class: {'records', 'distinct_hdris'}} of the oracle's chosen envs (counts only; the coordinator's 17 Nov
        request): per full-episode written record, the last env.set_hdri of its server call log (the env the oracle
        chose after its trials), mapped to its class by the P3 manifest rows ({id: {'class'}}); an id outside the
        manifest counts under '?', a record that set none under 'none'."""
        per = collections.defaultdict(lambda: [0, set()])
        for tid in self.order:
            r = self.tasks[tid]['record']
            if r is None or self.pt[tid]['kind'] != 'full':
                continue
            rec = json.loads(self._record_line(r))
            chosen = None
            for c in rec.get('server_calls') or []:
                if isinstance(c, dict) and c.get('name') == 'env.set_hdri' and isinstance(c.get('args'), dict) \
                        and isinstance(c['args'].get('hdri_id'), str):
                    chosen = c['args']['hdri_id']
            cls = 'none' if chosen is None else (manifest_rows.get(chosen) or {}).get('class', '?')
            per[cls][0] += 1
            if chosen is not None:
                per[cls][1].add(chosen)
        return {k: {'records': v[0], 'distinct_hdris': len(v[1])} for k, v in sorted(per.items())}


# ------------------------------------------------------------------------------------------------ the CLI
class R2iDefault:
    """R2i-a's two functions through the r2 package: sft_r3a.keep_problems and loss_labels_r3a.record_tokens."""

    def __init__(self, plan=None, root=None):
        import importlib
        if isinstance(root, str) and root:
            os.environ['CHARGEN_RUN_LOG'] = os.path.join(os.path.abspath(root), RUN_LOG)
        J.runner_mod('episode').load_r2()
        SFT = importlib.import_module('r2.sft_r3a')
        dry = bool(isinstance(plan, dict) and plan.get('dry_run'))
        pf = plan.get('pins_file') if isinstance(plan, dict) else None
        if dry and isinstance(pf, dict) and isinstance(pf.get('path'), str):
            J.install_pins(pf, J.runner_mod('r3a_pins'))
            SFT.EX.R3A_PINS_FILE = pf['path']
        self.keep_problems = (lambda rec: SFT.keep_problems(rec, dry=True)) if dry else SFT.keep_problems
        self.record_tokens = importlib.import_module('r2.loss_labels_r3a').record_tokens


class NoReader:
    """A keep-time reader that launches nothing (close and status: no judge box is used)."""

    def clock_offset(self, *a, **k):
        raise DatasetError('no judge reader in this command')

    launch = poll = alive = clock_offset


def families():
    import importlib
    J.runner_mod('episode').load_r2()
    return importlib.import_module('r2.families_r3a')


def _load(name, path):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def small_source(inp, F):
    """R2g-a's P26aSource for families_r3a.episode on the plan's one block: the people gate, the block's Ledger (P26a's:
    it reads the run ID file privately), gates {person, pool_mean} and the block's laptop folder."""
    T, G = J.runner_mod('r3a_target'), J.runner_mod('r3a_gate')
    s, st = inp['source'], inp['stage']
    if not (isinstance(s, dict) and tuple(sorted(s)) == SOURCE_KEYS):
        raise DatasetError(f'source is exactly {SOURCE_KEYS}')
    if not (isinstance(st, dict) and isinstance(st.get('blocks'), dict) and len(st['blocks']) == 1):
        raise DatasetError('a plan stages exactly one block')
    (blk, rel), = st['blocks'].items()

    def gate(g):
        t, r = inp[g]['table'], inp[g]['report']
        return G.Gate(t['path'], t['sha256'], r['path'], r['sha256'])
    pg, qg = gate('people_g14'), gate('pool_g14')
    return F.P26aSource(gate=pg, ledger=T.Ledger(blk, s['runid_file'], s['ledger_path']),
                        gates={G.PERSON: pg, G.POOL_MEAN: qg}, block_dirs={blk: os.path.join(st['root'], rel)})


def pins_now():
    P = J.runner_mod('r3a_pins')
    return {k: getattr(P, k, None) for k in PIN_RECORDED}


def open_keep(ds, state_root, reader, ruling=None):
    """The run's KeepRun through L1a's open_keep (the write-once stop store's hook, record_stop at open), with the
    plan's keep inputs: data root <root>/keep, the run log <root>/run_log.jsonl, the library identity_v21's."""
    KR = J.runner_mod('keep_reader')
    G = J.runner_mod('r3a_gate')
    M = J.runner_mod('r3a_markers')
    O = J.oracle()
    k = ds.plan['keep']
    data_root = os.path.join(ds.root, 'keep')
    os.makedirs(data_root, exist_ok=True)
    kst = k['state_root']
    os.makedirs(kst, exist_ok=True)

    def gate(table_path, table_sha256, report_path, report_sha256):
        g = G.Gate(table_path, table_sha256, report_path, report_sha256)
        return lambda subject: g.check(G.SUBMITTED, subject)
    return KR.open_keep(ds.run, 'r3a', state_root=kst, data_root=data_root, library=M.library(),
                        generator_pin=k['generator_pin'], ledger_path=k['ledger_path'],
                        run_log=os.path.join(ds.root, RUN_LOG),
                        pins=dict(k['pins'], licence_tag=ds.plan['licence_tag']), reader=reader,
                        counter=O.C13Counter(), gate=gate, mirror_root=k['mirror_root'])


def keep_read(ds, state_root, ruling, round_id=None, poll_s=60.0, max_wait_s=3600.0, mods=None, open_keep_fn=None):
    """The keep step with its adult read (the coordinator's: box verbs). The keep chain runs first, on the laptop,
    with no box. Only when records are queued and nothing holds: one L1a judge round (BoxRound.open(cfg, the dataset
    run, 'judge', ruling), or round_id to resume a cut one), and inside keep_reader.judge_session (rent, check,
    prepare_judge; any exception tears the box down): dispatch, collect with the round's tend() between polls (a lost
    read is re-launched once; a second loss, a held output, a tend stop or max_wait_s stops the dataset run), the
    pass and the results. Leaving the session tears the box down, right after the read. mods: (box_round,
    keep_reader) (tests; default keep_reader and its own box_round). Returns {read, queued, round_id, cost}."""
    open_keep_fn = open_keep_fn or open_keep
    kr = open_keep_fn(ds, state_root, NoReader())
    try:
        ds.keep_chain(kr)
    finally:
        kr.close()
    if not ds.queued() or ds.held is not None:
        return {'read': False, 'queued': len(ds.queued()), 'round_id': None, 'cost': None}
    if mods is None:
        KRm = J.runner_mod('keep_reader')
        mods = (KRm.BR, KRm)
    BR, KRm = mods
    cfg = BR.Config()
    rnd = BR.BoxRound.load(cfg, round_id) if round_id else BR.BoxRound.open(cfg, ds.run, 'judge', ruling)
    if rnd.run_id != ds.run or rnd.role != 'judge':
        raise DatasetError('the round is not this dataset run\'s judge round')
    with KRm.judge_session(rnd, ruling) as reader:
        kr = open_keep_fn(ds, state_root, reader)
        try:
            kr.dispatch()
            relaunched, t0 = False, cfg.clock()
            while True:
                st = kr.collect()
                if st == 'done':
                    break
                if st == 'lost' and not relaunched:
                    kr.relaunch()
                    relaunched = True
                elif st in ('lost', 'held'):
                    ds.stop('keep_read', f'the adult read is {st}')
                if cfg.clock() - t0 > max_wait_s:
                    ds.stop('keep_read', f'the adult read did not end in {max_wait_s:.0f} s')
                d = rnd.tend(ruling)
                if d[0] == 'stop':
                    ds.stop('keep_read', f'the judge round was stopped: {str(d[1])[:160]}')
                cfg.sleep(poll_s)
            kr.run_pass()
            ds.adult_results(kr)
        finally:
            kr.close()
    last = rnd.last('deleted') or {}
    return {'read': True, 'queued': len(ds.queued()), 'round_id': rnd.round_id,
            'cost': {k: last.get(k) for k in ('dph', 'billed_min', 'billed_usd', 'confirmed')}}


def main(argv=None):
    ap = argparse.ArgumentParser(prog='r3a_dataset.py', description='R3a dataset mode (P26b): the laptop side')
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('plan')
    p.add_argument('--inputs', required=True, help='plan_inputs.json (INPUT_KEYS)')
    p.add_argument('--test-list', default=None,
                   help='R2g-a\'s test-split small list (production: required; dry: only a SYNTHETIC-marked list)')
    p.add_argument('--pins-file', default=None,
                   help='dry only: the coordinator\'s provisional pins file (a copy of r3a_pins.py with values)')
    for name in ('plan', 'next-batch', 'stage-list', 'ingest', 'keep', 'release', 'close', 'status'):
        q = p if name == 'plan' else sub.add_parser(name)
        q.add_argument('--state-root', required=True, help='the journal\'s ext4 folder')
        if name != 'plan':
            q.add_argument('--root', required=True, help='the dataset root on D:')
    sub.choices['next-batch'].add_argument('--size', type=int, default=BATCH_SIZE)
    sub.choices['stage-list'].add_argument('--k', type=int, required=True)
    sub.choices['ingest'].add_argument('--k', type=int, required=True)
    sub.choices['ingest'].add_argument('--fetched', required=True)
    sub.choices['ingest'].add_argument('--cut', action='store_true')
    sub.choices['keep'].add_argument('--round', default=None, help='resume this L1a judge round (with --read)')
    sub.choices['keep'].add_argument('--ruling', default=None)
    sub.choices['keep'].add_argument('--read', action='store_true',
                                     help='the coordinator\'s: rent a judge round and read (keep_read)')
    sub.choices['keep'].add_argument('--poll-s', type=float, default=60.0)
    sub.choices['keep'].add_argument('--max-wait-s', type=float, default=3600.0)
    sub.choices['release'].add_argument('--ruling', required=True)
    sub.choices['release'].add_argument('--stop-keys', default='')
    sub.choices['close'].add_argument('--hdri-manifest', default=None,
                                      help='the pinned P3 HDRI manifest folder (counts; prim/env\'s pin)')
    a = ap.parse_args(argv)
    if a.cmd == 'plan':
        with open(a.inputs, 'rb') as f:
            inp = json.loads(f.read())
        F, O = families(), J.oracle()
        api = J.RunnerAPI()
        src = small_source(inp, F)

        def episode_fn(row):
            return F.episode(row, src, 'stable_v1')
        plan, items = make_plan(inp, F, O, J._ORACLE['TB'], api, episode_fn,
                                refused_types=tuple(getattr(src, 'refused', ())) + (F.BuildError,),
                                pins=None if a.pins_file else pins_now(), pins_file=a.pins_file,
                                test_list=a.test_list)
        path = write_plan(plan, items, a.state_root)
        print(json.dumps({'plan': path, 'tasks': len(items), 'pre_run': len(plan['pre_run']),
                          'provisional': plan['provisional'], 'dry_run': plan['dry_run']}))
        return 0
    ds = Dataset(a.root, a.state_root)
    if a.cmd == 'keep':
        ds.r2i = R2iDefault(ds.plan, ds.root)
    if a.cmd == 'next-batch':
        d = ds.next_batch(a.size)
        print(json.dumps({'batch': d, 'tasks': len(ds.batches[len(ds.batches)]['tasks']) if d else 0}))
    elif a.cmd == 'stage-list':
        print(json.dumps({'stage_root': ds.plan['stage']['root'],
                          'files': [{'laptop': p, 'rel': r, 'sha256': h} for p, r, h in ds.stage_list(a.k)]},
                         indent=1))
    elif a.cmd == 'ingest':
        ds.ingest(a.k, a.fetched, cut=a.cut)
        print(json.dumps({'k': a.k, 'counts': ds.key_counts(), 'held': ds.held, 'written': ds.written_stats()}))
    elif a.cmd == 'keep':
        if a.read:
            if not a.ruling:
                raise SystemExit('keep --read rents a judge box: it needs --ruling')
            res = keep_read(ds, a.state_root, a.ruling, round_id=a.round, poll_s=a.poll_s, max_wait_s=a.max_wait_s)
        else:
            kr = open_keep(ds, a.state_root, NoReader())
            try:
                ds.keep_chain(kr)
            finally:
                kr.close()
            res = {'read': False, 'queued': len(ds.queued())}
        print(json.dumps(dict(res, held=ds.held, written=ds.written_stats())))
    elif a.cmd == 'release':
        ds.release(a.ruling, [k for k in a.stop_keys.split(',') if k])
    elif a.cmd == 'close':
        kr = open_keep(ds, a.state_root, NoReader())
        try:
            cov = None
            if a.hdri_manifest:
                mfst = J.runner_mod('r3a_light').manifest(a.hdri_manifest)
                cov = ds.hdri_coverage({i: mfst.row(i) for i in mfst.ids})
            m = ds.close(families().select_kept, kr.admitted(), hdri_coverage=cov)
        finally:
            kr.close()
        print(json.dumps({'kept': len(m['records']), 'keep_rate': m['keep_rate'], 'outcomes': m['outcomes'],
                          'failed_turn': m['failed_turn'], 'hdri_coverage': m['hdri_coverage']}))
    elif a.cmd == 'status':
        print(json.dumps({'counts': ds.key_counts(), 'held': ds.held, 'stopped': ds.stopped,
                          'written': ds.written_stats(),
                          'batches': {k: b['status'] for k, b in ds.batches.items()}, 'closed': ds.closed is not None}))
    return 0


if __name__ == '__main__':
    sys.exit(main())
