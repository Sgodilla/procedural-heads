"""R3a's SFT writer for the 250 arm (package R2i-a, 17 Nov 2026; the design note and the coordinator's rulings 1-17
of 17 Nov, the keep_problems shape, the dry mode and L2a's names of 17 Nov).

Stable interface (L2a, L2b and P26b call these):
    train_line(view)   -> str    the exact text of one train line: json.dumps(view) + '\\n' (ASCII, no NaN)
    keep_problems(rec, dry=False) -> [(rule, why)]   rule in 'a', 'b', 'c', 'e'; [] for a record that may be kept;
                       dry=True only on the dry run's records (the exporter's N4: rule (c) then needs both dry
                       markers, and a production call refuses any)
    build(...)         -> manifest        one build folder (below); raises BuildRefused, and nothing is half-kept
    build_from_root(mode, root, build_id, kept_sha256, ...) -> manifest   the entry point on a closed dataset run:
                       reads kept_manifest.json (at kept_sha256), plan.json and outcome_log.jsonl (each at the
                       manifest's sha256; a mismatch refuses) and run_log.jsonl from the root, then build()
The mask and the count are loss_labels_r3a's (loss_labels_r3a, masked_loss_problems_r3a, record_tokens).

Kept (the design note section 3). A record is kept only when all five hold:
  (a) every unmasked turn commits: each role 'assistant' turn has at least one call and every call's result.ok is
      True (a failed oracle cell in a loss turn refuses the record: failed_turn; assistant_context turns may fail).
      The runner writes every policy turn as 'assistant' (CodeActEpisode.step), so an oracle episode with
      n_retries > 0 is refused here and lost: nothing rewrites or masks a retried cell;
  (b) the submit rebuilt: meta.runner.submitted, same and rebuild_ok are all True (P25's state-equality block, when
      the record carries meta.runner.rebuild, must say equal too: never an image sha);
  (c) the exporter's per-record r3a rules pass (exporter.r3a_record_problem: provenance and markers, G22 fields with
      the R3a system pins, instructed undo evidence only, drawable HDRIs, the deny-scan, R26R3a);
  (d) the keep-time row passes: the record's admit in P26b's kept manifest (found by the sha256 of its line) and
      runner/r3a_gate.Gate(that admit's table and report pins).check('submitted', ...) for its final front render;
      this is the submitted check inside export_file's R3aAdults, with the people table's PASS rows;
  (e) record_tokens(rec) <= 16,000 (the bound applies to every kind).
P26b drops on (a), (b) and (c) before the adult read; it never drops on (e): it passes record_tokens(rec) to
KeepRun.offer(), whose C13Counter refuses, counts and latches. This writer re-checks all four, and (d).
No reward, k, gain or timing value is read for any decision; the kept set comes from R2g-a's select_kept over P26b's
outcome log (no id list, no curation), and a re-derivation that differs from the kept manifest refuses the build.

Build modes:
  'r3a'  production: the tree's own runner/r3a_pins.py (every pin set), exactly 100 full + 150 small (a short mix
         reports and stops, no padding), meta.block the train split's block ID, and every dry marker refused;
  'dry'  the 18 Nov checkpoint: real dry-run records (run_id 'r3a-dry-...', meta.block the dev split's block ID,
         meta.runner.dry_run True: all three required) through export_file(mode 'r3a', dry=True: the exporter's N4
         check); provisional pins accepted from a pins file the caller names (a copy of runner/r3a_pins.py with
         values, and the tree's runner/r3a_markers.py byte for byte beside it: P24c; pins_provisional true and
         pins_file_sha256 in the manifest; a None pin still refuses); the test list may be absent (below); the mix
         is reported, not enforced; the manifest says not_for_training true. No record is stamped (exportable()
         refuses a stamp), so the dry output is marked by its manifest and its run ids, and it is never training data;
  'dev'  synthetic records only (P24b's dev writer: stamped, licence 'test'): never export_file; the train lines are
         the exporter's training_view; the manifest says not_for_training true.
Blocks (ruling of 17 Nov on P26b's finding): meta.block holds the block ID P26a sets (never the kind). The IDs come
from R2g-a's r2/families_r3a.py, SPLITS and FULL_SPLITS (which must agree): 'r3a' takes the train split's block,
'dry' the dev split's; a production build refuses the dev block ID (a dry marker) and a dry build the train one. The
kind comes from the ledger (photoreal/split_guard.block_of over block_ledger.json, or the ledger the caller names):
the person's block must be meta.block, of kind r3a_trn in production and r3a_dev in dry (as L2a's C6).

Build folder <root>/sft/<build_id>/ (<root>: the dataset root, P26b's laptop out_root, strictly under
/data/chargen_data/): sft_code_250.jsonl (the kept records.jsonl lines byte for byte, full then small, each in
task-list order), train_code_250.jsonl (line i = train_line(export_file(sft)[i])), images/<sha256>.jpg (byte copies
from the runs' image stores, re-hashed and decoded at their stated size, one size per sha; never re-encoded) and
sft_manifest_r3a.json (written last). Every file is opened O_CREAT|O_EXCL|O_NOFOLLOW and never overwritten; the train
file is written as train_code_250.jsonl.partial and renamed only once every check has passed, and no folder from the
root to the build folder may be a symlink (17 Nov review N1, N7). Each admitted line's provenance.run_id is the run
folder it was found in, and its meta.runner prereg_sha256 and k_table_sha256 are the build's pins (N3, S1).

Inputs (P26b's interface (a)-(f), the design note section 7): the dataset root with one folder per run id holding
P24b's records.jsonl and images/; the laptop run log (rows {run_id, model, seed, world 'real', mode 'r3a',
out_root = root}); P26b's kept_manifest.json in the ruled top-level form (_load_kept; no 'runs' block); the outcomes
{item id: outcome} (select_kept's form; build_from_root reads them from outcome_log.jsonl); the task list (R2g-a's
pinned small rows and full entries, read by families_r3a.item_fields; build_from_root reads them from plan.json's
task_lists); the people G14 table and its sha256; the test list (TESTP, below); the commit of record (pin 1: every
code file the build loads must equal its git blob there); the block ledger (default photoreal/block_ledger.json);
R2g-a's families_r3a (SPLITS, FULL_SPLITS, select_kept: the only select_kept taken).

TESTP (E7's M4 rule in R3a's unit): the test list is R2g-a's test-split small task list (task_lists'
jsonl form), pinned {path (absolute), sha256}: plan.json's 'test_list' when the plan pins one, else the caller's
test_list_path + test_list_sha256. The build refuses when any kept small train row's prompt_key (R2g-a's own
families_r3a.prompt_key: planted cells and instruction) equals a test row's. A first-user-turn comparison is not
made: in R3a every recovery task opens with the same user text. 'r3a' refuses a missing or empty list; 'dry' records
it as absent and goes on (the test block's lists need their own G14 read first). The manifest records the list's sha
and row count, and the count of train lines one of whose user texts holds a test instruction of 8 or more words
(contained: a report only).

Must 1: this module never imports r2.drive and never reads a record's timing; r2/tests/test_sft_r3a.py checks both in
a fresh child process.
"""
import copy
import hashlib
import io
import json
import os
import re
import subprocess

from . import r2_inputs as INP
from . import loss_labels_r3a as LL

EX = INP.load('r2_exporter', 'dataengine/exporter.py')

MODES = ('r3a', 'dry', 'dev')
ARM = 250
MIX = {'full': 100, 'small': 150}                  # the 250 arm (rulings 9 and 15: full then small; no padding)
FILES = {'sft': 'sft_code_250.jsonl', 'train': 'train_code_250.jsonl', 'images': 'images',
         'manifest': 'sft_manifest_r3a.json'}
TOKEN_BOUND = 16_000                               # oracle_r2.TOKEN_BOUND; test_sft_r3a checks they are equal
KEEP_RULES = ('a', 'b', 'c', 'e')
SPLIT_OF = {'r3a': 'train', 'dry': 'dev'}           # the build mode's split in R2g-a's SPLITS / FULL_SPLITS
KIND_OF = {'r3a': 'r3a_trn', 'dry': 'r3a_dev'}      # the ledger kind of that split's block (split_guard.block_of)
DRY_RUN_PREFIX = 'r3a-dry-'
D_DATA = '/data/chargen_data'
SHA = re.compile(r'[0-9a-f]{64}')
COMMIT = re.compile(r'[0-9a-f]{40}')
PIN_NAMES = ('PREREG_R3A_SHA256', 'LICENCE_TAG_R3A', 'SYSTEM_PINS_R3A', 'ORACLE_MODEL_R3A', 'K_TABLE_R3A_SHA256')
# the code a build loads (repository paths); the manifest pins each by sha256, and --commit compares each to its blob
CODE_FILES = ('design/primitives/dataengine/exporter.py', 'design/primitives/r2/sft_r3a.py',
              'design/primitives/r2/loss_labels_r3a.py', 'design/primitives/r2/loss_labels.py',
              'design/primitives/r2/plans.py', 'design/primitives/r2/r2_inputs.py', 'design/primitives/make_example.py',
              'design/primitives/serverlib/hdri_rule.py', 'runner/r3a_pins.py', 'runner/r3a_markers.py',
              'runner/r3a_gate.py', 'runner/records.py', 'runner/keep_time.py',
              'design/primitives/r2/families_r3a.py', 'photoreal/split_guard.py')
_CACHE = {}


class BuildRefused(RuntimeError):
    """The build stops; the reason names the rule, never a person, an HDRI id or a test prompt."""


# ------------------------------------------------------------------------------------------------ one train line
def train_line(view):
    """The exact text of one train line (L2a's serializer): json.dumps(view) + '\\n', ASCII (json's default), no NaN
    or Infinity (ValueError). view: exporter.training_view's {provenance, task, turns}."""
    if not (isinstance(view, dict) and set(view) <= set(EX.TRAIN_FIELDS['record'])):
        raise ValueError(f'a train view holds only {EX.TRAIN_FIELDS["record"]}')
    return json.dumps(view, allow_nan=False) + '\n'


# ------------------------------------------------------------------------------------------------ kept rules
def _runner(rec):
    meta = rec.get('meta') if isinstance(rec, dict) else None
    r = meta.get('runner') if isinstance(meta, dict) else None
    return r if isinstance(r, dict) else None


def commit_problem(rec):
    """(a): None when every role 'assistant' turn has at least one call and every call's result.ok is True, else why
    (failed_turn). assistant_context turns are masked and may fail (fix_traceback's history)."""
    turns = rec.get('turns') if isinstance(rec, dict) else None
    if not isinstance(turns, list):
        return 'failed_turn: the record has no turns'
    n = 0
    for i, t in enumerate(turns):
        if not isinstance(t, dict) or t.get('role') != 'assistant':
            continue
        n += 1
        calls = t.get('calls')
        if not (isinstance(calls, list) and calls):
            return f'failed_turn: turn {i} (a loss turn) has no call'
        for c in calls:
            res = c.get('result') if isinstance(c, dict) else None
            if not (isinstance(res, dict) and res.get('ok') is True):
                return f'failed_turn: turn {i} (a loss turn) holds a cell that did not commit'
    if not n:
        return 'failed_turn: no loss turn'
    return None


def _rebuild_equal(rb):
    return isinstance(rb, dict) and (rb.get('equal') is True or (
        rb.get('same') is True and rb.get('rebuild_ok') is True and rb.get('status') == 'ok'))


def rebuild_problem(rec):
    """(b): None when meta.runner.submitted, same and rebuild_ok are all True (and, when P25's meta.runner.rebuild is
    there, its 'equal' is True or its P25 verdicts are same=True, rebuild_ok=True, status='ok'), else why. Image shas
    are never the test of a rebuild."""
    r = _runner(rec)
    if r is None:
        return 'no meta.runner block'
    for k in ('submitted', 'same', 'rebuild_ok'):
        if r.get(k) is not True:
            return f'meta.runner.{k} is not True (the submit did not rebuild)'
    if r.get('rebuild') is not None and not _rebuild_equal(r['rebuild']):
        return 'meta.runner.rebuild does not say the rebuilt state is equal'
    return None


def r26():
    """R26R3a with R2g-a's sources (built once per process; FileNotFoundError while they have not landed)."""
    if 'r26' not in _CACHE:
        _CACHE['r26'] = EX.R26R3a()
    return _CACHE['r26']


def export_problem(rec, dry=False):
    """(c): None when the exporter's per-record r3a rules pass (EX.r3a_record_problem with the pins read now, R26R3a
    and dry: N4, a production check refuses every dry marker and a dry one needs both), else why ('<check>: <why>').
    The pins, the R26 sources or the rule module missing: why (fail closed)."""
    pins, why = EX.r3a_pins()
    if why:
        return f'pins: {why}'
    try:
        r = r26()
    except (OSError, ValueError) as e:
        return f'r26: {e}'
    _, _, prob = EX.r3a_record_problem(rec, r, pins, dry=dry is True)
    return None if prob is None else f'{prob["check"]}: {prob["why"]}'


def length_problem(rec):
    """(e): None when record_tokens(rec) <= TOKEN_BOUND, else why (the count is loss_labels_r3a.record_tokens)."""
    try:
        n = LL.record_tokens(rec)
    except Exception as e:                    # noqa: BLE001 - a record that cannot be counted is not kept
        return f'not counted ({type(e).__name__}: {str(e)[:120]})'
    return None if n <= TOKEN_BOUND else f'{n} tokens, over the C13 bound {TOKEN_BOUND}'


def keep_problems(rec, dry=False):
    """[(rule, why)] for the kept rules (a), (b), (c) and (e), in that order; [] when all pass. P26b
    calls it before KeepRun.offer() and drops on a, b or c; it never drops on 'e' (KeepRun's C13Counter refuses and
    counts it from record_tokens(rec)). The writer re-checks all four. dry: True on the dry run's records only (rule
    (c) is the exporter's dry check then, N4); the default is production, which refuses every dry marker."""
    out = []
    for rule, fn in (('a', commit_problem), ('b', rebuild_problem), ('c', lambda r: export_problem(r, dry)),
                     ('e', length_problem)):
        try:
            why = fn(rec)
        except Exception as e:                # noqa: BLE001 - fail closed: a check that breaks is a problem
            why = f'the check raised {type(e).__name__}'
        if why:
            out.append((rule, why))
    return out


# ------------------------------------------------------------------------------------------------ inputs
def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def read_pinned(path, sha256, what):
    with open(path, 'rb') as f:
        data = f.read()
    if not (isinstance(sha256, str) and SHA.fullmatch(sha256)) or sha256_bytes(data) != sha256:
        raise BuildRefused(f'{what} does not match its sha256 pin')
    return data


def jsonl_records(path):
    """[(line bytes, record)] of a records.jsonl (the exporter's jsonl_lines: every line an object and newline-ended);
    BuildRefused for anything else."""
    lines = EX.jsonl_lines(path)
    if lines is None:
        raise BuildRefused(f'{os.path.basename(path)}: not a JSONL file of record objects')
    return lines


def under_d(path):
    real = os.path.realpath(path)
    return real.startswith(D_DATA + os.sep) and os.path.commonpath([real, D_DATA]) == D_DATA


def _families():
    """R2g-a's r2/families_r3a.py: the split block IDs are read from it, never written here."""
    from . import families_r3a
    return families_r3a


def split_blocks():
    """{'r3a': the train split's block ID, 'dry': the dev split's}, from R2g-a's SPLITS and FULL_SPLITS: both must
    name the split with one block ID and the kind KIND_OF names; raises BuildRefused otherwise."""
    try:
        F = _families()
        tables = (F.SPLITS, F.FULL_SPLITS)
    except Exception as e:                       # noqa: BLE001 - not landed, or not loadable: no build
        raise BuildRefused(f"R2g-a's families_r3a SPLITS / FULL_SPLITS cannot be read ({type(e).__name__})") from None
    out = {}
    for mode, split in SPLIT_OF.items():
        rows = [t.get(split) if isinstance(t, dict) else None for t in tables]
        if not all(isinstance(r, dict) for r in rows):
            raise BuildRefused(f'SPLITS or FULL_SPLITS has no {split!r} split')
        got = {(r.get('block'), r.get('kind')) for r in rows}
        if len(got) != 1:
            raise BuildRefused(f'SPLITS and FULL_SPLITS disagree on the {split!r} split\'s block')
        (block, kind), = got
        if not (isinstance(block, str) and block) or kind != KIND_OF[mode]:
            raise BuildRefused(f'the {split!r} split is not one block of kind {KIND_OF[mode]}')
        out[mode] = block
    if out['r3a'] == out['dry']:
        raise BuildRefused('the train and dev splits name one block')
    return out


def _split_guard():
    """photoreal/split_guard.py, loaded by path (stdlib only)."""
    import importlib.util
    import sys
    if 'r2_split_guard' not in sys.modules:
        spec = importlib.util.spec_from_file_location('r2_split_guard',
                                                      os.path.join(repo_root(), 'photoreal', 'split_guard.py'))
        m = importlib.util.module_from_spec(spec)
        sys.modules['r2_split_guard'] = m
        try:
            spec.loader.exec_module(m)
        except BaseException:
            sys.modules.pop('r2_split_guard', None)
            raise
    return sys.modules['r2_split_guard']


def load_ledger(path=None):
    """(ledger, path, sha256): split_guard's LEDGER (CHARGEN_LEDGER or photoreal/block_ledger.json) or the caller's
    ledger, read once and validated by split_guard.validate."""
    SG = _split_guard()
    path = os.path.realpath(path or SG.LEDGER)
    try:
        with open(path, 'rb') as f:
            data = f.read()
        led = SG.validate(json.loads(data))
    except Exception as e:                       # noqa: BLE001 - an unreadable or malformed ledger: no build
        raise BuildRefused(f'the block ledger cannot be read or validated ({type(e).__name__})') from None
    return led, path, sha256_bytes(data)


def ledger_problem(rec, mode, led):
    """The kind through the ledger: block_of(meta.person_id) is meta.block's own block, of kind KIND_OF[mode]."""
    meta = rec.get('meta') if isinstance(rec, dict) else None
    meta = meta if isinstance(meta, dict) else {}
    try:
        b = _split_guard().block_of(meta.get('person_id'), led)
    except Exception as e:                       # noqa: BLE001 - an id the guard cannot parse
        return f'the ledger cannot place meta.person_id ({type(e).__name__})'
    if not isinstance(b, dict) or b.get('kind') != KIND_OF[mode]:
        return f'the ledger does not place meta.person_id in a {KIND_OF[mode]} block'
    if b.get('block') != meta.get('block'):
        return 'meta.block is not the ledger block of meta.person_id'
    return None


def dry_markers(rec, dev_block):
    """The dry markers a record carries: 'run_id' (provenance.run_id starts r3a-dry-), 'block' (meta.block is the
    dev split's block ID), 'dry_run' (meta.runner.dry_run True)."""
    out = []
    pv = rec.get('provenance') if isinstance(rec, dict) else None
    if isinstance(pv, dict) and isinstance(pv.get('run_id'), str) and pv['run_id'].startswith(DRY_RUN_PREFIX):
        out.append('run_id')
    meta = rec.get('meta') if isinstance(rec, dict) else None
    if isinstance(meta, dict) and meta.get('block') == dev_block:
        out.append('block')
    r = _runner(rec)
    if r is not None and r.get('dry_run') is True:
        out.append('dry_run')
    return out


RUNNER_PINS = (('prereg_sha256', 'PREREG_R3A_SHA256'), ('k_table_sha256', 'K_TABLE_R3A_SHA256'))


def mode_problem(rec, mode, blocks, pins):
    """blocks: split_blocks(); pins: the build's loaded pins (EX.r3a_pins()). Both modes: the pins the writer put in
    meta.runner (prereg_sha256, k_table_sha256) are the build's (S1 of the 17 Nov review: a record written under
    other pins never becomes a train line). Production refuses every dry marker (the dev block ID among them) and
    needs meta.block to be the train split's block ID; a dry build refuses the train block ID and needs all three
    dry markers."""
    r = _runner(rec) or {}
    for key, pin in RUNNER_PINS:
        if key not in r or r[key] != getattr(pins, pin, None):
            return f"meta.runner.{key} is not the build's {pin} (the record was written under other pins)"
    marks = dry_markers(rec, blocks['dry'])
    block = (rec.get('meta') or {}).get('block')
    if mode == 'r3a':
        if marks:
            return f'a dry marker in a production build ({", ".join(marks)})'
        if block != blocks['r3a']:
            return "meta.block is not the train split's block ID"
    elif mode == 'dry':
        if block == blocks['r3a']:
            return "a dry build refuses the train split's block ID"
        if sorted(marks) != ['block', 'dry_run', 'run_id']:
            return ('a dry build takes only records with all three dry markers (run_id r3a-dry-, the dev split\'s '
                    'block ID, dry_run)')
    return None


def item_of(item):
    """(id, kind) of a pinned-list item, read by R2g-a's families_r3a.item_fields (the one reader: a small row's id,
    a full entry's spec task_id; kind 'small' or 'full')."""
    try:
        f = _families().item_fields(item)
    except Exception as e:                       # noqa: BLE001 - BuildError, or families_r3a not there
        raise BuildRefused(f'a task-list item is not a small row or a full entry ({type(e).__name__})') from None
    return f[0], f[1]


def kept_task_ids(items, outcomes, select_kept):
    """R2g-a's select_kept(items, outcomes) -> (kept, report), re-derived here (no curation): the kept items' ids,
    in the order select_kept returns them. outcomes: {item id: outcome} for exactly the items (select_kept's form)."""
    ids_all = [item_of(x)[0] for x in items]
    if not isinstance(outcomes, dict) or len(set(ids_all)) != len(ids_all):
        raise BuildRefused('outcomes is {item id: outcome}, and the task-list ids are unique')
    if set(outcomes) != set(ids_all):
        raise BuildRefused('the outcomes are not one per task-list item')
    try:
        kept, report = select_kept(items, outcomes)
    except Exception as e:                       # noqa: BLE001 - select_kept fails closed (BuildError), so the build
        raise BuildRefused(f'select_kept refused ({type(e).__name__}: {str(e)[:160]})') from None
    ids = [item_of(x)[0] for x in kept]
    if any(not isinstance(x, str) for x in ids) or len(set(ids)) != len(ids):
        raise BuildRefused('select_kept returned items without one task id each')
    return ids, report


def ordered(ids, items):
    """The ids, full first then small, each in task-list order (ruling 9)."""
    got = [item_of(x) for x in items]
    pos = {i: k for k, (i, _) in enumerate(got)}
    kind = dict(got)
    if any(i not in pos for i in ids):
        raise BuildRefused('select_kept kept an id that is not in the task list')
    return sorted(ids, key=lambda i: (0 if kind[i] == 'full' else 1, pos[i]))


# ------------------------------------------------------------------------------------------------ images
def image_items(rec):
    """[(sha256, [w, h])] of every image the record's turns show (P24b's records.image_items, the same reading)."""
    out = []
    for t in rec.get('turns') or []:
        c = t.get('content')
        for it in c if isinstance(c, list) else []:
            if isinstance(it, dict) and it.get('type') == 'image':
                out.append((it.get('sha256'), it.get('size')))
        for call in t.get('calls') or []:
            r = call.get('result') if isinstance(call, dict) else None
            for im in (r.get('images') or []) if isinstance(r, dict) else []:
                out.append((im.get('sha256') if isinstance(im, dict) else None,
                            im.get('size') if isinstance(im, dict) else None))
    return out


def image_bytes(sha, size, run_dir, strict=True):
    """The bytes of images/<sha>.jpg under run_dir: a plain file whose bytes hash to its name and decode as JPEG to
    the stated size (P24b's records.verify_images, strict; strict=False only for dev records); BuildRefused else.
    Decoding reads only; nothing is re-encoded."""
    if not (isinstance(sha, str) and SHA.fullmatch(sha)):
        raise BuildRefused('an image item without a sha256')
    p = os.path.join(run_dir, 'images', f'{sha}.jpg')
    if os.path.islink(p) or not os.path.isfile(p):
        raise BuildRefused(f'image {sha[:12]}: missing or not a plain file')
    with open(p, 'rb') as f:
        b = f.read()
    if sha256_bytes(b) != sha:
        raise BuildRefused(f'image {sha[:12]}: the file does not hash to its name')
    from PIL import Image
    try:
        with Image.open(io.BytesIO(b)) as im:
            im.load()
            got, fmt = [int(im.size[0]), int(im.size[1])], im.format
    except Exception as e:                        # noqa: BLE001
        raise BuildRefused(f'image {sha[:12]}: does not decode ({type(e).__name__})') from None
    if fmt != 'JPEG' or (strict and got != list(size or [])):
        raise BuildRefused(f'image {sha[:12]}: decodes to {got} {fmt}, the turn states {size}')
    return b


def write_new(path, data):
    """Write bytes to a new file (O_CREAT|O_EXCL|O_NOFOLLOW): never overwrite, never follow a link."""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644)
    with os.fdopen(fd, 'wb') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    return sha256_bytes(data)


PARTIAL = '.partial'


def no_link_below(root, path):
    """N7: refuse when path, or any folder on the way to it from root (root/sft, root/sft/<build id>), is a symlink:
    os.makedirs follows links, and O_NOFOLLOW guards only a file's last component. root is a realpath."""
    rel = os.path.relpath(path, root)
    if rel == os.curdir or rel.startswith(os.pardir):
        raise BuildRefused('the build folder is not under the dataset root')
    p = root
    for part in rel.split(os.sep):
        p = os.path.join(p, part)
        if os.path.islink(p):
            raise BuildRefused(f'{os.path.relpath(p, root)} under the dataset root is a symlink (N7)')


def image_set_sha256(shas):
    """L2a's files.images.set_sha256: sha256(''.join(sha + '\\n' for sha in sorted(shas)))."""
    return hashlib.sha256(''.join(s + '\n' for s in sorted(shas)).encode('ascii')).hexdigest()


# ------------------------------------------------------------------------------------------------ code and model pins
def repo_root():
    return os.path.dirname(os.path.dirname(INP.activate()['prim']))


def code_sha256(root=None):
    root = root or repo_root()
    out = {}
    for rel in CODE_FILES:
        with open(os.path.join(root, rel), 'rb') as f:
            out[rel] = sha256_bytes(f.read())
    return out


def git_blob_sha1(data):
    return hashlib.sha1(b'blob %d\0' % len(data) + data).hexdigest()


def commit_problems(commit, root=None):
    """Ruling 11: every CODE_FILES file equals its git blob at the commit of record (read-only git: rev-parse)."""
    if not (isinstance(commit, str) and COMMIT.fullmatch(commit)):
        return ['the commit of record is not 40 hex digits']
    root = root or repo_root()
    env = dict(os.environ, GIT_OPTIONAL_LOCKS='0')
    probs = []
    for rel in CODE_FILES:
        p = subprocess.run(['git', '-C', root, 'rev-parse', '--verify', '-q', f'{commit}:{rel}'], env=env,
                           capture_output=True, text=True, timeout=60)
        path = os.path.join(root, rel)
        if os.path.islink(path) or not os.path.isfile(path):
            probs.append(f'{rel} is missing from the tree')
            continue
        with open(path, 'rb') as f:
            here = git_blob_sha1(f.read())
        if p.returncode != 0 or p.stdout.strip() != here:
            probs.append(f'{rel} differs from the commit of record')
    return probs


def model_md5():
    """{tokenizer.json, chat_template.jinja: md5} of the LFM3 folder, each equal to r2_inputs.MODEL_MD5."""
    d = INP.model_dir()
    out = {n: INP.md5(os.path.join(d, n)) for n in INP.MODEL_MD5}
    if out != INP.MODEL_MD5:
        raise BuildRefused('the LFM3 tokenizer or chat template is not the pinned one (r2_inputs.MODEL_MD5)')
    return out


# ------------------------------------------------------------------------------------------------ the test list (TESTP)
def _pinned_rows(pin, what):
    """The JSON rows of a pinned jsonl file {path (absolute), sha256}: a regular file at its sha256, no torn line."""
    if not (isinstance(pin, dict) and set(pin) == {'path', 'sha256'} and isinstance(pin['path'], str)
            and os.path.isabs(pin['path'])):
        raise BuildRefused(f'{what} is not pinned as {{path (absolute), sha256}}')
    raw = _regular(pin['path'], what)
    if sha256_bytes(raw) != pin['sha256']:
        raise BuildRefused(f'{what} is not at its pinned sha256')
    if raw and not raw.endswith(b'\n'):
        raise BuildRefused(f'{what}: the last line is torn')
    try:
        return [json.loads(x) for x in raw.split(b'\n') if x]
    except ValueError:
        raise BuildRefused(f'{what}: a line is not JSON') from None


def read_test_list(pin):
    """R2g-a's test-split small task list at its pin (TESTP): its rows. An empty list refuses, and so does a row that
    R2g-a's item_fields does not read as a small row of the test split."""
    rows = _pinned_rows(pin, 'the test list')
    if not rows:
        raise BuildRefused('the test list is empty (TESTP)')
    for r in rows:
        try:
            f = _families().item_fields(r)
        except Exception:                          # noqa: BLE001 - R2g-a's BuildError, or a row it cannot read
            raise BuildRefused('the test list holds a row that is not a task-list row (item_fields)') from None
        if f[1] != 'small' or f[6] != 'test':
            raise BuildRefused('the test list holds a row that is not a small row of the test split (TESTP)')
    return rows


def prompt_keys(rows):
    """R2g-a's own families_r3a.prompt_key of each row (never a copy of it): what the model reads of a small task."""
    try:
        key = _families().prompt_key
        return [key(r) for r in rows]
    except Exception as e:                         # noqa: BLE001 - a key that cannot be made refuses the build
        raise BuildRefused(f"R2g-a's prompt_key cannot read a row ({type(e).__name__})") from None


def user_texts(view):
    """The text of each user turn of a view (a list's text items joined)."""
    out = []
    for t in view.get('turns') or []:
        if isinstance(t, dict) and t.get('role') == 'user':
            c = t.get('content')
            out.append(c if isinstance(c, str) else '\n'.join(
                x.get('text', '') for x in c or [] if isinstance(x, dict) and x.get('type') == 'text'))
    return out


def contained(views, test_rows):
    """E7's M4 'contained' (a report): train views one of whose user texts holds the instruction of a test row, for
    instructions of 8 or more words."""
    long_tests = {r.get('instruction') for r in test_rows if isinstance(r, dict)}
    long_tests = [p for p in long_tests if isinstance(p, str) and len(p.split()) >= 8]
    return sum(any(p in x for p in long_tests for x in user_texts(v)) for v in views)


# ------------------------------------------------------------------------------------------------ the build
def _pins_block(pins, adult_sha):
    out = {k: copy.deepcopy(getattr(pins, k, None)) for k in PIN_NAMES}
    out['ADULT_TABLE_SHA256'] = adult_sha
    return out


KEPT_KEYS = ('dataset_run_id', 'plan_sha256', 'outcome_log_sha256', 'admitted', 'records', 'offered', 'counts')
KEPT_ROW_KEYS = ('record_sha256', 'task_id', 'quota_key', 'n_tokens', 'front_sha256')


def _load_kept(kept_path, kept_sha256):
    """P26b's kept_manifest.json in the ruled top-level form L2a reads: dataset_run_id, plan_sha256,
    outcome_log_sha256, admitted (KeepRun.admitted() as is), records [{record_sha256, task_id, quota_key, n_tokens,
    front_sha256}], offered {record_sha256: n_tokens} (every record offered to KeepRun, kept or not) and counts {kept,
    offered}. A 'runs' key or a missing key refuses; so does a records row that is not its admit's (task id, front
    render, n_tokens = offered) and counts.kept that is not the number of admits. Returns (manifest, {record_sha256:
    the admit with run_id = dataset_run_id}): one KeepRun per dataset run, opened with that id, so the gate's
    'submitted:<run_id>:<n>' subjects are KeepRun's."""
    data = read_pinned(kept_path, kept_sha256, 'the kept manifest')
    try:
        kept = json.loads(data)
    except ValueError:
        raise BuildRefused('the kept manifest is not JSON') from None
    if not isinstance(kept, dict):
        raise BuildRefused('the kept manifest is not a JSON object')
    if 'runs' in kept:
        raise BuildRefused("the kept manifest has a 'runs' block (the ruled form is top-level: one dataset run)")
    missing = [k for k in KEPT_KEYS if k not in kept]
    if missing:
        raise BuildRefused(f'the kept manifest lacks {missing}')
    run_id = kept['dataset_run_id']
    if not (isinstance(run_id, str) and run_id) or not all(
            isinstance(kept[k], str) and SHA.fullmatch(kept[k]) for k in ('plan_sha256', 'outcome_log_sha256')):
        raise BuildRefused('the kept manifest\'s dataset_run_id, plan_sha256 or outcome_log_sha256 is malformed')
    if not (isinstance(kept['admitted'], list) and isinstance(kept['records'], list) and
            isinstance(kept['offered'], dict) and isinstance(kept['counts'], dict)):
        raise BuildRefused('the kept manifest\'s admitted, records, offered or counts has the wrong type')
    admits = {}
    for a in kept['admitted']:
        s = a.get('record_sha256') if isinstance(a, dict) else None
        if not (isinstance(s, str) and SHA.fullmatch(s)) or s in admits:
            raise BuildRefused('the kept manifest holds an admit without one record_sha256 of its own')
        admits[s] = dict(a, run_id=run_id)
    rows = {}
    for r in kept['records']:
        if not (isinstance(r, dict) and all(k in r for k in KEPT_ROW_KEYS)) or r['record_sha256'] in rows:
            raise BuildRefused(f'a kept manifest records row is not one record of {KEPT_ROW_KEYS}')
        rows[r['record_sha256']] = r
    if set(rows) != set(admits):
        raise BuildRefused('the kept manifest\'s records and admitted name other records')
    for s, r in rows.items():
        a = admits[s]
        if (r['task_id'], r['front_sha256'], r['n_tokens']) != (a.get('task_id'), a.get('image_sha256'),
                                                                   kept['offered'].get(s)):
            raise BuildRefused('a kept manifest records row is not its admit\'s (task id, front render, n_tokens)')
    c = kept['counts']
    if c.get('kept') != len(admits):
        raise BuildRefused('the kept manifest\'s counts.kept is not the number of admits')
    if c.get('offered') != len(kept['offered']):
        raise BuildRefused('the kept manifest\'s counts.offered is not the number of records offered (len(offered))')
    return kept, admits


# ------------------------------------------------------------------------------------------------ the entry point
ROOT_FILES = {'kept': 'kept_manifest.json', 'plan': 'plan.json', 'outcomes': 'outcome_log.jsonl',
              'run_log': 'run_log.jsonl'}


def _regular(path, what):
    if os.path.islink(path) or not os.path.isfile(path):
        raise BuildRefused(f'{what} is not a regular file')
    with open(path, 'rb') as f:
        return f.read()


def read_outcome_log(path, sha256):
    """P26b's outcome_log.jsonl at the kept manifest's outcome_log_sha256 -> {task_id: outcome} (select_kept's
    outcomes). A sha256 that differs refuses, as do a torn or malformed line and a repeated task id."""
    data = _regular(path, 'outcome_log.jsonl')
    if sha256_bytes(data) != sha256:
        raise BuildRefused("outcome_log.jsonl is not at the kept manifest's outcome_log_sha256")
    if data and not data.endswith(b'\n'):
        raise BuildRefused('outcome_log.jsonl: the last line is torn')
    out = {}
    for ln in data.split(b'\n')[:-1]:
        try:
            row = json.loads(ln)
        except ValueError:
            raise BuildRefused('outcome_log.jsonl: a line is not JSON') from None
        tid = row.get('task_id') if isinstance(row, dict) else None
        if not (isinstance(tid, str) and isinstance(row.get('outcome'), str)) or tid in out:
            raise BuildRefused('outcome_log.jsonl: a line is not one task\'s {task_id, outcome}')
        out[tid] = row['outcome']
    return out


def read_plan(plan_path, plan_sha256):
    """plan.json at the kept manifest's plan_sha256 -> (items, test list pin or None). items: its task_lists {small,
    full: {path (absolute), sha256}}, each read at its pin, small rows then full entries, in file order (P26b's
    lists_items). The test list: plan.json's 'test_list' pin {path (absolute), sha256} when the plan has one (TESTP)."""
    data = _regular(plan_path, 'plan.json')
    if sha256_bytes(data) != plan_sha256:
        raise BuildRefused("plan.json is not at the kept manifest's plan_sha256")
    try:
        plan = json.loads(data)
        tl = plan.get('task_lists')
    except (ValueError, AttributeError):
        raise BuildRefused('plan.json is not a JSON object') from None
    if not (isinstance(tl, dict) and set(tl) == {'small', 'full'}):
        raise BuildRefused('plan.json has no task_lists {small, full}')
    items = []
    for k in ('small', 'full'):
        items += _pinned_rows(tl[k], f'plan.json: the {k} task list')
    test = plan.get('test_list')
    if 'test_list' in plan and not isinstance(test, dict):
        raise BuildRefused("plan.json's test_list is not pinned as {path (absolute), sha256}")
    return items, test


def build_from_root(mode, root, build_id, kept_sha256, people_path, people_sha256, commit=None, pins_file=None,
                    gate_cls=None, ledger_path=None, test_list_path=None, test_list_sha256=None):
    """The entry point on a closed dataset run (L2a's): <root>/kept_manifest.json at kept_sha256 (the pin the caller
    holds); plan.json at the manifest's plan_sha256 (its task lists at their pins: the items; its test_list pin when
    it has one); outcome_log.jsonl at the manifest's outcome_log_sha256 (a mismatch refuses: the outcomes);
    run_log.jsonl; then build() with R2g-a's select_kept. mode 'r3a' or 'dry'. The test list (TESTP) is plan.json's
    when the plan pins one (a caller's test_list_path + test_list_sha256 must then name the same pin), else the
    caller's."""
    if mode not in ('r3a', 'dry'):
        raise BuildRefused("build_from_root builds mode 'r3a' or 'dry'")
    real = os.path.realpath(root)
    if not under_d(real):
        raise BuildRefused('the dataset root is not strictly under /data/chargen_data/')
    kept_path = os.path.join(real, ROOT_FILES['kept'])
    kept, _ = _load_kept(kept_path, kept_sha256)
    items, plan_test = read_plan(os.path.join(real, ROOT_FILES['plan']), kept['plan_sha256'])
    given = None
    if test_list_path is not None or test_list_sha256 is not None:
        given = {'path': test_list_path, 'sha256': test_list_sha256}
    if plan_test is not None and given is not None and given != plan_test:
        raise BuildRefused("the test list given is not plan.json's test_list (TESTP: the plan's pin when it has one)")
    test_list = plan_test if plan_test is not None else given
    outcomes = read_outcome_log(os.path.join(real, ROOT_FILES['outcomes']), kept['outcome_log_sha256'])
    return build(mode, real, build_id, os.path.join(real, ROOT_FILES['run_log']), kept_path, kept_sha256, items,
                 outcomes, None, people_path, people_sha256, commit=commit, pins_file=pins_file,
                 gate_cls=gate_cls, ledger_path=ledger_path, test_list=test_list)


def submitted_checker(admits, gate_cls):
    """R3aAdults.submitted for export_file: the record's admit (by its line sha) and the gate's kind 'submitted' at
    that admit's table and report pins; the admit's task id and render sha must be the record's."""
    gates = {}

    def check(line_sha256, rec):
        a = admits.get(line_sha256)
        if a is None:
            return 'no admit in the kept manifest for this line'
        r = _runner(rec) or {}
        ff = r.get('final_front') if isinstance(r.get('final_front'), dict) else {}
        if a.get('task_id') != r.get('task_id') or a.get('image_sha256') != ff.get('sha256'):
            return 'the admit\'s task id or render is not the record\'s'
        key = (a.get('table_path'), a.get('table_sha256'), a.get('report_path'), a.get('report_sha256'))
        if key not in gates:
            gates[key] = gate_cls(*key)
        subject = {'person_id': f'submitted:{a["run_id"]}:{a.get("n")}', 'run_id': a['run_id'],
                   'population': 'r3a_submitted', 'image_sha256': [ff.get('sha256')]}
        try:
            gates[key].check('submitted', subject)
        except Exception as e:                # noqa: BLE001 - GateRefused or a gate that cannot load: refused
            return f'gate: {type(e).__name__}'
        return None
    return check


def build(mode, root, build_id, run_log, kept_path, kept_sha256, items, outcomes, select_kept, people_path,
          people_sha256, commit=None, pins_file=None, gate_cls=None, dev_records=None, ledger_path=None,
          test_list=None):
    """One build (module doc). Returns the manifest; raises BuildRefused (the build folder may then hold partial
    files; it is never reused: a new build takes a new build_id). gate_cls: runner/r3a_gate.Gate (tests inject a
    fake). pins_file: dry mode only, the provisional pins (a copy of runner/r3a_pins.py with values; its sha256 is
    recorded and must not change during the build), with a byte copy of the tree's runner/r3a_markers.py beside it
    (P24c: r3a_pins.py loads r3a_markers.py from its own folder; a missing or other copy refuses). ledger_path: the
    block ledger (default split_guard's LEDGER).
    select_kept: None or R2g-a's families_r3a.select_kept itself (any other function refuses). test_list: the TESTP
    pin {path (absolute), sha256}, or None (refused in 'r3a', recorded as absent in 'dry')."""
    if mode not in MODES:
        raise BuildRefused(f'mode {str(mode)[:20]!r} is not one of {MODES}')
    if mode == 'dev':
        return build_dev(root, build_id, dev_records)
    if not under_d(root):
        raise BuildRefused('the dataset root is not strictly under /data/chargen_data/')
    if pins_file is not None and mode != 'dry':
        raise BuildRefused('only a dry build takes a pins file (production reads runner/r3a_pins.py)')
    if mode == 'r3a':
        probs = commit_problems(commit)
        if probs:
            raise BuildRefused('; '.join(probs[:5]))
    old_pins = EX.R3A_PINS_FILE
    pins_sha = None
    if pins_file is not None:
        pins_sha = sha256_bytes(_regular(os.path.realpath(pins_file), 'the pins file'))
        beside = os.path.join(os.path.dirname(os.path.realpath(pins_file)), 'r3a_markers.py')
        if _regular(beside, 'r3a_markers.py beside the pins file') != _regular(
                os.path.join(repo_root(), 'runner', 'r3a_markers.py'), "the tree's runner/r3a_markers.py"):
            raise BuildRefused("r3a_markers.py beside the pins file is not the tree's (P24c: r3a_pins.py loads it from "
                               "its own folder)")
        EX.R3A_PINS_FILE = os.path.realpath(pins_file)
    try:
        return _build(mode, root, build_id, run_log, kept_path, kept_sha256, items, outcomes, select_kept,
                      people_path, people_sha256, test_list, commit, pins_sha, gate_cls, ledger_path)
    finally:
        EX.R3A_PINS_FILE = old_pins


def _build(mode, root, build_id, run_log, kept_path, kept_sha256, items, outcomes, select_kept, people_path,
           people_sha256, test_list, commit, pins_sha, gate_cls, ledger_path):
    pins, why = EX.r3a_pins()
    if why:
        raise BuildRefused(why)
    try:
        code = code_sha256()
    except OSError as e:
        raise BuildRefused(f'a code file the build pins cannot be read ({type(e).__name__})') from None
    blocks = split_blocks()
    led, led_path, led_sha = load_ledger(ledger_path)
    log = EX.load_run_log(run_log)
    real_root = os.path.realpath(root)
    if not log or any(r.get('out_root') != real_root for r in log.values()):
        raise BuildRefused('the run log has no rows, or a row whose out_root is not the dataset root (F2)')
    kept, admits = _load_kept(kept_path, kept_sha256)
    try:
        theirs = _families().select_kept
    except Exception as e:                       # noqa: BLE001 - R2g-a's select_kept is the only one a build takes
        raise BuildRefused(f"R2g-a's families_r3a.select_kept cannot be read ({type(e).__name__})") from None
    if select_kept is None:
        select_kept = theirs
    if select_kept is not theirs:
        raise BuildRefused("a build takes R2g-a's families_r3a.select_kept and no other function (no curation)")
    ids, select_report = kept_task_ids(items, outcomes, select_kept)
    ids = ordered(ids, items)
    # TESTP: no kept small train row shows a test row's prompt (R2g-a's prompt_key)
    if test_list is None:
        if mode == 'r3a':
            raise BuildRefused("an r3a build needs R2g-a's test-split small task list (TESTP: plan.json's test_list, "
                               'or test_list_path + test_list_sha256)')
        test_rows, test_info = [], 'absent'
    else:
        test_rows = read_test_list(test_list)
        test_info = {'sha256': test_list['sha256'], 'rows': len(test_rows)}
    by_id = {item_of(x)[0]: x for x in items}
    small_kept = [by_id[i] for i in ids if item_of(by_id[i])[1] == 'small']
    test_keys = set(prompt_keys(test_rows))
    seen = sum(k in test_keys for k in prompt_keys(small_kept)) if test_keys else 0
    if seen:
        raise BuildRefused(f"{seen} kept small train rows show a test row's prompt (prompt_key; TESTP, E7 M4)")
    # the kept records, from every run folder the run log names
    by_task, lines = {}, {}
    for run_id in sorted(log):
        path = os.path.join(real_root, run_id, 'records.jsonl')
        if not os.path.isfile(path):
            continue
        for b, rec in jsonl_records(path):
            s = sha256_bytes(b)
            if s in admits:
                if (rec.get('provenance') or {}).get('run_id') != run_id:
                    raise BuildRefused("an admitted record's provenance.run_id is not the run folder it is in")
                lines[s] = (b, rec, os.path.join(real_root, run_id))
                by_task.setdefault((_runner(rec) or {}).get('task_id'), []).append(s)
    if set(lines) != set(admits):
        raise BuildRefused(f'{len(set(admits) - set(lines))} admitted records are not in the runs\' records.jsonl')
    outcome_kept = {i for i, o in outcomes.items() if o == 'kept'}
    admitted_tasks = {a.get('task_id') for a in admits.values()}
    if outcome_kept != admitted_tasks:
        raise BuildRefused('the outcome log\'s kept tasks are not the kept manifest\'s admits (no curation)')
    if any(len(by_task.get(t, [])) != 1 for t in ids):
        raise BuildRefused('a kept task has no admitted record, or more than one')
    chosen = [by_task[t][0] for t in ids]
    # the per-record rules: kept (a)-(e) but (d), the mode's markers, the people limits, the C13 recount
    per_person, rows, recount = {}, [], []
    system_text = None
    for s in chosen:
        rec = lines[s][1]
        probs = keep_problems(rec, dry=mode == 'dry')
        if probs:
            raise BuildRefused(f'a kept record fails rule {probs[0][0]} ({probs[0][1][:160]})')
        why = mode_problem(rec, mode, blocks, pins) or ledger_problem(rec, mode, led)
        if why:
            raise BuildRefused(why)
        kind = rec['task']['kind']
        pid = (rec.get('meta') or {}).get('person_id')
        per_person.setdefault(pid, {'full': 0, 'small': 0})[kind] += 1
        if per_person[pid][kind] > 1:
            raise BuildRefused(f'a person has more than one {kind} record (ruling 17: at most 1 full + 1 small)')
        n = LL.record_tokens(rec)
        offered = kept['offered'].get(s)
        if offered != n:
            recount.append(s)
        text = LL.system_text_for(rec)
        if system_text is None:
            system_text = text
        elif text != system_text:
            raise BuildRefused('the kept records do not share one system text')
        rows.append({'record_sha256': s, 'task_id': (_runner(rec) or {}).get('task_id'), 'kind': kind,
                     'family': rec['task']['family'], 'n_tokens': n})
    if recount:
        raise BuildRefused(f'{len(recount)} records recount to another n_tokens than KeepRun was offered (C13)')
    mix = {k: sum(r['kind'] == k for r in rows) for k in MIX}
    if mode == 'r3a' and mix != MIX:
        raise BuildRefused(f'short mix: {mix["full"]} full + {mix["small"]} small, not {MIX["full"]} + '
                           f'{MIX["small"]} (ruling 15: report and stop, no padding)')
    # the folder and the sft file: the kept lines, byte for byte
    out = os.path.join(real_root, 'sft', build_id)
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,63}', str(build_id)) or os.path.lexists(out):
        raise BuildRefused('the build id is not a plain name, or its folder exists (a build is never reused)')
    no_link_below(real_root, out)
    os.makedirs(os.path.join(out, FILES['images']))
    no_link_below(real_root, out)
    sft_path = os.path.join(out, FILES['sft'])
    sft_sha = write_new(sft_path, b''.join(lines[s][0] + b'\n' for s in chosen))
    # export_file in r3a mode: every record, in order, nothing dropped; the adults' keep-time part is the gate
    gate_cls = gate_cls or _gate_cls()
    adults = EX.R3aAdults(EX.AdultTable(people_path, people_sha256), submitted_checker(admits, gate_cls))
    views, rep = EX.export_file(sft_path, r26(), log, adults=adults, system_pins=None, mode='r3a', dry=mode == 'dry')
    drops = {k: v for k, v in rep.items() if k.endswith('_dropped') and v}
    if 'refused' in rep or drops or len(views) != len(chosen) or rep.get('line_sha256') != chosen:
        raise BuildRefused(f'export_file (r3a) did not return every kept record in order: '
                           f'{rep.get("refused") or drops or "a count or order differs"}')
    train = ''.join(train_line(v) for v in views).encode('ascii')
    # re-export the written file: the same train bytes (line for line)
    views2, rep2 = EX.export_file(sft_path, r26(), log, adults=adults, system_pins=None, mode='r3a',
                                  dry=mode == 'dry')
    if ''.join(train_line(v) for v in views2).encode('ascii') != train:
        raise BuildRefused('a second export of the written sft file gives other train bytes')
    if rep2.get('pins_sha256') != rep.get('pins_sha256') or (pins_sha is not None
                                                              and rep.get('pins_sha256') != pins_sha):
        raise BuildRefused('the exports did not both run the pins file this build read (N2: report pins_sha256)')
    for v, s in zip(views, chosen):
        if v != EX.training_view(lines[s][1])[0]:
            raise BuildRefused('a train view is not the record\'s training view')
    partial = os.path.join(out, FILES['train'] + PARTIAL)       # N1: renamed only once every check has passed
    train_sha = write_new(partial, train)
    # the loss mask on every line, the token counts, the images
    shas = {}                                   # N2: {sha256: size}; one image never has two sizes
    for row, v, s in zip(rows, views, chosen):
        ids, labels, info = LL.loss_labels_r3a(v, system_text)
        probs = LL.masked_loss_problems_r3a(v, system_text, ids, labels)
        if probs:
            raise BuildRefused(f'the loss mask fails on a kept line: {probs[0][:160]}')
        if len(ids) != row['n_tokens']:
            raise BuildRefused('loss_labels_r3a and record_tokens count differently')
        row['n_loss_tokens'] = sum(x != LL.IGNORE for x in labels)
        row['n_images'] = info['n_images']
        run_dir = lines[s][2]
        for h, size in image_items(lines[s][1]):
            if h in shas:
                if shas[h] != list(size or []):
                    raise BuildRefused(f'image {h[:12]}: two records state two sizes for it')
                continue
            data = image_bytes(h, size, run_dir)
            if write_new(os.path.join(out, FILES['images'], f'{h}.jpg'), data) != h:
                raise BuildRefused(f'image {h[:12]}: the copy does not hash to its name')
            shas[h] = list(size or [])
    ov = {'test_list': test_info, 'key_seen': seen, 'contained': contained(views, test_rows)}
    if pins_sha is not None and sha256_bytes(_regular(EX.R3A_PINS_FILE, 'the pins file')) != pins_sha:
        raise BuildRefused('the pins file changed during the build')
    train_path = os.path.join(out, FILES['train'])
    no_link_below(real_root, out)
    if os.path.lexists(train_path):
        raise BuildRefused(f'{FILES["train"]} exists before the rename')
    os.rename(partial, train_path)
    manifest = {
        'mode': mode, 'commit': commit, 'pins': _pins_block(pins, people_sha256),
        'pins_provisional': pins_sha is not None, 'pins_file_sha256': rep['pins_sha256'],
        'model_md5': model_md5(), 'code_sha256': code, 'r2_inputs': INP.summary(),
        'split': {'block': blocks[mode], 'kind': KIND_OF[mode], 'ledger_sha256': led_sha},
        'files': {'sft': {'name': FILES['sft'], 'sha256': sft_sha, 'lines': len(chosen)},
                  'train': {'name': FILES['train'], 'sha256': train_sha, 'lines': len(views)},
                  'images': {'set_sha256': image_set_sha256(shas), 'count': len(shas)}},
        'lines': rows, 'max_n_tokens': max([r['n_tokens'] for r in rows] or [0]), 'mix': mix,
        'mix_enforced': mode == 'r3a', 'select_kept': select_report, 'overlap': ov,
        'inputs': {'kept_manifest_sha256': kept_sha256, 'run_log_sha256': _file_sha(run_log),
                   'people_table_sha256': people_sha256, 'dataset_run_id': kept['dataset_run_id'],
                   'plan_sha256': kept['plan_sha256'], 'outcome_log_sha256': kept['outcome_log_sha256']},
        'keep_pins': [{k: admits[s].get(k) for k in ('run_id', 'n', 'table_sha256', 'report_sha256')}
                      for s in chosen]}
    if mode == 'dry':
        manifest['not_for_training'] = True
    write_new(os.path.join(out, FILES['manifest']), (json.dumps(manifest, indent=1, sort_keys=True) + '\n').encode())
    return manifest


def _file_sha(path):
    with open(path, 'rb') as f:
        return sha256_bytes(f.read())


def _gate_cls():
    """runner/r3a_gate.Gate, loaded by path (it loads facelib only when a check needs the library)."""
    import importlib.util
    import sys
    if 'r2_r3a_gate' not in sys.modules:
        path = os.path.join(repo_root(), 'runner', 'r3a_gate.py')
        spec = importlib.util.spec_from_file_location('r2_r3a_gate', path)
        m = importlib.util.module_from_spec(spec)
        sys.modules['r2_r3a_gate'] = m
        try:
            spec.loader.exec_module(m)
        except BaseException:
            sys.modules.pop('r2_r3a_gate', None)
            raise
    return sys.modules['r2_r3a_gate'].Gate


def build_dev(root, build_id, records):
    """'dev': synthetic, stamped records (P24b's dev writer: licence 'test', meta.not_for_training) as [(line bytes,
    record)]; never export_file. The sft lines are the records' lines; the train lines are training_view's; the
    manifest says not_for_training true. Images are not copied (dev images are Sim2 stand-ins)."""
    if not records:
        raise BuildRefused('a dev build needs its records')
    for b, rec in records:
        if not EX.has_stamp(rec) or (rec.get('provenance') or {}).get('licence_tag') != EX.TEST_TAG:
            raise BuildRefused('a dev build takes only stamped records with the test tag')
    out = os.path.join(os.path.realpath(root), 'sft', build_id)
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,63}', str(build_id)) or os.path.lexists(out):
        raise BuildRefused('the build id is not a plain name, or its folder exists (a build is never reused)')
    no_link_below(os.path.realpath(root), out)
    os.makedirs(out)
    no_link_below(os.path.realpath(root), out)
    sft_sha = write_new(os.path.join(out, FILES['sft']), b''.join(b + b'\n' for b, _ in records))
    views = [EX.training_view(rec)[0] for _, rec in records]
    train_sha = write_new(os.path.join(out, FILES['train']), ''.join(train_line(v) for v in views).encode('ascii'))
    manifest = {'mode': 'dev', 'not_for_training': True,
                'files': {'sft': {'name': FILES['sft'], 'sha256': sft_sha, 'lines': len(records)},
                          'train': {'name': FILES['train'], 'sha256': train_sha, 'lines': len(views)}}}
    write_new(os.path.join(out, FILES['manifest']), (json.dumps(manifest, indent=1, sort_keys=True) + '\n').encode())
    return manifest


INP.e7_guard('r2.sft_r3a')
