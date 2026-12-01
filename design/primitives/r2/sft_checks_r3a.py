"""L2a: the SFT data checks of R3a, the gate before R3a's first SFT step (package L2a).

"R3a started" (R3a plan section 1 item 3; PREREG_R3a section 9) needs L2a's checks passed in full: the mask, the token
bound, image-token counts, the ledger and provenance never Claude. L2b's trainer refuses to train without this
module's pass report (r1_codeact/sft_source.verify_pass_report), and the report's sha256 goes into L2b's manifest.
Design note l2a_design_1148, approved 17 Nov with rulings 1-13.

L2a is the gate, so it trusts no verdict of the writer (R2i-a). It runs in a fresh `python -I` process on the files as
they lie on D: and re-runs the ONE shared decider of each rule from the commit of record. It never re-implements one:
  - R2i-a: loss_labels_r3a, masked_loss_problems_r3a and record_tokens (THE 16,000-token count), train_line and
    keep_problems; the exporter's export_file in r3a mode (R26R3a, R3aAdults);
  - R2g-a: select_kept (small rows and full entries), prompt_key, fam_key, R3A_MIX, mix_sha256 and r1_hits;
  - photoreal/split_guard, runner/r3a_gate.Gate, keep_time.stratum_of, records.check_record, plans.render_calls,
    chat.image_tokens and the LFM3 processor (in a child process: sft_image_count_r3a.py).
Where it is cheap it adds an invariant that does not depend on those deciders (the decoded loss runs, the image bytes,
decode and q90 tables, the ledger counts, the person-id and R-1 scans). The checks (source rules in SOURCES):
  code        every loaded code file equals its git blob at --commit (pin 1); dry mode records the dirty files;
  files       the files and the build manifest agree; every sft line is a line of its run's records.jsonl; the pins,
              model md5s and code shas; train = export_file(sft, mode r3a) by R2i-a's train_line, byte for byte;
  provenance  provenance.model is the oracle pin 'oracle_r2:<sha8 of the blob at the commit>', never Claude; world,
              tag, seed, run IDs, the run log, the R3a markers (dry: the run ID prefix and meta.runner.dry_run; the
              block is the ledger check's), records.check_record, no stamp, no string that hashes to a ledger claim
              run ID;
  mask        masked_loss_problems_r3a on every train line, and the loss runs decode to exactly the 'assistant'
              turns' markup + <|im_end|>;
  bound       record_tokens <= 16,000 on every line, = len(ids) of the train line, = the manifest's and the kept
              manifest's counts;
  images      exactly the referenced images, each sha-correct, an RGB JPEG at its stated size with the q90 tables;
              per image the processor's count = loss_labels' run = chat.image_tokens; no final front (the eval-shot
              render, meta.runner.final_front) is referenced by a line (design C5);
  ledger      each person in the profile's block kind (r3a_trn; dry: r3a_dev) with meta.block that block, on the
              block's list, at most one full and one small; no other person's id; the face binding (target table for a
              full episode, the start face for a small task); the plan's target table is the block kind's; production
              reads only this tree's ledger (no inputs or $CHARGEN_LEDGER override), and plan.json's ledger is exactly
              {source, keep}, each with that ledger's sha256;
  mix         full then small, each in task-list order; R3A_MIX per key; kept set = kept manifest = outcome log =
              select_kept; keep_problems rules a and b; the keep-time 'submitted' gate per record;
  overlap     no R3a test-task prompt (prompt_key) in a train line; no eval or test target reference image in one;
              full-episode text matches are reported only (ruling 5). Every given test list holds rows, all of split
              'test', with unique ids and unique (person, kind) pairs, each person in an r3a_test block
              (production: at R2g-a's test quotas, n_test per mix key and FULL_SPLITS test n); duplicate test prompt
              keys are counted only; every given target table is an object of the ledger's r3a_eval / r3a_test block
              with rows of that block's people that each name a refs[].image_sha256; a train small line's rebuilt
              key equals prompt_key of its own task row (the key's positive control);
  r1          no label key and no R-1 word (r1_hits) in any value or key of the records, nor in the system text
              (ruling 6: fail closed everywhere); an audit hook refuses the label files;
  system      the system file's bytes, their sha256, SYSTEM_PINS_R3A, the blob at the commit and every line agree.
Every check always runs. A check that could not run on a line because a shared computation failed there is 'blocked'
(it names the failed check); only 'passed' passes. A planted fault fails exactly its own check, or its own check and
'files' when the exporter refuses it too (ruling 2).

Profiles: production (--mode r3a: block r3a_trn, split train, 100 full + 150 small, R3A_MIX, the tree's own
runner/r3a_pins.py, every dry marker refused, --commit required); dry (--mode dry, the 18 Nov checkpoint: block
r3a_dev, split dev, all three dry markers required, the mix reported, provisional pins from --pins-file accepted,
--commit defaults to the tree's HEAD; never a production pass).

Outputs, write-once, under <dataset root>/l2a/<build_id>/<n>/ (n: the next free number), with SHA256SUMS:
  pass_report.json   production, every check passed (production true): the only file L2b accepts;
  dry_report.json    dry, every check passed: not_for_training true;
  test_report.json   a test profile;
  fail_report.json   any failure (passed false). A failure never leaves a pass report, not even a partial one.
Reports hold input and code sha256s, per-check statuses, counts and problems (line numbers, task ids and locations,
never a person id, a claim run ID, an R-1 word or record text).

    nice -n 19 PY -I -B design/primitives/r2/sft_checks_r3a.py check --build <root>/sft/<build_id> \\
        --mode r3a|dry --inputs <inputs.json> [--commit <commit of record>] [--pins-file <dry pins>] [--model DIR]
inputs.json: {test_small_tasks, test_full_tasks, eval_target_table, test_target_table: {path, sha256} (dry: may be
null), r3a_mix_sha256 (production), ledger: {path} (dry and test only: $CHARGEN_LEDGER, else this tree's ledger;
production refuses both overrides and reads ROOT/photoreal/block_ledger.json)}.
"""
import ast
import functools
import hashlib
import importlib
import importlib.util
import io
import json
import os
import re
import shutil
import socket
import stat
import subprocess
import sys
import tempfile
import time
from collections import Counter
from typing import NamedTuple

if __name__ == '__main__' and not __package__:       # run as a script (python -I keeps r2/ off sys.path): load r2/ as
    _d = os.path.dirname(os.path.abspath(__file__))    # a package by path, then run r2.sft_checks_r3a.main()
    _s = importlib.util.spec_from_file_location('r2', os.path.join(_d, '__init__.py'), submodule_search_locations=[_d])
    _m = importlib.util.module_from_spec(_s)
    sys.modules['r2'] = _m
    _s.loader.exec_module(_m)
    os.environ['CHARGEN_LAPTOP'] = '1'                 # S66: a laptop entry point
    sys.exit(importlib.import_module('r2.sft_checks_r3a').main())

from . import r2_inputs as INP  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))      # design/primitives/r2
PRIM = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(PRIM))           # the tree
REL_SELF = 'design/primitives/r2/sft_checks_r3a.py'
REL_CHILD = 'design/primitives/r2/sft_image_count_r3a.py'
CHILD = os.path.join(ROOT, REL_CHILD)
D_DATA = '/data/chargen_data'                           # per-person data lies strictly under this folder (D:)
SCHEMA = 'chargen-l2a/1'
TOKEN_BOUND = 16_000                                     # C13; L2b's max_length
N_FULL, N_SMALL = 300, 290                               # R3b: 590 kept (R3a: 100 + 150, PREREG_R3a section 3)
# P26b's dataset root (runner/r3a_dataset.py as of 17 Nov 12:41): plan.json, run_log.jsonl, kept_manifest.json,
# outcome_log.jsonl, <run_id>/records.jsonl; R2i-a's build folder <root>/sft/<build_id>/. One place, so a renamed
# file is one edit. plan.json: dataset_run_id, split, dry_run, model, seed, mode, pins {name: {value, provisional}},
# task_lists {full, small}, people_g14 {table, report}, target_table and items' file pins ({path, sha256}),
# mix_sha256, tasks. kept_manifest.json: dataset_run_id, plan_sha256, outcome_log_sha256, dry_run, admitted
# (keep_time.KeepRun.admitted()), records [{record_sha256, task_id, quota_key, n_tokens, front_sha256}], offered
# {record_sha256: n_tokens} (every record offered to KeepRun, kept or not) and counts {kept, offered} (coordinator,
# 17 Nov). Other keys are allowed (no key-set comparison).
PLAN_REL, KEPT_NAME, OUTCOME_NAME = 'plan.json', 'kept_manifest.json', 'outcome_log.jsonl'
RUN_LOG_NAME = 'run_log.jsonl'
SFT_NAME, TRAIN_NAME = 'sft_code_250.jsonl', 'train_code_250.jsonl'
MANIFEST_NAME, IMAGES_DIR = 'sft_manifest_r3a.json', 'images'
SYSTEM_FILE = 'system_r3a_code.txt'
SYSTEM_REL = 'design/primitives/r2/' + SYSTEM_FILE
ORACLE_REL = 'design/primitives/r2/oracle_r2.py'
ORACLE_PREFIX = 'oracle_r2:'
EPISODE_REL = 'r1_codeact/codeact_episode.py'           # WALL_BASIS and CAPS['image_limit'], read as source (ast)
LEDGER_REL = 'photoreal/block_ledger.json'
PROD_LEDGER = os.path.join(ROOT, LEDGER_REL)           # production's only ledger (review S3)
HELD_KINDS = {'eval_target_table': 'r3a_eval', 'test_target_table': 'r3a_test'}      # the held-out tables' blocks
PLAN_LEDGER_KEYS = {'source', 'keep'}                  # plan.json's ledger: P26b's two {path, sha256} entries
DRY_RUN_PREFIX = 'r3a-dry-'
RUN_ID_RE = re.compile(r'^r3a-[A-Za-z0-9][A-Za-z0-9._-]{0,123}$')     # r3a_markers.RUN_ID_RE
PLAIN_RE = re.compile(r'[A-Za-z0-9][A-Za-z0-9._-]{0,127}')
PROVENANCE_FIELDS = ('model', 'run_id', 'seed', 'world', 'licence_tag')
PIN_NAMES = ('PREREG_R3A_SHA256', 'LICENCE_TAG_R3A', 'SYSTEM_PINS_R3A', 'ORACLE_MODEL_R3A', 'K_TABLE_R3A_SHA256')
NEEDED_PINS = ('PREREG_R3A_SHA256', 'LICENCE_TAG_R3A', 'SYSTEM_PINS_R3A', 'ORACLE_MODEL_R3A')
# R-1 keys: runner/r3a_faces.FORBIDDEN_KEYS (a test checks they are equal); any key whose [^A-Za-z]+ tokens hit
# R2g-a's r1_hits is refused too.
FORBIDDEN_KEYS = ('age',)
R1_EXTRA_KEYS = ()
CLAUDE_WORDS = re.compile(r'claude|anthropic', re.I)    # beside the exporter's CLAUDE regex
LIBRARY_PREFIX = 'identity_v21'
R3A_RUN = 'r3a'
GROOM_BUILDER = 'stable_v1'
SUBMITTED_POPULATION = 'r3a_submitted'
FACE_REF_KEYS = {'library', 'id', 'sha256'}             # P26a's face ref (small_start's face; P24c's r3a_start_face)
PERSON_ID = re.compile(r'(?<![A-Za-z0-9])(?:dev|trn|gen|battery|pt)[0-9]{3,}(?![0-9])')
SHA_RE = re.compile(r'[0-9a-f]{64}')
COMMIT_RE = re.compile(r'[0-9a-f]{40}')
TOKEN_SPLIT = re.compile(r'[\s"\'`,;:()\[\]{}=<>/]+')
JPEG_MAGIC = b'\xff\xd8\xff'
KEEP_RULES_HERE = ('a', 'b')     # keep_problems' rules the mix check owns; 'c' (export r3a) is files', 'e' bound's
MAX_PROBLEMS = 50
CHECKS = ('files', 'provenance', 'mask', 'bound', 'images', 'ledger', 'mix', 'overlap', 'r1', 'system', 'code')
SOURCES = {
    'code': 'PREREG_R3a pin 1 (commit of record); ruling 12 (--commit required in production)',
    'files': "R2i-a section 1 (sft = kept lines byte for byte; train = export_file line for line); r3_scope row C; "
             "R3a plan section 1 item 2; ruling 3 (dry markers)",
    'provenance': "R3a plan section 1 item 3 (never Claude); ruling 17 Nov 11:37 (provenance.model = "
                  "'oracle_r2:<sha8>'); PREREG_R3a section 7; must (j) markers; P24c RUNNER_KEYS; ruling 3",
    'mask': 'loss_labels decision 3 (12 Nov): loss only on assistant turns; R2i-a section 6 (TestLossMask)',
    'bound': 'C13 (16,000 LFM3 tokens, images expanded); ruling 17 Nov 11:34 (record_tokens is THE count)',
    'images': 'D9 (the exact JPEG q90 bytes); ruling 17 Nov 11:17 (stored bytes by sha, never re-rendered); L2b '
              'section 2 (three counts agree); rulings 1 and 10',
    'ledger': 'PREREG_R3a section 2 ledger blocks and draft 2 section 2 (at most one full + one small per r3a_trn '
              'person); R-2; split_guard; ruling 7 (face binding); ruling 11 (the live ledger)',
    'mix': 'PREREG_R3a section 3 Mix; R3A_MIX; R2i-a section 3 (kept a-e, order); P26b section 5; ruling 4',
    'overlap': 'E7 M4 amendment (12 Nov); R2i-a Q10; ruling 5',
    'r1': 'R-1 (16 Nov); PREREG_R3a section 2; R2g-a review M2 (token scan); ruling 6 (fail closed everywhere)',
    'system': 'R3 scope L203 (template parity); R2i-a F1; PREREG_R3a pin 5 (SYSTEM_PINS_R3A)',
}
REPORT_NAMES = {'production': 'pass_report.json', 'dry': 'dry_report.json', 'test': 'test_report.json'}
FAIL_NAME = 'fail_report.json'
# R-1 (PREREG_R3a draft 2 section 2) and the hard rules: no L2a process opens these
REFUSED_OPEN = (re.compile(r'(^|/)presets_meta\.json$'), re.compile(r'(^|/)u9_labels(/|$)'),
                re.compile(r'(^|/)quarantine(/|$)'), re.compile(r'(^|/)identities/PR'),
                re.compile(r'^/data/other_private(/|$)'), re.compile(r'/private/other_project(/|$)'))


class LoadError(Exception):
    """An input cannot be read, parsed or matched to its pin: every check but code is blocked by 'files'."""


class DeciderMissing(RuntimeError):
    """A shared decider is not in this tree (fail closed: L2a never stands in for one)."""


class ProcessorError(RuntimeError):
    """The processor child failed (pins, isolation, an image, or its own two counts)."""


class Profile(NamedTuple):
    name: str           # 'production' | 'dry' | 'test'
    mode: str           # the build manifest's mode: 'r3a' (production, test) or 'dry'
    block_kind: str     # the ledger kind of every record's person
    split: str          # the task lists' split
    n_full: object      # int, or None (counted, not checked)
    n_small: object
    mix: object         # 'R3A_MIX' (the decider's constant), a tuple of R3A_MIX's form, or None (reported only)
    min_lines: int
    token_bound: int


PRODUCTION = Profile('production', 'r3a', 'r3a_trn', 'train', N_FULL, N_SMALL, 'R3A_MIX', N_FULL + N_SMALL,
                     TOKEN_BOUND)
DRY = Profile('dry', 'dry', 'r3a_dev', 'dev', None, None, None, 10, TOKEN_BOUND)    # the 18 Nov checkpoint: >= 10


def is_production(profile):
    return profile is PRODUCTION


def is_dry(profile):
    return profile.name == 'dry'


# ------------------------------------------------------------------------------------------------ small helpers
def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def canon(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), ensure_ascii=False)


def image_set_sha256(shas):
    """The manifest's images.set_sha256: sha256 of ''.join(sha + '\\n' for sha in sorted(shas))."""
    return sha256_bytes(''.join(s + '\n' for s in sorted(shas)).encode())


@functools.lru_cache(maxsize=8192)
def real(path):
    """os.path.realpath, once per path and process (each lstat on D: costs about 20 ms; a check resolves the same
    few paths for every record)."""
    return os.path.realpath(path)


def under(path, base):
    """path lies strictly under base (both resolved)."""
    p, b = real(path), real(base)
    return p != b and os.path.commonpath([p, b]) == b


def read_nofollow(path):
    """The bytes of a regular file, opened without following a symlink."""
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise OSError('not a regular file')
        chunks = []
        while True:
            b = os.read(fd, 1 << 20)
            if not b:
                break
            chunks.append(b)
        return b''.join(chunks)
    finally:
        os.close(fd)


def _no_dup(pairs):
    d = {}
    for k, v in pairs:
        if k in d:
            raise ValueError(f'duplicated JSON key {k[:40]!r}')
        d[k] = v
    return d


def _no_const(c):
    raise ValueError(f'JSON constant {c} is refused')


def loads_strict(b, what):
    """One JSON value from UTF-8 bytes: no BOM, no duplicated key, no NaN or Infinity."""
    try:
        if b.startswith(b'\xef\xbb\xbf'):
            raise ValueError('a BOM')
        return json.loads(b.decode('utf-8'), object_pairs_hook=_no_dup, parse_constant=_no_const)
    except (UnicodeDecodeError, ValueError, RecursionError) as e:
        raise LoadError(f'{what}: not strict JSON ({type(e).__name__}: {str(e)[:120]})') from None


def jsonl_lines(b, what):
    """The lines of a JSONL file as bytes without their '\\n': it ends with '\\n', holds no '\\r' and no blank line."""
    if not b:
        raise LoadError(f'{what}: empty')
    if not b.endswith(b'\n'):
        raise LoadError(f'{what}: the last line has no newline')
    if b'\r' in b:
        raise LoadError(f'{what}: a carriage return')
    lines = b[:-1].split(b'\n')
    if any(not ln.strip() for ln in lines):
        raise LoadError(f'{what}: a blank line')
    return lines


def walk(obj, path='', depth=0):
    """(path, key, value) of every node of a JSON value: key is the dict key that holds value (None for list
    items)."""
    if depth > 200:
        raise ValueError('nested too deep')
    if isinstance(obj, dict):
        for k, v in obj.items():
            p = f'{path}.{k}' if path else str(k)
            yield p, k, v
            yield from walk(v, p, depth + 1)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            p = f'{path}[{i}]'
            yield p, None, v
            yield from walk(v, p, depth + 1)


def strings(obj):
    """(path, string) of every string value of a JSON value (keys are not values)."""
    if isinstance(obj, str):
        yield '', obj
    for p, _k, v in walk(obj):
        if isinstance(v, str):
            yield p, v


def keys(obj):
    for p, k, _v in walk(obj):
        if k is not None:
            yield p, k


def shape(path):
    """A JSON path with its list indices dropped (turns[3].calls[0] -> turns[].calls[]) and each key cut to 40
    characters: a location, never a value."""
    return '.'.join(x[:40] for x in re.sub(r'\[\d+\]', '[]', path).split('.'))[:120]


def text_of(content):
    """A user turn's text: the string, or its text items joined (images left out)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return ''.join(x.get('text', '') for x in content if isinstance(x, dict) and x.get('type') == 'text')
    return ''


def image_items(view):
    """[(sha256, size)] of every image a record or view shows, in the order loss_labels expands them: user content
    items (type image), then per call its result images (records.image_items' reading)."""
    out = []
    for t in view.get('turns') or []:
        c = t.get('content') if isinstance(t, dict) else None
        for it in c if isinstance(c, list) else []:
            if isinstance(it, dict) and it.get('type') == 'image':
                out.append((it.get('sha256'), it.get('size')))
        for call in (t.get('calls') or []) if isinstance(t, dict) else []:
            r = call.get('result') if isinstance(call, dict) else None
            for im in (r.get('images') or []) if isinstance(r, dict) else []:
                out.append((im.get('sha256') if isinstance(im, dict) else None,
                            im.get('size') if isinstance(im, dict) else None))
    return out


def get(d, *path):
    """d[path[0]][path[1]]..., or None when any step is missing or not a dict."""
    for k in path:
        if not isinstance(d, dict):
            return None
        d = d.get(k)
    return d


def is_int(x):
    return isinstance(x, int) and not isinstance(x, bool)


def block_kind(led, name):
    """The ledger's kind of the block named name, or None."""
    for b in get(led, 'blocks') or []:
        if isinstance(b, dict) and isinstance(name, str) and b.get('block') == name:
            return b.get('kind')
    return None


def not_false(v):
    """A dry_run value other than absent (None) or False: any other value (True, 1, 'yes', 0) is a dry marker."""
    return v is not None and v is not False


def same_int(x, n):
    """x is an int (never a bool or a float) equal to n."""
    return is_int(x) and x == n


def row_id(row):
    """A task-list item's id: a small row's 'id', a full entry's spec.task_id (R2g-a's item_fields)."""
    return get(row, 'spec', 'task_id') if 'spec' in row else row.get('id')


def row_task(row):
    """(kind, family, recovery, variant) of a task-list item: a small row carries family, recovery and variant; a
    full entry carries task {family, recovery}."""
    if 'spec' in row:
        return 'full', get(row, 'task', 'family'), get(row, 'task', 'recovery'), None
    return 'small', row.get('family'), row.get('recovery'), row.get('variant')


def source_constant(rel, name, root=None):
    """A module-level constant of a source file, read with ast (the module is never imported)."""
    src = read_nofollow(os.path.join(root or ROOT, rel)).decode('utf-8')
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise DeciderMissing(f'{rel} has no constant {name}')


def git_blob(commit, rel, root=None):
    """The bytes of rel at commit in this tree's git, or None (no such commit or path). Read-only git."""
    env = dict(os.environ, GIT_OPTIONAL_LOCKS='0')
    try:
        r = subprocess.run(['git', '-C', root or ROOT, 'cat-file', 'blob', f'{commit}:{rel}'], capture_output=True,
                           env=env, timeout=120)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return r.stdout if r.returncode == 0 else None


def git_head(root=None):
    env = dict(os.environ, GIT_OPTIONAL_LOCKS='0')
    try:
        r = subprocess.run(['git', '-C', root or ROOT, 'rev-parse', 'HEAD'], capture_output=True, text=True, env=env,
                           timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return None
    h = r.stdout.strip()
    return h if r.returncode == 0 and COMMIT_RE.fullmatch(h) else None


# ------------------------------------------------------------------------------------------------ the processor leg
def processor_counts(model_dir, items, tmp_root='/var/tmp'):
    """{counts {sha: n}, sizes, versions, model_pins} from sft_image_count_r3a.py in a child process (ruling 1): -I,
    offline, HF_MODULES_CACHE and HF_HOME in a new /var/tmp/l2a_* folder that is removed afterwards."""
    base = tempfile.mkdtemp(prefix='l2a_', dir=tmp_root)
    try:
        mod, home = os.path.join(base, 'mod'), os.path.join(base, 'home')
        os.mkdir(mod)
        os.mkdir(home)
        lst, out = os.path.join(base, 'list.json'), os.path.join(base, 'out.json')
        with open(lst, 'x', encoding='utf-8') as f:
            json.dump(items, f)
        env = {'PATH': os.environ.get('PATH', '/usr/bin:/bin'), 'HOME': home, 'TMPDIR': base,
               'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'HF_MODULES_CACHE': mod, 'HF_HOME': home,
               'PYTHONDONTWRITEBYTECODE': '1', 'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2',
               'OPENBLAS_NUM_THREADS': '2', 'CUDA_VISIBLE_DEVICES': ''}
        r = subprocess.run(['nice', '-n', '19', sys.executable, '-I', '-B', CHILD, '--model', model_dir, '--list', lst,
                            '--out', out], env=env, capture_output=True, text=True, timeout=1100, cwd=base)
        if r.returncode != 0:
            raise ProcessorError(f'the processor child exited {r.returncode}: {r.stderr.strip()[-600:]}')
        with open(out, encoding='utf-8') as f:
            return json.load(f)
    finally:
        shutil.rmtree(base, ignore_errors=True)


# ------------------------------------------------------------------------------------------------ the deciders
DECIDER_NAMES = ('loss_labels', 'masked_loss_problems', 'record_tokens', 'train_line', 'keep_problems', 'export',
                 'select_kept', 'prompt_key', 'fam_key', 'R3A_MIX', 'mix_sha256', 'r1_hits', 'stratum_of',
                 'render_calls', 'tok', 'image_tokens', 'check_record', 'gate', 'split_guard', 'pins',
                 'pin_problems', 'pins_source', 'claude_re', 'has_stamp', 'processor_counts', 'blob', 'model_md5',
                 'model_dir', 'system_path', 'ledger_path', 'wall_basis', 'image_limit', 'code_files',
                 'inputs_mode', 'full_test_n')


class Deciders:
    """The shared deciders L2a calls, by name. load_deciders() takes them from this tree; tests pass fakes for the
    ones not yet on main. export(sft_path, run_log_path, adult_path, adult_sha256, submitted) -> (views, report);
    gate(table_path, table_sha256, report_path, report_sha256).check(kind, subject); processor_counts({sha: path})
    -> {counts, sizes, versions, model_pins}; blob(commit, rel) -> bytes or None; code_files() -> [rel] of the code
    loaded; pins: {name: value}; pins_source: 'tree' or the sha256 of the dry pins file."""

    def __init__(self, **kw):
        missing = [n for n in DECIDER_NAMES if n not in kw]
        extra = [n for n in kw if n not in DECIDER_NAMES]
        if missing or extra:
            raise DeciderMissing(f'deciders missing {missing}, unknown {extra}')
        self.__dict__.update(kw)


def _load_path(name, path):
    m = sys.modules.get(name)
    if m is not None:
        return m
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    try:
        spec.loader.exec_module(m)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return m


def _runner(sub):
    """runner.<sub>, with runner/ loaded as a package by path (its modules use relative imports)."""
    if 'runner' not in sys.modules:
        d = os.path.join(ROOT, 'runner')
        spec = importlib.util.spec_from_file_location('runner', os.path.join(d, '__init__.py'),
                                                      submodule_search_locations=[d])
        m = importlib.util.module_from_spec(spec)
        sys.modules['runner'] = m
        spec.loader.exec_module(m)
    return importlib.import_module(f'runner.{sub}')


def _need(modname, what):
    try:
        return importlib.import_module(modname)
    except ModuleNotFoundError as e:
        raise DeciderMissing(f'{what}: {modname} cannot be imported from this tree ({e})') from None


def _attr(mod, name, what):
    if not hasattr(mod, name):
        raise DeciderMissing(f'{what}: {mod.__name__} has no {name}')
    return getattr(mod, name)


def _full_test_n(FAM):
    fs = _attr(FAM, 'FULL_SPLITS', 'R2g-a')
    n = get(fs, 'test', 'n')
    if not is_int(n):
        raise DeciderMissing("R2g-a: FULL_SPLITS['test']['n'] is not an int")
    return n


def _export_real(EX, pins_file, profile, sft_path, run_log_path, adult_path, adult_sha256, submitted):
    """export_file in r3a mode as R2i-a's writer calls it (R2i-a, 17 Nov: R26R3a(), R3aAdults(people, submitted),
    system_pins None: the exporter's own pins). Dry: the exporter reads the dry pins file (R2i-a's pins_file).
    dry= is the profile's (R2i-a patch 2, ruling (A) of 17 Nov): the exporter's r3a mode refuses every dry marker
    (meta.runner.dry_run, an r3a-dry- run id) unless dry=True, and then takes only dry-run records, as the writer's dry
    build calls it. Only the dry profile passes True; production, and a profile of None, pass False. A pins file
    never unlocks dry records by itself."""
    dry = profile is not None and is_dry(profile)
    old = EX.R3A_PINS_FILE
    if pins_file is not None:
        EX.R3A_PINS_FILE = os.path.realpath(pins_file)
    try:
        run_log = EX.load_run_log(run_log_path)
        adults = EX.R3aAdults(EX.AdultTable(adult_path, adult_sha256), submitted)
        return EX.export_file(sft_path, EX.R26R3a(), run_log, adults=adults, system_pins=None, mode='r3a',
                              dry=dry)
    finally:
        EX.R3A_PINS_FILE = old


def _check_record_with(REC, pins_mod, rec, mode):
    """records.check_record under the dry pins (dry only: records reads its module global P)."""
    old = REC.P
    REC.P = pins_mod
    try:
        return REC.check_record(rec, mode)
    finally:
        REC.P = old


def tree_code_files():
    """[rel] of every loaded module file inside this tree, plus the child and the source-read constant file."""
    out = {REL_SELF, REL_CHILD, EPISODE_REL}
    root = os.path.realpath(ROOT)
    for m in list(sys.modules.values()):
        f = getattr(m, '__file__', None)
        if isinstance(f, str) and f.endswith('.py'):
            p = os.path.realpath(f)
            if os.path.commonpath([p, root]) == root:
                out.add(os.path.relpath(p, root))
    return sorted(out)


def load_deciders(model_dir=None, pins_file=None, profile=None):
    """The real deciders of this tree. Fails closed (DeciderMissing) when one is not here: R2i-a's loss_labels_r3a
    and sft_r3a, R2g-a's families_r3a and the exporter's r3a mode must be in the tree that runs L2a. pins_file (dry
    only): a copy of runner/r3a_pins.py with provisional values, as R2i-a's dry build takes it. profile: the run's
    (export's dry= is the profile's, _export_real; None exports as production)."""
    LL = _need('r2.loss_labels_r3a', "R2i-a's mask fork")
    SFT = _need('r2.sft_r3a', "R2i-a's SFT writer")
    FAM = _need('r2.families_r3a', "R2g-a's families")
    PL = importlib.import_module('r2.plans')
    EX = INP.load('r2_exporter', 'dataengine/exporter.py')
    for n in ('R26R3a', 'R3aAdults', 'AdultTable', 'load_run_log', 'export_file', 'CLAUDE', 'has_stamp',
              'R3A_PINS_FILE'):
        _attr(EX, n, "the exporter's r3a mode (R2b-2a)")
    KT, RG, RP, REC = _runner('keep_time'), _runner('r3a_gate'), _runner('r3a_pins'), _runner('records')
    SG = _load_path('l2a_split_guard', os.path.join(ROOT, 'photoreal', 'split_guard.py'))
    CHAT = sys.modules.get('chat') or _load_path('chat', os.path.join(ROOT, 'r1_codeact', 'chat.py'))
    model_dir = model_dir or INP.model_dir()
    if pins_file is not None:
        pins_mod = _load_path('l2a_dry_pins', os.path.realpath(pins_file))
        pins_source = sha256_bytes(read_nofollow(pins_file))
        check_record = functools.partial(_check_record_with, REC, pins_mod)
    else:
        pins_mod, pins_source, check_record = RP, 'tree', REC.check_record
    return Deciders(
        loss_labels=_attr(LL, 'loss_labels_r3a', 'R2i-a'),
        masked_loss_problems=_attr(LL, 'masked_loss_problems_r3a', 'R2i-a'),
        record_tokens=_attr(LL, 'record_tokens', 'R2i-a'), train_line=_attr(SFT, 'train_line', 'R2i-a'),
        keep_problems=_attr(SFT, 'keep_problems', 'R2i-a'),
        export=functools.partial(_export_real, EX, pins_file, profile),
        select_kept=_attr(FAM, 'select_kept', 'R2g-a'), prompt_key=_attr(FAM, 'prompt_key', 'R2g-a'),
        fam_key=_attr(FAM, 'fam_key', 'R2g-a'), R3A_MIX=_attr(FAM, 'R3A_MIX', 'R2g-a'),
        mix_sha256=_attr(FAM, 'mix_sha256', 'R2g-a'), r1_hits=_attr(FAM, 'r1_hits', 'R2g-a'),
        stratum_of=KT.stratum_of, render_calls=PL.render_calls, tok=PL.ME.tok(), image_tokens=CHAT.image_tokens,
        check_record=check_record, gate=RG.Gate, split_guard=SG,
        pins={n: getattr(pins_mod, n, None) for n in PIN_NAMES}, pin_problems=pins_mod.pin_problems,
        pins_source=pins_source, claude_re=EX.CLAUDE, has_stamp=EX.has_stamp,
        processor_counts=functools.partial(processor_counts, model_dir), blob=git_blob,
        model_md5=dict(INP.MODEL_MD5), model_dir=model_dir, system_path=os.path.join(HERE, SYSTEM_FILE),
        ledger_path=os.environ.get('CHARGEN_LEDGER') or os.path.join(ROOT, LEDGER_REL),
        wall_basis=source_constant(EPISODE_REL, 'WALL_BASIS'),
        image_limit=source_constant(EPISODE_REL, 'CAPS')['image_limit'], code_files=tree_code_files,
        inputs_mode=INP.activate()['mode'], full_test_n=_full_test_n(FAM))


# ------------------------------------------------------------------------------------------------ the inputs
class Build:
    """Every input of one check, read once (O_NOFOLLOW, regular files), parsed strictly and sha-checked where a pin
    exists. shas: {name: sha256} of everything read (the report's inputs)."""

    def __init__(self, build_dir, inputs_path, profile, D):
        self.shas = {}
        self.absent = []
        d = os.path.realpath(build_dir)
        if not under(d, D_DATA):
            raise LoadError(f'the build is not strictly under {D_DATA} (per-person data lives on D: only)')
        if os.path.basename(os.path.dirname(d)) != 'sft':
            raise LoadError('a build lies in <dataset root>/sft/<build_id>/ (R2i-a section 7b)')
        self.dir, self.build_id = d, os.path.basename(d)
        self.root = os.path.dirname(os.path.dirname(d))
        self.manifest = loads_strict(self.read('manifest', os.path.join(d, MANIFEST_NAME)), 'the build manifest')
        if not isinstance(self.manifest, dict):
            raise LoadError('the build manifest is not an object')
        names = {}
        for k, want in (('sft', SFT_NAME), ('train', TRAIN_NAME)):
            n = get(self.manifest, 'files', k, 'name')
            if not (isinstance(n, str) and PLAIN_RE.fullmatch(n)):
                raise LoadError(f'the manifest names no plain {k} file')
            if is_production(profile) and n != want:
                raise LoadError(f'the {k} file is not {want!r}')
            names[k] = n
        self.sft_path = os.path.join(d, names['sft'])
        self.train_path = os.path.join(d, names['train'])
        self.sft_lines = jsonl_lines(self.read('sft', self.sft_path), 'the sft file')
        self.train_lines = jsonl_lines(self.read('train', self.train_path), 'the train file')
        self.sft = [loads_strict(b, f'sft line {i + 1}') for i, b in enumerate(self.sft_lines)]
        self.train = [loads_strict(b, f'train line {i + 1}') for i, b in enumerate(self.train_lines)]
        for what, recs in (('sft', self.sft), ('train', self.train)):
            if not all(isinstance(r, dict) for r in recs):
                raise LoadError(f'a {what} line is not an object')
        self.line_sha = [sha256_bytes(b) for b in self.sft_lines]          # keep_time's record_sha256
        self.images_dir = os.path.join(d, IMAGES_DIR)
        self.plan = loads_strict(self.read('plan', os.path.join(self.root, PLAN_REL)), 'plan.json')
        self.kept = loads_strict(self.read('kept_manifest', os.path.join(self.root, KEPT_NAME)), 'kept_manifest.json')
        self.outcomes = [loads_strict(b, 'an outcome line') for b in
                         jsonl_lines(self.read('outcome_log', os.path.join(self.root, OUTCOME_NAME)), 'outcome_log')]
        for what, x in (('plan.json', self.plan), ('kept_manifest.json', self.kept)):
            if not isinstance(x, dict):
                raise LoadError(f'{what} is not an object')
        if not all(isinstance(o, dict) for o in self.outcomes):
            raise LoadError('an outcome line is not an object')
        self.run_log_path = os.path.join(self.root, RUN_LOG_NAME)
        self.run_log = [loads_strict(b, 'a run-log row') for b in
                        jsonl_lines(self.read('run_log', self.run_log_path), 'the run log')]
        if not (isinstance(inputs_path, str) and inputs_path):
            raise LoadError('no inputs file (--inputs)')
        self.inputs = loads_strict(self.read('inputs', inputs_path), 'the inputs file')
        if not isinstance(self.inputs, dict):
            raise LoadError('the inputs file is not an object')
        self.rows = {'small': self.jsonl_pinned('task_list_small', get(self.plan, 'task_lists', 'small')),
                     'full': self.jsonl_pinned('task_list_full', get(self.plan, 'task_lists', 'full'))}
        self.test_rows = {}
        for kind in ('small', 'full'):
            ent = self.inputs.get(f'test_{kind}_tasks')
            self.test_rows[kind] = self.optional(f'test_{kind}_tasks', ent, profile, self.jsonl_pinned) or []
        self.other_tables = {k: self.optional(k, self.inputs.get(k), profile, self.json_pinned)
                             for k in ('eval_target_table', 'test_target_table')}
        self.target_table = self.optional('target_table', self.plan.get('target_table'), profile, self.json_pinned)
        self.adult = self.pinned_entry('people_table', get(self.plan, 'people_g14', 'table'))   # the G14 adult table
        self.read_pinned('people_table', self.adult)
        self.ledger_path = get(self.inputs, 'ledger', 'path') or D.ledger_path
        self.ledger_bytes = self.read('ledger', self.ledger_path)
        self.ledger = loads_strict(self.ledger_bytes, 'the ledger')
        if not isinstance(self.ledger, dict):
            raise LoadError('the ledger is not an object')
        self.system_bytes = self.read('system_text', D.system_path)

    def read(self, name, path):
        try:
            b = read_nofollow(path)
        except (OSError, TypeError, ValueError) as e:
            raise LoadError(f'{name}: cannot be read ({type(e).__name__})') from None
        self.shas[name] = sha256_bytes(b)
        return b

    def pinned_entry(self, name, ent):
        if not (isinstance(ent, dict) and isinstance(ent.get('path'), str) and isinstance(ent.get('sha256'), str)
                and SHA_RE.fullmatch(ent['sha256'])):
            raise LoadError(f'{name}: no {{path, sha256}} entry')
        return ent

    def read_pinned(self, name, ent):
        ent = self.pinned_entry(name, ent)
        b = self.read(name, ent['path'])
        if self.shas[name] != ent['sha256']:
            raise LoadError(f'{name}: the file does not match its sha256 pin')
        return b

    def json_pinned(self, name, ent):
        return loads_strict(self.read_pinned(name, ent), name)

    def jsonl_pinned(self, name, ent):
        rows = [loads_strict(b, name) for b in jsonl_lines(self.read_pinned(name, ent), name)]
        if not all(isinstance(r, dict) for r in rows):
            raise LoadError(f'{name}: a row is not an object')
        return rows

    def optional(self, name, ent, profile, reader):
        """A pinned input a dry check may lack (null or absent: recorded in absent); production requires it."""
        if ent is None and not is_production(profile):
            self.absent.append(name)
            return None
        return reader(name, ent)


# ------------------------------------------------------------------------------------------------ check results
class Result:
    def __init__(self, name):
        self.name, self.problems, self.counts, self.blocked_by, self.n_problems = name, [], {}, set(), 0

    def bad(self, msg):
        self.n_problems += 1
        if len(self.problems) < MAX_PROBLEMS:
            self.problems.append(str(msg)[:400])

    def block(self, by):
        self.blocked_by.add(by)
        self.counts['blocked_lines'] = self.counts.get('blocked_lines', 0) + 1

    def status(self):
        return 'failed' if self.n_problems else ('blocked' if self.blocked_by else 'passed')

    def as_dict(self):
        return {'status': self.status(), 'source': SOURCES[self.name], 'problems': self.problems,
                'n_problems': self.n_problems, 'counts': self.counts, 'blocked_by': sorted(self.blocked_by)}


# ------------------------------------------------------------------------------------------------ the run
class Run:
    """One check of one build: run() returns the report dict (all checks run; any failure means no pass)."""
    code_sha256, code_shas = None, None

    def __init__(self, build_dir, commit, profile, D, inputs_path=None):
        self.build_dir, self.commit, self.profile, self.D, self.inputs_path = build_dir, commit, profile, D, inputs_path
        self.B = None
        self._tok, self._gates, self._admits, self.proc = {}, {}, {}, None

    # ---- shared computations
    def where(self, i):
        tid = get(self.B.sft[i], 'meta', 'runner', 'task_id') if self.B and i < len(self.B.sft) else None
        return f'line {i + 1}' + (f' ({tid})' if isinstance(tid, str) and PLAIN_RE.fullmatch(tid) else '')

    @property
    def system_text(self):
        return self.B.system_bytes.decode('utf-8')

    def tokens(self, i):
        """('ok', (ids, labels, info)) or ('err', why): loss_labels_r3a on train line i with the system file's text."""
        if i not in self._tok:
            try:
                self._tok[i] = ('ok', self.D.loss_labels(self.B.train[i], self.system_text))
            except Exception as e:                    # noqa: BLE001 - any failure is the mask check's finding
                self._tok[i] = ('err', f'{type(e).__name__}: {str(e)[:200]}')
        return self._tok[i]

    def dataset_run(self):
        return get(self.B.kept, 'dataset_run_id')

    def submitted_problem(self, line_sha, rec):
        """None when the record's keep-time admit is in the kept manifest and r3a_gate's 'submitted' check passes on
        it (R2i-a kept rule (d)); else why not. Also export_file's R3aAdults submitted function."""
        found = self._admits.get(line_sha) or []
        if len(found) != 1:
            return f'{len(found)} keep-time admits for this record in the kept manifest (one is required)'
        a = found[0]
        run = self.dataset_run()
        front = get(rec, 'meta', 'runner', 'final_front', 'sha256')
        if not (isinstance(run, str) and RUN_ID_RE.fullmatch(run)):
            return 'the kept manifest names no R3a dataset run ID'
        if a.get('task_id') != get(rec, 'meta', 'runner', 'task_id'):
            return "the admit's task_id is not the record's"
        if not (isinstance(front, str) and a.get('image_sha256') == front):
            return "the admit's image is not the record's final front"
        if not (is_int(a.get('n')) and a['n'] >= 0):
            return 'the admit has no keep order n'
        for k in ('table_path', 'report_path'):
            if not (isinstance(a.get(k), str) and under(a[k], D_DATA)):
                return f"the admit's {k} is not under {D_DATA}"
        pins = (a.get('table_path'), a.get('table_sha256'), a.get('report_path'), a.get('report_sha256'))
        try:
            if pins not in self._gates:
                self._gates[pins] = self.D.gate(*pins)
            self._gates[pins].check('submitted', {'person_id': f'submitted:{run}:{a["n"]}', 'image_sha256': [front],
                                                  'run_id': run, 'population': SUBMITTED_POPULATION})
        except Exception as e:                        # noqa: BLE001 - GateRefused or any failure refuses
            return f'r3a_gate refused the submitted check ({type(e).__name__})'
        return None

    # ---- the run
    def run(self):
        results = {n: Result(n) for n in CHECKS}
        t0 = time.time()
        load_problem = None
        try:
            self.B = Build(self.build_dir, self.inputs_path, self.profile, self.D)
            for a in get(self.B.kept, 'admitted') or []:
                if isinstance(a, dict) and isinstance(a.get('record_sha256'), str):
                    self._admits.setdefault(a['record_sha256'], []).append(a)
        except LoadError as e:
            load_problem = str(e)
            self.B = None
        if load_problem is not None:
            results['files'].bad(f'inputs: {load_problem}')
            for n in CHECKS:
                if n not in ('files', 'code'):
                    results[n].block('files')
        else:
            for n in CHECKS:
                if n == 'code':
                    continue
                try:
                    getattr(self, f'check_{n}')(results[n])
                except Exception as e:                # noqa: BLE001 - a check that crashes fails (fail closed)
                    results[n].bad(f'the check crashed: {type(e).__name__}: {str(e)[:200]}')
        try:
            self.check_code(results['code'])          # last: after every decider module has loaded
        except Exception as e:                        # noqa: BLE001
            results['code'].bad(f'the check crashed: {type(e).__name__}: {str(e)[:200]}')
        return self.report(results, time.time() - t0)

    def report(self, results, seconds):
        checks = {n: r.as_dict() for n, r in results.items()}
        passed = all(c['status'] == 'passed' for c in checks.values())
        prod = is_production(self.profile)
        B = self.B
        rep = {'schema': SCHEMA, 'profile': self.profile.name, 'mode': self.profile.mode, 'passed': passed,
               'production': bool(prod and passed), 'commit': self.commit,
               'build_id': B.build_id if B else None, 'dataset_run': self.dataset_run() if B else None,
               'inputs': dict(sorted(B.shas.items())) if B else {}, 'inputs_absent': B.absent if B else [],
               'pins_source': self.D.pins_source, 'code_sha256': self.code_sha256, 'code_files': self.code_shas,
               'checks': checks, 'seconds': round(seconds, 1), 'laptop_time': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
               'host': socket.gethostname(), 'processor_versions': (self.proc or {}).get('versions'),
               'processor_model_pins': (self.proc or {}).get('model_pins'), 'token_bound': self.profile.token_bound}
        if B:
            kinds = [get(r, 'task', 'kind') for r in B.sft]
            rep['totals'] = {'lines': len(B.sft), 'full': kinds.count('full'), 'small': kinds.count('small'),
                             'train_sha256': B.shas.get('train'), 'sft_sha256': B.shas.get('sft'),
                             'manifest_sha256': B.shas.get('manifest')}
        if not prod:
            rep['not_for_training'] = True
        return rep

    # ---- C0 code
    def check_code(self, r):
        prod = is_production(self.profile)
        if not (isinstance(self.commit, str) and COMMIT_RE.fullmatch(self.commit)):
            r.bad('--commit is not a 40-hex commit')
            return
        if prod and self.D.inputs_mode != 'dev':
            r.bad(f'the r2 inputs are a snapshot (mode {str(self.D.inputs_mode)[:10]}), not this tree at the commit')
        files = self.D.code_files()
        shas, dirty = {}, []
        for rel in files:
            try:
                b = read_nofollow(os.path.join(ROOT, rel))
            except OSError as e:
                r.bad(f'{rel}: cannot be read ({type(e).__name__})')
                continue
            shas[rel] = sha256_bytes(b)
            blob = self.D.blob(self.commit, rel)
            if blob is None or sha256_bytes(blob) != shas[rel]:
                dirty.append(rel)
        self.code_shas = shas
        self.code_sha256 = sha256_bytes(canon(shas).encode())
        r.counts.update(files=len(files), differ_from_commit=len(dirty))
        if prod:
            for rel in dirty:
                r.bad(f'{rel}: differs from its blob at the commit of record (or is not in it)')
            if self.B is not None and get(self.B.manifest, 'commit') != self.commit:
                r.bad("the build manifest's commit is not --commit")
        else:
            r.counts['dirty_files'] = dirty

    # ---- C1 files
    def check_files(self, r):
        B, D, prof = self.B, self.D, self.profile
        mfst, plan, kept = B.manifest, B.plan, B.kept
        if mfst.get('mode') != prof.mode:
            r.bad(f"the manifest mode is {str(mfst.get('mode'))[:12]!r}, not {prof.mode!r} (a dev build never passes)")
        stamps = [n for n, x in (('manifest', mfst), ('plan', plan), ('kept manifest', kept))
                  if 'not_for_training' in x or not_false(x.get('dry_run'))]
        if not is_dry(prof):                          # production (and the test profile, which mirrors it)
            if stamps:
                r.bad(f'a not_for_training or dry_run marker on the {", ".join(stamps)} (production refuses every '
                      'dry marker)')
            if mfst.get('pins_provisional') is not False:
                r.bad('the build manifest does not say pins_provisional false (production)')
            if any(isinstance(v, dict) and v.get('provisional') for v in (plan.get('pins') or {}).values()):
                r.bad('plan.json marks a pin provisional (production)')
            if D.pins_source != 'tree':
                r.bad("production reads the tree's runner/r3a_pins.py, never a pins file")
        else:
            for n, x in (('manifest', mfst), ('plan', plan), ('kept manifest', kept)):
                if not x.get('not_for_training'):
                    r.bad(f'the dry {n} carries no not_for_training')
            if plan.get('dry_run') is not True or kept.get('dry_run') is not True:
                r.bad('the dry plan and kept manifest say dry_run true')
        if plan.get('split') != prof.split:
            r.bad(f"plan.json's split is not {prof.split!r}")
        run = plan.get('dataset_run_id')
        if not (isinstance(run, str) and RUN_ID_RE.fullmatch(run)) or run != kept.get('dataset_run_id'):
            r.bad("plan.json's and the kept manifest's dataset run IDs are not one R3a run ID")
        elif is_dry(prof) != run.startswith(DRY_RUN_PREFIX):
            r.bad(f"the dataset run ID {'lacks' if is_dry(prof) else 'carries'} the dry prefix")
        if kept.get('plan_sha256') != B.shas['plan']:
            r.bad("the kept manifest's plan_sha256 is not plan.json's")
        if kept.get('outcome_log_sha256') != B.shas['outcome_log']:
            r.bad("the kept manifest's outcome_log_sha256 is not the outcome log's")
        for k in NEEDED_PINS:
            pv = get(plan, 'pins', k)
            if not isinstance(pv, dict) or pv.get('value') != D.pins.get(k):
                r.bad(f"plan.json's pin {k} is missing or not the pin this check reads")
        n = len(B.sft)
        r.counts.update(sft_lines=n, train_lines=len(B.train))
        for k, lines in (('sft', B.sft_lines), ('train', B.train_lines)):
            if get(mfst, 'files', k, 'sha256') != B.shas[k]:
                r.bad(f"the {k} file's sha256 is not the manifest's")
            if get(mfst, 'files', k, 'lines') != len(lines):
                r.bad(f"the {k} file has {len(lines)} lines, the manifest says {get(mfst, 'files', k, 'lines')}")
        if len(B.train) != n:
            r.bad(f'{n} sft lines, {len(B.train)} train lines')
        mlines = mfst.get('lines') if isinstance(mfst.get('lines'), list) else []
        if len(mlines) != n:
            r.bad(f'the manifest lists {len(mlines)} lines for {n}')
        for i, rec in enumerate(B.sft):
            ml = mlines[i] if i < len(mlines) and isinstance(mlines[i], dict) else {}
            if ml.get('record_sha256') != B.line_sha[i]:
                r.bad(f"{self.where(i)}: the line's sha256 is not the manifest's record_sha256")
            for key, val in (('kind', get(rec, 'task', 'kind')), ('family', get(rec, 'task', 'family')),
                             ('task_id', get(rec, 'meta', 'runner', 'task_id'))):
                if ml.get(key) != val:
                    r.bad(f"{self.where(i)}: the manifest's {key} is not the record's")
            if i < len(B.train) and ml.get('n_images') != len(image_items(B.train[i])):
                r.bad(f"{self.where(i)}: the manifest's n_images is not the train line's")
        ins = mfst.get('inputs') if isinstance(mfst.get('inputs'), dict) else {}
        for k, want in (('kept_manifest_sha256', B.shas['kept_manifest']), ('run_log_sha256', B.shas['run_log']),
                        ('people_table_sha256', B.adult['sha256'])):
            if ins.get(k) != want:
                r.bad(f"the manifest's inputs.{k} is not the file's (did the run log or kept manifest change?)")
        # every sft line is a line of its run's records.jsonl, byte for byte
        runs = {}
        for i, rec in enumerate(B.sft):
            rid = get(rec, 'provenance', 'run_id')
            if not (isinstance(rid, str) and PLAIN_RE.fullmatch(rid)):
                r.bad(f'{self.where(i)}: no plain provenance.run_id')
                continue
            if rid not in runs:
                d = os.path.join(B.root, rid)
                try:
                    if os.path.islink(d):
                        raise OSError('a symlinked run folder')
                    runs[rid] = set(jsonl_lines(read_nofollow(os.path.join(d, 'records.jsonl')), 'records.jsonl'))
                except (OSError, LoadError) as e:
                    runs[rid] = None
                    r.bad(f"{self.where(i)}: its run's records.jsonl cannot be read ({type(e).__name__})")
            if runs[rid] is not None and B.sft_lines[i] not in runs[rid]:
                r.bad(f"{self.where(i)}: not byte-equal to a line of its run's records.jsonl")
        r.counts['runs'] = len(runs)
        # pins, model md5s, code shas
        pins = mfst.get('pins') if isinstance(mfst.get('pins'), dict) else {}
        for k in PIN_NAMES:
            if pins.get(k) != D.pins.get(k):
                r.bad(f"the manifest's pin {k} is not the pin this check reads")
        probs = D.pin_problems()
        if probs:
            r.bad(f'r3a_pins.pin_problems(): {[str(p)[:80] for p in probs][:5]}')
        for k in NEEDED_PINS:
            if D.pins.get(k) is None:
                r.bad(f'pin {k} is None')
        if pins.get('ADULT_TABLE_SHA256') != B.adult['sha256']:
            r.bad("the manifest's ADULT_TABLE_SHA256 is not plan.json's people table")
        if mfst.get('model_md5') != D.model_md5:
            r.bad("the manifest's tokenizer/template md5s are not r2_inputs.MODEL_MD5")
        for name, want in sorted(D.model_md5.items()):
            try:
                got = hashlib.md5(read_nofollow(os.path.join(D.model_dir, name))).hexdigest()
            except OSError:
                got = None
            if got != want:
                r.bad(f"the model folder's {name} md5 is not the pin")
        code = mfst.get('code_sha256') if isinstance(mfst.get('code_sha256'), dict) else None
        if not code:
            r.bad('the manifest lists no code_sha256')
        for rel, sha in sorted((code or {}).items()):
            if is_production(prof):
                blob = D.blob(self.commit, rel) if isinstance(self.commit, str) else None
                got = sha256_bytes(blob) if blob is not None else None
            else:
                try:
                    got = sha256_bytes(read_nofollow(os.path.join(ROOT, rel)))
                except (OSError, ValueError):
                    got = None
            if got != sha:
                r.bad(f"the manifest's code sha of {str(rel)[:80]} is not the file's "
                      f"({'at the commit' if is_production(prof) else 'in the tree'})")
        # export_file in r3a mode, then train line i = train_line(view i), byte for byte
        try:
            views, rep = D.export(B.sft_path, B.run_log_path, B.adult['path'], B.adult['sha256'],
                                  self.submitted_problem)
        except Exception as e:                        # noqa: BLE001
            r.bad(f'export_file raised {type(e).__name__}: {str(e)[:200]}')
            return
        if not isinstance(rep, dict) or rep.get('refused'):
            r.bad(f"export_file refused the sft file: {str(get(rep, 'refused'))[:200]}")
            return
        drops = {k: v for k, v in rep.items() if k.endswith('_dropped') and v}
        if drops or rep.get('records') != n or len(views) != n:
            checks = sorted({str(m[0])[:20] for m in rep.get('matches') or [] if isinstance(m, (list, tuple)) and m})
            r.bad(f'export_file kept {len(views)} of {n} (records {rep.get("records")}, drops {drops}); checks: '
                  f'{checks[:10]}')
        if rep.get('mode') != 'r3a':
            r.bad("export_file's report is not mode 'r3a'")
        if rep.get('line_sha256') != B.line_sha[:len(views)]:
            r.bad("export_file's line_sha256 list is not the sft lines' sha256s, in order")
        for i in range(min(len(views), len(B.train))):
            try:
                line = D.train_line(views[i])
            except Exception as e:                    # noqa: BLE001
                r.bad(f'{self.where(i)}: train_line raised {type(e).__name__}')
                continue
            line = line.encode('utf-8') if isinstance(line, str) else line
            if not line.endswith(b'\n') or line[:-1] != B.train_lines[i]:
                r.bad(f"{self.where(i)}: the train line is not train_line(export_file's view), byte for byte")

    # ---- C2 provenance and markers (the r3a_trn / r3a_dev block marker is the ledger check's: meta.block must be
    # the person's own ledger block, of the profile's kind)
    def check_provenance(self, r):
        B, D, prof = self.B, self.D, self.profile
        pin = D.pins.get('ORACLE_MODEL_R3A')
        blob = D.blob(self.commit, ORACLE_REL) if isinstance(self.commit, str) else None
        want = ORACLE_PREFIX + sha256_bytes(blob)[:8] if blob is not None else None
        if pin is None:
            r.bad('pin ORACLE_MODEL_R3A is None')
        if want is None:
            r.bad(f'{ORACLE_REL} has no blob at the commit')
        elif pin != want:
            r.bad("ORACLE_MODEL_R3A is not 'oracle_r2:' + the sha8 of oracle_r2.py at the commit of record")
        tag = D.pins.get('LICENCE_TAG_R3A')
        run = self.dataset_run()
        log = {}
        for row in B.run_log:
            rid = row.get('run_id') if isinstance(row, dict) else None
            if rid in log and log[rid] != row:
                r.bad('the run log holds two different rows for one run ID')
            log[rid] = row
        claims = {u.get('run_sha256') for u in (B.ledger.get('uses') or [])
                  if isinstance(u, dict) and isinstance(u.get('run_sha256'), str)}
        for i, rec in enumerate(B.sft):
            w = self.where(i)
            pv = rec.get('provenance') if isinstance(rec.get('provenance'), dict) else {}
            if tuple(pv) != PROVENANCE_FIELDS:
                r.bad(f'{w}: provenance holds exactly {PROVENANCE_FIELDS}, in order')
            model = pv.get('model')
            if not (isinstance(model, str) and model == pin == want):
                r.bad(f'{w}: provenance.model is not the oracle pin')
            meta = rec.get('meta') if isinstance(rec.get('meta'), dict) else {}
            for p, s in list(strings(pv)) + list(strings(meta)) + list(keys(pv)) + list(keys(meta)):
                if CLAUDE_WORDS.search(s) or D.claude_re.search(s):
                    r.bad(f'{w}: a Claude name in provenance or meta ({shape(p)})')
            if pv.get('world') != 'real':
                r.bad(f"{w}: world is not 'real'")
            if not (isinstance(tag, str) and tag and pv.get('licence_tag') == tag):
                r.bad(f'{w}: the licence tag is not LICENCE_TAG_R3A')
            if not is_int(pv.get('seed')):
                r.bad(f'{w}: seed is not an int')
            rid = pv.get('run_id')
            if not (isinstance(rid, str) and RUN_ID_RE.fullmatch(rid)):
                r.bad(f'{w}: run_id is not an R3a run ID')
            else:
                if is_dry(prof) != rid.startswith(DRY_RUN_PREFIX):
                    r.bad(f"{w}: run_id {'lacks' if is_dry(prof) else 'carries'} the dry prefix {DRY_RUN_PREFIX!r}")
                if not (isinstance(run, str) and re.fullmatch(re.escape(run) + r'(\.b[0-9]+)?', rid)):
                    r.bad(f"{w}: run_id is not the dataset run's (or one of its .b<k> batches)")
            row = log.get(rid)
            if not isinstance(row, dict):
                r.bad(f'{w}: run_id is not in the run log')
            else:
                for k in ('model', 'world', 'seed'):           # the exporter compares model and seed
                    if row.get(k) != pv.get(k):
                        r.bad(f"{w}: the run log's {k} is not the record's")
                if row.get('mode') != 'r3a':
                    r.bad(f"{w}: the run log's mode is not 'r3a'")
                if not (isinstance(row.get('out_root'), str) and
                        real(row['out_root']) == real(B.root)):
                    r.bad(f"{w}: the run log's out_root is not the dataset root")
            if meta.get('run') != R3A_RUN:
                r.bad(f"{w}: meta.run is not 'r3a'")
            libs = [v for _p, k, v in walk(meta) if k == 'library']
            if not libs or not all(isinstance(v, str) and v.startswith(LIBRARY_PREFIX) for v in libs):
                r.bad(f'{w}: a meta library that is not {LIBRARY_PREFIX}* (or none)')
            run_meta = meta.get('runner') if isinstance(meta.get('runner'), dict) else {}
            for k, v in (('writer_mode', 'r3a'), ('library_view', 'r3a')):
                if run_meta.get(k) != v:
                    r.bad(f'{w}: meta.runner.{k} is not {v!r}')
            for key, val in (('groom_builder', GROOM_BUILDER), ('wall_basis', D.wall_basis)):
                got = [v for _p, k, v in walk(meta) if k == key]
                if not got or any(v != val for v in got):
                    r.bad(f'{w}: meta {key} is not the R3a value (or missing)')
            dry = run_meta.get('dry_run')
            if is_dry(prof) and dry is not True:
                r.bad(f'{w}: a dry record carries meta.runner.dry_run true')
            if not is_dry(prof) and not_false(dry):   # 17 Nov: the licence tag no longer tells dry records apart
                r.bad(f'{w}: meta.runner.dry_run (production refuses every dry marker)')
            if D.has_stamp(rec):
                r.bad(f"{w}: the exporter's not_for_training stamp")
            try:
                why = D.check_record(rec, 'r3a')
            except Exception as e:                    # noqa: BLE001
                why = f'raised {type(e).__name__}'
            if why:
                r.bad(f'{w}: records.check_record: {str(why)[:200]}')
            for _p, s in strings(rec):
                for t in {s, *TOKEN_SPLIT.split(s)}:
                    if t and sha256_bytes(t.encode('utf-8')) in claims:
                        r.bad(f'{w}: a string hashes to a ledger claim run ID')
        r.counts.update(lines=len(B.sft), claims_known=len(claims), oracle_pin_ok=pin is not None and pin == want)

    # ---- C3 mask
    def check_mask(self, r):
        B, D = self.B, self.D
        tok = D.tok
        special = {tok.token_to_id(t) for t in ('<|image|>', '<|vision_start|>', '<|vision_end|>', '<|startoftext|>')}
        special.discard(None)
        n_loss_total = 0
        mlines = B.manifest.get('lines') if isinstance(B.manifest.get('lines'), list) else []
        for i, view in enumerate(B.train):
            w = self.where(i)
            st, val = self.tokens(i)
            if st != 'ok':
                r.bad(f'{w}: loss_labels_r3a raised: {val}')
                continue
            ids, labels = val[0], val[1]
            try:
                probs = D.masked_loss_problems(view, self.system_text, ids, labels)
            except Exception as e:                    # noqa: BLE001
                probs = [f'masked_loss_problems_r3a raised {type(e).__name__}']
            for p in probs or []:
                r.bad(f'{w}: TestLossMask: {str(p)[:200]}')
            # L2a's own invariant (independent of loss_labels' spans)
            if len(ids) != len(labels):
                r.bad(f'{w}: {len(ids)} ids, {len(labels)} labels')
                continue
            if any(lab != -100 and lab != t for t, lab in zip(ids, labels)):
                r.bad(f'{w}: a label that is neither -100 nor its token')
            if any(lab != -100 and t in special for t, lab in zip(ids, labels)):
                r.bad(f'{w}: loss on an image, vision or BOS token')
            runs, a = [], None
            for j, lab in enumerate(list(labels) + [-100]):
                if lab != -100 and a is None:
                    a = j
                elif lab == -100 and a is not None:
                    runs.append((a, j))
                    a = None
            turns = view.get('turns') if isinstance(view.get('turns'), list) else []
            try:
                want = [D.render_calls([{'name': c['name'], 'args': c['args']} for c in t['calls']]) + '<|im_end|>'
                        for t in turns if isinstance(t, dict) and t.get('role') == 'assistant']
            except Exception as e:                    # noqa: BLE001
                r.bad(f'{w}: an assistant turn does not render ({type(e).__name__})')
                continue
            got = [tok.decode(list(ids[a:b]), skip_special_tokens=False) for a, b in runs]
            if not want:
                r.bad(f'{w}: no assistant turn (no loss token)')
            elif got != want:
                r.bad(f"{w}: the loss runs ({len(got)}) do not decode to exactly the {len(want)} assistant turns' "
                      'markup + <|im_end|>')
            n_loss = sum(1 for lab in labels if lab != -100)
            n_loss_total += n_loss
            ml = mlines[i] if i < len(mlines) and isinstance(mlines[i], dict) else {}
            if ml.get('n_loss_tokens') != n_loss:
                r.bad(f"{w}: the manifest's n_loss_tokens is not the count")
        r.counts.update(lines=len(B.train), loss_tokens=n_loss_total)

    # ---- C4 the token bound
    def check_bound(self, r):
        B, D, bound = self.B, self.D, self.profile.token_bound
        mlines = B.manifest.get('lines') if isinstance(B.manifest.get('lines'), list) else []
        offered = {x.get('record_sha256'): x.get('n_tokens') for x in get(B.kept, 'records') or []
                   if isinstance(x, dict)}
        offered_map = get(B.kept, 'offered')
        if not isinstance(offered_map, dict):
            r.bad("the kept manifest has no offered map {record_sha256: n_tokens}")
            offered_map = {}
        ns, strata = [], {}
        for i, rec in enumerate(B.sft):
            w = self.where(i)
            st, val = self.tokens(i)
            try:
                n = D.record_tokens(rec)
            except Exception as e:                    # noqa: BLE001
                if st != 'ok':
                    r.block('mask')
                else:
                    r.bad(f'{w}: record_tokens raised {type(e).__name__}')
                continue
            if not is_int(n):
                r.bad(f'{w}: record_tokens did not return an int')
                continue
            ns.append(n)
            if st != 'ok':
                r.block('mask')
            elif len(val[0]) != n:
                r.bad(f'{w}: record_tokens {n} is not len(ids) {len(val[0])} of the train line (one count)')
            if n > bound:
                r.bad(f'{w}: {n} tokens, over the {bound:,} bound (C13: refused, never truncated)')
            ml = mlines[i] if i < len(mlines) and isinstance(mlines[i], dict) else {}
            if not same_int(ml.get('n_tokens'), n):
                r.bad(f"{w}: the manifest's n_tokens is not record_tokens'")
            if not same_int(offered.get(B.line_sha[i]), n):
                r.bad(f"{w}: the kept manifest's offered n_tokens is not record_tokens'")
            if not same_int(offered_map.get(B.line_sha[i]), n):
                r.bad(f"{w}: the kept manifest's offered map does not hold the record at record_tokens' count")
            try:
                s = '/'.join(str(x) for x in D.stratum_of(rec))
            except Exception as e:                    # noqa: BLE001
                r.bad(f'{w}: stratum_of raised {type(e).__name__}')
                continue
            c = strata.setdefault(s, {'lines': 0, 'max_tokens': 0})
            c['lines'] += 1
            c['max_tokens'] = max(c['max_tokens'], n)
        if ns and B.manifest.get('max_n_tokens') != max(ns):
            r.bad("the manifest's max_n_tokens is not the largest count")
        r.counts.update(max_tokens=max(ns) if ns else None, total_tokens=sum(ns), strata=strata)

    # ---- C5 images
    @staticmethod
    def q90_tables():
        """The quantization tables of a fresh quality-90 encode in this process's PIL (ruling 10: a difference from
        the stored tables that only library versions explain is a finding, never a weaker check)."""
        from PIL import Image
        buf = io.BytesIO()
        Image.new('RGB', (16, 16), (128, 128, 128)).save(buf, 'JPEG', quality=90)
        with Image.open(io.BytesIO(buf.getvalue())) as im:
            return {k: list(v) for k, v in im.quantization.items()}

    def check_images(self, r):
        from PIL import Image
        B, D = self.B, self.D
        ref, order = {}, []
        for i, view in enumerate(B.train):
            w = self.where(i)
            items = image_items(view)
            order.append(items)
            if len(items) > D.image_limit:
                r.bad(f'{w}: {len(items)} images, over the episode image limit {D.image_limit}')
            for t in view.get('turns') or []:
                if not isinstance(t, dict):
                    continue
                for it in (t.get('content') if isinstance(t.get('content'), list) else []):
                    if isinstance(it, dict) and it.get('type') == 'image' and set(it) != {'type', 'size', 'sha256'}:
                        r.bad(f'{w}: a user image item is not {{type, size, sha256}}')
                for c in t.get('calls') or []:
                    for im in (get(c, 'result', 'images') or []):
                        if not (isinstance(im, dict) and {'size', 'sha256'} <= set(im)):
                            r.bad(f'{w}: a result image without size and sha256')
            for sha, size in items:
                if not (isinstance(sha, str) and SHA_RE.fullmatch(sha)):
                    r.bad(f'{w}: an image item without a sha256')
                    continue
                if not (isinstance(size, list) and len(size) == 2 and all(is_int(x) and x > 0 for x in size)):
                    r.bad(f'{w}: image {sha[:12]}: its size is not [w, h]')
                    continue
                if sha in ref and ref[sha] != size:
                    r.bad(f'image {sha[:12]}: two stated sizes')
                ref.setdefault(sha, size)
        fronts = {get(rec, 'meta', 'runner', 'final_front', 'sha256') for rec in B.sft}
        d = B.images_dir
        if os.path.islink(d) or not os.path.isdir(d):
            r.bad('images/ is missing or a symlink')
            return
        present = {}
        for e in os.scandir(d):
            m = re.fullmatch(r'([0-9a-f]{64})\.jpg', e.name)
            if not m or not e.is_file(follow_symlinks=False):
                r.bad('images/ holds an entry that is not a plain <sha256>.jpg')
                continue
            present[m.group(1)] = e.path
        for sha in sorted(set(ref) - set(present)):
            r.bad(f'image {sha[:12]}: referenced, not in images/')
        for sha in sorted(set(present) - set(ref)):
            r.bad(f'image {sha[:12]}: in images/, referenced by no train line')
        if get(B.manifest, 'files', 'images', 'set_sha256') != image_set_sha256(present):
            r.bad("the manifest's image-set sha256 is not the folder's")
        if get(B.manifest, 'files', 'images', 'count') != len(present):
            r.bad("the manifest's image count is not the folder's")
        q90 = self.q90_tables()
        good = {}
        for sha in sorted(set(ref) & set(present)):
            try:
                b = read_nofollow(present[sha])
            except OSError as e:
                r.bad(f'image {sha[:12]}: cannot be read ({type(e).__name__})')
                continue
            if sha256_bytes(b) != sha:
                r.bad(f'image {sha[:12]}: the bytes do not hash to the name')
                continue
            if not b.startswith(JPEG_MAGIC):
                r.bad(f'image {sha[:12]}: not JPEG bytes')
                continue
            try:
                with Image.open(io.BytesIO(b)) as im:
                    im.load()
                    fmt, mode, size = im.format, im.mode, [int(im.size[0]), int(im.size[1])]
                    qt = {k: list(v) for k, v in (getattr(im, 'quantization', None) or {}).items()}
            except Exception as e:                    # noqa: BLE001
                r.bad(f'image {sha[:12]}: does not decode ({type(e).__name__})')
                continue
            if fmt != 'JPEG' or mode != 'RGB' or size != ref[sha]:
                r.bad(f'image {sha[:12]}: decodes to {fmt} {mode} {size}, stated {ref[sha]}')
                continue
            if qt != q90:
                r.bad(f'image {sha[:12]}: its quantization tables are not the q90 tables')
                continue
            good[sha] = present[sha]
        pc = None
        try:
            self.proc = D.processor_counts(good) if good else {'counts': {}}
            pc = self.proc.get('counts')
            if not isinstance(pc, dict):
                raise ProcessorError('no counts')
        except Exception as e:                        # noqa: BLE001
            r.bad(f'the processor leg failed: {type(e).__name__}: {str(e)[:300]}')
            pc = None
        img_id = D.tok.token_to_id('<|image|>')
        for i, items in enumerate(order):
            st, val = self.tokens(i)
            if st != 'ok':
                r.block('mask')
                continue
            runs, a = [], None
            for j, t in enumerate(list(val[0]) + [None]):
                if t == img_id and a is None:
                    a = j
                elif t != img_id and a is not None:
                    runs.append(j - a)
                    a = None
            if len(runs) != len(items):
                r.bad(f'{self.where(i)}: {len(runs)} image-token runs for {len(items)} images')
                continue
            for k, (sha, size) in enumerate(items):
                if not (isinstance(size, list) and len(size) == 2 and all(is_int(x) and x > 0 for x in size)):
                    continue
                chat_n = D.image_tokens(size[0], size[1])
                if runs[k] != chat_n:
                    r.bad(f'{self.where(i)}: image {k + 1}: loss_labels expands {runs[k]}, chat.image_tokens {chat_n}')
                if pc is not None and sha in good and pc.get(sha) != chat_n:
                    r.bad(f'{self.where(i)}: image {k + 1}: the processor counts {pc.get(sha)}, chat.image_tokens '
                          f'{chat_n}')
        if set(ref) & fronts:
            r.bad(f'{len(set(ref) & fronts)} final-front image(s) (the eval-shot render) referenced by the lines (C5)')
        r.counts.update(images=len(present), referenced=len(ref), checked=len(good),
                        sizes=sorted({f'{w}x{h}' for w, h in ref.values()}), processor_counted=len(pc or {}),
                        final_fronts_in_lines=len(set(ref) & fronts))

    # ---- C6 ledger
    def check_ledger(self, r):
        B, D, prof = self.B, self.D, self.profile
        SG = D.split_guard
        try:
            led = SG.validate(loads_strict(B.ledger_bytes, 'the ledger'))
        except Exception as e:                        # noqa: BLE001
            r.bad(f'the ledger does not validate ({type(e).__name__})')
            return
        if is_production(prof):                       # review S3: production reads this tree's ledger, unredirected
            if B.inputs.get('ledger') is not None:
                r.bad('production takes no inputs ledger override')
            if real(B.ledger_path) != real(PROD_LEDGER):
                r.bad(f"the ledger is not this tree's {LEDGER_REL}")
            pl = B.plan.get('ledger')                 # fix 2 S1: P26b always writes both entries
            if not (isinstance(pl, dict) and set(pl) == PLAN_LEDGER_KEYS and
                    all(isinstance(pl[k], dict) and pl[k].get('sha256') == B.shas.get('ledger')
                        for k in PLAN_LEDGER_KEYS)):
                r.bad("plan.json's ledger is not {source, keep}, each with this ledger's sha256")
        if B.target_table is not None and block_kind(led, get(B.target_table, 'block')) != prof.block_kind:
            r.bad(f"plan.json's target table is not of an {prof.block_kind} block in the ledger")
        listed, per = {}, Counter()
        table = {}
        for row in get(B.target_table, 'rows') or []:
            if isinstance(row, dict) and isinstance(row.get('person_id'), str):
                table[row['person_id']] = row
        for i, rec in enumerate(B.sft):
            w = self.where(i)
            meta = rec.get('meta') if isinstance(rec.get('meta'), dict) else {}
            pid, kind = meta.get('person_id'), get(rec, 'task', 'kind')
            try:
                split, k = SG.parse_id(pid)
                canonical = SG.format_id(split, k) == pid
            except Exception:                         # noqa: BLE001
                r.bad(f'{w}: meta.person_id is not a person id')
                continue
            if not canonical:
                r.bad(f'{w}: meta.person_id is not in canonical form')
            b = SG.block_of(pid, led)
            if b is None or b.get('kind') != prof.block_kind:
                r.bad(f'{w}: the person is not in a {prof.block_kind} block')
                continue
            if meta.get('block') != b.get('block'):
                r.bad(f"{w}: meta.block is not the person's ledger block")
            if b['block'] not in listed:
                try:
                    listed[b['block']] = set(SG.admitted(b['block'], ledger_path=B.ledger_path))
                except Exception as e:                # noqa: BLE001
                    listed[b['block']] = set()
                    r.bad(f'{w}: split_guard.admitted refused the block ({type(e).__name__})')
            if pid not in listed[b['block']]:
                r.bad(f"{w}: the person is not on the block's list (refused, retired or an unused spare)")
            per[(pid, kind)] += 1
            for p, s in list(strings(rec)) + [(f'{p2} (key)', k2) for p2, k2 in keys(rec)]:
                if s != b['block'] and any(m != pid for m in PERSON_ID.findall(s)):
                    r.bad(f"{w}: another person's id at {shape(p)}")
            fsha = meta.get('face_state_sha256')
            if not (isinstance(fsha, str) and SHA_RE.fullmatch(fsha)):
                r.bad(f'{w}: no meta.face_state_sha256')
                continue
            if kind == 'full':
                row = table.get(pid)
                if B.target_table is None:
                    r.bad(f'{w}: no train target table to bind the full episode to')
                elif row is None:
                    r.bad(f'{w}: the person has no row in the train target table')
                else:
                    if get(row, 'face', 'face_state_sha256') != fsha:
                        r.bad(f"{w}: meta.face_state_sha256 is not the target table row's")
                    want = [x.get('image_sha256') for x in row.get('refs') or [] if isinstance(x, dict)]
                    first = next((t for t in rec.get('turns') or [] if isinstance(t, dict) and t.get('role') ==
                                  'user'), {})
                    content = first.get('content') if isinstance(first.get('content'), list) else []
                    shown = [it.get('sha256') for it in content if isinstance(it, dict) and it.get('type') == 'image']
                    pos = [want.index(s) if s in want else None for s in shown]
                    if not shown or None in pos or pos != sorted(set(pos)):
                        r.bad(f"{w}: the task's reference images are not the target row's refs, in ref order")
            elif kind == 'small':
                refs = [v for _p, _k, v in walk(rec) if isinstance(v, dict) and set(v) == FACE_REF_KEYS]
                if not refs or any(x.get('id') != pid or x.get('sha256') != fsha for x in refs):
                    r.bad(f"{w}: the start face is not the person's own face at meta.face_state_sha256")
            else:
                r.bad(f'{w}: task.kind is neither full nor small')
        for (pid, kind), c in per.items():
            if c > 1:
                r.bad(f'a person has {c} {kind} records (at most one full and one small)')
        full_p = {p for p, k in per if k == 'full'}
        small_p = {p for p, k in per if k == 'small'}
        r.counts.update(people=len(full_p | small_p), full_people=len(full_p), small_people=len(small_p),
                        people_in_both=len(full_p & small_p), ledger_sha256=B.shas.get('ledger'))

    # ---- C7 mix and kept
    def check_mix(self, r):
        B, D, prof = self.B, self.D, self.profile
        kinds = [get(rec, 'task', 'kind') for rec in B.sft]
        n_full, n_small = kinds.count('full'), kinds.count('small')
        if kinds != ['full'] * n_full + ['small'] * n_small:
            r.bad('the lines are not all full episodes first, then all small tasks')
        if prof.n_full is not None and n_full != prof.n_full:
            r.bad(f'{n_full} full episodes, not {prof.n_full}')
        if prof.n_small is not None and n_small != prof.n_small:
            r.bad(f'{n_small} small tasks, not {prof.n_small}')
        if len(B.sft) < prof.min_lines:
            r.bad(f'{len(B.sft)} lines, fewer than {prof.min_lines}')
        rows, items, ids_seen = {}, [], set()
        for kind in ('full', 'small'):
            for pos, row in enumerate(B.rows[kind]):
                rid = row_id(row)
                if not isinstance(rid, str) or rid in ids_seen:
                    r.bad(f'the {kind} task list has a row without an id, or an id twice')
                    continue
                ids_seen.add(rid)
                if row.get('split') != prof.split:
                    continue
                rows[rid] = (kind, pos, row)
                items.append(row)
        last_pos, fams, seen = {}, Counter(), set()
        for i, rec in enumerate(B.sft):
            w = self.where(i)
            tid = get(rec, 'meta', 'runner', 'task_id')
            if tid in seen:
                r.bad(f'{w}: a task id twice')
            seen.add(tid)
            kind, pos, row = rows.get(tid, (None, None, None))
            if row is None:
                r.bad(f'{w}: the task id is not in the {prof.split} task lists')
                continue
            _k, fam, recov, variant = row_task(row)
            if kind != get(rec, 'task', 'kind') or fam != get(rec, 'task', 'family') or \
                    recov != get(rec, 'task', 'recovery'):
                r.bad(f"{w}: the record's kind, family or recovery is not its task row's")
            if pos <= last_pos.get(kind, -1):
                r.bad(f'{w}: not in task-list order')
            last_pos[kind] = pos
            if kind == 'small':
                fams[D.fam_key(fam, recov, variant)] += 1
        mix = D.R3A_MIX if prof.mix == 'R3A_MIX' else prof.mix
        if mix is not None:
            want = {D.fam_key(f, rc, v): n for f, rc, v, n, *_rest in mix}
            if dict(fams) != want:
                r.bad(f'per-key small counts {dict(sorted(fams.items()))} are not the mix {want}')
        if is_production(prof) and D.mix_sha256() != get(B.inputs, 'r3a_mix_sha256'):
            r.bad("R3A_MIX's sha256 is not the inputs' r3a_mix_sha256 pin")
        if B.plan.get('mix_sha256') != D.mix_sha256():
            r.bad("plan.json's mix_sha256 is not R3A_MIX's")
        r.counts.update(full=n_full, small=n_small, families=dict(sorted(fams.items())))
        # kept set = kept manifest (in order) = admits = outcome log's kept = select_kept
        sft_pairs = [(get(rec, 'meta', 'runner', 'task_id'), B.line_sha[i]) for i, rec in enumerate(B.sft)]
        krows = [x for x in get(B.kept, 'records') or [] if isinstance(x, dict)]
        if [(x.get('task_id'), x.get('record_sha256')) for x in krows] != sft_pairs:
            r.bad("the sft lines are not the kept manifest's records rows, in order")
        for i, (rec, x) in enumerate(zip(B.sft, krows)):
            if x.get('front_sha256') != get(rec, 'meta', 'runner', 'final_front', 'sha256'):
                r.bad(f"{self.where(i)}: the kept row's final front is not the record's")
        cnt, offered_map = get(B.kept, 'counts'), get(B.kept, 'offered')
        if not (isinstance(cnt, dict) and isinstance(offered_map, dict) and same_int(cnt.get('kept'), len(krows))
                and same_int(cnt.get('offered'), len(offered_map))):
            r.bad("the kept manifest's counts {kept, offered} are not its records' and its offered map's")
        adm = sorted(a.get('record_sha256') for a in get(B.kept, 'admitted') or [] if isinstance(a, dict))
        if adm != sorted(B.line_sha):
            r.bad("the kept manifest's admits are not the sft lines")
        outcomes, kept_ids = {}, set()
        plan_ids = [t.get('task_id') for t in get(B.plan, 'tasks') or [] if isinstance(t, dict)]
        for o in B.outcomes:
            tid = o.get('task_id')
            if tid in outcomes:
                r.bad('the outcome log lists a task twice')
            outcomes[tid] = o.get('outcome')
            if not isinstance(o.get('attempts'), list):
                r.bad("an outcome line's attempts is not a list")
            if o.get('outcome') == 'kept':
                kept_ids.add(tid)
        if list(outcomes) != plan_ids:
            r.bad("the outcome log's tasks are not plan.json's tasks, in order")
        if kept_ids != {t for t, _s in sft_pairs}:
            r.bad("the outcome log's kept tasks are not the sft lines' tasks")
        try:
            sel, rep = D.select_kept(items, {rid: outcomes.get(rid) for rid in rows})
            got = sorted((row_id(x) for x in sel), key=lambda t: (0 if rows[t][0] == 'full' else 1, rows[t][1]))
            if got != [t for t, _s in sft_pairs]:
                r.bad('select_kept over the task lists and the outcome log is not the kept lines (no curation)')
            r.counts['select_kept'] = get(rep, 'kept')
        except Exception as e:                        # noqa: BLE001
            r.bad(f'select_kept refused the task lists and outcomes ({type(e).__name__}: {str(e)[:160]})')
        # per record: keep_problems rules a and b; the keep-time gate
        for i, rec in enumerate(B.sft):
            w = self.where(i)
            try:
                kp = D.keep_problems(rec)
            except Exception as e:                    # noqa: BLE001
                r.bad(f'{w}: keep_problems raised {type(e).__name__}')
                continue
            for rule, why in kp or []:
                if rule in KEEP_RULES_HERE:
                    r.bad(f'{w}: keep rule ({rule}): {str(why)[:160]}')
            why = self.submitted_problem(B.line_sha[i], rec)
            if why:
                r.bad(f'{w}: kept (d): {why}')

    # ---- C8 overlap
    def check_overlap(self, r):
        B, D, prof = self.B, self.D, self.profile
        # review M1: what the held-out inputs must be before an empty overlap means anything
        SG = D.split_guard
        key_dups = 0
        for kind in ('small', 'full'):
            name = f'test_{kind}_tasks'
            if name in B.absent:
                continue
            rows = B.test_rows[kind]
            if not rows:
                r.bad(f'{name} holds no rows')
            elif any(x.get('split') != 'test' for x in rows):
                r.bad(f"{name}: a row's split is not 'test'")
            ids = [row_id(x) for x in rows]
            pids = [x.get('person_id') if kind == 'small' else get(x, 'spec', 'meta', 'person_id') for x in rows]
            if len(set(map(str, ids))) != len(ids) or not all(isinstance(t, str) and t for t in ids):
                r.bad(f'{name}: task ids are not unique (or one is missing)')
            if len(set(map(str, pids))) != len(pids):    # ruling 17 Nov: (person_id, kind) unique; one list per kind
                r.bad(f'{name}: a (person, {kind}) pair repeats (R2g-a: at most one small and one full task each)')
            for pid in pids:                          # fix 2 N1: each test person in an r3a_test block
                try:
                    b = SG.block_of(pid, B.ledger)
                except Exception:                     # noqa: BLE001
                    b = None
                if not (isinstance(b, dict) and b.get('kind') == 'r3a_test'):
                    r.bad(f"{name}: a row's person is not in an r3a_test block")
                    break
            if kind == 'small':
                try:
                    keys_ = [D.prompt_key(x) for x in rows]
                    key_dups = len(keys_) - len(set(keys_))   # reported only: R2g-a does not make them unique
                except Exception:                     # noqa: BLE001 - a raising prompt_key fails in the key loop
                    key_dups = 0
        if is_production(prof):
            mix = D.R3A_MIX if prof.mix == 'R3A_MIX' else prof.mix
            try:
                have = Counter(D.fam_key(x.get('family'), x.get('recovery'), x.get('variant'))
                               for x in B.test_rows['small'])
                short = [m for m in mix if have[D.fam_key(m[0], m[1], m[2])] < m[5]]
            except Exception as e:                    # noqa: BLE001
                r.bad(f'the test quotas could not be counted ({type(e).__name__})')
                short = []
            if short:
                r.bad(f"test_small_tasks: fewer rows than the mix's n_test for {len(short)} key(s)")
            if len(B.test_rows['full']) < D.full_test_n:
                r.bad(f"test_full_tasks: {len(B.test_rows['full'])} rows, fewer than FULL_SPLITS test n "
                      f'{D.full_test_n}')
        held = set()
        for name, kind in HELD_KINDS.items():
            if name in B.absent:
                continue
            t = B.other_tables.get(name)
            if not isinstance(t, dict):
                r.bad(f'{name} is not an object')
                continue
            if block_kind(B.ledger, t.get('block')) != kind:
                r.bad(f'{name} is not of an {kind} block in the ledger')
            trows = t.get('rows')
            if not (isinstance(trows, list) and trows):
                r.bad(f'{name} holds no rows')
                continue
            for x in trows:                           # fix 2 N1: each row's person in the table's own block
                try:
                    b = SG.block_of(x.get('person_id'), B.ledger) if isinstance(x, dict) else None
                except Exception:                     # noqa: BLE001
                    b = None
                if not (isinstance(b, dict) and b.get('block') == t.get('block')):
                    r.bad(f"{name}: a row's person is not in the table's block")
                    break
            for x in trows:
                refs = x.get('refs') if isinstance(x, dict) and isinstance(x.get('refs'), list) else []
                if not any(isinstance(f, dict) and isinstance(f.get('image_sha256'), str) and
                           SHA_RE.fullmatch(f['image_sha256']) for f in refs):
                    r.bad(f'{name}: a row names no refs[].image_sha256')
                    break
            held |= {v for _p, k, v in walk(t) if k == 'image_sha256' and isinstance(v, str)}
        if not held and any(n not in B.absent for n in HELD_KINDS):
            r.bad('the held-out image set is empty')
        own_rows = {row_id(x): x for x in B.rows['small']}
        test_keys, test_instr, test_full = set(), set(), set()
        for row in B.test_rows['small']:
            try:
                test_keys.add(D.prompt_key(row))
            except Exception as e:                    # noqa: BLE001
                r.bad(f'prompt_key raised on a test row ({type(e).__name__})')
            if isinstance(row.get('instruction'), str):
                test_instr.add(row['instruction'])
        for row in B.test_rows['full']:
            op = get(row, 'spec', 'opening')
            first = op[0] if isinstance(op, list) and op and isinstance(op[0], dict) else {}
            test_full.add(text_of(first.get('user')))
        n_seen = n_instr = n_full_text = 0
        for i, view in enumerate(B.train):
            w = self.where(i)
            turns = [t for t in view.get('turns') or [] if isinstance(t, dict)]
            first = next((j for j, t in enumerate(turns) if t.get('role') == 'assistant'), len(turns))
            pre = turns[:first]
            users = [t for t in pre if t.get('role') == 'user']
            if get(view, 'task', 'kind') == 'small':
                cells = [get(c, 'args', 'code') for t in pre if t.get('role') == 'assistant_context'
                         for c in t.get('calls') or [] if isinstance(c, dict) and c.get('name') == 'python']
                instr = text_of(users[-1].get('content')) if users else ''
                try:
                    key = D.prompt_key({'history': [{'cell': c} for c in cells], 'instruction': instr})
                except Exception as e:                # noqa: BLE001
                    r.bad(f'{w}: prompt_key raised ({type(e).__name__})')
                    continue
                own = own_rows.get(get(B.sft[i], 'meta', 'runner', 'task_id')) if i < len(B.sft) else None
                try:
                    own_key = D.prompt_key(own) if isinstance(own, dict) else None
                except Exception:                     # noqa: BLE001
                    own_key = None
                if own_key is None or key != own_key:  # review S1: the rebuilt key must find its own row's key
                    r.bad(f"{w}: the rebuilt prompt key is not prompt_key of its own task row (no positive control)")
                if key in test_keys:
                    n_seen += 1
                    r.bad(f"{w}: its prompt equals an R3a test task's (M4)")
                elif instr in test_instr:
                    n_instr += 1
            elif users and text_of(users[0].get('content')) in test_full:
                n_full_text += 1
            for sha, _size in image_items(view):
                if sha in held:
                    r.bad(f'{w}: an eval or test target reference image appears in the line')
        r.counts.update(prompt_seen=n_seen, instruction_only_matches=n_instr, full_text_matches=n_full_text,
                        test_small=len(B.test_rows['small']), test_full=len(B.test_rows['full']),
                        test_prompt_key_duplicates=key_dups,
                        held_out_images=len(held))

    # ---- C9 R-1
    def check_r1(self, r):
        B, D = self.B, self.D
        bad_keys = set(FORBIDDEN_KEYS) | set(R1_EXTRA_KEYS)
        where = Counter()
        records = [('sft', x) for x in B.sft] + [('train', x) for x in B.train]
        for name, doc in records + [('manifest', B.manifest), ('kept manifest', B.kept)]:
            for p, k in keys(doc):
                if k in bad_keys or D.r1_hits(k):
                    where[f'{name} key {shape(p)}'] += 1
        for name, doc in records:
            for p, s in strings(doc):
                if D.r1_hits(s):
                    where[f'{name} value {shape(p)}'] += 1
        if D.r1_hits(self.system_text):
            where['the system text'] += 1
        for loc, c in sorted(where.items()):
            r.bad(f'R-1: {c} hit(s) at {loc}')       # locations and counts only: never the word
        r.counts.update(audit_hook=AUDIT['installed'], hit_locations=len(where), hits=sum(where.values()))

    # ---- C10 the system text
    def check_system(self, r):
        B, D = self.B, self.D
        sha = B.shas['system_text']
        try:
            B.system_bytes.decode('utf-8')
        except UnicodeDecodeError:
            r.bad('the system text is not UTF-8')
        pins = D.pins.get('SYSTEM_PINS_R3A')
        if not (isinstance(pins, dict) and pins.get(SYSTEM_FILE) == sha):
            r.bad(f'SYSTEM_PINS_R3A[{SYSTEM_FILE!r}] is not the sha256 of the system file')
        if get(B.manifest, 'pins', 'SYSTEM_PINS_R3A') != pins:
            r.bad("the manifest's SYSTEM_PINS_R3A is not the pin this check reads")
        if isinstance(self.commit, str):
            blob = D.blob(self.commit, SYSTEM_REL)
            if blob is None or blob != B.system_bytes:
                r.bad('the system file is not its blob at the commit')
        want = {'file': SYSTEM_FILE, 'sha256': sha}
        for name, docs in (('sft', B.sft), ('train', B.train)):
            for i, doc in enumerate(docs):
                if get(doc, 'task', 'system') != want:
                    r.bad(f"{name} {self.where(i)}: task.system is not {{file {SYSTEM_FILE}, the file's sha256}}")
        r.counts['system_sha256'] = sha


# ------------------------------------------------------------------------------------------------ report writing
def write_once(path, data):
    """Create path with data: a new temp file (O_EXCL | O_NOFOLLOW, mode 0444, fsynced), hard-linked to path (refused
    when path exists), then removed; the folder is fsynced. Never over a file, never half-written."""
    d, name = os.path.split(path)
    tmp = os.path.join(d, f'.{name}.{os.getpid()}.{os.urandom(4).hex()}.tmp')
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o444)
    try:
        with os.fdopen(fd, 'wb') as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.link(tmp, path)
    finally:
        os.unlink(tmp)
    dfd = os.open(d, os.O_RDONLY)
    try:
        os.fsync(dfd)
    finally:
        os.close(dfd)


def report_name(rep):
    if not rep.get('passed'):
        return FAIL_NAME
    return REPORT_NAMES.get(rep.get('profile'), FAIL_NAME)


def write_report(rep, root, build_id):
    """(path, sha256): the report, write-once, in a new folder <root>/l2a/<build_id>/<n>/ with its SHA256SUMS
    (ruling 9). A pass_report.json is written only for a production profile whose every check passed."""
    if not (isinstance(build_id, str) and PLAIN_RE.fullmatch(build_id)):
        raise ValueError('no plain build id')
    name = report_name(rep)
    if name == REPORT_NAMES['production'] and not (rep.get('production') is True and rep.get('passed') is True and
                                                   rep.get('profile') == 'production' and rep.get('mode') == 'r3a'
                                                   and 'not_for_training' not in rep):
        raise ValueError('a pass report is written only for a production pass')
    base = os.path.join(root, 'l2a', build_id)
    os.makedirs(base, exist_ok=True)
    for n in range(1, 10000):
        d = os.path.join(base, f'{n:04d}')
        try:
            os.mkdir(d)
            break
        except FileExistsError:
            continue
    else:
        raise RuntimeError('no free report folder')
    data = (canon(rep) + '\n').encode('utf-8')
    sha = sha256_bytes(data)
    write_once(os.path.join(d, name), data)
    write_once(os.path.join(d, 'SHA256SUMS'), f'{sha}  {name}\n'.encode())
    return os.path.join(d, name), sha


# ------------------------------------------------------------------------------------------------ the audit hook
AUDIT = {'installed': False}


def refused_path(p):
    if isinstance(p, bytes):
        p = p.decode('utf-8', 'replace')
    if isinstance(p, os.PathLike):
        p = os.fspath(p)
    if not (isinstance(p, str) and p):
        return False
    q = os.path.abspath(p)
    return any(rx.search(q) for rx in REFUSED_OPEN)


def _audit(event, args):
    if event in ('open', 'os.listdir', 'os.scandir', 'shutil.copyfile', 'shutil.copytree') and args and \
            refused_path(args[0]):
        raise PermissionError('L2a refuses to open a label, quarantine or private path (R-1)')


def install_audit_hook():
    if not AUDIT['installed']:
        sys.addaudithook(_audit)
        AUDIT['installed'] = True


# ------------------------------------------------------------------------------------------------ CLI
def main(argv=None):
    import argparse
    install_audit_hook()
    ap = argparse.ArgumentParser(description='L2a: the R3a SFT data checks (the gate before the first SFT step)')
    sub = ap.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('check')
    c.add_argument('--build', required=True, help='<dataset root>/sft/<build_id>')
    c.add_argument('--mode', required=True, choices=('r3a', 'dry'))
    c.add_argument('--inputs', required=True, help='the inputs file (test lists, eval/test target tables, mix pin)')
    c.add_argument('--commit', default=None, help='the commit of record (40 hex; required with --mode r3a)')
    c.add_argument('--pins-file', default=None, help="dry only: the provisional pins file R2i-a's dry build read")
    c.add_argument('--model', default=None, help='the LFM3 model folder (default: r2_inputs.model_dir())')
    a = ap.parse_args(argv)
    profile = PRODUCTION if a.mode == 'r3a' else DRY
    if is_production(profile) and (a.commit is None or a.pins_file is not None):
        print('L2a refused: production needs --commit and takes no --pins-file (rulings 3 and 12)', file=sys.stderr)
        return 2
    if is_production(profile) and os.environ.get('CHARGEN_LEDGER'):
        print("L2a refused: production reads only this tree's ledger ($CHARGEN_LEDGER is set)", file=sys.stderr)
        return 2
    commit = a.commit or git_head()
    root = os.path.dirname(os.path.dirname(os.path.realpath(a.build)))
    if not under(root, D_DATA):
        print(f'L2a refused: the build is not under {D_DATA}', file=sys.stderr)
        return 2
    try:
        D = load_deciders(a.model, a.pins_file, profile)
    except DeciderMissing as e:
        print(f'L2a refused: {e}', file=sys.stderr)
        return 2
    rep = Run(a.build, commit, profile, D, a.inputs).run()
    path, sha = write_report(rep, root, os.path.basename(os.path.realpath(a.build)))
    print(json.dumps({'report': path, 'sha256': sha, 'passed': rep['passed'], 'production': rep['production'],
                      'statuses': {n: c['status'] for n, c in rep['checks'].items()}}, indent=1))
    return 0 if rep['passed'] else 1


INP.e7_guard('r2.sft_checks_r3a')
