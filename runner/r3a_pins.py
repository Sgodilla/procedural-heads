"""R3a's PREREG pins and the R-2 quarantine (P24b, 16 Nov 2026; R3a rulings R-1, R-2, R-5; P24b design note Q1-Q3 as
ruled 16 Nov 17:4x).

The pins. The coordinator writes them at the PREREG_R3a pin step (one reviewed diff of this file), never a builder.
None means not pinned. runner/records.py's mode 'r3a' refuses every record while a REQUIRED pin is None ("R3a started"
item 4: no r3a pin is None), so nothing is written for R3a before PREREG_R3a exists:
  PREREG_R3A_SHA256  sha256 of PREREG_R3a's text;
  LICENCE_TAG_R3A    the licence tag every R3a record carries (ruled 16 Nov 09:08: required, no default). It is never
                     the test tag 'test', and never R2's 'DiffLocks NC research' (R3a has no DiffLocks part, C19 b1;
                     and R2's exporter refuses any record whose tag equals this pin, so an equal tag would refuse
                     every R2 record). P24c: it equals r3a_markers.LICENCE_TAG, the ruled 'chargen R3a internal
                     (MetaHuman EULA, no DiffLocks)';
  SYSTEM_PINS_R3A    {system file name: sha256} of the R3a system texts (the exporter's check_fields pins);
  K_TABLE_R3A_SHA256 optional: PREREG_R3a's k table, recorded in each record's meta when pinned, never required.
                     R3a writes no 'measured' undo evidence (cut C: instructed only), so nothing reads the table.
  ORACLE_MODEL_R3A   provenance.model of every R3a record: 'oracle_r2:<sha8 of oracle_r2.py at the commit of
                     record>' (R2b-2a). Not in REQUIRED (the ruling's list): the exporter's r3a mode
                     refuses every file while it is None or not of that form, and checks the exact string.
  EVAL_SHOT_R3A_SHA256  P25 (ruling 2, 16 Nov 22:0x): sha256 of serverlib/data/r3a_eval_shot.json's bytes, the R3a
                     eval shot (the final front and S_look). Not in REQUIRED (the record writer does not read it):
                     runner/episode.py's FinalPlan refuses mode 'r3a' while it is None or the file is another.
                     Pinned 17 Nov on P3's 9f1ab68: the HDRI picked from the drawable manifest (63f0221a...) by its
                     class and people-detect flags (submit.eval_hdri_pick; never by viewing, never named here).
                     Re-pinned 17 Nov (v2, decision 3): the explicit fixed front camera (every camera row once, P4's
                     default front values from prim/camera.py), so the eval shot fixes env AND camera.

The quarantine (R-2: R3a records and adapters never enter R2, R4 or R5 data). In R2 mode the exporter refuses a
record when ANY one of these markers holds:
  - provenance.licence_tag equals LICENCE_TAG_R3A or r3a_markers.LICENCE_TAG;
  - meta.run == 'r3a' (a 'run' key with value 'r3a' at any depth of meta);
  - meta.library starts with 'identity_v21' (a 'library' key at any depth of meta; R-1: every R3a face record carries
    library identity_v21 and run r3a);
  - its run_id is in a run-log row whose mode is 'r3a' (records.py writes mode into its run-log row).
file_problem() is what dataengine/exporter.py's export_file calls in R2 mode (p24b_exporter_r2.diff), loading this
file by path: it is pure stdlib, with no runner import but runner/r3a_markers.py.

P24c (P26a part 1): the R3a markers come from runner/r3a_markers.py, loaded by path from
this file's own folder (a package import when this file is runner.r3a_pins). Only LICENCE_TAG and RUN are read from it:
r3a_markers.library() loads scene_server/facelib.py (and numpy), which the exporter's R-2 hunk never does, so the
library marker stays the literal prefix 'identity_v21' (the broader form, for the quarantine). A missing or broken
r3a_markers.py fails this module's load, so the exporter's R-2 hunk refuses every file (fail closed). The tag:
LICENCE_TAG_R3A, once pinned, must equal r3a_markers.LICENCE_TAG ('test' and R2's tag are refused either way), and the
quarantine's tag marker holds for r3a_markers.LICENCE_TAG even before the pin exists.
"""
import hashlib
import importlib.util
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MARKERS_PATH = os.path.join(HERE, 'r3a_markers.py')


def _load_markers():
    """runner/r3a_markers.py beside this file: the package's module when this is runner.r3a_pins; else (loaded by
    path, as the exporter loads this file) the scene process's 'r3a_markers' if it is this very file, or a private
    copy keyed by the file's path (never another tree's markers). Raises when the file is missing or fails."""
    if __package__:
        from . import r3a_markers
        return r3a_markers
    have = sys.modules.get('r3a_markers')
    if have is not None and os.path.realpath(getattr(have, '__file__', '') or '') == os.path.realpath(MARKERS_PATH):
        return have
    name = 'r3a_pins_markers_' + hashlib.sha256(os.path.realpath(MARKERS_PATH).encode()).hexdigest()[:16]
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, MARKERS_PATH)
        m = importlib.util.module_from_spec(spec)
        sys.modules[name] = m
        try:
            spec.loader.exec_module(m)
        except BaseException:
            del sys.modules[name]
            raise
    return sys.modules[name]


MARKERS = _load_markers()

PREREG_R3A_SHA256 = 'c3ec64a7d94b31738ffc450adc64f2aa258790a2b5667ef4c519d754fcd8b3c2'   # design/primitives/r2/PREREG_R3a.md (corrected 21 Nov)
LICENCE_TAG_R3A = 'chargen R3b internal (MetaHuman EULA; DiffLocks hair, non-commercial research only)'                   # = r3a_markers.LICENCE_TAG
SYSTEM_PINS_R3A = {'system_r3a_code.txt': 'c883a49600cd7982f812da8c4cc0f108d84e1b2326c1a0bb907e7f209e27aa94'}   # R3b; fit.5 (the tight hair length words)
K_TABLE_R3A_SHA256 = '2b9cf218e490634888c185492e5530af9e8e420a17db72f544cc033d5eef7fa5'  # design/primitives/r2/data/k_table_r3a.json
ORACLE_MODEL_R3A = 'oracle_r2:21432e4d'   # R3b: sha8 of design/primitives/r2/oracle_r2.py (fit.5)
EVAL_SHOT_R3A_SHA256 = 'b844630c8cf7ded87e34a5f38b9bd58607806d96036f190ddfc7944ee6ded120'   # P25 v2: env + camera

REQUIRED = ('PREREG_R3A_SHA256', 'LICENCE_TAG_R3A', 'SYSTEM_PINS_R3A')
TEST_TAG = 'test'                          # the runner tests' tag: refused by every export
R2_LICENCE_TAG = 'DiffLocks NC research'   # dataengine/exporter.py LICENCE_TAG (SPEC D12)
R3A_RUN = MARKERS.RUN                      # 'r3a' (r3a_markers.RUN)
R3A_LICENCE_TAG = MARKERS.LICENCE_TAG      # the ruled R3a tag (r3a_markers.LICENCE_TAG): the pin must equal it
V21_PREFIX = 'identity_v21'                # literal: never r3a_markers.library(), which loads facelib
RUN_LOG_ENV = 'CHARGEN_RUN_LOG'            # dataengine/exporter.py RUN_LOG_ENV
MAX_DEPTH = 64
SHA256 = re.compile(r'[0-9a-f]{64}')


def _sha(v):
    return isinstance(v, str) and SHA256.fullmatch(v) is not None


def pin_problems(pins=None):
    """[] when the r3a pins are usable, else what is missing or malformed. pins: a dict of the names above (tests);
    None reads this module's values."""
    g = globals() if pins is None else pins
    out = [f'{k} is not pinned (PREREG_R3a)' for k in REQUIRED if g.get(k) is None]
    v = g.get('PREREG_R3A_SHA256')
    if v is not None and not _sha(v):
        out.append('PREREG_R3A_SHA256 is not a sha256 hex string')
    t = g.get('LICENCE_TAG_R3A')
    if t is not None:
        if not isinstance(t, str) or not t.strip() or t != t.strip():
            out.append('LICENCE_TAG_R3A is a non-empty string without outer spaces')
        elif t == TEST_TAG or t == R2_LICENCE_TAG:
            out.append(f'LICENCE_TAG_R3A may not be {t!r} (the test tag, or R2\'s tag)')
        elif t != R3A_LICENCE_TAG:
            out.append('LICENCE_TAG_R3A is not r3a_markers.LICENCE_TAG (P24c: the PREREG pin equals the ruled tag)')
    if R3A_LICENCE_TAG in (TEST_TAG, R2_LICENCE_TAG) or not (isinstance(R3A_LICENCE_TAG, str) and R3A_LICENCE_TAG):
        out.append('r3a_markers.LICENCE_TAG is the test tag, R2\'s tag or empty (P24c)')
    sp = g.get('SYSTEM_PINS_R3A')
    if sp is not None and not (isinstance(sp, dict) and sp and all(isinstance(k, str) and k and _sha(h)
                                                                   for k, h in sp.items())):
        out.append('SYSTEM_PINS_R3A is a non-empty {file: sha256} dict')
    k = g.get('K_TABLE_R3A_SHA256')
    if k is not None and not _sha(k):
        out.append('K_TABLE_R3A_SHA256 is None or a sha256 hex string')
    e = g.get('EVAL_SHOT_R3A_SHA256')
    if e is not None and not _sha(e):
        out.append('EVAL_SHOT_R3A_SHA256 is None or a sha256 hex string')
    return out


def pins(values=None):
    """The pins as one dict (a copy), for records and reports (ORACLE_MODEL_R3A too: N6 of 17 Nov)."""
    g = globals() if values is None else values
    sp = g.get('SYSTEM_PINS_R3A')
    return {'PREREG_R3A_SHA256': g.get('PREREG_R3A_SHA256'), 'LICENCE_TAG_R3A': g.get('LICENCE_TAG_R3A'),
            'SYSTEM_PINS_R3A': dict(sp) if isinstance(sp, dict) else sp,
            'K_TABLE_R3A_SHA256': g.get('K_TABLE_R3A_SHA256'), 'ORACLE_MODEL_R3A': g.get('ORACLE_MODEL_R3A')}


# ------------------------------------------------------------------------------------------------ the quarantine
def _has(obj, key, test, depth=0):
    """A key `key` whose value passes test, at any depth of obj (dicts and lists); too deep counts as found."""
    if depth > MAX_DEPTH:
        return True
    if isinstance(obj, dict):
        return any((k == key and test(v)) or _has(v, key, test, depth + 1) for k, v in obj.items())
    if isinstance(obj, list):
        return any(_has(v, key, test, depth + 1) for v in obj)
    return False


def run_log_rows(run_log=None):
    """The run log's rows as written: the JSONL file named by CHARGEN_RUN_LOG, plus run_log's own rows when it is a
    {run_id: row} dict (the exporter's load_run_log keeps each row's mode: fix round M1, so the run-log marker holds in
    export_file's normal calling form, run_log=<dict>, whatever CHARGEN_RUN_LOG names) or a path. Unreadable lines are
    skipped here (the exporter refuses a file it cannot check by its own run-log rules)."""
    rows = []
    paths = [os.environ.get(RUN_LOG_ENV)]
    if isinstance(run_log, str):
        paths.append(run_log)
    for p in paths:
        if not p:
            continue
        try:
            with open(p, encoding='utf-8') as f:
                for line in f:
                    try:
                        r = json.loads(line)
                    except ValueError:
                        continue
                    if isinstance(r, dict):
                        rows.append(r)
        except (OSError, UnicodeDecodeError):
            continue
    if isinstance(run_log, dict):
        rows += [dict(v, run_id=k) for k, v in run_log.items() if isinstance(v, dict)]
    return rows


def quarantine_problem(rec, rows=(), r3a_tag=None):
    """R-2 in R2 mode: None when no R3a marker holds, else which one (Q3: any one refuses). rows: run-log rows
    (run_log_rows()); r3a_tag: LICENCE_TAG_R3A (None reads the pin; an unpinned pin matches nothing). The ruled tag
    r3a_markers.LICENCE_TAG is a marker whatever the pin."""
    if not isinstance(rec, dict):
        return 'R-2: not a record object'
    tag = LICENCE_TAG_R3A if r3a_tag is None else r3a_tag
    pv = rec.get('provenance') if isinstance(rec.get('provenance'), dict) else {}
    if pv.get('licence_tag') in {t for t in (tag, R3A_LICENCE_TAG) if t is not None}:
        return 'R-2: provenance.licence_tag is the R3a tag (R3a records never enter R2 data)'
    meta = rec.get('meta')
    if _has(meta, 'run', lambda v: v == R3A_RUN):
        return "R-2: meta.run is 'r3a' (R3a records never enter R2 data)"
    if _has(meta, 'library', lambda v: isinstance(v, str) and v.startswith(V21_PREFIX)):
        return "R-2: meta.library is identity_v21 (R-1's label-free v21 faces are R3a-only)"
    rid = pv.get('run_id')
    if rid is not None and any(r.get('run_id') == rid and r.get('mode') == R3A_RUN for r in rows):
        return "R-2: the run_id is an R3a run's (its run-log row has mode 'r3a')"
    return None


def _records(path):
    """The records of a .json or .jsonl file (the exporter's own reader decides what is exportable; this one only
    has to see every record it would see). None when the file cannot be read."""
    try:
        with open(path, encoding='utf-8') as f:
            if path.endswith('.jsonl'):
                vals = [json.loads(line) for line in f if line.strip()]
            else:
                vals = [json.load(f)]
    except (OSError, UnicodeDecodeError, ValueError):
        return None
    if path.endswith('.json') and len(vals) == 1 and isinstance(vals[0], list):
        vals = vals[0]
    return vals


def file_problem(path, run_log=None):
    """R-2 for one file in the exporter's R2 mode: None when no record holds an R3a marker, else why the whole file is
    refused (an R2 file holding an R3a record is a pipeline fault: nothing in it is exported). A file that cannot be
    read is refused too (fail closed)."""
    recs = _records(path)
    if recs is None:
        return 'R-2: the file could not be read for the quarantine check (fail closed)'
    rows = run_log_rows(run_log)
    for i, r in enumerate(recs, 1):
        why = quarantine_problem(r, rows)
        if why:
            return f'record {i}: {why}'
    return None
