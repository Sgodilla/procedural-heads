"""R3a's gate before use (design note section 5, part-1 fix round, D1 ruled 16 Nov).

Nothing is built for use or handed out without a PASS row in a sha-pinned R3a G14 table (the adult screen's JSONL,
adult_screen/screen.py write_table) from a pass that went (its sha-pinned report: go true, not a dry run, and naming
that table's sha256). Both pins are passed at run time; there is no default.

    check(kind, subject, table_path, table_sha256, report_path, report_sha256) -> row   one call; raises GateRefused
    Gate(table_path, table_sha256, report_path, report_sha256).check(kind, subject)   load once, check many

The report (D1): screen.py main() writes it with the table, even when the pass stops (exit 4) or is a dry run. The gate
reads it only when its bytes have the report pin, and refuses unless report['go'] is True (the pass did not stop: exit
0), report['dry_run'] is False (a dry run registers no refusal) and report['table_sha256'] equals the table pin. So a
table from a stopped or dry-run pass never gates anything, with one exception: kind 'submitted' below k* of a pass
whose only stops are keep-window stops (below).

kind 'person': subject = {'person_id', 'block', 'face_sha256', 'recipe_sha256', 'image_sha256': [...]}; the image list
    is required (an explicit [] checks no image: the face authority's load, which hands out none). The person's one
    row must have verdict PASS, population r3a_markers.POPULATION, library r3a_markers.library(), block, face_sha256
    and recipe_sha256 equal to the subject's, and the image of every handed-out sha256 must be a PASS shot of THAT row.
kind 'submitted' (G14 keep time; the R3a keep-time amendment, L1c): subject = {'person_id': 'submitted:<run>:<n>',
    'image_sha256': [the final front render's sha256]} (+ optional 'run_id' and 'population', which must be the id's run
    and SUBMITTED_POPULATION); run is an R3a run ID (r3a_markers.RUN_ID_RE). The one row must have verdict PASS, action
    outcome 'kept' (the screen's keep decision: not dropped, not at or after k*, not in a pass with another stop),
    population SUBMITTED_POPULATION, the library, no block, one shot, the subject's image as its PASS shot, and
    screen.prereg_amendments must also name KEEP_AMENDMENT at its pin. The keep-window exception to D1 (the
    coordinator's ruling on D1 and PREREG section 5, 16 Nov 2026; the R3a keep-time amendment): a keep-time pass that
    found k* did not go, yet the PREREG keeps its PASS examples below k*. So a report with go false gates kind
    'submitted' only when every stop in it is a keep-window stop (each with its run and an int k*, one per run), and
    then only rows of that one run with n below its k*. A keep-window stop hides no FAIL; any other stop can (a refused
    output, a 'not read' character, a cell), so a report with one gates nothing, nor does a dry run. Kinds 'person'
    and 'pool_mean' never take a report that did not go.
kind 'pool_mean': subject = {'face_sha256', 'recipe_sha256'} (+ optional 'person_id', which must be POOL_MEAN_ID,
    and 'image_sha256'). Its one row must have verdict PASS, population POOL_MEAN_POPULATION, the library, and the two
    sha256s equal. screen.py reads the pooled mean alone, in a pass of its own: its table and report are not the
    people's, so a caller that checks both holds two gates.
Every row must also come from an R3a pass and carry no cell: row['cell'] is None, and row['screen']
['prereg_amendments'] holds {'file': AMENDMENT, 'sha256': AMENDMENT_SHA256} (screen.py's provenance of an R3a pass;
the amendment file is never edited, so its pin is fixed). Every row's shots must be a list of objects, each with a str
image_sha256.

Refused (fail closed; only GateRefused is raised): a pin that is not a sha256, a path that is not a str or PathLike, a
file that cannot be read, a changed sha256, not JSON/JSONL, a duplicated JSON key, a malformed row or report, a report
that did not go, a dry run, a report naming another table, no row, more than one row for the subject, a verdict that
is not PASS (FAIL, INCOMPLETE, anything else), a field that differs, a library marker that cannot be read. The reason
names the field, never a value from the table. Callers: r3a_target.release_target and start_face_ref (which also check
the ledger through split_guard), R3aFaceAuthority.load (agent and rebuild modes), P24's runner before begin(), and
runner/keep_time.py in an R3a run (kind 'submitted', before an example enters R3a's training data).
"""
import copy
import hashlib
import json
import os
import re
import sys

if __package__:
    from . import r3a_markers as M
else:                                   # loaded by path, outside the runner package (the scene process)
    import importlib.util as _ilu
    M = sys.modules.get('r3a_markers')
    if M is None:
        _spec = _ilu.spec_from_file_location(
            'r3a_markers', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'r3a_markers.py'))
        M = _ilu.module_from_spec(_spec)
        sys.modules['r3a_markers'] = M
        try:
            _spec.loader.exec_module(M)
        except BaseException:
            del sys.modules['r3a_markers']
            raise

PASS = 'PASS'                           # adult_screen.screen.PASS == exporter.ADULT_PASS
PERSON, POOL_MEAN, SUBMITTED = 'person', 'pool_mean', 'submitted'
KINDS = (PERSON, POOL_MEAN, SUBMITTED)
AMENDMENT = 'PREREG_G14_amendment_2026-11-16_R3a.md'     # screen.R3A_AMENDMENT: the amendment that governs R3a passes
AMENDMENT_SHA256 = '3bb393fff3b500859f457b05f66cdeb00bc1cf87596c87f04de5fb6a46c9dd8e'   # screen.AMENDMENTS' pin
KEEP_AMENDMENT = 'PREREG_G14_amendment_2026-11-17_R3a_keep.md'   # screen.R3A_KEEP_AMENDMENT: governs r3a_submitted
KEEP_AMENDMENT_SHA256 = 'd060c159f340055b365f41fe8dc428a534ebd8292a05269564ac09f26fc657e4'   # screen.AMENDMENTS' pin
KEPT = 'kept'                           # screen.py's keep-time action outcome of an example the keep step may add
SHA_RE = re.compile(r'^[0-9a-f]{64}$')


class GateRefused(ValueError):
    """The gate refused: the subject has no matching PASS row in the pinned R3a G14 table of a pass that went."""


def _need_sha(v, what):
    if not (isinstance(v, str) and SHA_RE.fullmatch(v)):
        raise GateRefused(f'{what} is not a sha256 (64 lowercase hex digits)')
    return v


def _no_dup_keys(pairs):
    d = {}
    for k, v in pairs:
        if k in d:
            raise ValueError('a duplicated JSON key')
        d[k] = v
    return d


def _read_pinned(path, pin, what):
    """The bytes of a pinned file (path a str or PathLike, never an int file descriptor or bytes)."""
    _need_sha(pin, f'the {what} pin')
    if not isinstance(path, (str, os.PathLike)):
        raise GateRefused(f'the {what} path is not a str or PathLike')
    try:
        with open(path, 'rb') as f:
            data = f.read()
    except (OSError, TypeError, ValueError):
        raise GateRefused(f'the {what} cannot be read') from None
    if hashlib.sha256(data).hexdigest() != pin:
        raise GateRefused(f'the {what} does not match its sha256 pin')
    return data


def _parse(data, jsonl, what):
    try:
        txt = data.decode('utf-8')
        if jsonl:
            return [json.loads(line, object_pairs_hook=_no_dup_keys) for line in txt.splitlines() if line.strip()]
        return json.loads(txt, object_pairs_hook=_no_dup_keys)
    except (UnicodeDecodeError, ValueError, RecursionError):
        raise GateRefused(f'the {what} is not JSON or JSONL (or repeats a key)') from None


def _keep_windows(rep):
    """{run: k*} when the report's stops are all keep-window stops, one per run, each with a str run and an int k*;
    else None (no stop, any other stop, or a malformed one: the table gates nothing)."""
    stops, out = rep.get('stops'), {}
    if not (isinstance(stops, list) and stops):
        return None
    for s in stops:
        if not isinstance(s, dict) or s.get('kind') != 'keep_window':
            return None                                 # any other stop: the pass may hide a FAIL (D1)
        if not (isinstance(s.get('run'), str) and type(s.get('k_star')) is int) or s['run'] in out:
            return None
        out[s['run']] = s['k_star']
    return out


def _library():
    try:
        return M.library()
    except Exception as e:                                  # MarkerError, an import or load error: refuse
        raise GateRefused(f'the library marker cannot be read ({type(e).__name__})') from None


class Gate:
    """The pinned R3a G14 table of a pass that went, read once. rows = {person_id: [row, ...]}."""

    def __init__(self, table_path, table_sha256, report_path, report_sha256):
        _need_sha(table_sha256, 'the R3a G14 table pin')
        rep = _parse(_read_pinned(report_path, report_sha256, 'R3a G14 report'), False, 'R3a G14 report')
        if not isinstance(rep, dict):
            raise GateRefused('the R3a G14 report is not an object')
        self.keep_windows = None                        # {run: k*}: a pass that stopped only at keep windows
        if rep.get('go') is not True:
            self.keep_windows = _keep_windows(rep)
            if rep.get('go') is not False or self.keep_windows is None:
                raise GateRefused('the R3a G14 report says the pass did not go (a stop: exit 4); its table gates '
                                  'nothing')
        if rep.get('dry_run') is not False:
            raise GateRefused('the R3a G14 report is a dry run (or does not say); its table gates nothing')
        if rep.get('table_sha256') != table_sha256:
            raise GateRefused('the R3a G14 report names another table than the pinned one')
        data = _read_pinned(table_path, table_sha256, 'R3a G14 table')
        rows = _parse(data, os.fspath(table_path).endswith('.jsonl'), 'R3a G14 table')
        if not isinstance(rows, list):
            raise GateRefused('the R3a G14 table is not a list of rows')
        self.rows = {}
        for r in rows:
            if not (isinstance(r, dict) and isinstance(r.get('person_id'), str) and r['person_id']
                    and isinstance(r.get('verdict'), str)):
                raise GateRefused('the R3a G14 table holds a row that is not {person_id, verdict}')
            self.rows.setdefault(r['person_id'], []).append(r)
        self.sha256, self.report_sha256 = table_sha256, report_sha256

    def check(self, kind, subject):
        """The subject's one matching PASS row (a deep copy); raises GateRefused."""
        if kind not in KINDS:
            raise GateRefused(f'kind {kind!r} is not one of {KINDS}')
        if not isinstance(subject, dict):
            raise GateRefused('the subject is not an object')
        if self.keep_windows is not None and kind != SUBMITTED:
            raise GateRefused('the R3a G14 report says the pass did not go (a keep-window stop); its table gates only '
                              'submitted examples below k*')
        lib = _library()
        if kind == PERSON:
            pid = subject.get('person_id')
            block = subject.get('block')
            if not (isinstance(pid, str) and pid):
                raise GateRefused('the subject names no person_id')
            if not (isinstance(block, str) and block):
                raise GateRefused(f'{pid}: the subject names no block')
            if 'image_sha256' not in subject:
                raise GateRefused(f'{pid}: the subject gives no image_sha256 list (an explicit [] checks none)')
            want = {'population': M.POPULATION, 'library': lib, 'block': block}
        elif kind == POOL_MEAN:
            pid = subject.get('person_id', M.POOL_MEAN_ID)
            if pid != M.POOL_MEAN_ID:
                raise GateRefused(f'the pooled mean is {M.POOL_MEAN_ID!r}, not {str(pid)[:60]!r}')
            want = {'population': M.POOL_MEAN_POPULATION, 'library': lib}
        else:                                                   # SUBMITTED: no face or recipe; its render
            pid = subject.get('person_id')
            m = M.SUBMITTED_ID_RE.fullmatch(pid) if isinstance(pid, str) else None
            if m is None:
                raise GateRefused('the subject is not a submitted character of an R3a run (submitted:r3a-<run>:<n>)')
            for k, v in (('run_id', m.group(1)), ('population', M.SUBMITTED_POPULATION)):
                if k in subject and subject[k] != v:
                    raise GateRefused(f'{pid}: the subject\'s {k} differs from its id\'s')
            if not (isinstance(subject.get('image_sha256'), (list, tuple)) and len(subject['image_sha256']) == 1):
                raise GateRefused(f'{pid}: the subject gives one image_sha256, the final front render that was read')
            if self.keep_windows is not None:           # the keep-window exception: this run's stop only, below k*
                if set(self.keep_windows) != {m.group(1)}:
                    raise GateRefused(f'{pid}: the pass stopped at a keep window that is not its run\'s alone')
                if int(m.group(2)) >= self.keep_windows[m.group(1)]:
                    raise GateRefused(f'{pid}: n is at or after k* (the run is stopped there; nothing is kept)')
            want = {'population': M.SUBMITTED_POPULATION, 'library': lib, 'block': None}
        if kind != SUBMITTED:
            want['face_sha256'] = _need_sha(subject.get('face_sha256'), f'{pid}: face_sha256')
            want['recipe_sha256'] = _need_sha(subject.get('recipe_sha256'), f'{pid}: recipe_sha256')
        images = subject.get('image_sha256', [])
        if not isinstance(images, (list, tuple)):
            raise GateRefused(f'{pid}: image_sha256 is not a list')
        for i, s in enumerate(images):
            _need_sha(s, f'{pid}: image_sha256[{i}]')

        found = self.rows.get(pid)
        if not found:
            raise GateRefused(f'{pid}: no row in the R3a G14 table (G14; fail closed)')
        if len(found) != 1:
            raise GateRefused(f'{pid}: {len(found)} rows in the R3a G14 table, not one')
        row = found[0]
        if row['verdict'] != PASS:
            v = row['verdict'] if row['verdict'] in ('FAIL', 'INCOMPLETE') else 'not PASS'
            raise GateRefused(f'{pid}: verdict {v} (G14)')
        for k, v in want.items():
            if row.get(k) != v:
                raise GateRefused(f'{pid}: the row\'s {k} differs from the subject\'s (G14)')
        if 'cell' not in row or row['cell'] is not None:
            raise GateRefused(f'{pid}: the row carries a cell; an R3a row carries none (R-1)')
        scr = row.get('screen')
        amend = scr.get('prereg_amendments') if isinstance(scr, dict) else None
        if not (isinstance(amend, list) and any(isinstance(a, dict) and a.get('file') == AMENDMENT
                                                and a.get('sha256') == AMENDMENT_SHA256 for a in amend)):
            raise GateRefused(f'{pid}: the row is not from an R3a pass (screen.prereg_amendments does not name '
                              f'{AMENDMENT} at its pin)')
        shots = row.get('shots')
        if not (isinstance(shots, list) and all(isinstance(s, dict) and isinstance(s.get('image_sha256'), str)
                                                for s in shots)):
            raise GateRefused(f'{pid}: the row\'s shots are not a list of {{image_sha256, ...}} objects')
        passed = {s['image_sha256'] for s in shots if s.get('verdict') == PASS}
        missing = sum(s not in passed for s in images)
        if missing:
            raise GateRefused(f'{pid}: {missing} of {len(images)} handed-out images have no PASS shot in the row (G14)')
        if kind == SUBMITTED:
            act = row.get('action')
            if not (isinstance(act, dict) and act.get('outcome') == KEPT):
                raise GateRefused(f'{pid}: the row is not marked kept (dropped, or not kept at a stop: G14 keep time)')
            if not any(isinstance(a, dict) and a.get('file') == KEEP_AMENDMENT
                       and a.get('sha256') == KEEP_AMENDMENT_SHA256 for a in amend):
                raise GateRefused(f'{pid}: the row is not from an R3a keep-time pass (screen.prereg_amendments does '
                                  f'not name {KEEP_AMENDMENT} at its pin)')
            if len(shots) != 1:
                raise GateRefused(f'{pid}: a submitted row has one shot, the final front render')
        return copy.deepcopy(row)


def check(kind, subject, table_path, table_sha256, report_path, report_sha256):
    """One gate call: Gate(table_path, table_sha256, report_path, report_sha256).check(kind, subject)."""
    return Gate(table_path, table_sha256, report_path, report_sha256).check(kind, subject)
