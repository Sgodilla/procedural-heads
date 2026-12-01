"""Training exporter checks (SPEC v3 D7; rules review 1 P8 and P12; user decision 11 Nov 2026; R2 plan v2 gates G22,
G23, G29, G4a's instructed part and G14's hook, 14 Nov 2026: item 5 below).

The user's decision ("keep as is"): Claude-written cheat sheet, docs, skill sources and the three advice lines may sit
in the LOSS-MASKED prompt and in tool results as tooling. Claude-written text must never be a training TARGET:
thoughts, traces, actions, labels, rewards, judgements. So this exporter guards the loss-bearing text (assistant turns:
code cells, and thoughts when an arm has them):

  0. allowlist  only .json / .jsonl files whose EVERY record is an object with a runner provenance
                record {"provenance": {"model", "run_id", "seed"}} from a model that is not Claude, and no stamp at
                any depth, may enter training data: exportable(). Everything else is refused, prose and Markdown
                included. The stamp alone was opt-out and stamped() saw only a top-level object.
                v3.1 (rules review 3 item 10): provenance is no longer self-declared. A record is accepted only when
                its run_id is in the RUNNER'S RUN LOG (a JSONL file the episode runner appends to: run_id, model,
                seed, out_root) with the same model and seed, and the file lies under that run's out_root. No run
                log, no export (fail closed).
                Within an exportable record only the fields in TRAIN_FIELDS enter training data (training_view): the
                task, the turns (role, thought, content, calls) and each call's name, args and result (text, images,
                ok). Every other field (stats, rendered text, notes, labels, rewards, judgements) is left out and
                named in the report. export_file() runs the whole chain on one file.
  1. stamps     refuse any input that carries the not_for_training stamp: the JSON key at any depth of any record
                (a list of records, a nested object, every JSONL line) and the text stamp in the .md
  2. R26        drop an example when its loss-bearing natural-language text matches a Claude-written source
                (v3.1, rules review 3 item 10: thoughts, the assistant's content, and the string literals of every
                cell, print strings included; content that is not code is checked whole):
                  templates  make_example.TEST_ONLY_THOUGHTS split at their placeholders into fragments of >= 4 words
                             (a whole-string check misses every template with a placeholder: 4 of 15)
                  prose      word 8-grams of the cheat sheets, docs and skill docstrings (a thought that copies an
                             advice line would turn Claude's prompt text into a target)
                code tokens are not checked: cells come from the mechanical formatter (tooling) and carry no comments
  3. undos      (training review 2 T2) every doc.undo in a record must follow a measure that got worse: the runner's
                undo_evidence entry with the server's target, before and after values (check_undos); else the record
                is dropped. v3.1: undo turns come from the SERVER'S CALL LOG (rec['server_calls'], written by the
                runner), so an alias (u = cg.doc.undo; u(cells=1)) or getattr(cg.doc, "undo") cannot hide one.
                v3.2 (rules review 3 verify R3-2 / R3-10): a record WITHOUT the log is refused; v3.1's AST fallback
                is gone, since no scan of the cell text sees getattr(cg.doc, "un" + "do") or exec of an encoded
                string (SPEC S73: the runner writes the log for every record). Proto follow-up (rules review 3 verify
                pass §5): a log entry that is not an object with a str name and an int turn refuses the record too
                (log_problem; such entries were skipped, and a JSON true read as turn 1). The error must grow by more
                than MARGIN_SD x the measure's repeat sd (training review 3, 2.1: with no margin, half of the no-op
                records were kept on noise alone).
  3b. HDRIs     (the coordinator's ruling 3 of 11 Nov 2026; SPEC S63, S71) a record that sets an HDRI find() would not
                offer (a people flag, an interim street-like class, an id outside the pool; serverlib/hdri_rule.py)
                is dropped: check_hdris. Ids come from the server's call log only (v3.2: a record without the log is
                refused, as for undos, and so is one with an entry that cannot be read); a logged set_hdri whose id
                cannot be read refuses the record (fail closed).
                'hdri_id' values in the task count.
  4. report     the match rate per source; a non-zero rate on Qwen-written thoughts is a finding, not noise
  5. R2         (R2 plan v2 §4 and §6 'kept'; the coordinator's R2 rulings of 14 Nov 2026, TS2)
                G22  field allowlists. A record's provenance may hold only PROVENANCE_FIELDS (model, run_id, seed,
                     world, licence_tag) and its task only TASK_FIELDS: form, kind, family (names), recovery (a name
                     or null), system {file, sha256} (required: it pins the system text) and env {class, hdri_id}.
                     Any other key at any level refuses the record and is named (exportable for provenance, for the
                     whole file; check_fields for the task), so privileged values (gains, twin labels, face ids,
                     seeds, checks, verdicts) can live only in meta, which never trains. Task values are names
                     (TASK_NAME), never free text.
                     The scoped deny-scan (deny_scan, on the training view): the task's keys and string values (its
                     system aside); every turn's role, content (user and assistant text; not a 'system' or 'tool' turn)
                     and thought; every call's name and args, at any depth. Not scanned: call results and 'tool' turns
                     (server output), provenance (allowlisted, and checked against the run log) and the system text,
                     which is pinned instead (check_fields, TS2 round 1): task.system must equal a pin of the
                     caller's system_pins {file: sha256}, the system texts of the C18-frozen inputs (never the record's
                     own declaration; export_file(..., system_pins=None) refuses every record, fail closed), and a
                     'system' turn may stand only at index 0 and must hash to that pin. A person or library face id,
                     or a privileged word or meta key (DENY, bounded by any character that is not a letter or digit,
                     so inside an identifier too) refuses the record. E7's 1,000 code views pass (0 refused, as plan
                     v2's deny_scope_probe.py; proto/tests/test_exporter_r2.py).
                G23  every record's provenance.licence_tag is exactly LICENCE_TAG, 'DiffLocks NC research' (SPEC D12:
                     every training example carries it; INT-14), else the file is refused (exportable).
                G29  provenance.world is 'real' (C7: every R2 training record comes from the real server; a Sim2
                     record is refused, since SIM2_FAMILIES, the families that may train from Sim2, is empty), and it
                     equals the world the runner wrote for that run_id in the run log (a builder cannot relabel it;
                     a run-log row without a world matches no record).
                G4a  check_undos accepts an 'instructed' undo_evidence entry {kind, turn, instruction_turn} (SPEC S59
                     v3.4, Y-11; BUILD_PLAN M4 v2.2; C4): only for a task kind on INSTRUCTED_KINDS
                     (recovery/undo_replace, with its clamp variants; keep twins carry other kind names), with the
                     undo in the first turn after the instruction's user turn that is not a user turn, a trained
                     assistant turn, and exactly one doc.undo in that turn in the server's call log
                     (instructed_problem). A forged entry drops the record, whether or not its turn holds an undo.
                     Entries of kinds other than 'measured' (the default) and 'instructed' are refused until C4's
                     'state' and 'rule' kinds land (R2b-2; fail closed).
                     C4: a doc.restore to a pre-fit checkpoint counts as an undo. The log does not say whether a
                     restore's checkpoint came before a fit, so every doc.restore counts (restore_turns; TS2 round 1,
                     R1-2): its turn needs measured evidence by the rule of item 3, and an instructed entry never
                     covers it (its turn must hold exactly one doc.undo and no doc.restore). R2b-2's 'state' kind may
                     narrow this later.
                G14  check_adults: a record whose target (meta.person_id) has no PASS row, or any row that is not
                     PASS, in the sha-pinned adult-screen table the caller passes (AdultTable) is refused; export_file
                     refuses every record without a table (fail closed).
  6. r3a        (package R2b-2a, the R3a rulings R-1, the design note's Q1-Q6 as ruled 17 Nov)
                export_file(..., mode='r3a') is R3a's own mode; mode 'r2' (the default) is unchanged. Each mode refuses
                the other's records: R2 mode by P24b's quarantine (any one R3a marker, runner/r3a_pins.py), r3a mode by
                requiring every marker on every record, else the whole file is refused (must (j)):
                  provenance.licence_tag == r3a_pins.LICENCE_TAG_R3A and provenance.model ==
                  r3a_pins.ORACLE_MODEL_R3A (exact pinned strings); world 'real'; the run log's row for the run_id has
                  world 'real' and mode 'r3a'; meta.run and every 'run' key at any depth of meta are 'r3a'; meta.library
                  and every 'library' key at any depth of meta are exactly identity_v21 (R-1: R3a draws v21 faces
                  label-free, and no other library rides along; N3 of 17 Nov: facelib's version string, no suffix);
                  meta.runner.writer_mode 'r3a'; and no dry marker (N4: meta.runner.dry_run, or any 'dry_run' key in
                  meta, that is not False; a run_id of the r3a-dry- form). export_file(..., dry=True) is the writer's
                  dry build only: it requires both dry markers instead (meta.runner.dry_run True, run_id r3a-dry-...),
                  so neither export takes the other's records.
                The pins come from runner/r3a_pins.py (R3A_PINS_FILE, read once at each export and run from those
                bytes; the report names its realpath and sha256, N2): a pin that is None refuses every file ("R3a
                started" item 4), and the system pins are SYSTEM_PINS_R3A (a caller's table that differs is refused).
                The file is JSONL, one record per line, read once (N5); each record is bound to its line's sha256 (the
                keep-time journal's record_sha256). Per record (r3a_record_problem, which P24's writer and R2i-a's
                keep_problems call too): the stamp, the provenance and the markers above; G22's fields with form
                'code' and kind 'full' or 'small', and below a turn's content and a call's result images only the
                allowlisted keys (S1: R3A_CONTENT_ITEM_KEYS, R3A_IMAGE_KEYS); undo evidence of kind 'instructed' only
                ('measured' is cut C's, C4's 'state' and 'rule' go to full R3 and are refused by name), so a
                doc.restore never passes; check_undos; check_hdris, then hdri_rule.drawable() for every id (G26: the H3
                reserve is refused; the reason names the place, never the id); the scoped deny-scan with DENY and
                R3A_DENY, plus every image item's keys and values (S1); R26 with the R3a system text and the
                chargen_r3a library's docstrings (R26R3a: the system text must hash to a SYSTEM_PINS_R3A pin, S2; the
                report's r3a_sources names both). check_adults_r3a needs R3aAdults: the target's PASS rows in the
                sha-pinned people table (AdultTable, as R2) and the injected keep-time check of the record's submitted
                character (R2i-a binds runner/r3a_gate.py's kind 'submitted' to the record's admit), which gets a deep
                copy and must return None. C5's comparison nodes in cells are R2h-a's (oracle_cells, checked by
                c5_problems at generation); no mode checks cell grammar (FC-2).
Short generic templates (<= 6 words, e.g. "I look at the renders.") are kept but reported separately: they can match
independent text.

  python -I -B dataengine/exporter.py          # self-test: the stamped example files (all four refused), the run
                                               # log, R26's reach and the undo checks on synthetic records, and the
                                               # R2 checks (provenance, task fields and system pins, deny-scan,
                                               # instructed and restore undos, adults)
"""
import ast
import hashlib
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
PRIM = os.path.dirname(HERE)
STAMP_KEY = 'not_for_training'
STAMP_TEXT = 'TEST ONLY, never export to training'
PROVENANCE = 'provenance'                 # written by the episode runner: model, run_id, seed (+ world, licence_tag)
CLAUDE = re.compile(r'claude|anthropic|\b(?:opus|sonnet|haiku|fable)\b', re.I)   # Claude output is never a target
MAX_DEPTH = 64
WORD = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
RUN_LOG_ENV = 'CHARGEN_RUN_LOG'           # the runner's run log (JSONL: run_id, model, seed, world, out_root)
MARGIN_SD = 3.0                           # an undo's measure must get worse by more than 3 x its repeat sd
# R2 plan v2 (TS2): G23's licence tag, G29's world rule and G22's provenance allowlist
LICENCE_TAG = 'DiffLocks NC research'     # SPEC D12 (the user's 11 Nov decision): on every training example
WORLD_REAL = 'real'                       # C7: every R2 training record comes from the real server
SIM2_FAMILIES = ()                        # C7: task families that may train from Sim2 worlds; none (G29)
PROVENANCE_FIELDS = ('model', 'run_id', 'seed', 'world', 'licence_tag')
SHA256 = re.compile(r'[0-9a-f]{64}')
# R2b-2a: R3a's export mode (item 6 above)
MODES = ('r2', 'r3a')
R3A_RUN = 'r3a'                           # meta.run and the run log's mode of every R3a record
R3A_WRITER = 'r3a'                        # meta.runner.writer_mode (runner/records.py)
V21_LIBRARY = 'identity_v21'              # R-1: R3a's faces are the label-free v21 library's (N3: exactly this)
R3A_FORM = 'code'
R3A_TASK_KINDS = ('full', 'small')        # runner.episode.KINDS
R3A_EVIDENCE_KINDS = ('instructed',)      # R-5, cut C
FULL_R3_EVIDENCE_KINDS = ('state', 'rule')   # C4's kinds: R2b-2 builds them for full R3; refused by name in r3a
TEST_TAG = 'test'                         # the runner tests' licence tag: never exported
ORACLE_MODEL = re.compile(r'oracle_r2:[0-9a-f]{8}')   # the pinned model string's form (17 Nov ruling)
R3A_PINS_FILE = os.path.join(os.path.dirname(os.path.dirname(PRIM)), 'runner', 'r3a_pins.py')
R3A_SYSTEM_TEXT = os.path.join(PRIM, 'r2', 'system_r3a_code.txt')    # R2g-a's R3a system text (R26 prose source)
R3A_LIBRARY = os.path.join(PRIM, 'proto', 'chargen_r3a')             # R2g-a's r3a help overlay (R26 docstrings)
# S1 (patch 1 review): r3a's allowlist below a turn's content (user content items) and a call result's
# images (drive.py's {image_id, size, view, tier, sha256}); any other key drops the record as 'fields'
R3A_CONTENT_ITEM_KEYS = ('type', 'text', 'size', 'sha256')
R3A_IMAGE_KEYS = ('image_id', 'size', 'sha256', 'view', 'tier')
R3A_DRY_PREFIX = 'r3a-dry-'                    # the dry run's run ids (R2i-a's DRY_RUN_PREFIX)
R3A_DRY_FORM = re.compile(r'r3a[-_ ]?dry', re.I)   # N4: a production export refuses any run id of this form


def _is_int(x):
    """An int that is not a bool (a JSON true is not a turn index)."""
    return isinstance(x, int) and not isinstance(x, bool)


def words(s):
    return WORD.findall(s.lower())


def _read_text(path):
    """The file's UTF-8 text, read with the file closed after (17 Nov NIT: no file is left open)."""
    with open(path, encoding='utf-8') as f:
        return f.read()


def _values(path):
    """The JSON values of a .json file (one value) or a .jsonl file (one per non-empty line); None if unreadable."""
    try:
        txt = _read_text(path)
        if path.endswith('.jsonl'):
            return [json.loads(line) for line in txt.splitlines() if line.strip()]
        return [json.loads(txt)]
    except (OSError, UnicodeDecodeError, ValueError, RecursionError):
        return None


def records(path):
    """The records of a .json file (one object or a list of objects) or a .jsonl file (one object per line); None if
    the file is anything else or holds anything else."""
    if not path.endswith(('.json', '.jsonl')):
        return None
    vals = _values(path)
    if vals is None:
        return None
    if path.endswith('.json') and len(vals) == 1 and isinstance(vals[0], list):
        vals = vals[0]
    return vals if vals and all(isinstance(v, dict) for v in vals) else None


def has_stamp(obj, depth=0):
    """A not_for_training key, or the text stamp in any key or string, anywhere in a JSON value (too deep counts)."""
    if depth > MAX_DEPTH:
        return True
    if isinstance(obj, dict):
        return any(k == STAMP_KEY or (isinstance(k, str) and STAMP_TEXT in k) or has_stamp(v, depth + 1)
                   for k, v in obj.items())
    if isinstance(obj, list):
        return any(has_stamp(v, depth + 1) for v in obj)
    return isinstance(obj, str) and STAMP_TEXT in obj


def stamped(path):
    """True if a file carries the stamp anywhere: the JSON key at any depth of a .json or .jsonl file (a list of
    records, a nested object, any JSONL line) or the text stamp in any other file. Unreadable JSON counts as stamped."""
    if path.endswith(('.json', '.jsonl')):
        vals = _values(path)
        return vals is None or any(has_stamp(v) for v in vals)
    try:
        return STAMP_TEXT in _read_text(path)
    except (OSError, UnicodeDecodeError):
        return True


def load_run_log(path=None):
    """The runner's run log: {run_id: {'model', 'seed', 'world', 'out_root', 'mode'}}; None if there is none or it is
    unreadable. R2 plan v2 G29 (TS2): the runner writes the run's world ('real' or 'sim2') in its row, and exportable
    refuses a record whose provenance names another world (a row with no world matches none). R-2 (P24b fix round M1):
    the row's mode is kept, so runner/r3a_pins.py's run-log marker (mode 'r3a') holds for a run_log dict too."""
    path = path or os.environ.get(RUN_LOG_ENV)
    if not path:
        return None
    try:
        with open(path, encoding='utf-8') as f:
            rows = [json.loads(line) for line in f if line.strip()]
    except (OSError, UnicodeDecodeError, ValueError):
        return None
    log = {}
    for r in rows:
        if isinstance(r, dict) and isinstance(r.get('run_id'), str) and isinstance(r.get('out_root'), str):
            log[r['run_id']] = {'model': r.get('model'), 'seed': r.get('seed'), 'world': r.get('world'),
                                'out_root': os.path.realpath(r['out_root']), 'mode': r.get('mode')}
    return log


def provenance_problem(pv, task=None):
    """R2 plan v2 G22, G23 and G29 (TS2): None when a runner provenance record passes, else why not. Only the fields
    in PROVENANCE_FIELDS may appear (G22: a provenance.target_seed is refused); licence_tag must be exactly
    LICENCE_TAG (G23, SPEC D12); world must be 'real', or 'sim2' only for a task family on SIM2_FAMILIES, which is
    empty (G29, C7: no Sim2 record trains in R2). exportable() calls it after the model, run_id and seed checks."""
    extra = sorted(str(k) for k in pv if k not in PROVENANCE_FIELDS)
    if extra:
        return f'provenance.{extra[0]} is not a provenance field (G22 allowlist: {", ".join(PROVENANCE_FIELDS)})'
    if pv.get('licence_tag') != LICENCE_TAG:
        return f'provenance.licence_tag is not {LICENCE_TAG!r} (G23; SPEC D12: every training example carries it)'
    world = pv.get('world')
    family = task.get('family') if isinstance(task, dict) else None
    if world != WORLD_REAL and not (world == 'sim2' and isinstance(family, str) and family in SIM2_FAMILIES):
        return (f'provenance.world is {str(world)[:20]!r}, not {WORLD_REAL!r} (G29; C7: Sim2 records never train, '
                f'and no family is on the Sim2 list)')
    return None


def exportable(path, run_log=None, mode='r2', r3a=None, recs=None):
    """The allowlist (rules review 3 item 10): (ok, reason). A file may enter training data only if
    it is .json / .jsonl, every record in it is an object with a runner provenance record (model, run_id, seed) from a
    model that is not Claude, the run_id is in the runner's run log with the same model and seed, the file lies under
    that run's out_root, and nothing in it carries the stamp. Everything else is refused.
    R2 plan v2 (TS2): every record's provenance also passes provenance_problem (G22's allowlist, G23's licence tag,
    G29's world), and its world equals the run log's world for that run_id (the runner names the world).
    R2b-2a: mode 'r3a' checks the provenance by r3a_provenance_problem against r3a, the loaded R3a pins module
    (r3a_pins(): PREREG_R3a's licence tag and model string), and the run log's row must have mode 'r3a'. Any other
    mode is refused. recs: the file's records as the caller already read them (export_file_r3a's one read, N5); None
    reads them here."""
    if mode not in MODES:
        return False, f'mode {str(mode)[:20]!r} is not one of {MODES} (fail closed)'
    recs = records(path) if recs is None else recs
    if recs is None:
        return False, 'not a .json / .jsonl file of records (only runner output with provenance is exported)'
    log = run_log if run_log is not None else load_run_log()
    real = os.path.realpath(path)
    for i, r in enumerate(recs, 1):
        pv = r.get(PROVENANCE)
        if not (isinstance(pv, dict) and isinstance(pv.get('model'), str) and pv['model'].strip()
                and isinstance(pv.get('run_id'), str) and pv['run_id'].strip()
                and isinstance(pv.get('seed'), int) and not isinstance(pv.get('seed'), bool)):
            return False, f'record {i} has no runner provenance (model, run_id, seed)'
        if CLAUDE.search(pv['model']):
            return False, f'record {i} was written by a Claude model ({pv["model"][:40]}): never a training target'
        why = provenance_problem(pv, r.get('task')) if mode == 'r2' else r3a_provenance_problem(pv, r3a)
        if why:
            return False, f'record {i}: {why}'
        if not log:
            return False, 'no runner run log: provenance cannot be checked, so nothing is exported'
        run = log.get(pv['run_id'])
        if run is None:
            return False, f'record {i}: run_id {pv["run_id"][:40]!r} is not in the runner\'s run log'
        if run['model'] != pv['model'] or run['seed'] != pv['seed']:
            return False, f'record {i}: provenance does not match the run log (model or seed)'
        if run.get('world') != pv['world']:
            return False, (f'record {i}: provenance.world is not the world the run log names for this run '
                           f'({str(run.get("world"))[:20]!r}; G29: the runner names the world)')
        if mode == 'r3a' and run.get('mode') != R3A_RUN:
            return False, (f'record {i}: the run log\'s row for this run does not have mode {R3A_RUN!r} (R-2; must (j): '
                           f'each mode refuses the other\'s records)')
        if os.path.commonpath([real, run['out_root']]) != run['out_root']:
            return False, f'record {i}: the file is outside the run\'s output root'
        if has_stamp(r):
            return False, f'record {i} carries the {STAMP_KEY} stamp'
    return True, ''


# rules review 2 R6: the only fields of a record that may enter training data; all others are left out and reported
TRAIN_FIELDS = {'record': ('provenance', 'task', 'turns'), 'turn': ('role', 'thought', 'content', 'calls'),
                'call': ('name', 'args', 'result'), 'result': ('text', 'images', 'ok')}


def training_view(rec):
    """(view, dropped): the record cut down to TRAIN_FIELDS, and the paths of the fields left out (list indices as []).
    A turn, call or result that is not an object is left out whole."""
    dropped = []

    def pick(d, level, path):
        if not isinstance(d, dict):
            dropped.append(path or '<record>')
            return None
        out = {}
        for k, v in d.items():
            if k in TRAIN_FIELDS[level]:
                out[k] = v
            else:
                dropped.append(f'{path}.{k}' if path else str(k))
        return out

    view = pick(rec, 'record', '')
    if view is None:
        return None, dropped
    if 'turns' in view:
        if not isinstance(view['turns'], list):
            dropped.append('turns')
            view['turns'] = []
        turns = []
        for t in view['turns']:
            t = pick(t, 'turn', 'turns[]')
            if t is None:
                continue
            if 'calls' in t:
                calls = []
                for c in t['calls'] if isinstance(t['calls'], list) else []:
                    c = pick(c, 'call', 'turns[].calls[]')
                    if c is None:
                        continue
                    if 'result' in c:
                        c['result'] = pick(c['result'], 'result', 'turns[].calls[].result')
                    calls.append(c)
                if not isinstance(t['calls'], list):
                    dropped.append('turns[].calls')
                t['calls'] = calls
            turns.append(t)
        view['turns'] = turns
    return view, dropped


# R2 plan v2 G22 (TS2; INT-06): the task allowlist, level by level. A record whose task holds any other key, at any
# level, is refused (check_fields), never cut down: an outcome label that reaches the task is a builder bug.
TASK_FIELDS = ('form', 'kind', 'family', 'recovery', 'system', 'env')
TASK_SYSTEM_FIELDS = ('file', 'sha256')
TASK_ENV_FIELDS = ('class', 'hdri_id')
PLAIN_NAME = re.compile(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,127}')
TASK_NAME = re.compile(r'[a-z][a-z0-9_]{0,63}')   # form, kind, family, recovery and env.class: names, never free text


def task_problem(task):
    """G22: None when a record's task passes the allowlist at every level, else why not (the first key outside it is
    named). form, kind and family are names (TASK_NAME: lower-case snake_case, so no free text, number or sentence
    rides in them); recovery (optional) a name or null; system (required: the system text is pinned by it) holds only
    file (a plain file name) and sha256 (64 hex digits); env (optional) holds only class (a name) and hdri_id (a plain
    name; check_hdris then requires an offered id)."""
    if not isinstance(task, dict):
        return 'the task is not an object (G22)'
    extra = sorted(str(k) for k in task if k not in TASK_FIELDS)
    if extra:
        return f'task.{extra[0]} is not a task field (G22 allowlist: {", ".join(TASK_FIELDS)})'
    for k in ('form', 'kind', 'family'):
        if not (isinstance(task.get(k), str) and TASK_NAME.fullmatch(task[k])):
            return f'task.{k} is missing or not a name (G22: lower-case snake_case)'
    if task.get('recovery') is not None and not (isinstance(task['recovery'], str)
                                                 and TASK_NAME.fullmatch(task['recovery'])):
        return 'task.recovery is not a name or null (G22)'
    sysd = task.get('system')
    if not isinstance(sysd, dict):
        return 'task.system is missing or not an object (G22: {file, sha256} pins the system text)'
    extra = sorted(str(k) for k in sysd if k not in TASK_SYSTEM_FIELDS)
    if extra:
        return f'task.system.{extra[0]} is not a system field (G22 allowlist: {", ".join(TASK_SYSTEM_FIELDS)})'
    if not (isinstance(sysd.get('file'), str) and PLAIN_NAME.fullmatch(sysd['file'])
            and isinstance(sysd.get('sha256'), str) and SHA256.fullmatch(sysd['sha256'])):
        return 'task.system needs a plain file name and a sha256 of 64 hex digits (G22)'
    if 'env' in task:
        env = task['env']
        if not isinstance(env, dict):
            return 'task.env is not an object (G22)'
        extra = sorted(str(k) for k in env if k not in TASK_ENV_FIELDS)
        if extra:
            return f'task.env.{extra[0]} is not an env field (G22 allowlist: {", ".join(TASK_ENV_FIELDS)})'
        if not (isinstance(env.get('class'), str) and TASK_NAME.fullmatch(env['class'])):
            return 'task.env needs a class that is a name (G22)'
        if 'hdri_id' in env and not (isinstance(env['hdri_id'], str) and PLAIN_NAME.fullmatch(env['hdri_id'])):
            return 'task.env.hdri_id is not a plain name (G22)'
    return None


def pins_problem(system_pins):
    """G22 (TS2 round 1): None when system_pins is a pin table {system file name: sha256} (plain file names,
    64 lower-case hex digits each), else why not. The caller takes it from the C18-frozen inputs (r2_inputs' freeze:
    the system texts the frozen make_example builds, one per form); a record never supplies its own pin."""
    if not isinstance(system_pins, dict):
        return ('no system pins: export_file(..., system_pins={file: sha256}) takes them from the C18-frozen inputs '
                '(G22; fail closed)')
    for f, s in system_pins.items():
        if not (isinstance(f, str) and PLAIN_NAME.fullmatch(f) and isinstance(s, str) and SHA256.fullmatch(s)):
            return 'the system pins are not {plain file name: sha256 of 64 hex digits} (G22; fail closed)'
    return None


def check_fields(rec, system_pins=None):
    """G22 (TS2): (ok, why). The record's task passes task_problem, and its system text is pinned by the caller, not
    by the record (TS2 round 1): task.system must equal a pin of system_pins {file: sha256} (the C18-frozen
    inputs' system texts; None, or a table pins_problem refuses, refuses every record: fail closed); a 'system' turn
    may stand only at index 0, and its text must hash to that pin. The deny-scan leaves the system text out because
    it is pinned here."""
    why = pins_problem(system_pins)
    if why:
        return False, why
    why = task_problem(rec.get('task'))
    if why:
        return False, why
    sysd = rec['task']['system']
    pin = system_pins.get(sysd['file'])
    if pin is None or sysd['sha256'] != pin:
        return False, f'task.system ({sysd["file"][:40]}) is not a pinned system text (C18-frozen inputs; G22)'
    for i, t in enumerate(rec.get('turns') if isinstance(rec.get('turns'), list) else []):
        if isinstance(t, dict) and t.get('role') == 'system':
            if i != 0:
                return False, f'turn {i}: a system turn after turn 0 (G22: only the pinned system text, first)'
            c = t.get('content')
            if not (isinstance(c, str) and hashlib.sha256(c.encode('utf-8')).hexdigest() == pin):
                return False, f'turn {i}: a system turn that is not the sha-pinned system text (task.system; G22)'
    return True, ''


# G22's scoped deny-scan (TS2; INT-06; CMP2-S1): plan v2's deny_scope_probe.py list (the reviewed baseline: 0 of
# E7's 1,000 code views refused), widened to every face-library level (L0-L9), to the meta keys R2i keeps (seeds, ids,
# group keys, shas, gains) and to matches inside an identifier: a match is bounded by anything that is not a letter or
# a digit, so '_' bounds it too ('face_L2_0865', 'fit_oracle_gain_mm', 'meta_target_seed'), while 'again', 'against',
# 'default', 'target_mm', 'lift_gain', 'unprivileged', 'probing' and a prose 'held-out' never match. Case-blind.
# Words that name API arguments or reply keys ('seed', 'gain', 'target_mm', 'error') are not on it (CMP2-S1).
DENY = re.compile(
    r'(?<![A-Za-z0-9])(?:'
    r'(?:dev|trn|gen)[0-9]{3,}|L[0-9]_[0-9]{3,}'                  # person ids (H1 blocks) and library faces (L2_0865)
    r'|(?:target|source|person|face|run|task|episode|draw)_seeds?'  # privileged seeds
    r'|(?:person|face|pair|group|target)_(?:ids?|keys?)'            # meta ids and group keys
    r'|(?:recipe|state|face)_sha(?:[0-9]+|sum|s)?'                 # face, state and recipe shas (not face_shape)
    r'|fit_gains?|[A-Za-z0-9]*gain_mm|held_?out[A-Za-z0-9]*'        # gains and held-out names
    r'|privilege[ds]?|oracle[A-Za-z0-9]*|truths?|fault[A-Za-z0-9]*|probe[A-Za-z0-9]*|compensat[A-Za-z0-9]*'
    r'|twins?|exploratory'                                          # twin labels (keep_twin) and FIT-D's draw
    r')(?![A-Za-z0-9])', re.I)
SCAN_SKIP_ROLES = ('system', 'tool')      # the pinned system text (check_fields) and server output are not scanned


def deny_tokens(text):
    """What the deny-scan refuses in one text: every DENY match, in order."""
    return DENY.findall(text)


def deny_scan(view, tokens=None):
    """G22 (TS2): the scoped deny-scan of one training view (or record): [(where, token)], empty when it passes.
    Scanned: the task's keys and string values, its system aside (pinned by sha); every turn's role, its content
    (user and assistant text; not a 'system' turn, which check_fields pins, nor a 'tool' turn, which is server output)
    and its thought; every call's name and args (keys and strings, at any depth). Not scanned: call results (server
    output) and provenance (allowlisted and checked against the run log). tokens: the per-text finder (None:
    deny_tokens; r3a mode passes deny_tokens_r3a, the same scope)."""
    hits = []
    find = deny_tokens if tokens is None else tokens

    def scan(where, o, depth=0):
        if depth > MAX_DEPTH:
            hits.append((where, 'nested too deep'))
        elif isinstance(o, dict):
            for k, v in o.items():
                scan(where, k, depth + 1)
                scan(where, v, depth + 1)
        elif isinstance(o, list):
            for v in o:
                scan(where, v, depth + 1)
        elif isinstance(o, str):
            hits.extend((where, tok) for tok in find(o))

    task = view.get('task')
    scan('task', {k: v for k, v in task.items() if k != 'system'} if isinstance(task, dict) else task)
    for i, t in enumerate(view.get('turns') if isinstance(view.get('turns'), list) else []):
        if not isinstance(t, dict):
            continue
        scan(f'turn {i} role', t.get('role'))
        if t.get('role') not in SCAN_SKIP_ROLES:
            scan(f'turn {i} content', t.get('content'))
        scan(f'turn {i} thought', t.get('thought'))
        for c in t.get('calls') if isinstance(t.get('calls'), list) else []:
            if isinstance(c, dict):
                scan(f'turn {i} call name', c.get('name'))
                scan(f'turn {i} call args', c.get('args'))
    return hits


def template_fragments(make_example_path=os.path.join(PRIM, 'make_example.py'), min_words=4):
    src = _read_text(make_example_path)
    tpl = {}
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Assign) and any(getattr(t, 'id', '') == 'TEST_ONLY_THOUGHTS' for t in node.targets):
            tpl = ast.literal_eval(node.value)
    frags, short = [], []
    for k, v in tpl.items():
        if len(words(v)) <= 6:
            short.append((k, tuple(words(v))))
        for fr in re.split(r'\{[^}]*\}', v):
            w = tuple(words(fr))
            if len(w) >= min_words:
                frags.append((k, w))
    return frags, short


DOC_KEYS = ('doc', 'docs', 'note', 'notes', 'what', 'returns', 'printed_as')


def api_doc_texts(api_path=os.path.join(PRIM, 'api.json')):
    """The natural-language fields of api.json (docs and notes of every call), as one text per field."""
    out = []

    def walk(o):
        if isinstance(o, dict):
            for k, v in o.items():
                if k in DOC_KEYS and isinstance(v, str):
                    out.append(v)
                elif k in DOC_KEYS and isinstance(v, list):
                    out.extend(x for x in v if isinstance(x, str))
                walk(v)
        elif isinstance(o, list):
            for x in o:
                walk(x)
    try:
        with open(api_path, encoding='utf-8') as f:
            walk(json.load(f))
    except (OSError, ValueError):
        pass
    return out


def docstring_texts(root=os.path.join(PRIM, 'proto', 'chargen')):
    """Module, class and function docstrings of the library and its skills."""
    out = []
    for dp, _, fns in os.walk(root):
        for f in sorted(fns):
            if not f.endswith('.py'):
                continue
            try:
                tree = ast.parse(_read_text(os.path.join(dp, f)))
            except (OSError, SyntaxError, ValueError):
                continue
            for node in ast.walk(tree):
                if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                    d = ast.get_docstring(node)
                    if d:
                        out.append(d)
    return out


def prose_ngrams(paths, n=8, texts=()):
    """8-grams of the given files and of extra (source, text) pairs."""
    grams = {}
    items = [(os.path.basename(p), _read_text(p)) for p in paths if os.path.exists(p)]
    for src, txt in items + list(texts):
        w = words(txt)
        for i in range(len(w) - n + 1):
            grams.setdefault(tuple(w[i:i + n]), src)
    return grams


def contains(seq, sub):
    n = len(sub)
    return any(tuple(seq[i:i + n]) == sub for i in range(len(seq) - n + 1))


class R26:
    def __init__(self, prose_paths=None):
        self.frags, self.short = template_fragments()
        if prose_paths:
            self.prose = prose_ngrams(prose_paths)
        else:                                 # D7: the cheat sheets, skills.md, api.json's docs, library docstrings
            self.prose = prose_ngrams([os.path.join(PRIM, 'cheatsheet.txt'), os.path.join(PRIM, 'cheatsheet_xml.txt'),
                                       os.path.join(PRIM, 'skills.md')],
                                      texts=[('api.json', t) for t in api_doc_texts()] +
                                            [('library docstrings', t) for t in docstring_texts()])

    def check(self, text):
        """Matches of one loss-bearing natural-language text: [(source, what)]."""
        w = words(text)
        hits = [('template', k) for k, fr in self.frags if contains(w, fr)]
        hits += [('template_short', k) for k, fr in self.short if contains(w, fr)]
        hits += [('prose', self.prose[tuple(w[i:i + 8])]) for i in range(len(w) - 7) if tuple(w[i:i + 8]) in self.prose]
        return hits


def cell_texts(code):
    """(strings, is_code): the string literals of a Python cell (print strings, f-string parts, docstrings) when it
    parses; else the whole text as prose (content that is not code)."""
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return [code], False
    return [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)], True


def export_example(example, r26):
    """example: {'turns': [{'role', 'content'?, 'thought'?, 'calls'?}], ...}. Returns (ok, matches). The loss-bearing
    natural-language text of an assistant turn (v3.1): its thought; its content (the string literals when the
    content is a cell, else the whole text); the string literals of every cell in its calls. The cells (a turn's
    content, a call's code) must hold no comment (the mechanical formatter writes none)."""
    hits = []
    for t in example.get('turns', []):
        if not isinstance(t, dict) or t.get('role', 'assistant') != 'assistant':
            continue
        if isinstance(t.get('thought'), str) and t['thought']:
            hits += r26.check(t['thought'])
        cells = [t.get('content')] + [c['args'].get('code') for c in t.get('calls') or []
                                      if isinstance(c, dict) and isinstance(c.get('args'), dict)]
        for x in cells:
            if isinstance(x, str) and x:
                for txt in cell_texts(x)[0]:
                    hits += [(src, f'in a cell or content: {what}') for src, what in r26.check(txt)]
        if any(isinstance(x, str) and '#' in x for x in cells):
            hits.append(('comment_in_cell', 'formatter emits no comments'))
    return (not hits), hits


NO_LOG = ('no server call log (rec["server_calls"]): undos and HDRIs are read from the server\'s log only, never from '
          'the cell text (SPEC S73; fail closed)')
LOG_OK = 'server call log'


def log_problem(rec):
    """None when the server's call log (rec['server_calls'], S73) can be read, else why not (fail closed): no log, a
    log that is not a list, or any entry that is not an object with a str 'name' and an int 'turn' (a JSON true is
    not an int: it read as turn 1). Rules review 3 verify pass (proto follow-up) §5: such entries were skipped and
    the record passed; check_undos and check_hdris now refuse the record alike."""
    log = rec.get('server_calls')
    if not isinstance(log, list):
        return NO_LOG
    for i, e in enumerate(log):
        if not (isinstance(e, dict) and isinstance(e.get('name'), str) and type(e.get('turn')) is int):
            return (f'server call log entry {i} is not an object with a str name and an int turn (SPEC S73; fail '
                    f'closed)')
    return None


def undo_turns(rec):
    """Turn indices whose cell called doc.undo, from the server's call log (rec['server_calls']: [{'turn', 'name'}],
    written by the runner for every record, S73). None when the record has no log, or one that cannot be read
    (log_problem): v3.2 refuses it (check_undos), since no scan of the cell text sees a getattr whose name is built at
    run time or an exec of an encoded string."""
    why = log_problem(rec)
    if why:
        return None, why
    return sorted({e['turn'] for e in rec['server_calls'] if e['name'] == 'doc.undo'}), LOG_OK


RESTORE_PRIM = 'doc.restore'


def restore_turns(rec):
    """C4 (R2 plan v2 G4a; TS2 round 1): turn indices whose cell called doc.restore, from the server's call log.
    C4 counts a restore to a pre-fit checkpoint as an undo; the log does not say whether the checkpoint came before a
    fit, so check_undos counts every restore as an undo (fail closed): its turn needs measured evidence. check_undos
    calls this only after undo_turns has read the log (log_problem refused any entry that is not an object with a
    str name and an int turn), so the filter below never drops an entry there; it keeps a direct call from raising."""
    log = rec.get('server_calls')
    return sorted({e['turn'] for e in log if isinstance(e, dict) and e.get('name') == RESTORE_PRIM
                   and _is_int(e.get('turn'))}) if isinstance(log, list) else []


# SPEC S59 v3.4 (Y-11), BUILD_PLAN M4 v2.2, C4 (R2 plan v2 G4a, the instructed part; TS2)
INSTRUCTED_KINDS = (('recovery', 'undo_replace'),)   # (task.family, task.recovery): undo_replace and its clamp variants
EVIDENCE_KINDS = ('measured', 'instructed')          # C4's 'state' and 'rule' land with R2b-2 (refused until then)


def instructed_problem(rec, e):
    """G4a's instructed part: None when an 'instructed' undo_evidence entry {'kind': 'instructed', 'turn': u,
    'instruction_turn': q} holds, else why it is forged. It holds only when the task kind (task.family,
    task.recovery) is on INSTRUCTED_KINDS (keep twins carry other kind names, so an entry in one is refused), turn q
    is a user turn before u, u is the first turn after q that is not a user turn (no assistant, assistant_context,
    tool, system or role-less turn between them), u is a trained 'assistant' turn, and the server's call log holds
    exactly one doc.undo and no doc.restore in turn u (C4: a restore needs measured evidence, so an instructed entry
    never covers one). The runner writes the entry from the task spec (S59); the exporter never reads the
    instruction's text. The caller has already checked the server's call log (log_problem)."""
    task = rec.get('task') if isinstance(rec.get('task'), dict) else {}
    kind = (task.get('family'), task.get('recovery'))
    if kind not in INSTRUCTED_KINDS:
        return f'task kind {str(kind[0])[:30]}/{str(kind[1])[:30]} is not on the instructed list'
    u, q = e.get('turn'), e.get('instruction_turn')
    turns = rec.get('turns') if isinstance(rec.get('turns'), list) else []
    if not (_is_int(u) and _is_int(q) and 0 <= q < u < len(turns)):
        return 'turn and instruction_turn must be int turns of the record, the instruction before the undo'
    role = [t.get('role') if isinstance(t, dict) else None for t in turns]
    if role[q] != 'user':
        return f'the instruction turn {q} is not a user turn'
    first = next((i for i in range(q + 1, len(turns)) if role[i] != 'user'), None)
    if first != u:
        return f'the undo is not in the first assistant turn after the instruction (turn {first})'
    if role[u] != 'assistant':
        return f'turn {u} is not a trained assistant turn'
    n = sum(1 for c in rec['server_calls'] if c['name'] == 'doc.undo' and c['turn'] == u)
    if n != 1:
        return f'turn {u} holds {n} doc.undo calls in the server log, not one'
    if any(c['name'] == RESTORE_PRIM and c['turn'] == u for c in rec['server_calls']):
        return f'turn {u} also holds a doc.restore (C4: a restore needs measured evidence)'
    return None


def check_undos(rec):
    """Training review 2 T2, training review 3 2.1: every undo in a trajectory must follow a measure that got worse by
    more than its noise. The runner writes, for each turn whose cell called doc.undo, an entry in rec['undo_evidence']:
    {'turn': index, 'measure', 'key', 'target', 'before', 'after', 'repeat_sd'} with the SERVER's values (the measure
    against the target before the faulty edit and after it, and the measure's repeat sd at that tier, S59).
    Returns (ok, reason): refused when the record has no server call log (v3.2), when an undo turn has no entry, no
    numbers or no repeat sd, or when |after - target| - |before - target| <= MARGIN_SD x repeat_sd.
    SPEC v3.4 Y-11 (R2 plan v2 G4a; TS2): an entry's 'kind' is 'measured' (the default: the rule above) or
    'instructed' (instructed_problem; the undo then needs no measure). Any other kind, an entry whose turn is not an
    int, a second entry for one turn and an undo_evidence that is not a list of objects refuse the record (fail
    closed). A forged instructed entry drops the record, whether or not its turn holds an undo.
    C4 (TS2 round 1): a turn whose cell called doc.restore counts as an undo turn too (restore_turns), so it
    needs an entry by the same rules; the refusal text without one stays 'an undo with no measure evidence'."""
    turns, how = undo_turns(rec)
    if turns is None:
        return False, how
    restored = restore_turns(rec)
    turns = sorted(set(turns) | set(restored))            # C4: a restore counts as an undo (fail closed)
    evs = rec.get('undo_evidence')
    evs = [] if evs is None else evs
    if not (isinstance(evs, list) and all(isinstance(e, dict) for e in evs)):
        return False, 'undo_evidence is not a list of objects (S59; fail closed)'
    ev = {}
    for e in evs:
        kind, t = e.get('kind', 'measured'), e.get('turn')
        if kind not in EVIDENCE_KINDS:
            return False, (f'undo evidence of kind {str(kind)[:20]!r}: the exporter accepts only '
                           f'{", ".join(EVIDENCE_KINDS)} (C4; fail closed)')
        if not _is_int(t) or t in ev:
            return False, f'undo evidence whose turn is not an int, or a second entry for turn {str(t)[:12]}'
        if kind == 'instructed':
            why = instructed_problem(rec, e)
            if why:
                return False, f'turn {t}: forged instructed undo evidence, dropped ({why}; SPEC S59 v3.4)'
        ev[t] = e
    for i in turns:
        e = ev.get(i)
        if e is None:
            return False, (f'turn {i}: an undo with no measure evidence ({how}'
                           f'{"; a doc.restore counts as an undo, C4" if i in restored else ""})')
        if e.get('kind') == 'instructed':
            continue                                      # instructed_problem held above: no measure is needed
        try:
            tg, b4, af, sd = float(e['target']), float(e['before']), float(e['after']), float(e['repeat_sd'])
        except (KeyError, TypeError, ValueError):
            return False, f'turn {i}: undo evidence without numeric target / before / after / repeat_sd'
        if not sd > 0:
            return False, f'turn {i}: undo evidence with no positive repeat sd'
        grew = abs(af - tg) - abs(b4 - tg)
        if not grew > MARGIN_SD * sd:
            return False, (f'turn {i}: the measure did not get worse beyond its noise ({e.get("measure")} '
                           f'{e.get("key")}: grew {grew:g} <= {MARGIN_SD:g} x sd {sd:g})')
    return True, ''


HDRI_PRIM = 'env.set_hdri'
_RULE = []


def hdri_rule():
    """serverlib/hdri_rule.py, the one HDRI people rule (shared with coverage_check.py; SPEC S63, S71), loaded by path
    once; None when it cannot be loaded (check_hdris then refuses every record that sets an HDRI)."""
    if not _RULE:
        import importlib.util
        try:
            spec = importlib.util.spec_from_file_location('chargen_hdri_rule',
                                                          os.path.join(PRIM, 'serverlib', 'hdri_rule.py'))
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            _RULE.append(mod)
        except (OSError, ImportError, SyntaxError, AttributeError):
            _RULE.append(None)
    return _RULE[0]


def hdri_ids(rec):
    """(ids, unreadable, how): the HDRI ids a record sets, as (where, id) pairs, and the places where an id cannot be
    read, from the server's call log (rec['server_calls']: [{'turn', 'name', 'args'}], written by the runner for every
    record, S73). v3.2: a record without the log, or (proto follow-up) with an entry that cannot be read (log_problem),
    is unreadable as a whole and `how` says why (check_hdris refuses it); v3.1's AST scan of the cells is gone, since it
    cannot see a getattr whose name is built at run time or an exec of an encoded string.
    'hdri_id' values anywhere in rec['task'] are checked too (S63: /task references come from find() as well)."""
    ids, bad = [], []

    def task_walk(o, depth=0):
        if depth > MAX_DEPTH:
            bad.append('task (too deep)')
        elif isinstance(o, dict):
            for k, v in o.items():
                if k == 'hdri_id':
                    (ids.append(('task', v)) if isinstance(v, str) else bad.append('task'))
                else:
                    task_walk(v, depth + 1)
        elif isinstance(o, list):
            for v in o:
                task_walk(v, depth + 1)
    task_walk(rec.get('task'))
    why = log_problem(rec)
    if why:
        return ids, bad + ['the record'], why
    for e in rec['server_calls']:
        if e['name'] == HDRI_PRIM:
            h = e['args'].get('hdri_id') if isinstance(e.get('args'), dict) else None
            (ids.append((f'turn {e["turn"]}', h)) if isinstance(h, str) else bad.append(f'turn {e["turn"]}'))
    return ids, bad, LOG_OK


def check_hdris(rec, entries=None):
    """The coordinator's ruling 3 of 11 Nov 2026 (SPEC S63, S71): refuse a record that sets an HDRI find() would not
    offer (a people flag, an interim street-like class, an id outside the pool). Fail closed: a record without the
    server's call log (v3.2) or with an entry of it that cannot be read (log_problem), an unreadable logged set_hdri,
    a rule module that will not load, or no catalogue refuses the record. entries: a catalogue for the self-test; None
    reads mh_env's catalogue."""
    ids, bad, how = hdri_ids(rec)
    if how != LOG_OK:
        return False, how
    if bad:
        return False, f'{bad[0]}: an HDRI id that cannot be read ({how}; fail closed)'
    if not ids:
        return True, ''
    rule = hdri_rule()
    if rule is None:
        return False, 'serverlib/hdri_rule.py could not be loaded (fail closed)'
    for where, h in ids:
        ok, why = rule.offered(h, entries)
        if not ok:
            return False, f'{where}: HDRI {h!r} is not offered ({why}; S63)'
    return True, ''


ADULT_PASS = 'PASS'


class AdultTable:
    """G14's adult-screen table (R2 plan v2 §6 'kept'; TS2's hook), read from a file whose sha256 must equal the
    pin the caller passes (the screen PREREG's). The file is JSON (a list of rows) or JSONL (one row per line); each
    row is an object with a non-empty str 'person_id' and a str 'verdict' (other fields are allowed, e.g. one row per
    screened shot). rows = {person_id: [verdict, ...]}. problem is None when the table loaded and matched its pin,
    else why not; check_adults then refuses every record (fail closed)."""

    def __init__(self, path, sha256):
        self.path, self.sha256, self.rows, self.problem = path, sha256, {}, None
        if not (isinstance(sha256, str) and SHA256.fullmatch(sha256)):
            self.problem = 'the adult-screen table has no sha256 pin (64 hex digits)'
            return
        try:
            with open(path, 'rb') as f:
                data = f.read()
        except (OSError, TypeError, ValueError):
            self.problem = 'the adult-screen table cannot be read'
            return
        if hashlib.sha256(data).hexdigest() != sha256:
            self.problem = 'the adult-screen table does not match its sha256 pin'
            return
        try:
            txt = data.decode('utf-8')
            rows = ([json.loads(line) for line in txt.splitlines() if line.strip()] if str(path).endswith('.jsonl')
                    else json.loads(txt))
        except (UnicodeDecodeError, ValueError, RecursionError):
            self.problem = 'the adult-screen table is not JSON or JSONL'
            return
        table = {}
        for r in rows if isinstance(rows, list) else [None]:
            if not (isinstance(r, dict) and isinstance(r.get('person_id'), str) and r['person_id']
                    and isinstance(r.get('verdict'), str)):
                self.problem = 'the adult-screen table holds a row that is not {person_id, verdict}'
                return
            table.setdefault(r['person_id'], []).append(r['verdict'])
        self.rows = table


def check_adults(rec, adults):
    """G14 (TS2): (ok, why). Refuse a record whose target has no PASS row in the sha-pinned adult-screen table
    (AdultTable). The target is rec['meta']['person_id'] (meta never trains; R2i writes it). Fail closed: no table, a
    table that did not load or match its pin, no person id, no row for the person, or any row of the person whose
    verdict is not PASS refuses the record."""
    if not isinstance(adults, AdultTable):
        return False, 'no sha-pinned adult-screen table (G14; fail closed)'
    if adults.problem:
        return False, f'{adults.problem} (G14; fail closed)'
    meta = rec.get('meta')
    pid = meta.get('person_id') if isinstance(meta, dict) else None
    if not (isinstance(pid, str) and pid):
        return False, 'the record names no target person (meta.person_id; G14)'
    verdicts = adults.rows.get(pid)
    if not verdicts:
        return False, f'target {pid[:40]}: no row in the adult-screen table (G14)'
    if any(v != ADULT_PASS for v in verdicts):
        return False, f'target {pid[:40]}: an adult-screen row that is not {ADULT_PASS} (G14)'
    return True, ''


# ------------------------------------------------------------------------------------------------ r3a mode (R2b-2a)
# Q5: R3a's own deny words, beside DENY and on the same scope, bounded the same way. They name the
# privileged sides of an R3a record that DENY does not: a library name (the v21 marker lives in meta only), the trusted
# start op's seed and its start-row, setup and reference shas, the pooled-mean start face, and R3a's ledger blocks.
# S3 (patch 1 review): the parts may be joined by '-', '_', '.', a space or nothing (camelCase: the match
# is case-blind), and a letter-or-digit tail rides along (start_seed0, r3a_trns, poolMeanFace). A sha's tail starts
# with a digit or is sum(s) or s, so refs_shape still passes. A tail never takes '_': '_' bounds a match, as in DENY.
# DENY (E7's reviewed baseline) is unchanged.
R3A_DENY = re.compile(
    r'(?<![A-Za-z0-9])'                          # bounded as DENY is: '_' bounds a match too
    r'(?:'
    r'identity[-_. ]?v[0-9]+[A-Za-z0-9]*'         # a face library's name (identity_v21, identity-v21, identityV21s075)
    r'|start[-_. ]?seed[A-Za-z0-9]*'              # the trusted start op's seed (start_seed, startSeed, start_seed0)
    r'|(?:rows|setup|refs)[-_. ]?sha(?:[0-9]+[A-Za-z0-9]*|sums?|s)?'   # start-row, setup and reference shas
    r'|pool[-_. ]?mean[A-Za-z0-9]*'               # the pooled-mean start face (pool_mean, poolMean, pool-means)
    r'|r3a[-_. ]?(?:trn|eval|test|dev)[A-Za-z0-9]*'   # R3a's ledger block kinds (r3a_trn, r3a-trn1, r3aTrns)
    r')'
    r'(?![A-Za-z0-9])', re.I)


def deny_tokens_r3a(text):
    """r3a's deny-scan of one text: every DENY match, then every R3A_DENY match."""
    return DENY.findall(text) + R3A_DENY.findall(text)


def r3a_image_items(view):
    """[(where, item)]: every image item of a training view (S1): each item of a turn's content list that is not a
    text item, in any role (a 'tool' or 'system' turn's text stays unscanned, as in deny_scan), and each entry of a
    call result's images."""
    out = []
    for i, t in enumerate(view.get('turns') if isinstance(view.get('turns'), list) else []):
        if not isinstance(t, dict):
            continue
        c = t.get('content')
        for it in c if isinstance(c, list) else []:
            if not (isinstance(it, dict) and it.get('type') == 'text'):
                out.append((f'turn {i} content item', it))
        for call in t.get('calls') if isinstance(t.get('calls'), list) else []:
            r = call.get('result') if isinstance(call, dict) else None
            ims = r.get('images') if isinstance(r, dict) else None
            for im in ims if isinstance(ims, list) else []:
                out.append((f'turn {i} result image', im))
    return out


def deny_scan_r3a(view):
    """deny_scan's scope with DENY and R3A_DENY, plus every image item's keys and string values at any depth (S1:
    deny_scan leaves call results out, and a result image item rides into the training line)."""
    hits = deny_scan(view, tokens=deny_tokens_r3a)

    def scan_item(where, o, depth=0):
        if depth > MAX_DEPTH:
            hits.append((where, 'nested too deep'))
        elif isinstance(o, dict):
            for k, v in o.items():
                scan_item(where, k, depth + 1)
                scan_item(where, v, depth + 1)
        elif isinstance(o, list):
            for v in o:
                scan_item(where, v, depth + 1)
        elif isinstance(o, str):
            hits.extend((where, tok) for tok in deny_tokens_r3a(o))

    for where, it in r3a_image_items(view):
        scan_item(where, it)
    return hits


def r3a_pins():
    """(module, None), or (None, why): runner/r3a_pins.py (R3A_PINS_FILE, a .py file) read once at each call and run
    from the bytes read, so an export reads the file as it is, with every pin r3a mode needs set: pin_problems() empty
    (PREREG_R3A_SHA256, LICENCE_TAG_R3A, SYSTEM_PINS_R3A) and ORACLE_MODEL_R3A, the exact model string of every R3a
    record, of the form 'oracle_r2:<sha8 of oracle_r2.py at the commit of record>' (the 17 Nov ruling). Anything else
    refuses (fail closed; "R3a started" item 4: no r3a pin is None). N2: the module's _export_path (the file's
    realpath) and _export_sha256 (the sha256 of the bytes run) name what was loaded."""
    import types
    try:
        real = os.path.realpath(R3A_PINS_FILE)
        if not real.endswith('.py'):
            raise ValueError('the pins file is not a .py file')
        with open(real, 'rb') as f:
            data = f.read()
        mod = types.ModuleType('chargen_r3a_pins_export')
        mod.__file__ = real
        exec(compile(data, real, 'exec'), mod.__dict__)
        probs = list(mod.pin_problems())
        tag, model = mod.LICENCE_TAG_R3A, getattr(mod, 'ORACLE_MODEL_R3A', None)
    except Exception as e:                  # noqa: BLE001 - fail closed
        return None, f'r3a: runner/r3a_pins.py could not be loaded or checked ({type(e).__name__}; fail closed)'
    if probs:
        return None, f'r3a: {str(probs[0])[:160]} ("R3a started" item 4: no r3a pin is None; fail closed)'
    if not isinstance(tag, str) or tag in (TEST_TAG, LICENCE_TAG):
        return None, 'r3a: LICENCE_TAG_R3A is the test tag or R2\'s (fail closed)'
    if not (isinstance(model, str) and ORACLE_MODEL.fullmatch(model)):
        return None, 'r3a: ORACLE_MODEL_R3A is not pinned as oracle_r2:<sha8> (fail closed)'
    mod._export_path, mod._export_sha256 = real, hashlib.sha256(data).hexdigest()
    return mod, None


def r3a_provenance_problem(pv, r3a):
    """r3a's provenance rule: None when it passes, else why not. G22's allowlist; model, run_id and seed as the runner
    writes them; licence_tag exactly the pinned R3a tag (never 'test', never R2's); model exactly the pinned oracle
    model string ORACLE_MODEL_R3A (an exact string, not a pattern); world 'real'. r3a: the loaded pins
    (r3a_pins())."""
    if r3a is None:
        return 'r3a: no R3a pins (r3a_pins(); fail closed)'
    if not isinstance(pv, dict):
        return 'the record has no provenance object'
    extra = sorted(str(k) for k in pv.keys() if k not in PROVENANCE_FIELDS)    # G22's allowlist
    if extra:
        return f'provenance.{extra[0]} is not a provenance field (G22 allowlist: {", ".join(PROVENANCE_FIELDS)})'
    if not (isinstance(pv.get('model'), str) and isinstance(pv.get('run_id'), str) and pv['run_id'].strip()
            and _is_int(pv.get('seed'))):
        return 'provenance needs a str model, a non-empty str run_id and an int seed'
    tag = pv.get('licence_tag')
    if tag in (TEST_TAG, LICENCE_TAG) or tag != r3a.LICENCE_TAG_R3A:
        return 'provenance.licence_tag is not PREREG_R3a\'s (r3a_pins.LICENCE_TAG_R3A; never \'test\' or R2\'s tag)'
    if pv['model'] != r3a.ORACLE_MODEL_R3A:
        return 'provenance.model is not the pinned oracle model string (r3a_pins.ORACLE_MODEL_R3A)'
    if pv.get('world') != WORLD_REAL:
        return f'provenance.world is not {WORLD_REAL!r} (C7: R3a records come from the real server)'
    return None


def _key_values(obj, key, depth=0):
    """Every value of a key `key` at any depth of obj (dicts and lists); a None entry marks a part too deep to read."""
    if depth > MAX_DEPTH:
        return [None]
    if isinstance(obj, dict):
        return [v for k, v in obj.items() if k == key] + [x for v in obj.values() for x in _key_values(v, key, depth + 1)]
    if isinstance(obj, list):
        return [x for v in obj for x in _key_values(v, key, depth + 1)]
    return []


def _v21(v):
    return isinstance(v, str) and v == V21_LIBRARY


def r3a_dry_problem(rec, dry=False):
    """N4 (defence in depth beside R2i-a's writer and L2a): None when the record's dry markers fit the
    export, else why. A production export (dry not True) refuses a 'dry_run' key at any depth of meta (meta.runner's
    among them) whose value is not False, and a run_id of the r3a-dry form anywhere in it (R3A_DRY_FORM: any case,
    '-', '_', ' ' or nothing between). The writer's dry build (dry True) needs meta.runner.dry_run True, every
    'dry_run' key in meta True, and a run_id that starts with r3a-dry-: neither export takes the other's records."""
    meta = rec.get('meta') if isinstance(rec.get('meta'), dict) else {}
    pv = rec.get(PROVENANCE) if isinstance(rec.get(PROVENANCE), dict) else {}
    rid = pv.get('run_id') if isinstance(pv.get('run_id'), str) else ''
    flags = _key_values(meta, 'dry_run')
    if dry is not True:
        if any(v is not False for v in flags):
            return 'r3a: a dry_run marker in meta (N4: a dry run\'s records never reach a production export)'
        if R3A_DRY_FORM.search(rid):
            return f'r3a: a dry run\'s run_id ({R3A_DRY_PREFIX}...; N4: never in a production export)'
        return None
    runner = meta.get('runner')
    if not (isinstance(runner, dict) and runner.get('dry_run') is True and all(v is True for v in flags)
            and rid.startswith(R3A_DRY_PREFIX)):
        return (f'r3a: the dry export takes only dry-run records (meta.runner.dry_run True and a run_id '
                f'{R3A_DRY_PREFIX}...; N4)')
    return None


def r3a_marker_problem(rec, dry=False):
    """Must (j) on one record: None when it carries R3a's meta markers, else which is missing. meta.run
    is 'r3a', and so is every 'run' key at any depth of meta (N3: R2's quarantine reads run at any depth); meta.library
    is exactly identity_v21, and so is every 'library' key at any depth of meta (N3; r3a refuses any other library);
    meta.runner.writer_mode is 'r3a'; then r3a_dry_problem(rec, dry) (N4). The tag, the model and the run log's mode
    are checked with the provenance (r3a_provenance_problem, exportable)."""
    meta = rec.get('meta') if isinstance(rec, dict) else None
    if not isinstance(meta, dict):
        return 'r3a: the record has no meta object (its R3a markers)'
    if meta.get('run') != R3A_RUN:
        return f"r3a: meta.run is not {R3A_RUN!r} (R-1, R-2)"
    if not all(v == R3A_RUN for v in _key_values(meta, 'run')):
        return f"r3a: a run marker in meta is not {R3A_RUN!r} (N3: R2's quarantine reads run at any depth)"
    if not _v21(meta.get('library')):
        return f'r3a: meta.library is not {V21_LIBRARY} (R-1; must (j); N3: exactly)'
    if not all(_v21(v) for v in _key_values(meta, 'library')):
        return f'r3a: a library marker in meta is not {V21_LIBRARY} (must (j): r3a refuses any other library)'
    runner = meta.get('runner')
    if not (isinstance(runner, dict) and runner.get('writer_mode') == R3A_WRITER):
        return f"r3a: meta.runner.writer_mode is not {R3A_WRITER!r} (runner/records.py's r3a writer)"
    return r3a_dry_problem(rec, dry)


def r3a_item_problem(view):
    """S1 (patch 1 review): None when every item below a turn's content and a call result's images is on
    r3a's allowlist, else why (the place, never the key: a key may carry anything). A turn's content is a string, None
    or a list of objects whose keys are in R3A_CONTENT_ITEM_KEYS; a result's images, when present, a list of objects
    whose keys are in R3A_IMAGE_KEYS. view: the training view (it keeps a turn's content and a call's result whole)."""
    for i, t in enumerate(view.get('turns') if isinstance(view.get('turns'), list) else []):
        c = t.get('content') if isinstance(t, dict) else None
        if isinstance(c, list):
            for it in c:
                if not (isinstance(it, dict) and all(k in R3A_CONTENT_ITEM_KEYS for k in it)):
                    return (f'turn {i}: a content item that is not an object of {", ".join(R3A_CONTENT_ITEM_KEYS)} '
                            f'only (S1)')
        elif c is not None and not isinstance(c, str):
            return f'turn {i}: the content is not a string or a list of items (S1)'
        for call in t.get('calls') if isinstance(t, dict) and isinstance(t.get('calls'), list) else []:
            r = call.get('result') if isinstance(call, dict) else None
            ims = r.get('images') if isinstance(r, dict) else None
            if ims is None:
                continue
            if not isinstance(ims, list):
                return f'turn {i}: a call result\'s images is not a list (S1)'
            for im in ims:
                if not (isinstance(im, dict) and all(k in R3A_IMAGE_KEYS for k in im)):
                    return f'turn {i}: a result image that is not an object of {", ".join(R3A_IMAGE_KEYS)} only (S1)'
    return None


def r3a_task_problem(task):
    """r3a: the task's form is 'code' and its kind 'full' or 'small' (after G22's task_problem)."""
    if task.get('form') != R3A_FORM:
        return f'r3a: task.form is not {R3A_FORM!r} (R3a trains the code form only)'
    if task.get('kind') not in R3A_TASK_KINDS:
        return f'r3a: task.kind is not one of {R3A_TASK_KINDS}'
    return None


def r3a_evidence_problem(rec):
    """r3a's undo evidence kinds (cut C; the design note): None when every entry is 'instructed',
    else why not. 'measured' (an entry without a kind is measured, as check_undos reads it) is cut C's; C4's 'state'
    and 'rule' go to full R3 (R2b-2). A doc.restore needs measured evidence, so no restore passes in r3a."""
    evs = rec.get('undo_evidence')
    evs = [] if evs is None else evs
    if not (isinstance(evs, list) and all(isinstance(e, dict) for e in evs)):
        return 'undo_evidence is not a list of objects (S59; fail closed)'
    for e in evs:
        kind = e.get('kind', 'measured')
        if kind in FULL_R3_EVIDENCE_KINDS:
            return (f'undo evidence of kind {kind!r}: C4\'s state and rule kinds go to full R3 (R2b-2) and are '
                    f'refused in r3a')
        if kind not in R3A_EVIDENCE_KINDS:
            return (f'undo evidence of kind {str(kind)[:20]!r}: r3a accepts only {", ".join(R3A_EVIDENCE_KINDS)} '
                    f'(R-5, cut C)')
    return None


def check_hdris_r3a(rec, entries=None):
    """r3a's HDRI rule (G26): (ok, why). check_hdris's reading (hdri_ids: the server's call log,
    turn -1 included, and the task's hdri_id values; fail closed on a missing log, an entry or an id that cannot be
    read, or a rule module that will not load), then hdri_rule.drawable() for every id instead of offered(): an id in
    the H3 held-out reserve or outside TS12's pool is refused, and drawable() includes offered() (the people rule).
    A rule module without drawable() refuses. The reason names the place, never the id, and is fixed text (N1: what
    drawable() says may carry an id)."""
    ids, bad, how = hdri_ids(rec)
    if how != LOG_OK:
        return False, how
    if bad:
        return False, f'{bad[0]}: an HDRI id that cannot be read ({how}; fail closed)'
    if not ids:
        return True, ''
    draw = getattr(hdri_rule(), 'drawable', None)
    if not callable(draw):
        return False, 'serverlib/hdri_rule.py could not be loaded or has no drawable() (G26; fail closed)'
    for where, h in ids:
        try:
            ok, why = draw(h, entries=entries)
        except Exception as e:              # noqa: BLE001 - fail closed
            ok, why = False, f'drawable() raised {type(e).__name__}'
        if ok is not True:
            return False, f'{where}: an HDRI that is not drawable (G26, S63)'
    return True, ''


class R26R3a(R26):
    """R26 for r3a mode: R26's sources (the templates, the cheat sheets, skills.md, api.json's docs
    and the library's docstrings) plus the word 8-grams of the R3a system text (R2g-a's system_r3a_code.txt) and the
    docstrings of the r3a library overlay (R2g-a's proto/chargen_r3a/). Both must exist, and the overlay must hold
    docstrings (FileNotFoundError / ValueError: fail closed). S2 (patch 1 review): the system text is
    read once, and its sha256 must be one of SYSTEM_PINS_R3A's values (pins: a loaded pins module; None loads
    r3a_pins(), and pins that do not load refuse; ValueError). r3a_sources names what was read: {system_text,
    system_sha256, library, docstrings_sha256}; export_file's r3a report carries it, and r3a_record_problem checks
    r3a_system_sha256 against the export's own pins."""

    def __init__(self, system_text=None, library=None, pins=None):
        system_text = system_text or R3A_SYSTEM_TEXT
        library = library or R3A_LIBRARY
        if not os.path.isfile(system_text):
            raise FileNotFoundError('r3a: the R3a system text is missing (R26 checks against it)')
        if not os.path.isdir(library):
            raise FileNotFoundError('r3a: the r3a library overlay (proto/chargen_r3a) is missing')
        if pins is None:
            pins, why = r3a_pins()
            if why:
                raise ValueError(f'r3a: R26R3a checks its system text against the R3a pins, which refuse ({why})')
        with open(system_text, 'rb') as f:
            data = f.read()
        sys_sha = hashlib.sha256(data).hexdigest()
        pinned = getattr(pins, 'SYSTEM_PINS_R3A', None)
        if not (isinstance(pinned, dict) and sys_sha in pinned.values()):
            raise ValueError('r3a: the R3a system text is not one of SYSTEM_PINS_R3A\'s texts (S2; fail closed)')
        docs = docstring_texts(library)
        if not docs:
            raise ValueError('r3a: the r3a library overlay holds no docstrings')
        super().__init__()
        extra = prose_ngrams([], texts=[(os.path.basename(system_text), data.decode('utf-8'))]
                             + [('r3a library docstrings', t) for t in docs])
        self.r3a_added = 0
        for g, src in extra.items():
            if g not in self.prose:
                self.prose[g] = src
                self.r3a_added += 1
        self.r3a_system_sha256 = sys_sha
        self.r3a_sources = {'system_text': os.path.realpath(system_text), 'system_sha256': sys_sha,
                            'library': os.path.realpath(library),
                            'docstrings_sha256': hashlib.sha256(json.dumps(sorted(docs)).encode('utf-8')).hexdigest()}


class R3aAdults:
    """check_adults_r3a's input. people: the sha-pinned AdultTable of the R3a people screen (the
    target's PASS rows, or for a small task the person's: G14 as in R2). submitted: a callable (line_sha256, record) ->
    None when the record's submitted character passed its keep-time read, else why not (R2i-a binds
    runner/r3a_gate.py's kind 'submitted' to the record's admit: 'submitted:<run>:<n>', its final front's sha256, the
    table and report pins of the pass that admitted it). The exporter stays stdlib-only; the gate stays the decider."""

    def __init__(self, people, submitted):
        self.people, self.submitted = people, submitted


def check_adults_r3a(rec, adults, line_sha256):
    """G14 in r3a mode: (ok, why). The target's rows in adults.people (check_adults), then adults.submitted on the
    record's line sha256 and a copy of the record, which must return None. Fail closed: no R3aAdults, a table that did
    not load, no callable, a line sha that is not 64 hex digits, a check that raises or returns anything but None."""
    if not isinstance(adults, R3aAdults):
        return False, 'r3a: no R3aAdults (the people table and the keep-time check; G14; fail closed)'
    ok, why = check_adults(rec, adults.people)
    if not ok:
        return False, why
    if not callable(adults.submitted):
        return False, 'r3a: no keep-time check of the submitted character (G14 keep time; fail closed)'
    if not (isinstance(line_sha256, str) and SHA256.fullmatch(line_sha256)):
        return False, 'r3a: the record\'s line sha256 is missing (fail closed)'
    try:
        why = adults.submitted(line_sha256, json.loads(json.dumps(rec)))
    except Exception as e:                  # noqa: BLE001 - fail closed
        return False, f'r3a: the keep-time check raised {type(e).__name__} (G14 keep time; fail closed)'
    if why is not None:
        return False, f'r3a: the submitted character has no keep-time PASS ({str(why)[:160]}; G14 keep time)'
    return True, ''


R3A_CHECKS = ('stamp', 'provenance', 'markers', 'fields', 'undo', 'hdri', 'deny', 'r26')


def r3a_record_problem(rec, r26, r3a, hdri_entries=None, dry=False):
    """Every per-record r3a check but the adult screen's (check_adults_r3a: the keep-time read comes last) and the
    file's (the run log and out_root, in exportable): (view, dropped, None) when the record passes, else (None, None,
    {'check', 'why', 'matches'}) with check one of R3A_CHECKS. In order: the stamp; r3a_provenance_problem; the
    markers (must (j); the dry markers by dry, N4); check_fields with SYSTEM_PINS_R3A, r3a_task_problem and
    r3a_item_problem on the training view (S1); r3a_evidence_problem and check_undos; check_hdris_r3a; the training
    view's deny-scan with R3A_DENY and the image items (S1); R26 with R26R3a (another R26 refuses), built from a
    system text these pins pin (S2). r3a: the loaded pins (r3a_pins()). export_file's r3a mode, P24's r3a writer and
    R2i-a's keep_problems all call it."""
    def no(check, why, matches=()):
        return None, None, {'check': check, 'why': why, 'matches': list(matches)}
    if r3a is None:
        return no('provenance', 'r3a: no R3a pins (r3a_pins(); fail closed)')
    if not isinstance(rec, dict):
        return no('fields', 'the record is not an object')
    if has_stamp(rec):
        return no('stamp', f'the record carries the {STAMP_KEY} stamp')
    why = r3a_provenance_problem(rec.get(PROVENANCE), r3a)
    if why is None and CLAUDE.search(rec[PROVENANCE]['model']):
        why = 'the record was written by a Claude model: never a training target'
    if why:
        return no('provenance', why)
    why = r3a_marker_problem(rec, dry)
    if why:
        return no('markers', why)
    ok, why = check_fields(rec, dict(r3a.SYSTEM_PINS_R3A))
    why = why if not ok else r3a_task_problem(rec['task'])
    view, dropped = training_view(rec)
    why = why or r3a_item_problem(view)
    if why:
        return no('fields', why)
    why = r3a_evidence_problem(rec)
    if why is None:
        ok, why = check_undos(rec)
        why = None if ok else why
    if why:
        return no('undo', why)
    ok, why = check_hdris_r3a(rec, hdri_entries)
    if not ok:
        return no('hdri', why)
    hits = deny_scan_r3a(view)
    if hits:
        return no('deny', f'{hits[0][0]}: {str(hits[0][1])[:40]}', [f'{w}: {str(tok)[:40]}' for w, tok in hits])
    if not isinstance(r26, R26R3a):
        return no('r26', 'r3a: R26 without the R3a sources (R26R3a; fail closed)')
    if getattr(r26, 'r3a_system_sha256', None) not in r3a.SYSTEM_PINS_R3A.values():
        return no('r26', 'r3a: R26R3a was built from a system text these pins do not pin (S2; fail closed)')
    ok, hits = export_example(view, r26)
    if not ok:
        return no('r26', f'{hits[0][0]}: {str(hits[0][1])[:60]}', hits)
    return view, dropped, None


# a character other than '\n' that a text reader takes as a line break (universal newlines, str.splitlines)
OTHER_BREAKS = re.compile('[\r\x0b\x0c\x1c\x1d\x1e\x85\u2028\u2029]')


def jsonl_lines(path):
    """[(line bytes, record)] of a JSONL file whose every line ends with a newline and holds one JSON object; None
    for anything else (a blank line, a last line without its newline, a value that is not an object, bytes that are
    not UTF-8 JSON, or a character another line reader would split on: OTHER_BREAKS, so every reader sees these lines).
    The line bytes exclude the newline: their sha256 is the keep-time journal's record_sha256. The file is read once
    (N5: export_file_r3a passes these records on to exportable)."""
    try:
        with open(path, 'rb') as f:
            data = f.read()
    except OSError:
        return None
    if not data or not data.endswith(b'\n'):
        return None
    out = []
    for b in data[:-1].split(b'\n'):
        if not b.strip():
            return None
        try:
            text = b.decode('utf-8')
            r = json.loads(text)
        except (UnicodeDecodeError, ValueError, RecursionError):
            return None
        if OTHER_BREAKS.search(text) or not isinstance(r, dict):
            return None
        out.append((b, r))
    return out


R3A_COUNTER = {'fields': 'field_dropped', 'undo': 'undo_dropped', 'hdri': 'hdri_dropped', 'deny': 'deny_dropped',
               'r26': 'r26_dropped'}


def export_file_r3a(path, r26, run_log=None, adults=None, system_pins=None, dry=False):
    """export_file(..., mode='r3a'): (examples, report). File level, each refusing the whole file: the R3a
    pins (r3a_pins()); system_pins None or equal to SYSTEM_PINS_R3A; a .jsonl file that jsonl_lines reads (its one
    read, N5); exportable in mode 'r3a' on those records (the run log's row with mode 'r3a', out_root, the stamp,
    the provenance); then every record through r3a_record_problem, and a stamp, provenance or marker problem in any
    record refuses the file (must (j); a dry marker in a production export, or a record without both in the dry
    export, N4) before any record's keep-time check runs. Per record after that: a record whose fields, undo, HDRI,
    deny or R26 check failed is dropped and counted (the R2 report's counters); then check_adults_r3a with the sha256
    of its line. The report adds 'mode', 'dry', 'pins_file' and 'pins_sha256' (N2: the pins file's realpath and the
    sha256 of the bytes run; refusals after the pins load carry them too), 'r3a_sources' (S2: R26R3a's) and
    'line_sha256' (the exported records', in order). The examples are the training views (TRAIN_FIELDS). dry: the
    writer's dry build only (R2i-a: dry-run records, never training data)."""
    r3a, why = r3a_pins()
    if why:
        return [], {'refused': why, 'mode': 'r3a'}
    dry = dry is True
    head = {'mode': 'r3a', 'dry': dry, 'pins_file': r3a._export_path, 'pins_sha256': r3a._export_sha256}

    def refuse(why):
        return [], dict(head, refused=why)
    if system_pins is not None and system_pins != r3a.SYSTEM_PINS_R3A:
        return refuse('r3a: the system pins are PREREG_R3a\'s (r3a_pins.SYSTEM_PINS_R3A), never the caller\'s')
    if not str(path).endswith('.jsonl'):
        return refuse('r3a: only a .jsonl file of records (one per line) is exported')
    lines = jsonl_lines(path)
    if lines is None:
        return refuse('r3a: not a JSONL file of one record object per line (fail closed)')
    ok, why = exportable(path, run_log, mode='r3a', r3a=r3a, recs=[r for _, r in lines])
    if not ok:
        return refuse(why)
    checked = []
    for i, (b, rec) in enumerate(lines, 1):
        view, dropped, prob = r3a_record_problem(rec, r26, r3a, dry=dry)
        if prob is not None and prob['check'] not in R3A_COUNTER:     # stamp, provenance, markers: the whole file
            return refuse(f'record {i}: {prob["why"]}')
        checked.append((b, rec, view, dropped, prob))
    src = getattr(r26, 'r3a_sources', None)
    out, report = [], dict(head, records=0, dropped_fields=set(), r26_dropped=0, undo_dropped=0, hdri_dropped=0,
                           field_dropped=0, adult_dropped=0, deny_dropped=0, matches=[], line_sha256=[],
                           r3a_sources=dict(src) if isinstance(src, dict) else None)
    for b, rec, view, dropped, prob in checked:
        report['records'] += 1
        if prob is not None:
            report[R3A_COUNTER.get(prob['check'], 'field_dropped')] += 1
            report['matches'] += [(prob['check'], m) for m in (prob['matches'] or [prob['why']])]
            continue
        line_sha = hashlib.sha256(b).hexdigest()
        ok_a, why_a = check_adults_r3a(rec, adults, line_sha)
        if not ok_a:
            report['adult_dropped'] += 1
            report['matches'].append(('adult', why_a))
            continue
        report['dropped_fields'].update(dropped)
        out.append(view)
        report['line_sha256'].append(line_sha)
    report['dropped_fields'] = sorted(report['dropped_fields'])
    return out, report


def export_file(path, r26, run_log=None, adults=None, system_pins=None, mode='r2', dry=False):
    """One runner output file through the whole chain: the allowlist (exportable, with the runner's run log), the
    undo and HDRI checks on the raw record, each record cut to TRAIN_FIELDS, then R26. Returns (examples, report).
    R2 plan v2 (TS2): exportable also checks G22's provenance allowlist, G23's tag and G29's world; each record must
    pass check_fields (G22's task allowlist, and its system text pinned by system_pins {file: sha256}, the
    C18-frozen inputs' system texts; None refuses every record) before the undo and HDRI checks, check_adults after
    them (G14; adults is the sha-pinned AdultTable, and None refuses every record), and deny_scan on its training
    view (G22) before R26. This is the only function that returns training examples: exportable alone is the
    file-level allowlist, and every example returned here has passed check_fields with the caller's pins.
    R2b-2a: mode 'r3a' is export_file_r3a (dry: the writer's dry build, N4); mode 'r2' is the default and
    unchanged, and takes no dry flag; any other mode is refused."""
    if mode != 'r2':
        if mode == 'r3a':
            return export_file_r3a(path, r26, run_log, adults, system_pins, dry)
        return [], {'refused': f'mode {str(mode)[:20]!r} is not one of {MODES} (fail closed)'}
    if dry is not False:
        return [], {'refused': 'R2 mode takes no dry flag (dry is r3a\'s: the writer\'s dry build; fail closed)'}
    ok, why = exportable(path, run_log)
    if not ok:
        return [], {'refused': why}
    try:                                    # R-2 (ruled 16 Nov Q3/Q7): R3a records never enter R2 data. Any one
        import importlib.util               # marker in any record (r3a_pins.quarantine_problem) refuses the whole
        spec = importlib.util.spec_from_file_location(   # file; a quarantine that cannot load or run refuses it too
            'chargen_r3a_pins', os.path.join(os.path.dirname(os.path.dirname(PRIM)), 'runner', 'r3a_pins.py'))
        pins = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(pins)
        why = pins.file_problem(path, run_log)
    except Exception as e:                  # noqa: BLE001 - fail closed
        why = f'R-2: runner/r3a_pins.py could not be loaded or run ({type(e).__name__}; fail closed)'
    if why:
        return [], {'refused': why}
    out, report = [], {'records': 0, 'dropped_fields': set(), 'r26_dropped': 0, 'undo_dropped': 0, 'hdri_dropped': 0,
                       'field_dropped': 0, 'adult_dropped': 0, 'deny_dropped': 0, 'matches': []}
    for rec in records(path):
        report['records'] += 1
        ok_f, why_f = check_fields(rec, system_pins)   # G22: the task allowlist and the pinned system text
        if not ok_f:
            report['field_dropped'] += 1
            report['matches'].append(('fields', why_f))
            continue
        ok_u, why_u = check_undos(rec)                 # on the raw record: the evidence is not a training field
        if not ok_u:
            report['undo_dropped'] += 1
            report['matches'].append(('undo', why_u))
            continue
        ok_h, why_h = check_hdris(rec)                 # ruling 3: an HDRI find() would not offer never trains
        if not ok_h:
            report['hdri_dropped'] += 1
            report['matches'].append(('hdri', why_h))
            continue
        ok_a, why_a = check_adults(rec, adults)        # G14: adults only, by the sha-pinned screen table
        if not ok_a:
            report['adult_dropped'] += 1
            report['matches'].append(('adult', why_a))
            continue
        view, dropped = training_view(rec)
        report['dropped_fields'].update(dropped)
        hits_d = deny_scan(view)                       # G22: the scoped deny-scan of what trains
        if hits_d:
            report['deny_dropped'] += 1
            report['matches'] += [('deny', f'{w}: {tok[:40]}') for w, tok in hits_d]
            continue
        ok, hits = export_example(view, r26)
        if ok:
            out.append(view)
        else:
            report['r26_dropped'] += 1
            report['matches'] += hits
    report['dropped_fields'] = sorted(report['dropped_fields'])
    return out, report


if __name__ == '__main__':
    import tempfile
    files = ['example_trajectory.json', 'example_variants.json', 'token_counts.json', 'example_trajectory.md']
    for f in files:
        p = os.path.join(PRIM, f)
        if os.path.exists(p):
            print(f'{f:28s} stamped={stamped(p)} exportable={exportable(p)}')
        else:
            print(f'{f:28s} missing')
    r = R26()
    traj = json.load(open(os.path.join(PRIM, 'example_trajectory.json')))
    caught = sum(1 for t in traj['turns'] if t.get('thought') and r.check(t['thought']))
    total = sum(1 for t in traj['turns'] if t.get('thought'))
    print(f'R26 on the stamped worked episode: {caught} of {total} thought turns matched '
          f'({len(r.frags)} template fragments, {len(r.short)} short templates, {len(r.prose)} prose 8-grams)')
    bad = 0

    def want(label, got, expect):
        global bad
        bad += got != expect
        print(('OK  ' if got == expect else 'BAD '), label, got)

    # the run log (rules review 3 item 10): written in a scratch directory, never in design/
    tmp = tempfile.mkdtemp(prefix='exporter-selftest-')
    out_root = os.path.join(tmp, 'runs', 'r1')
    os.makedirs(out_root)
    pv = {'model': 'LFM3-VL-2B', 'run_id': 'r1', 'seed': 7, 'world': WORLD_REAL, 'licence_tag': LICENCE_TAG}
    log = {'r1': {'model': 'LFM3-VL-2B', 'seed': 7, 'world': WORLD_REAL, 'out_root': os.path.realpath(out_root)}}
    rec = {'provenance': pv, 'task': 't', 'turns': [{'role': 'assistant', 'content': 'r = cg.render(views=["front"])'}]}
    inside, outside = os.path.join(out_root, 'ep.json'), os.path.join(tmp, 'ep.json')
    for f in (inside, outside):
        json.dump(rec, open(f, 'w'))
    json.dump(dict(rec, provenance=dict(pv, run_id='forged')), open(os.path.join(out_root, 'forged.json'), 'w'))
    json.dump(dict(rec, provenance=dict(pv, seed=8)), open(os.path.join(out_root, 'seed.json'), 'w'))
    want('in the log, under out_root -> exportable', exportable(inside, log)[0], True)
    want('no run log -> refused', exportable(inside, {})[0], False)
    want('outside out_root -> refused', exportable(outside, log)[0], False)
    want('run_id not in the log -> refused', exportable(os.path.join(out_root, 'forged.json'), log)[0], False)
    want('seed differs from the log -> refused', exportable(os.path.join(out_root, 'seed.json'), log)[0], False)
    # R2 plan v2 (TS2): G23's tag, G29's world (from the run log too) and G22's provenance allowlist
    for label, p in (('no licence tag', {k: v for k, v in pv.items() if k != 'licence_tag'}),
                     ('another licence tag', dict(pv, licence_tag='DiffLocks')),
                     ('world sim2', dict(pv, world='sim2')),
                     ('no world', {k: v for k, v in pv.items() if k != 'world'}),
                     ('provenance.target_seed', dict(pv, target_seed=4242))):
        json.dump(dict(rec, provenance=p), open(os.path.join(out_root, 'r2.json'), 'w'))
        want(f'R2: {label} -> refused', exportable(os.path.join(out_root, 'r2.json'), log)[0], False)
    want('R2: the run log names another world -> refused',
         exportable(inside, {'r1': dict(log['r1'], world='sim2')})[0], False)
    want('R2: the run log names no world -> refused',
         exportable(inside, {'r1': {k: v for k, v in log['r1'].items() if k != 'world'}})[0], False)
    # R26's reach (rules review 3 item 10): thought, content and the string literals of cells
    sentence = 'Images and measure results remember the state they were made on'
    a = lambda **k: {'turns': [dict({'role': 'assistant'}, **k)]}      # noqa: E731
    want('R26 thought', export_example(a(thought=sentence + '.'), r)[0], False)
    want('R26 prose content', export_example(a(content=sentence + ', so I render again.'), r)[0], False)
    want('R26 print string in a cell', export_example(a(content=f'print("{sentence}")'), r)[0], False)
    want('R26 string in a call\'s code', export_example(
        a(calls=[{'name': 'python', 'args': {'code': f'x = "{sentence}"'}}]), r)[0], False)
    want('R26 plain code passes', export_example(a(content='r = cg.render(views=["front"], tier="P1")\nprint(r)'),
                                                 r)[0], True)
    # check_undos (training review 3 2.1; rules review 3 item 10; v3.2: the server's call log only, R3-2 / R3-10)
    import base64
    cut = {'role': 'assistant', 'content': 'cg.hair.cut_below(below_chin_mm=(h["below_chin_mm"] - 1))'}
    ev = {'turn': 1, 'measure': 'measure.hair', 'key': 'below_chin_mm', 'target': 60.0, 'before': 80.0,
          'after': 20.0, 'repeat_sd': 3.0}
    ul = [{'turn': 0, 'name': 'hair.cut_below'}, {'turn': 1, 'name': 'doc.undo'}]       # the server logged the undo
    u = lambda code, evs, **k: dict({'provenance': pv, 'turns': [cut, {'role': 'assistant', 'content': code}],
                                     'undo_evidence': evs}, **k)            # noqa: E731
    built = 'getattr(cg.doc, "un" + "do")(cells=1)'                         # a name built at run time
    enc_undo = f'exec(base64.b64decode("{base64.b64encode(b"cg.doc.undo(cells=1)").decode()}").decode())'
    want('undo, worse by 20 > 9 -> kept', check_undos(u('cg.doc.undo(cells=1)', [ev], server_calls=ul))[0], True)
    want('undo, worse by 2 < 9 (noise) -> dropped', check_undos(u('cg.doc.undo(cells=1)', [dict(ev, after=38.0)],
                                                                  server_calls=ul))[0], False)
    want('undo, better -> dropped', check_undos(u('cg.doc.undo(cells=1)', [dict(ev, after=66.0)],
                                                  server_calls=ul))[0], False)
    want('undo, no repeat sd -> dropped', check_undos(u('cg.doc.undo(cells=1)', [{k: v for k, v in ev.items()
                                                                                  if k != 'repeat_sd'}],
                                                        server_calls=ul))[0], False)
    want('undo, no evidence -> dropped', check_undos(u('cg.doc.undo(cells=1)', [], server_calls=ul))[0], False)
    want('server log names an aliased undo, no evidence -> dropped',
         check_undos(u('u = cg.doc.undo\nu(cells=1)', [], server_calls=ul))[0], False)
    want('server log names the undo, the cell text does not, no evidence -> dropped',
         check_undos(u('f(1)', [], server_calls=[{'turn': 1, 'name': 'doc.undo'}]))[0], False)
    want('server log, no undo -> kept', check_undos(u('print(1)', [], server_calls=[{'turn': 0, 'name':
                                                                                   'hair.cut_below'}]))[0], True)
    want('v3.2: no server log, plain undo with evidence -> dropped', check_undos(u('cg.doc.undo(cells=1)', [ev]))[0],
         False)
    want('v3.2: no server log, no undo at all -> dropped', check_undos(u('print(1)', []))[0], False)
    want('v3.2: getattr with a name built at run time, no log -> dropped', check_undos(u(built, []))[0], False)
    want('v3.2: getattr with a built name, the log names it, evidence -> kept',
         check_undos(u(built, [ev], server_calls=ul))[0], True)
    want('v3.2: getattr with a built name, the log names it, no evidence -> dropped',
         check_undos(u(built, [], server_calls=ul))[0], False)
    want('v3.2: exec of a base64 string, no log -> dropped', check_undos(u(enc_undo, []))[0], False)
    want('v3.2: exec of a base64 string, the log names the undo, no evidence -> dropped',
         check_undos(u(enc_undo, [], server_calls=ul))[0], False)
    # check_hdris (the coordinator's ruling 3; SPEC S63, S71) on a synthetic catalogue, then on mh_env's if readable;
    # v3.2: ids come from the server's call log only, and a record without one is refused
    cat = {'open_field': {'pool': True, 'class': 'park_nature', 'info_flags': []},
           'tagged_hall': {'pool': True, 'class': 'office', 'info_flags': ['people_tagged']},
           'main_street': {'pool': True, 'class': 'street', 'info_flags': []},
           'night_shop': {'pool': True, 'class': 'night', 'place_class': 'cafe_shop', 'info_flags': []},
           'not_pooled': {'pool': False, 'class': 'park_nature', 'info_flags': []}}
    sh = lambda code, **k: dict({'provenance': pv, 'turns': [{'role': 'assistant', 'content': code}]}, **k)  # noqa
    log1 = lambda h: [{'turn': 0, 'name': HDRI_PRIM, 'args': {'hdri_id': h}}]                            # noqa: E731
    built_h = 'getattr(cg.env, "set_" + "hdri")("main_street")'                 # a name built at run time
    hexed = 'cg.env.set_hdri(hdri_id=chr(109) + "ain_street")'.encode().hex()   # the id is built at run time too
    enc_h = f'exec(bytes.fromhex("{hexed}").decode())'
    want('hdri: empty server log -> kept', check_hdris(sh('print(1)', server_calls=[]), cat)[0], True)
    want('hdri: server log, offered -> kept', check_hdris(sh('f()', server_calls=log1('open_field')), cat)[0], True)
    want('hdri: server log, people tag -> dropped', check_hdris(sh('f()', server_calls=log1('tagged_hall')), cat)[0],
         False)
    want('hdri: server log, interim class -> dropped', check_hdris(sh('f()', server_calls=log1('main_street')),
                                                                   cat)[0], False)
    want('hdri: server log, night/cafe_shop -> dropped', check_hdris(sh('f()', server_calls=log1('night_shop')),
                                                                     cat)[0], False)
    want('hdri: server log, id outside the pool -> dropped', check_hdris(sh('f()', server_calls=log1('not_pooled')),
                                                                         cat)[0], False)
    want('hdri: server log, no id -> dropped', check_hdris(sh('f()', server_calls=[{'turn': 0, 'name': HDRI_PRIM}]),
                                                           cat)[0], False)
    want('hdri: task names an interim id -> dropped',
         check_hdris(sh('print(1)', server_calls=[], task={'ref': {'env': {'hdri_id': 'main_street'}}}), cat)[0],
         False)
    want('hdri: empty catalogue -> dropped (fail closed)',
         check_hdris(sh('f()', server_calls=log1('open_field')), {})[0], False)
    want('v3.2 hdri: no server log, no set_hdri -> dropped', check_hdris(sh('print(1)'), cat)[0], False)
    want('v3.2 hdri: no server log, literal offered id -> dropped (the cell text is not read)',
         check_hdris(sh('cg.env.set_hdri("open_field")'), cat)[0], False)
    want('v3.2 hdri: getattr with a name built at run time, no log -> dropped', check_hdris(sh(built_h), cat)[0],
         False)
    want('v3.2 hdri: getattr with a built name, the log has main_street -> dropped',
         check_hdris(sh(built_h, server_calls=log1('main_street')), cat)[0], False)
    want('v3.2 hdri: getattr with a built name, the log has open_field -> kept',
         check_hdris(sh('getattr(cg.env, "set_" + "hdri")("open_field")', server_calls=log1('open_field')), cat)[0],
         True)
    want('v3.2 hdri: exec of a hex string, no log -> dropped', check_hdris(sh(enc_h), cat)[0], False)
    want('v3.2 hdri: exec of a hex string, the log has main_street -> dropped',
         check_hdris(sh(enc_h, server_calls=log1('main_street')), cat)[0], False)
    # rules review 3 verify pass (proto follow-up) §5: a log entry that is not an object with a str name and an int
    # turn refuses the record in both checks (fail closed); before, it was skipped and the record passed
    for what, e in (('an entry that is not an object', 'doc.undo'), ('an undo whose turn is a string',
                                                                     {'turn': '1', 'name': 'doc.undo'}),
                    ('an undo with no turn', {'name': 'doc.undo'}), ('an undo whose turn is null',
                                                                    {'turn': None, 'name': 'doc.undo'}),
                    ('a turn that is true', {'turn': True, 'name': 'doc.undo'}),
                    ('an entry with no name', {'turn': 0, 'args': {}}),
                    ('a set_hdri entry that is not an object', 'env.set_hdri')):
        want(f'log shape: a good undo log plus {what} -> dropped',
             check_undos(u('cg.doc.undo(cells=1)', [ev], server_calls=ul + [e]))[0], False)
        want(f'log shape: an empty HDRI log plus {what} -> dropped', check_hdris(sh('print(1)', server_calls=[e]),
                                                                                cat)[0], False)
    # R2 plan v2 G4a (TS2; SPEC S59 v3.4, BUILD_PLAN M4 v2.2): the instructed undo and its forged forms
    T = {'form': 'code', 'kind': 'small', 'family': 'recovery', 'recovery': 'undo_replace',
         'system': {'file': 'system_code.txt', 'sha256': '0' * 64}}
    ur = [{'role': 'user', 'content': 'Edit the character in this session.'},
          {'role': 'assistant_context', 'content': '', 'calls': [{'name': 'python', 'args': {
              'code': 'cg.face.adjust_chin_height(delta_mm=1.5)'}}]},
          {'role': 'user', 'content': 'The last edit went the wrong way. Undo it and change chin height by -1.2 mm '
                                      'instead.'},
          {'role': 'assistant', 'content': '', 'calls': [{'name': 'python', 'args': {
              'code': 'cg.doc.undo(cells=1)\ncg.face.adjust_chin_height(delta_mm=-1.2)'}}]}]
    ul3 = [{'turn': 1, 'name': 'face.adjust_chin_height'}, {'turn': 3, 'name': 'doc.undo'},
           {'turn': 3, 'name': 'face.adjust_chin_height'}]
    ie = {'kind': 'instructed', 'turn': 3, 'instruction_turn': 2}
    ui = lambda evs, **k: dict({'provenance': pv, 'task': T, 'turns': ur, 'server_calls': ul3,  # noqa: E731
                                'undo_evidence': evs}, **k)
    want('instructed: recovery/undo_replace, first assistant turn, one undo -> kept', check_undos(ui([ie]))[0], True)
    want('instructed: no evidence -> dropped', check_undos(ui([]))[0], False)
    want('instructed: a kind outside the list (full_episode) -> dropped',
         check_undos(ui([ie], task=dict(T, family='full_episode', recovery=None)))[0], False)
    want('instructed: a keep twin\'s kind name -> dropped',
         check_undos(ui([ie], task=dict(T, recovery='undo_replace_keep')))[0], False)
    want('instructed: the undo in a later turn -> dropped',
         check_undos(ui([dict(ie, turn=4)], turns=ur + [dict(ur[3])],
                        server_calls=ul3[:1] + [{'turn': 3, 'name': 'face.adjust_chin_height'},
                                                {'turn': 4, 'name': 'doc.undo'}]))[0], False)
    want('instructed: two undos in the turn -> dropped',
         check_undos(ui([ie], server_calls=ul3 + [{'turn': 3, 'name': 'doc.undo'}]))[0], False)
    want('instructed: the instruction turn is not a user turn -> dropped',
         check_undos(ui([dict(ie, instruction_turn=1)]))[0], False)
    want('instructed: an entry on a turn with no undo (keep) -> dropped',
         check_undos(ui([ie], server_calls=ul3[:1] + ul3[2:]))[0], False)
    want('instructed: a tool turn between the instruction and the undo -> dropped',
         check_undos(ui([dict(ie, turn=4)], turns=ur[:3] + [{'role': 'tool', 'content': 'x'}] + ur[3:],
                        server_calls=[dict(c, turn=4) if c['turn'] == 3 else c for c in ul3]))[0], False)
    want('evidence of kind state (not yet accepted) -> dropped',
         check_undos(ui([dict(ev, turn=3, kind='state')]))[0], False)
    want('instructed: the undo turn also holds a doc.restore -> dropped',
         check_undos(ui([ie], server_calls=ul3 + [{'turn': 3, 'name': RESTORE_PRIM}]))[0], False)
    # C4 (TS2 round 1): a doc.restore counts as an undo, so its turn needs measured evidence
    rs = [{'turn': 0, 'name': 'hair.cut_below'}, {'turn': 1, 'name': RESTORE_PRIM}]
    want('restore, no evidence -> dropped', check_undos(u('cg.doc.restore(name="pre_cut")', [], server_calls=rs))[0],
         False)
    want('restore, worse by 20 > 9 -> kept', check_undos(u('cg.doc.restore(name="pre_cut")', [ev],
                                                           server_calls=rs))[0], True)
    want('restore, worse by 2 < 9 (noise) -> dropped',
         check_undos(u('cg.doc.restore(name="pre_cut")', [dict(ev, after=38.0)], server_calls=rs))[0], False)
    want('restore, an instructed entry -> dropped',
         check_undos(ui([ie], server_calls=ul3[:1] + [{'turn': 3, 'name': RESTORE_PRIM}]))[0], False)
    # G22 (TS2): the task allowlist, the system pins (round 1) and the scoped deny-scan
    pins = {'system_code.txt': '0' * 64}
    want('fields: the task above passes', check_fields(ui([]), pins)[0], True)
    want('fields: no system pins -> refused', check_fields(ui([]))[0], False)
    want('fields: a pin table that is not {file: sha256} -> refused',
         check_fields(ui([]), dict(pins, extra='not-a-sha'))[0], False)
    want('fields: task.system names a sha that is not pinned -> refused',
         check_fields(ui([], task=dict(T, system=dict(T['system'], sha256='1' * 64))), pins)[0], False)
    want('fields: task.system names a file that is not pinned -> refused',
         check_fields(ui([], task=dict(T, system=dict(T['system'], file='system_xml.txt'))), pins)[0], False)
    for k, v in (('fit_gain', 0.3), ('keep_twin', True), ('face_id', 'x'), ('oracle_gain_mm', 0.4), ('check', [1])):
        want(f'fields: task.{k} -> refused', check_fields(ui([], task=dict(T, **{k: v})), pins)[0], False)
    want('fields: task.system.text -> refused',
         check_fields(ui([], task=dict(T, system=dict(T['system'], text='x'))), pins)[0], False)
    want('fields: free text in task.family -> refused',
         check_fields(ui([], task=dict(T, family='face_delta gain 0.42')), pins)[0], False)
    want('fields: a system turn that is not the pinned text -> refused',
         check_fields(ui([], turns=[{'role': 'system', 'content': 'other text'}] + ur), pins)[0], False)
    leak = 'Person trn000042 (L2_0865): oracle fit_gain 2.5 mm.'
    lp = {'file': 'system_code.txt', 'sha256': hashlib.sha256(leak.encode('utf-8')).hexdigest()}
    want('fields: a system turn pinned only by the record itself -> refused',
         check_fields(ui([], task=dict(T, system=lp), turns=[{'role': 'system', 'content': leak}] + ur), pins)[0],
         False)
    want('fields: the pinned system text at turn 0 -> kept',
         check_fields(ui([], task=dict(T, system=lp), turns=[{'role': 'system', 'content': leak}] + ur),
                      {'system_code.txt': lp['sha256']})[0], True)
    want('fields: the pinned system text after turn 0 -> refused',
         check_fields(ui([], task=dict(T, system=lp), turns=ur[:1] + [{'role': 'system', 'content': leak}] + ur[1:]),
                      {'system_code.txt': lp['sha256']})[0], False)
    want('deny: the record above passes', deny_scan(ui([])), [])
    for label, t in (('an L2 id in a user turn', {'role': 'user', 'content': 'Start from L2_0865.'}),
                     ('a person id in a cell', {'role': 'assistant', 'content': 'print("trn000123")'}),
                     ('an L2 id inside a name', {'role': 'assistant', 'content': 'face_L2_0865 = 1'}),
                     ('oracle in a thought', {'role': 'assistant', 'thought': 'The oracle keeps it.', 'content': ''})):
        want(f'deny: {label} -> refused', bool(deny_scan(ui([], turns=ur + [t]))), True)
    want('deny: a tool result is not scanned', deny_scan(ui([], turns=[dict(ur[3], calls=[dict(
        ur[3]['calls'][0], result={'text': 'L2_0865 oracle', 'images': [], 'ok': True})])])), [])
    # G14 (TS2): check_adults against a sha-pinned table
    tab = os.path.join(tmp, 'adults.jsonl')
    with open(tab, 'w') as f:
        f.write(json.dumps({'person_id': 'trn000001', 'verdict': ADULT_PASS}) + '\n'
                + json.dumps({'person_id': 'trn000002', 'verdict': 'FAIL'}) + '\n')
    pin = hashlib.sha256(open(tab, 'rb').read()).hexdigest()
    at = AdultTable(tab, pin)
    want('adults: a PASS row -> kept', check_adults({'meta': {'person_id': 'trn000001'}}, at)[0], True)
    want('adults: a FAIL row -> refused', check_adults({'meta': {'person_id': 'trn000002'}}, at)[0], False)
    want('adults: no row -> refused', check_adults({'meta': {'person_id': 'trn000003'}}, at)[0], False)
    want('adults: no person id -> refused', check_adults({'meta': {}}, at)[0], False)
    want('adults: no table -> refused', check_adults({'meta': {'person_id': 'trn000001'}}, None)[0], False)
    want('adults: another pin -> refused', check_adults({'meta': {'person_id': 'trn000001'}},
                                                        AdultTable(tab, '0' * 64))[0], False)
    real = hdri_rule().catalogue() if hdri_rule() else None
    if real is None:
        print('SKIP hdri: mh_env catalogue not readable here; the synthetic cases above stand')
    else:
        first = next(k for k in sorted(real) if hdri_rule().offered(k)[0])
        want(f'hdri: mh_env catalogue, offered {first} -> kept',
             check_hdris(sh('f()', server_calls=log1(first)))[0], True)
        want('hdri: mh_env catalogue, place_053 (people tag) -> dropped',
             check_hdris(sh('f()', server_calls=log1('place_053')))[0], False)
    import shutil
    shutil.rmtree(tmp, ignore_errors=True)          # the synthetic run log and records are scratch only
    print('exporter self-test:', 'PASS' if not bad else f'FAIL ({bad})')
    raise SystemExit(1 if bad else 0)
