"""R3a episode records: BUILD_PLAN M4 exits 3 (r3a part), 8, 9 and 10, and exit 12's margin
policy, on P24a's EpisodeResult. Rulings: R3a R-1, R-2, R-5 (cut C: instructed undo only); the P24a design note's
licence rule; the P4 review POLICY (margin demos are excluded from SFT and counted, via h3_log); the
P24b design note Q1-Q8 (ruled 16 Nov 17:4x).

    w = RecordWriter(out_root, cfg, mode='r3a', run_log=...)   # cfg: the run's RunConfig (one per run)
    rec, why = w.add(result, spec, task)                         # result: run_episode's EpisodeResult; spec: its spec;
                                                                 # task: {family, recovery, env} from P26 / R2g
    rec, why = w.add(result, spec, task, final_front=ff)         # P24c: ff = P25's final front render
                                                                 # {'bytes': JPEG q90, 'sha256'}; required in r3a
    w.report()                                                   # local counts (report.json), never exported

What a record holds (one JSON line of <out_root>/<run_id>/records.jsonl per kept episode):
  provenance   {model, run_id, seed, world, licence_tag}: from the RunConfig and the episode process's world only. It
               replaces drive.record's r2 MODEL / RUN_ID / RUN_SEED (P24a review: drive.py:870 hard-codes the dry
               run's), so no r2 constant ever reaches an R3a record.
  task         {form 'code', kind, family, recovery, system {file, sha256}, env {class, hdri_id}}: names from the spec
               and the caller's task (P26 / R2g), checked by the exporter's task_problem; system is the pinned file
               whose sha256 is the spec's system text's.
  turns        drive.structured_turns over the result's messages and turn log: user turns (text, and image items
               {type, size, sha256}) and the assistant / assistant_context turns' calls {name, args, result {text,
               images [{image_id, size, sha256}], ok}}. THE ONLY MODEL-VISIBLE FIELDS.
  server_calls the S73 log (turn = the record's turn index, -1 = the silent setup): check-only.
  undo_evidence r3a writes 'instructed' entries only (cut C): {kind 'instructed', turn, instruction_turn},
               for a task kind on the exporter's INSTRUCTED_KINDS, from the spec: the instruction is the opening's last
               user step, and the undo turn is the first turn after it that is not a user turn. 'measured', 'state'
               and 'rule' entries are refused in r3a mode, whether or not any pin exists. Check-only.
  meta         never exported, check-only: the spec's meta, allowlisted (fix round S5: SPEC_META, the P26a design
               note's 6.6 keys person_id, k, face_state_sha256, recipe_sha256, plus the R-2 markers library, run and
               sampler; P24c item 9: block and the adult table's and report's shas, which the gate reads; each value of
               its key's kind; any other key refuses the episode, so a privileged value such as R2 drive's
               face_error_mm_privileged never reaches a record), and the runner's own block meta['runner'] (task id,
               end reason, submit outcome, budget, timing (17 Nov, R2i-a: with the episode's own-time wall_basis,
               so L2a can assert own time), recovered render retries, the PREREG and k-table shas, dry_run (17 Nov:
               the RunConfig's; it replaces any not_for_training stamp on a dry run's record);
               P24c: the calls refused in r3a and final_front {sha256, size}, P25's render of the rebuilt submitted
               scene, stored in images/ and never in turns). r3a: meta.run is 'r3a' and meta.library starts with
               'identity_v21' (fix round S2), so the library marker holds on every r3a record; P24c: the
               three markers are r3a_markers' exactly (library(), RUN, SAMPLER).
Images: <out_root>/<run_id>/images/<sha256>.jpg, the exact JPEG q90 bytes the model saw (D9; r1_codeact recorder's
OUT/images/<sha256>.<ext>), referenced by sha256 from the turns. Written before the record line: sha256(bytes) must be
the name, the bytes must decode to the result's stated size and (r3a, the real world's strict rule) to the turn's, every
referenced sha must be present, and a file already there is re-hashed and never overwritten. verify_images() is the
read side (R2i, L2a). The writer refuses a symlinked images/ folder or records.jsonl, and opens its temporary files
with O_EXCL | O_NOFOLLOW (fix round N3).

Never in any record file, nor in the report (stricter than "not model-visible"): P24a's LOCAL_ONLY_KEYS
(measure_priv_log, h3_log, scene.template, scene.stats.details, validity_faults), the raw messages and turn log,
Recorder 2's ids and logprobs, measure_log and the 'privileged' block; P24c: a reference's shot record (ref['shot'],
P4's shot_m1_v1: camera, env spec, h3 block, face record), which only the episode process reads (match:<ref>). The
record is built from the allowed sources only; private_problem() also refuses a record holding a private key name or a
whole private value.

Write-time gates (fail closed). A refused episode writes nothing and is counted under one reason in the report:
  error / infra   result['error'] (an 'infra: ...' error is counted as infra: the R4 audit's numerator);
  invalid         result['invalid'] (P24a SHOULD 6);
  mode, world     the result's run mode is the writer's; r3a: world 'real';
  licence         'test' never in r3a; r3a needs PREREG_R3a's tag (r3a_pins), dev needs 'test' (so a dev record can
                  never be exported: the exporter refuses 'test', and dev records also carry the exporter's stamp);
  pin_missing     r3a: a REQUIRED pin of r3a_pins is None (the writer also refuses to start);
  h3_unverified   r3a: h3_log is None or a stand-in. P4's backend (on main since 53ed006) keeps a real h3_log,
                  so scene_proc reports no stand-in and an r3a episode with an empty log passes this gate;
  margin_render   h3_log holds at least one entry (P4's entries are margin views only): excluded in every mode,
                  counted with its number of views (P4 review POLICY);
  spec, task, meta, turns   the inputs' own shape (meta: the S5 allowlist and, in r3a, the S2 library prefix);
  undo_unevidenced an undo or restore turn with no evidence the writer may write;
  evidence_kind   an entry of a kind r3a refuses (never written; checked on the built record);
  images          an image the turns reference is missing, mis-hashed or of another size;
  final_front     P24c: r3a without P25's final front render, or one whose bytes are not a JPEG hashing to its stated
                  sha256 (optional in dev, checked when given);
  fields, undos, hdris, deny   the exporter's own check_fields, check_undos, check_hdris and deny_scan (training
                  view), loaded read-only from dataengine/exporter.py, so a record the exporter would drop is never
                  written; in r3a (F4, R2b-2a) the r3a export's own rules instead: check_hdris_r3a (drawable(), not
                  offered()), deny_scan_r3a (R3A_DENY too, and the image items) and r3a_item_problem (S1's key
                  allowlist on content items and result images, as 'fields'); check_adults stays at export (its
                  AdultTable is the exporter's input);
  private         private_problem().
The run log: the writer appends one row per run to CHARGEN_RUN_LOG (or run_log): {run_id, model, seed, world, out_root,
mode}; the exporter refuses records without one, and r3a_pins' quarantine reads its mode.

R4 audit: the report counts episodes, infra voids and recovered render retries, so a run's infra-void rate is
infra / episodes.
"""
import copy
import hashlib
import importlib.util
import io
import json
import math
import os
import threading
import types

from . import episode as E
from . import r3a_markers as M
from . import r3a_pins as P

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
EXPORTER = os.path.join(ROOT, 'design', 'primitives', 'dataengine', 'exporter.py')
MODES = ('r3a', 'dev')
RECORDS_NAME = 'records.jsonl'
IMAGES_DIR = 'images'
REPORT_NAME = 'report.json'
IMAGE_EXT = 'jpg'
PROVENANCE_KEYS = ('model', 'run_id', 'seed', 'world', 'licence_tag')
RECORD_KEYS = ('provenance', 'task', 'turns', 'server_calls', 'undo_evidence', 'meta')
TASK_IN_KEYS = ('family', 'recovery', 'env')            # what the caller's task may hold (the rest comes from the spec)
R3A_EVIDENCE = ('instructed',)                          # R-5, cut C: the only kind r3a writes or accepts
PRIVATE_KEYS = ('measure_priv_log', 'h3_log', 'validity_faults', 'privileged', 'scene', 'shot',
                'reward_priv', 'e_start', 'e_final', 'oracle_gain_mm')     # P25: no mm value in any record
REASONS = ('error', 'infra', 'invalid', 'mode', 'world', 'licence', 'pin_missing', 'h3_unverified', 'margin_render',
           'spec', 'task', 'meta', 'turns', 'undo_unevidenced', 'evidence_kind', 'images', 'final_front', 'fields',
           'undos', 'hdris', 'deny', 'private')
FINAL_FRONT = 'final_front'                             # P24c: meta.runner's key for P25's final front render
RUNNER_META = 'runner'
# Fix round S5: the only spec meta keys a record may carry, each with its value's kind. The P26a design
# note's 6.6 runner-facing meta {library, person_id, k, face_state_sha256, recipe_sha256} and the R-2 markers run and
# sampler (r3a_markers.MARKER_KEYS). A key P26 adds later is a reviewed change to this table, never a pass-through.
# P24c item 9: block and the people's adult table and report shas (r3a_target.release_target's meta), which the
# runner's gate before begin() reads (the spec's copies must equal the RunConfig's pins).
SPEC_META = {'person_id': 'str', 'library': 'str', 'run': 'str', 'sampler': 'str', 'k': 'int',
             'face_state_sha256': 'sha256', 'recipe_sha256': 'sha256', 'block': 'str',
             'adult_table_sha256': 'sha256', 'adult_report_sha256': 'sha256'}
# P24c (from P25's design): meta.runner's keys, each with its value's kind, as SPEC_META is for the spec's
# meta. check_record refuses a block that holds another key, lacks one (the writer writes every key) or holds a value
# of another kind. P25 adds rebuild and reward (REBUILD_KEYS, REWARD_KEYS; P25's rebase): a reviewed change
# to these tables, never a pass-through. final_front gains no 'shot' ('shot' is a PRIVATE_KEYS name since P24c); in
# r3a the eval shot is the pinned file (r3a_pins.EVAL_SHOT_R3A_SHA256; episode.FinalPlan refuses any other).
# Kinds: 'str' (non-empty), 'bool', 'int' (not a bool), 'num' (an int or a finite float, not a bool),
# 'sha256', 'mode' ('dev' or 'r3a'), 'counts' ({str: int >= 0}), 'size' ([w, h] of positive ints), P25's 'count'
# (an int >= 0), 'final_status' (REBUILD_STATUSES), 'look_mode' (REWARD_LOOK_MODES), 'nums' ({name: finite number})
# and 'regions' (a list of names of at most REGION_NAME_MAX characters), or a RUNNER_SUB
# name (an object holding exactly that table's keys); a trailing '?' also takes None. final_front is {sha256, size}
# (and required in r3a: final_front_problem). groom_builder is the RunConfig's (the 14 Nov must): exactly
# episode.GROOM_BUILDER_R3A in r3a (check_record), None or a name in dev. start_face is the trusted start's {kind
# ('pool_mean' or 'person': episode.START_KINDS), sha256, and source ('start_calls' or 'person', the start's
# own: check_record) and rows_sha256 (the start rows applied, R2g-a's canonical form)} (required in r3a; None in
# dev). built (P3's rebase turn) is the episode backend's own built set as rinfo reports it: kind 'built'
# (distinct non-empty names, sorted);
# in r3a it is required and holds 'env' (check_record; the runner refuses an episode whose backend lacks it).
# library_view (R2g-a's R3a help overlay) is the lib/chargen tree the episode served, kind 'view' ('full' or
# 'r3a'): 'r3a' in r3a, None or 'full' in dev (check_record).
# timing.wall_basis (R2i-a) is the result's timing.wall_basis: the episode's own-time basis, which StepEpisode
# states (codeact_episode.WALL_BASIS: what wall_s means), so L2a can assert own time; exactly WALL_BASIS in r3a, None or
# WALL_BASIS in dev (check_record).
# dry_run is the RunConfig's flag: True exactly when the run id starts episode.DRY_RUN_PREFIX (P26b's dry
# runs; check_record, every mode), never in dev. It replaces any not_for_training stamp on a dry record (the exporter
# refuses stamps at any depth); L2a and R2i-a's production modes refuse dry_run True.
REBUILD_KEYS = ('same', 'rebuild_ok', 'status', 'differs_in', 'guard', 'front_why', 'recovered_renders')
REWARD_KEYS = ('version', 'R', 'valid', 'why', 'terms', 'weights', 'p_tokens', 'r_no_hair', 'shape_in', 'look_mode',
               'look_regions', 'look_target_dropped', 'look_cand_refused')     # S_look's region names, never a value
REBUILD_STATUSES = ('ok', 'no_pair', 'differs', 'guard')   # P25: a written record's final step ('infra' voids the
#                                                            episode, 'harness' stops the run: never written)
REBUILD_STATUSES_R3A = ('ok', 'differs', 'guard')           # NIT 2: r3a always keeps a pair ('no_pair' is
#                                                            dev's only); check_record requires one of these in r3a
REWARD_LOOK_MODES = ('neutral', 'measured')                 # P25: runner/submit.LOOK_MODES (a test pins them equal)
REGION_NAME_MAX = 16                                        # P25: S_look's region names (runner/reward.LOOK_REGIONS)
RUNNER_SUB = {
    'budget': {'used': 'num', 'left': 'num', 'budget': 'int'},
    'timing': {'wall_s': 'num?', 'gen_s': 'num?', 'tool_s': 'num?', 'elapsed_s': 'num?', 'wall_basis': 'str?'},
    'recovered': {'n': 'int', 'kinds': 'counts'},
    'start': {'kind': 'start_kind', 'sha256': 'sha256', 'source': 'start_source', 'rows_sha256': 'sha256'},
    FINAL_FRONT: {'sha256': 'sha256', 'size': 'size'},
    # P25: the final step's verdicts (rebuild_block) and the record-safe reward block (runner/reward.public_block)
    'rebuild': {'same': 'bool?', 'rebuild_ok': 'bool?', 'status': 'final_status', 'differs_in': 'str?',
                'guard': 'str?', 'front_why': 'str?', 'recovered_renders': 'count'},
    'reward': {'version': 'str', 'R': 'num?', 'valid': 'bool?', 'why': 'str?', 'terms': 'nums?', 'weights': 'nums?',
               'p_tokens': 'num?', 'r_no_hair': 'num?', 'shape_in': 'bool', 'look_mode': 'look_mode',
               'look_regions': 'regions?', 'look_target_dropped': 'regions?', 'look_cand_refused': 'regions?'}}
assert tuple(RUNNER_SUB['rebuild']) == REBUILD_KEYS and tuple(RUNNER_SUB['reward']) == REWARD_KEYS
RUNNER_KEYS = {'task_id': 'str', 'end_reason': 'str?', 'submitted': 'bool', 'same': 'bool?', 'rebuild_ok': 'bool?',
               'budget': 'budget?', 'timing': 'timing', 'recovered_faults': 'recovered?', 'writer_mode': 'mode',
               'refused_calls': 'counts?', 'prereg_sha256': 'sha256?', 'k_table_sha256': 'sha256?',
               'groom_builder': 'str?', 'start_face': 'start?', 'built': 'built?', 'library_view': 'view?',
               'dry_run': 'bool', FINAL_FRONT: FINAL_FRONT + '?', 'rebuild': 'rebuild?', 'reward': 'reward?'}
WALL_BASIS = E.CE.WALL_BASIS        # R2i-a: the own-time basis StepEpisode's result states (must 1)


class RecordError(RuntimeError):
    """The writer cannot run (its pins, its run log, its output folder, an image store that disagrees with itself)."""


def hdris_in_manifest(rec, allowed):
    """(ok, why): the r3a HDRI rule in the form a box can run. hdri_rule.drawable() reads the H3
    held-out list, the HDRI catalogue and the people records, which stay on the laptop (P8 Q1; the bundle guard
    refuses the list by name), so on a box check_hdris_r3a refuses every record. A box holds only the staged
    drawable-only manifest, whose every row the stage verified with drawable(): there, every HDRI id the record names
    (the exporter's hdri_ids reading: the server's call log and the task, fail closed) must be one of that
    manifest's ids. The laptop's keep chain runs check_hdris_r3a itself on every record (the r3a export's
    r3a_record_problem). The reason names the place, never the id."""
    EX = exporter()
    ids, bad, how = EX.hdri_ids(rec)
    if how != EX.LOG_OK:
        return False, how
    if bad:
        return False, f'{bad[0]}: an HDRI id that cannot be read ({how}; fail closed)'
    for where, h in ids:
        if h not in allowed:
            return False, f'{where}: an HDRI outside the staged drawable manifest (G26)'
    return True, ''


class Refused(Exception):
    def __init__(self, reason, why):
        assert reason in REASONS, reason
        super().__init__(f'{reason}: {why}')
        self.reason, self.why = reason, why


# ------------------------------------------------------------------------------------------------ the exporter
_EX = {}


def exporter():
    """dataengine/exporter.py, loaded read-only by path (once): the checks a written record must already pass."""
    if 'm' not in _EX:
        spec = importlib.util.spec_from_file_location('runner_records_exporter', EXPORTER)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        _EX['m'] = m
    return _EX['m']


def sha256(b):
    return hashlib.sha256(b).hexdigest()


# ------------------------------------------------------------------------------------------------ pieces
def provenance_of(res):
    """M4 exits 9 and 10: the run's fields from the RunConfig (result['run']) and the world from the episode process
    (result['world']); never from model, task or drive text."""
    run = res.get('run') if isinstance(res.get('run'), dict) else {}
    return {'model': run.get('model'), 'run_id': run.get('run_id'), 'seed': run.get('seed'),
            'world': res.get('world'), 'licence_tag': run.get('licence_tag')}


def turns_of(res):
    """(turns, index, server_calls) as drive.record builds them (structured_turns over the result's messages and turn
    log; server_calls with each turn mapped to the record's index, -1 = setup)."""
    D, _ = E.load_r2()
    msgs, log = res.get('messages'), res.get('turn_log')
    if not (isinstance(msgs, list) and msgs and isinstance(log, list)):
        raise Refused('turns', 'the result has no messages or turn log')
    shim = types.SimpleNamespace(messages=copy.deepcopy(msgs), turn_log=copy.deepcopy(log))
    try:
        turns, index = D.structured_turns(shim)
    except (RuntimeError, KeyError, IndexError, TypeError, ValueError) as e:
        raise Refused('turns', f'the turns cannot be rebuilt ({type(e).__name__}: {str(e)[:120]})')
    calls = res.get('server_calls')
    if not isinstance(calls, list):
        raise Refused('turns', 'the result has no S73 call log')
    out = []
    for c in calls:
        if not (isinstance(c, dict) and isinstance(c.get('name'), str) and type(c.get('turn')) is int):
            raise Refused('turns', 'an S73 entry is not {turn, name, args}')
        out.append(dict(copy.deepcopy(c), turn=index.get(c['turn'], -1)))
    return turns, index, out


def instruction_turn(turns, spec):
    """The record index of the instruction: the opening's last user step (the spec's, never the text's)."""
    n_user = sum(1 for s in spec.get('opening') or [] if isinstance(s, dict) and 'user' in s)
    users = [i for i, t in enumerate(turns) if t.get('role') == 'user']
    if n_user < 1 or len(users) < n_user:
        raise Refused('turns', f'{len(users)} user turns for an opening of {n_user}')
    return users[n_user - 1]


def evidence_for(turns, calls, task, spec):
    """undo_evidence for r3a (cut C): one 'instructed' entry when the task kind is on the exporter's
    INSTRUCTED_KINDS and the first turn after the instruction that is not a user turn holds a doc.undo; nothing
    else. The exporter's instructed_problem then checks the entry (one doc.undo, no doc.restore, a trained turn)."""
    EX = exporter()
    if (task.get('family'), task.get('recovery')) not in EX.INSTRUCTED_KINDS:
        return []
    q = instruction_turn(turns, spec)
    u = next((i for i in range(q + 1, len(turns)) if turns[i].get('role') != 'user'), None)
    if u is None or not any(c['name'] == 'doc.undo' and c['turn'] == u for c in calls):
        return []
    return [{'kind': 'instructed', 'turn': u, 'instruction_turn': q}]


def undo_problem(rec):
    """Every doc.undo or doc.restore turn in the S73 log has an evidence entry (C4: a restore counts as an undo)."""
    covered = {e.get('turn') for e in rec['undo_evidence']}
    turns = sorted({c['turn'] for c in rec['server_calls'] if c['name'] in ('doc.undo', 'doc.restore')} - covered)
    return f'undo or restore in turn(s) {turns[:5]} with no evidence r3a may write (cut C: instructed only)' \
        if turns else None


def evidence_problem(rec, mode):
    """r3a: every undo_evidence entry is 'instructed'. 'measured' (an entry with no kind is measured, as the
    exporter reads it), 'state' and 'rule' are refused, whether or not any pin exists."""
    evs = rec.get('undo_evidence')
    if not isinstance(evs, list) or not all(isinstance(e, dict) for e in evs):
        return 'undo_evidence is not a list of objects'
    if mode == 'r3a':
        bad = sorted({str(e.get('kind', 'measured'))[:20] for e in evs} - set(R3A_EVIDENCE))
        if bad:
            return f'undo evidence of kind(s) {bad}: r3a writes and accepts only {R3A_EVIDENCE} (R-5, cut C)'
    return None


def image_items(rec):
    """[(sha256, [w, h])] of every image the record's turns show: user content items and call results."""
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


def _decoded_size(b):
    from PIL import Image
    with Image.open(io.BytesIO(b)) as im:
        im.load()
        return [int(im.size[0]), int(im.size[1])], im.format


def image_problem(items, store, strict=True):
    """None when every referenced image is in store {sha: {'bytes', 'size', 'ext'}} as JPEG bytes that hash to its
    name and decode to the store's size and (strict) to the size the turn states, else why not. strict is the real
    world's rule (P24a's put_file: on 'real' a published file must decode to its stated size); a Sim2 world's
    published files are small stand-ins, so dev records are not strict."""
    for h, size in items:
        if not (isinstance(h, str) and P.SHA256.fullmatch(h)):
            return f'an image item without a sha256 ({str(h)[:20]})'
        e = store.get(h) if isinstance(store, dict) else None
        b = e.get('bytes') if isinstance(e, dict) else None
        if not isinstance(b, (bytes, bytearray)):
            return f'image {h[:12]}: no bytes in the result'
        if sha256(bytes(b)) != h:
            return f'image {h[:12]}: its bytes hash to another sha256'
        if e.get('ext') != IMAGE_EXT:
            return f'image {h[:12]}: not JPEG ({str(e.get("ext"))[:8]})'
        try:
            got, fmt = _decoded_size(bytes(b))
        except Exception as ex:                   # noqa: BLE001 - any decoder failure refuses the record
            return f'image {h[:12]}: does not decode ({type(ex).__name__})'
        if fmt != 'JPEG' or got != list(e.get('size') or []) or (strict and got != list(size or [])):
            return f'image {h[:12]}: decodes to {got} {fmt}; the store states {e.get("size")}, the turn {size}'
    return None


def _private_values(res):
    """The whole private values of a result (each local-only key's value and its entries), as canonical JSON, for
    private_problem's whole-value check. Short dumps (under 16 characters, e.g. [] or {}) are left out."""
    vals = []
    scene = res.get('scene') if isinstance(res.get('scene'), dict) else {}
    stats = scene.get('stats') if isinstance(scene.get('stats'), dict) else {}
    for v in (res.get('measure_priv_log'), res.get('h3_log'), res.get('validity_faults'), scene.get('template'),
              stats.get('details'), res.get('privileged'), res.get('reward_priv')):
        for x in ([v] + (list(v) if isinstance(v, list) else list(v.values()) if isinstance(v, dict) else [])):
            if isinstance(x, (dict, list)):
                d = json.dumps(x, sort_keys=True, default=str)
                if len(d) >= 16:
                    vals.append(d)
    return vals


def rebuild_block(res):
    """P25: meta.runner.rebuild, the submit's rebuild outcome and the final step's verdicts (record-safe: no
    path, no worker text, no mm value), or None when the final step did not run (no submit, no plan)."""
    f = res.get('final')
    if not isinstance(f, dict):
        return None
    out = {'same': res.get('same'), 'rebuild_ok': res.get('rebuild_ok')}
    out.update({k: copy.deepcopy(f.get(k)) for k in REBUILD_KEYS[2:]})
    return out


def reward_block(res):
    """P25: meta.runner.reward, runner/reward.public_block's keys only (a result without a score: None)."""
    r = res.get('reward')
    if r is None:
        return None
    if not isinstance(r, dict) or set(r) != set(REWARD_KEYS):
        raise Refused('private', 'the result\'s reward block is not runner/reward.public_block\'s')
    for k in REWARD_KEYS[-3:]:                 # S_look's region lists: names only (no value can ride in them)
        v = r[k]
        if v is not None and not (isinstance(v, list) and all(isinstance(x, str) and len(x) <= 16 for x in v)):
            raise Refused('private', f'the result\'s reward block: {k} is not a list of region names')
    return copy.deepcopy(r)


def private_problem(rec, res=None):
    """None when the record holds no private key name (PRIVATE_KEYS, at any depth) and, given the result, no whole
    private value of it; else why not. The tests' canaries are the full guard; this is the runtime backstop."""
    def keys(o, depth=0):
        if depth > 64:
            return ['(too deep)']
        if isinstance(o, dict):
            return [k for k in o if k in PRIVATE_KEYS] + [x for v in o.values() for x in keys(v, depth + 1)]
        if isinstance(o, list):
            return [x for v in o for x in keys(v, depth + 1)]
        return []
    bad = keys(rec)
    if bad:
        return f'the record holds the private key {bad[0]!r}'
    if res is not None:
        flat = []

        def walk(o, depth=0):
            if depth > 64:
                return
            if isinstance(o, (dict, list)):
                flat.append(json.dumps(o, sort_keys=True, default=str))
                for v in (o.values() if isinstance(o, dict) else o):
                    walk(v, depth + 1)
        walk(rec)
        have = set(flat)
        for d in _private_values(res):
            if d in have:
                return 'the record holds a whole private value of the result'
    return None


def spec_meta_problem(meta):
    """Fix round S5: None when every key of a spec's meta is on SPEC_META with a value of its kind (a non-empty
    string, an int that is not a bool, or a sha256 hex string), else why not. The reason names the key, never a
    value."""
    if not isinstance(meta, dict):
        return 'the spec\'s meta is not an object'
    for k in sorted(meta, key=str):
        kind = SPEC_META.get(k) if isinstance(k, str) else None
        if kind is None:
            return f'meta key {str(k)[:40]!r} is not on the spec meta allowlist (S5: {", ".join(SPEC_META)})'
        v = meta[k]
        if kind == 'str':
            ok = isinstance(v, str) and bool(v)
        elif kind == 'int':
            ok = type(v) is int
        else:
            ok = P._sha(v)
        if not ok:
            return f'meta.{k} is not of kind {kind} (S5)'
    return None


def _object_problem(v, table, path):
    """None when v is an object holding exactly table's keys, each value of its kind (RUNNER_KEYS), else why not; the
    reason names the key path, never a value."""
    if not isinstance(v, dict):
        return f'{path} is an object'
    for k in sorted(set(v) | set(table), key=str):
        if k not in table:
            return f'{path} key {str(k)[:40]!r} is not on its allowlist ({", ".join(table)})'
        if k not in v:
            return f'{path}.{k} is missing'
        why = _kind_problem(table[k], v[k], f'{path}.{k}')
        if why:
            return why
    return None


def _kind_problem(kind, v, path):
    if kind.endswith('?'):
        if v is None:
            return None
        kind = kind[:-1]
    if kind in RUNNER_SUB:
        return _object_problem(v, RUNNER_SUB[kind], path)
    if kind == 'str':
        ok = isinstance(v, str) and bool(v)
    elif kind == 'bool':
        ok = type(v) is bool
    elif kind == 'int':
        ok = type(v) is int
    elif kind == 'num':
        ok = type(v) in (int, float) and math.isfinite(v)
    elif kind == 'sha256':
        ok = P._sha(v)
    elif kind == 'mode':
        ok = isinstance(v, str) and v in ('dev', 'r3a')
    elif kind == 'start_kind':
        ok = isinstance(v, str) and v in E.START_KINDS
    elif kind == 'start_source':
        ok = isinstance(v, str) and v in E.START_SOURCES
    elif kind == 'count':                       # P25: an int >= 0
        ok = type(v) is int and v >= 0
    elif kind == 'final_status':                # P25: a written record's final step status
        ok = isinstance(v, str) and v in REBUILD_STATUSES
    elif kind == 'look_mode':
        ok = isinstance(v, str) and v in REWARD_LOOK_MODES
    elif kind == 'nums':                        # P25: the reward's terms and weights {name: finite number}
        ok = isinstance(v, dict) and all(isinstance(k, str) and k and type(x) in (int, float) and math.isfinite(x)
                                         for k, x in v.items())
    elif kind == 'regions':                     # P25: S_look's region names only (no value can ride in them)
        ok = isinstance(v, list) and all(isinstance(x, str) and 0 < len(x) <= REGION_NAME_MAX for x in v)
    elif kind == 'counts':
        ok = isinstance(v, dict) and all(isinstance(k, str) and type(n) is int and n >= 0 for k, n in v.items())
    elif kind == 'size':
        ok = isinstance(v, list) and len(v) == 2 and all(type(x) is int and x > 0 for x in v)
    elif kind == 'view':
        ok = isinstance(v, str) and v in (E.LIBRARY_VIEW_FULL, E.LIBRARY_VIEW_R3A)
    elif kind == 'built':
        ok = isinstance(v, list) and bool(v) and all(isinstance(p, str) and p for p in v) and v == sorted(set(v))
    else:
        return f'{path}: kind {kind!r} is not a RUNNER_KEYS kind'
    return None if ok else f'{path} is not of kind {kind}'


def runner_meta_problem(block):
    """P24c: None when meta.runner holds exactly RUNNER_KEYS, each value of its kind, else why not."""
    return _object_problem(block, RUNNER_KEYS, f'meta.{RUNNER_META}')


def marker_problem(meta):
    """P24c (r3a): None when meta carries R3a's three R-2 markers exactly as runner/r3a_markers.py states them
    (library(): facelib's identity_v21 version string; RUN; SAMPLER), else which one differs (names the key only). The
    quarantine keeps its broader literal prefix 'identity_v21' (r3a_pins.V21_PREFIX)."""
    for k, want in (('library', M.library()), ('run', M.RUN), ('sampler', M.SAMPLER)):
        if meta.get(k) != want:
            return f'meta.{k} is not r3a_markers\' value (an R-2 marker; P24c)'
    return None


def final_front_of(ff, mode):
    """P24c: ({sha256, size}, bytes) of P25's final front render (the rebuilt submitted scene, front view, JPEG q90),
    given as {'bytes', 'sha256'}; (None, None) when there is none in mode 'dev'. Refused (Refused 'final_front'): none
    in r3a, another shape, bytes that hash to another sha256 than the one stated, or bytes that are not a JPEG."""
    if ff is None:
        if mode == 'r3a':
            raise Refused('final_front', 'no final front render (P25 renders the rebuilt submitted scene; required '
                                         'in r3a)')
        return None, None
    if not (isinstance(ff, dict) and set(ff) == {'bytes', 'sha256'} and isinstance(ff['bytes'], (bytes, bytearray))
            and P._sha(ff['sha256'])):
        raise Refused('final_front', 'the final front render is {bytes, sha256}')
    b = bytes(ff['bytes'])
    if sha256(b) != ff['sha256']:
        raise Refused('final_front', 'the final front render\'s bytes hash to another sha256 than the one stated')
    try:
        size, fmt = _decoded_size(b)
    except Exception as e:                        # noqa: BLE001 - any decoder failure refuses the record
        raise Refused('final_front', f'the final front render does not decode ({type(e).__name__})') from None
    if fmt != 'JPEG':
        raise Refused('final_front', f'the final front render is not a JPEG ({str(fmt)[:8]})')
    return {'sha256': ff['sha256'], 'size': size}, b


def final_front_problem(ff, mode):
    """A written record's meta.runner.final_front: {sha256, size [w, h]} (required in r3a; None or that in dev)."""
    if ff is None:
        return 'r3a: meta.runner.final_front is required (P25\'s final front render; P24c)' if mode == 'r3a' else None
    if not (isinstance(ff, dict) and set(ff) == {'sha256', 'size'} and P._sha(ff['sha256'])
            and isinstance(ff['size'], list) and len(ff['size']) == 2
            and all(type(x) is int and x > 0 for x in ff['size'])):
        return 'meta.runner.final_front is {sha256, size [w, h]}'
    return None


def start_face_of(res):
    """P24c: meta.runner.start_face {kind, sha256, source, rows_sha256} of the episode's trusted start (the result's
    start_face; 17 Nov: the start rows' source and their sha256 in R2g-a's canonical form), or None (dev, or a result
    without one: check_record refuses that in r3a)."""
    sf = res.get('start_face')
    if not isinstance(sf, dict):
        return None
    return {'kind': sf.get('kind'), 'sha256': sf.get('sha256'), 'source': sf.get('source'),
            'rows_sha256': sf.get('rows_sha256')}


def built_of(res):
    """P24c: meta.runner.built, the episode backend's built set (the result's 'built', from rinfo), copied as given, or
    None when the result has none (check_record refuses that in r3a, and any value not of kind 'built')."""
    b = res.get('built')
    return copy.deepcopy(b) if b is not None else None


def refused_calls_of(res):
    """{call name: n} of the calls the episode process refused in r3a (scene_proc.R3A_REFUSED), or None."""
    rc = res.get('refused_calls')
    if not (isinstance(rc, dict) and all(isinstance(k, str) and type(v) is int and v >= 0 for k, v in rc.items())):
        return None
    return dict(sorted(rc.items()))


def task_of(spec, task, system_pins):
    """The record's task: names from the spec and the caller's task; system from the pins (the file whose sha256 is
    the spec's system text's)."""
    if not isinstance(task, dict) or sorted(set(task) - set(TASK_IN_KEYS)):
        raise Refused('task', f'the caller\'s task holds only {TASK_IN_KEYS}')
    if task.get('family') != spec.get('family'):
        raise Refused('task', 'the task\'s family is not the spec\'s')
    sysd = spec.get('system')
    if not (isinstance(sysd, dict) and isinstance(sysd.get('text'), str)):
        raise Refused('task', 'the spec carries no system text')
    h = sha256(sysd['text'].encode('utf-8'))
    files = sorted(f for f, s in (system_pins or {}).items() if s == h) if isinstance(system_pins, dict) else []
    if len(files) != 1:
        raise Refused('task', f'the spec\'s system text is not one pinned system file ({len(files)} pins match)')
    out = {'form': 'code', 'kind': spec.get('kind'), 'family': task.get('family'),
           'recovery': task.get('recovery'), 'system': {'file': files[0], 'sha256': h}}
    if task.get('env') is not None:
        out['env'] = copy.deepcopy(task['env'])
    return out


# ------------------------------------------------------------------------------------------------ the writer
class RecordWriter:
    """One run's record writer. mode 'r3a': the R3a pins are required (r3a_pins), the RunConfig's licence tag is
    PREREG_R3a's, the world is 'real'. mode 'dev': tests and dry runs only (licence 'test', the exporter's stamp, any
    world, caller pins); never exportable."""

    def __init__(self, out_root, cfg, mode='r3a', run_log=None, system_pins=None, hdri_entries=None,
                 hdri_allowed=None):
        if mode not in MODES:
            raise RecordError(f'mode is one of {MODES}, not {mode!r}')
        if getattr(cfg, 'mode', None) != mode:
            raise RecordError(f'the run\'s mode {getattr(cfg, "mode", None)!r} is not the writer\'s {mode!r}')
        self.mode, self.cfg, self.hdri_entries = mode, cfg, hdri_entries
        if hdri_allowed is not None and not (mode == 'r3a' and isinstance(hdri_allowed, frozenset) and hdri_allowed
                                             and all(isinstance(h, str) and h for h in hdri_allowed)):
            raise RecordError('hdri_allowed is r3a only: a non-empty frozenset of HDRI ids (the staged manifest\'s)')
        self.hdri_allowed = hdri_allowed
        if mode == 'r3a':
            probs = P.pin_problems()
            if probs:
                raise RecordError('r3a: ' + '; '.join(probs))
            if cfg.licence_tag != P.LICENCE_TAG_R3A:
                raise RecordError("r3a: the run's licence tag is not PREREG_R3a's (r3a_pins.LICENCE_TAG_R3A)")
            if system_pins is not None:
                raise RecordError('r3a: the system pins are PREREG_R3a\'s (r3a_pins.SYSTEM_PINS_R3A), never the caller\'s')
            if cfg.world_required != 'real':
                raise RecordError("r3a: the run's world is 'real' (C7)")
            if getattr(cfg, 'groom_builder', None) != E.GROOM_BUILDER_R3A:
                raise RecordError(f"r3a: the run's groom_builder is {E.GROOM_BUILDER_R3A!r} (the 14 Nov must)")
            self.system_pins = dict(P.SYSTEM_PINS_R3A)
        else:
            if cfg.licence_tag != P.TEST_TAG:
                raise RecordError(f"dev: the run's licence tag is {P.TEST_TAG!r} (a dev record is never exportable)")
            why = exporter().pins_problem(system_pins)
            if why:
                raise RecordError(f'dev: {why}')
            self.system_pins = dict(system_pins)
        self.run_dir = os.path.realpath(os.path.join(out_root, cfg.run_id))
        if os.path.commonpath([self.run_dir, os.path.realpath(out_root)]) != os.path.realpath(out_root):
            raise RecordError('the run id leaves the output folder')
        self.images_dir = os.path.join(self.run_dir, IMAGES_DIR)
        os.makedirs(self.images_dir, exist_ok=True)
        self.records_path = os.path.join(self.run_dir, RECORDS_NAME)
        self.report_path = os.path.join(self.run_dir, REPORT_NAME)
        self._paths_ok()
        self.run_log = run_log or os.environ.get(P.RUN_LOG_ENV)
        if not self.run_log:
            raise RecordError(f'no run log (run_log= or {P.RUN_LOG_ENV}): the exporter refuses records without one')
        self._row()
        self._lock = threading.Lock()
        self.counts = {'episodes': 0, 'written': 0, 'excluded': {}, 'margin_views': 0, 'infra': 0,
                       'recovered_retries': 0, 'recovered_kinds': {}, 'images_written': 0, 'images_reused': 0,
                       'refused_calls': {}}

    def _row(self):
        row = {'run_id': self.cfg.run_id, 'model': self.cfg.model, 'seed': self.cfg.seed,
               'world': self.cfg.world_required, 'out_root': self.run_dir, 'mode': self.mode}
        have = [r for r in P.run_log_rows(self.run_log) if r.get('run_id') == row['run_id']]
        if have:
            if any(r != row for r in have):
                raise RecordError(f'the run log already has another row for run {row["run_id"][:40]!r}')
            return
        d = os.path.dirname(os.path.abspath(self.run_log))
        os.makedirs(d, exist_ok=True)
        with open(self.run_log, 'a', encoding='utf-8') as f:
            f.write(json.dumps(row) + '\n')
            f.flush()
            os.fsync(f.fileno())

    def _paths_ok(self):
        """Fix round N3: images/ is a real folder of run_dir (no symlink on the way: run_dir is a realpath) and
        records.jsonl is not a symlink; else RecordError."""
        d = self.images_dir
        if os.path.islink(d) or os.path.realpath(d) != d or not os.path.isdir(d):
            raise RecordError(f'{IMAGES_DIR}/ is not a plain folder of the run directory (a symlink is refused)')
        if os.path.islink(self.records_path) or (os.path.lexists(self.records_path)
                                                 and not os.path.isfile(self.records_path)):
            raise RecordError(f'{RECORDS_NAME} is not a plain file (a symlink is refused)')

    @staticmethod
    def _create(path, data):
        """Write a NEW file (O_EXCL | O_NOFOLLOW: never an existing file or a planted link), fsynced."""
        try:
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644)
        except OSError as e:
            raise RecordError(f'{os.path.basename(path)}: cannot create it ({type(e).__name__}; '
                              f'a leftover temporary file or a planted link)') from None
        with os.fdopen(fd, 'wb') as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())

    # ---- one episode
    def build(self, res, spec, task, final_front=None):
        """(record, images {sha: bytes}) or Refused: every gate above, in order; nothing is written here."""
        if not isinstance(res, dict) or not isinstance(spec, dict):
            raise Refused('spec', 'the result and the spec are dicts')
        err = res.get('error')
        if err is not None:
            raise Refused('infra' if str(err).startswith('infra: ') else 'error', str(err)[:200])
        if res.get('invalid') is not False:
            raise Refused('invalid', 'the result is marked invalid (validity faults) or carries no verdict')
        run = res.get('run') if isinstance(res.get('run'), dict) else {}
        if run.get('mode') != self.mode:
            raise Refused('mode', f'the result\'s run mode {run.get("mode")!r} is not the writer\'s')
        if any(run.get(k) != getattr(self.cfg, k) for k in ('run_id', 'model', 'seed', 'licence_tag')):
            raise Refused('mode', 'the result\'s run is not this writer\'s run')
        if self.mode == 'r3a':
            probs = P.pin_problems()
            if probs:
                raise Refused('pin_missing', probs[0])
            if res.get('world') != 'real':
                raise Refused('world', f'world {str(res.get("world"))[:12]!r}, not \'real\' (C7)')
            if run.get('licence_tag') == P.TEST_TAG or run.get('licence_tag') != P.LICENCE_TAG_R3A:
                raise Refused('licence', 'the licence tag is not PREREG_R3a\'s')
        elif run.get('licence_tag') != P.TEST_TAG:
            raise Refused('licence', f'a dev record carries the test tag {P.TEST_TAG!r} only')
        if res.get('world') != self.cfg.world_required:
            raise Refused('world', 'the result\'s world is not the run\'s')
        priv = res.get('privileged') if isinstance(res.get('privileged'), dict) else {}
        h3 = res.get('h3_log')
        if self.mode == 'r3a' and (h3 is None or priv.get('h3_log_standin') is not None):
            raise Refused('h3_unverified', 'no verified h3 log (P4\'s G26 log; a stand-in refuses: Q2)')
        if h3 is not None and not isinstance(h3, list):
            raise Refused('h3_unverified', 'the h3 log is not a list')
        if h3:
            raise Refused('margin_render', f'{len(h3)} margin view(s) (P4 review POLICY: excluded from SFT)')
        if res.get('task_id') != spec.get('task_id') or res.get('kind') != spec.get('kind') or \
                res.get('family') != spec.get('family'):
            raise Refused('spec', 'the result is not this spec\'s episode')
        rtask = task_of(spec, task, self.system_pins)
        turns, _, calls = turns_of(res)
        evidence = evidence_for(turns, calls, rtask, spec)
        meta = self.meta_of(res)
        ff, ff_bytes = final_front_of(final_front, self.mode)       # P24c: stored in images/, named in meta only
        if self.mode == 'r3a':                  # S2: the front is P25's render of this episode, no other image
            rff = res.get('final_front')
            if not (isinstance(rff, dict) and P._sha(rff.get('sha256')) and rff['sha256'] == ff['sha256']):
                raise Refused('final_front', 'the final front is not this result\'s (P25\'s eval-shot render: '
                                             'res[\'final_front\'][\'sha256\'])')
        if isinstance(meta.get(RUNNER_META), dict):                 # (check_record refuses a meta without it)
            meta[RUNNER_META][FINAL_FRONT] = ff
        rec = {'provenance': provenance_of(res), 'task': rtask, 'turns': turns, 'server_calls': calls,
               'undo_evidence': evidence, 'meta': meta}
        self.check(rec, res)
        images = {h: bytes(res['images'][h]['bytes']) for h, _ in image_items(rec)}
        if ff is not None:
            images[ff['sha256']] = ff_bytes
        return rec, images

    def meta_of(self, res):
        meta = res.get('meta')
        meta = {} if meta is None else copy.deepcopy(meta)
        if not isinstance(meta, dict):
            raise Refused('meta', 'the spec\'s meta is not an object')
        why = spec_meta_problem(meta)          # S5: also refuses a forged 'runner' block or the exporter's stamp key
        if why:
            raise Refused('meta', why)
        EX = exporter()
        if self.mode == 'r3a':
            if meta.get('run', P.R3A_RUN) != P.R3A_RUN:
                raise Refused('meta', 'meta.run is not \'r3a\'')
            if not (isinstance(meta.get('library'), str) and meta['library'].startswith(P.V21_PREFIX)):
                raise Refused('meta', 'meta.library starts with identity_v21 in r3a (R-1; S2; Q3: P26 writes it)')
            meta['run'] = P.R3A_RUN
            why = marker_problem(meta)
            if why:
                raise Refused('meta', why)
        else:
            meta[EX.STAMP_KEY] = EX.STAMP_TEXT          # a dev record is never training data
        timing = res.get('timing') if isinstance(res.get('timing'), dict) else {}
        meta[RUNNER_META] = {
            'task_id': res.get('task_id'), 'end_reason': res.get('end_reason'), 'submitted': res.get('submitted'),
            'same': res.get('same'), 'rebuild_ok': res.get('rebuild_ok'), 'budget': copy.deepcopy(res.get('budget')),
            'timing': {k: timing.get(k) for k in RUNNER_SUB['timing']},     # R2i-a: wall_basis copied too
            'recovered_faults': copy.deepcopy(res.get('recovered_faults')), 'writer_mode': self.mode,
            'refused_calls': refused_calls_of(res), 'groom_builder': getattr(self.cfg, 'groom_builder', None),
            'start_face': start_face_of(res), 'built': built_of(res), 'library_view': res.get('library_view'),
            'dry_run': getattr(self.cfg, 'dry_run', False),      # 17 Nov: the RunConfig's (never the result's)
            'prereg_sha256': P.PREREG_R3A_SHA256 if self.mode == 'r3a' else None,
            'k_table_sha256': P.K_TABLE_R3A_SHA256 if self.mode == 'r3a' else None,
            'rebuild': rebuild_block(res), 'reward': reward_block(res)}
        return meta

    def check(self, rec, res):
        """The built record's own gates, then the exporter's (raises Refused)."""
        EX = exporter()
        pv = rec['provenance']
        if tuple(pv) != PROVENANCE_KEYS or pv['run_id'] != self.cfg.run_id or pv['model'] != self.cfg.model or \
                pv['seed'] != self.cfg.seed or pv['world'] != self.cfg.world_required:
            raise Refused('fields', 'the provenance is not the run\'s')
        why = evidence_problem(rec, self.mode)
        if why:
            raise Refused('evidence_kind', why)
        why = undo_problem(rec)
        if why:
            raise Refused('undo_unevidenced', why)
        why = private_problem(rec, res)
        if why:
            raise Refused('private', why)
        why = image_problem(image_items(rec), res.get('images'), strict=self.mode == 'r3a')
        if why:
            raise Refused('images', why)
        ok, why = EX.check_fields(rec, self.system_pins)
        if not ok:
            raise Refused('fields', why)
        ok, why = EX.check_undos(rec)
        if not ok:
            raise Refused('undos', why)
        r3a = self.mode == 'r3a'                          # F4 (R2b-2a review): r3a writes by the r3a export's rules
        if r3a and self.hdri_allowed is not None:         # a box: the rule's own inputs are trusted side only
            ok, why = hdris_in_manifest(rec, self.hdri_allowed)
        else:
            ok, why = (EX.check_hdris_r3a if r3a else EX.check_hdris)(rec, self.hdri_entries)
        if not ok:
            raise Refused('hdris', why)
        view, _ = EX.training_view(rec)
        why = EX.r3a_item_problem(view) if r3a else None
        if why:
            raise Refused('fields', why)
        hits = (EX.deny_scan_r3a if r3a else EX.deny_scan)(view)
        if hits:
            raise Refused('deny', f'{hits[0][0]}: {str(hits[0][1])[:40]}')
        why = check_record(rec, self.mode)                # P24c: what the writer writes, check_record accepts
        if why:
            raise Refused('fields', f'check_record: {why}')

    def add(self, res, spec, task, final_front=None):
        """Build, check and write one episode's record: (record, None) when written, (None, reason) when refused.
        Every episode is counted (the R4 audit's denominator); a writer fault (RecordError) is raised. final_front:
        P25's render of the rebuilt submitted scene {'bytes': JPEG q90, 'sha256'} (P24c: required in r3a; S2, 17 Nov:
        in r3a its sha256 must be the result's own, res['final_front']['sha256']).
        """
        with self._lock:
            self.counts['episodes'] += 1
            rc = res.get('recovered_faults') if isinstance(res, dict) else None
            if isinstance(rc, dict) and isinstance(rc.get('n'), int):
                self.counts['recovered_retries'] += rc['n']
                for k, n in (rc.get('kinds') or {}).items():
                    self.counts['recovered_kinds'][str(k)[:32]] = self.counts['recovered_kinds'].get(str(k)[:32], 0) + n
            for k, n in (refused_calls_of(res) or {}).items() if isinstance(res, dict) else ():
                self.counts['refused_calls'][k[:64]] = self.counts['refused_calls'].get(k[:64], 0) + n
            try:
                rec, images = self.build(res, spec, task, final_front)
            except Refused as r:
                self.counts['excluded'][r.reason] = self.counts['excluded'].get(r.reason, 0) + 1
                if r.reason == 'infra':
                    self.counts['infra'] += 1
                if r.reason == 'margin_render':
                    self.counts['margin_views'] += len(res.get('h3_log') or [])
                self._report()
                return None, r.reason
            self._paths_ok()
            for h, b in images.items():
                self._put_image(h, b)
            line = json.dumps(rec, allow_nan=False)
            try:
                fd = os.open(self.records_path, os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW, 0o644)
            except OSError as e:
                raise RecordError(f'{RECORDS_NAME}: cannot open it ({type(e).__name__})') from None
            with os.fdopen(fd, 'w', encoding='utf-8') as f:
                f.write(line + '\n')
                f.flush()
                os.fsync(f.fileno())
            self.counts['written'] += 1
            self._report()
            return rec, None

    def _put_image(self, h, b):
        if sha256(b) != h:
            raise RecordError(f'image {h[:12]}: the bytes changed before the write')
        self._paths_ok()
        path = os.path.join(self.images_dir, f'{h}.{IMAGE_EXT}')
        if os.path.lexists(path):
            if os.path.islink(path) or not os.path.isfile(path):
                raise RecordError(f'image {h[:12]}: the store holds something that is not a plain file')
            with open(path, 'rb') as f:
                if sha256(f.read()) != h:
                    raise RecordError(f'image {h[:12]}: the stored file does not hash to its name')
            self.counts['images_reused'] += 1
            return
        tmp = f'{path}.tmp{os.getpid()}'
        self._create(tmp, b)
        os.replace(tmp, path)
        self.counts['images_written'] += 1

    def report(self):
        """The local report: counts only (no value from a result's private keys), plus the R4 audit's rate."""
        with self._lock:
            return self._report_dict()

    def _report_dict(self):
        c = copy.deepcopy(self.counts)
        c['infra_rate'] = round(c['infra'] / c['episodes'], 6) if c['episodes'] else None
        c.update(run_id=self.cfg.run_id, mode=self.mode, local_only=True)
        return c

    def _report(self):
        tmp = f'{self.report_path}.tmp{os.getpid()}'
        self._create(tmp, json.dumps(self._report_dict(), indent=1, sort_keys=True).encode('utf-8'))
        os.replace(tmp, self.report_path)


# ------------------------------------------------------------------------------------------------ the read side
def load_records(path):
    """The records of one records.jsonl."""
    with open(path, encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def verify_images(rec, run_dir, strict=True):
    """(ok, why): every image the record's turns reference is a plain file images/<sha256>.jpg under run_dir whose
    bytes hash to its name and decode as JPEG to the size the turn states (R2i and L2a read images through this;
    strict=False only for dev records from a Sim2 world, whose stand-in files are smaller than stated). P24c: so is
    meta.runner.final_front's, always to its recorded size."""
    m = rec.get('meta') if isinstance(rec, dict) else None
    ff = m.get(RUNNER_META, {}).get(FINAL_FRONT) if isinstance(m, dict) and isinstance(m.get(RUNNER_META), dict) \
        else None
    if ff is not None and final_front_problem(ff, 'dev'):
        return False, final_front_problem(ff, 'dev')
    items = [(h, size, strict) for h, size in image_items(rec)] + ([(ff['sha256'], ff['size'], True)] if ff else [])
    for h, size, st in items:
        if not (isinstance(h, str) and P.SHA256.fullmatch(h)):
            return False, 'an image item without a sha256'
        p = os.path.join(run_dir, IMAGES_DIR, f'{h}.{IMAGE_EXT}')
        if os.path.islink(p) or not os.path.isfile(p):
            return False, f'image {h[:12]}: missing or not a plain file'
        with open(p, 'rb') as f:
            b = f.read()
        if sha256(b) != h:
            return False, f'image {h[:12]}: the file does not hash to its name'
        try:
            got, fmt = _decoded_size(b)
        except Exception as e:                    # noqa: BLE001
            return False, f'image {h[:12]}: does not decode ({type(e).__name__})'
        if fmt != 'JPEG' or (st and got != list(size or [])):
            return False, f'image {h[:12]}: decodes to {got} {fmt}, the turn states {size}'
    return True, ''


def check_record(rec, mode):
    """A written record's runner-side rules (for R2b-2a's r3a export mode and L2a): the record's keys, the provenance
    allowlist, the evidence kinds, no private key, meta's keys (the S5 allowlist, the writer's 'runner' block and, in
    dev, the exporter's stamp), meta.runner.final_front (P24c: required in r3a), meta.runner's keys and kinds
    (RUNNER_KEYS; P24c from P25's design), and in r3a the licence pin, the groom builder (the 14 Nov must), world
    'real', meta.run 'r3a', a meta.library that starts with 'identity_v21' (S2) and the three R-2 markers exactly as
    r3a_markers states them, meta.runner.built with 'env' (P3's rebase turn), library_view 'r3a' ('full'
    or None in dev; R2g-a's R3a help overlay) and timing.wall_basis WALL_BASIS, the episode's own-time basis (None or
    WALL_BASIS in dev; R2i-a, so L2a can assert own time), and (P25 NIT 2) meta.runner.rebuild with a status
    in REBUILD_STATUSES_R3A ('no_pair' is dev's only), a full episode's reward valid only on status 'ok'. In every
    mode meta.runner.dry_run is True exactly when the run id starts episode.DRY_RUN_PREFIX; a dev record is
    never a dry run's."""
    if not isinstance(rec, dict) or tuple(rec) != RECORD_KEYS:
        return f'a record holds exactly {RECORD_KEYS}'
    pv = rec['provenance']
    if not isinstance(pv, dict) or tuple(pv) != PROVENANCE_KEYS:
        return f'provenance holds exactly {PROVENANCE_KEYS}'
    why = evidence_problem(rec, mode) or private_problem(rec)
    if why:
        return why
    meta = rec['meta']
    if not isinstance(meta, dict) or not isinstance(meta.get(RUNNER_META), dict):
        return f'meta is an object with the writer\'s {RUNNER_META!r} block'
    own = (RUNNER_META, exporter().STAMP_KEY) if mode == 'dev' else (RUNNER_META,)
    why = spec_meta_problem({k: v for k, v in meta.items() if k not in own})
    if why:
        return why
    rb = meta.get(RUNNER_META)
    why = final_front_problem(rb.get(FINAL_FRONT) if isinstance(rb, dict) else None, mode) or runner_meta_problem(rb)
    if why:
        return why
    if rb['dry_run'] != (isinstance(pv['run_id'], str) and pv['run_id'].startswith(E.DRY_RUN_PREFIX)):
        return (f"meta.runner.dry_run is True exactly when the run id starts {E.DRY_RUN_PREFIX!r} (P26b's dry runs; "
                "L2a and R2i-a's production modes refuse dry_run True)")
    if mode == 'r3a':
        if P.pin_problems():
            return 'r3a pins are missing (r3a_pins)'
        if pv['licence_tag'] != P.LICENCE_TAG_R3A or pv['licence_tag'] == P.TEST_TAG:
            return 'the licence tag is not PREREG_R3a\'s'
        if pv['world'] != 'real':
            return "world is not 'real'"
        lib = meta.get('library')
        if meta.get('run') != P.R3A_RUN or not (isinstance(lib, str) and lib.startswith(P.V21_PREFIX)):
            return 'meta.run and meta.library are R3a\'s (R-1; S2: the library starts with identity_v21)'
        why = marker_problem(meta)
        if why:
            return why
        if meta[RUNNER_META]['groom_builder'] != E.GROOM_BUILDER_R3A:
            return f'meta.runner.groom_builder is {E.GROOM_BUILDER_R3A!r} in r3a (the 14 Nov must)'
        sf = meta[RUNNER_META]['start_face']
        if sf is None:
            return ('r3a: meta.runner.start_face is required (the trusted start: {kind, sha256, source, rows_sha256}; '
                    'P24c)')
        if dict(zip(E.START_KINDS, (E.START_SOURCE_CALLS, E.START_SOURCE_PERSON))).get(sf['kind']) != sf['source']:
            return ("r3a: meta.runner.start_face's source is the start's (a pooled-mean start applies start_calls "
                    "rows, a person start its released state; 17 Nov)")
        if 'env' not in (meta[RUNNER_META]['built'] or ()):
            return "r3a: meta.runner.built holds 'env' (the backend builds env: R3A_BUILT; P24c)"
        if meta[RUNNER_META]['library_view'] != E.LIBRARY_VIEW_R3A:
            return "r3a: meta.runner.library_view is 'r3a' (R2g-a's R3a help overlay; P24c)"
        if meta[RUNNER_META]['timing']['wall_basis'] != WALL_BASIS:
            return ("r3a: meta.runner.timing.wall_basis is the episode's own-time basis (codeact_episode.WALL_BASIS; "
                    "R2i-a, so L2a can assert own time)")
        rbd, rwd = meta[RUNNER_META]['rebuild'], meta[RUNNER_META]['reward']
        if rbd is None or rbd['status'] not in REBUILD_STATUSES_R3A:
            return ("r3a: meta.runner.rebuild is required, its status one of "
                    f"{', '.join(REBUILD_STATUSES_R3A)} (P25's final step; NIT 2)")
        kind = rec['task'].get('kind') if isinstance(rec['task'], dict) else None
        if kind == 'full' and rwd is not None and rwd['valid'] is not False and rbd['status'] != 'ok':
            return ("r3a: a full episode's reward is valid only when its rebuild status is 'ok' (a differs or guard "
                    "rebuild fails validity; NIT 2)")
    elif pv['licence_tag'] != P.TEST_TAG:
        return 'a dev record carries the test tag only'
    elif meta[RUNNER_META]['library_view'] not in (None, E.LIBRARY_VIEW_FULL):
        return "a dev record's meta.runner.library_view is 'full' (the r3a view is mode 'r3a''s only)"
    elif meta[RUNNER_META]['timing']['wall_basis'] not in (None, WALL_BASIS):
        return "a dev record's meta.runner.timing.wall_basis is None or the episode's own-time basis (R2i-a)"
    elif meta[RUNNER_META]['dry_run']:
        return "a dev record is never a dry run's (dry_run is mode 'r3a''s only; a dev record carries the stamp)"
    return None
