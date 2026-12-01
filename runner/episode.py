"""The episode runner's core: TS13's step API and the episode loop on the real scene server (M4).

Rulings: TS13's step-API request (r1_codeact/session_protocol.py; R2_RULINGS 15 Nov 02:37 (c), 06:51 item 4); must 1
(own-time wall: 04:46 ruling 1, 15:03, 15:16 Q3); R3a R-5 (instructed undo only), R-10 (one episode per container);
the P24a design note's Q1-Q10 as ruled 16 Nov 09:09 (licence_tag required, no default; the 120 s cell timeout;
score_fn='none' in mode 'dev' only; the Episode shape guard; P6's skin-row fix in the parity test).

What a caller gets (P24b records, P25 submit/reward, P26 target builder and dataset mode, R2h-a's oracle, L3a's
evaluation through the rollout pump):

    cfg = RunConfig(run_id, model, seed, licence_tag, mode='r3a', template='mh:<char>', groom_builder='stable_v1',
                    shot_records={'path': ..., 'sha256': ...}, **<the two gates and the start: P24c's RunConfig fields>)
    ep = StepEpisode(spec, cfg, tok)        # tok: LFM3's tokenizer (chat.Tok or what it wraps)
    ep.begin()                              # a fresh episode process (and worker); setup at turn -1; the opening
    while not ep.done:
        req = ep.next_request()             # None once a stop fired; else messages, max_tokens, stop, n_prompt_tokens
        raw = <the caller's model or oracle>(req)
        ep.act_model(raw, usage=None, gen_s=<the generation call's wall time>)
    res = ep.finish()                       # EpisodeResult (a dict); the process is closed
  run_episode(spec, cfg, policy, tok) is that loop (policy(req, ep) -> raw | (raw, usage)), the oracle's and the
  dataset mode's; RealSource is the rollout pump's source on the real server (evaluation and RL).

One stop implementation. The step API wraps r1_codeact's CodeActEpisode, the one the rollout pump drives, so
generation, evaluation and RL stop by the same rules in e7 Episode.run's order (submitted; a turn without tool-call
markup; the reply's usage over the token cap; the turn cap; the wall cap; before each request the next prompt over the
token cap, over the image limit or past max_model_len). A text caller's reply is tokenized with LFM3's tokenizer and
ends with <|im_end|> (or is cut at max_tokens, finish 'length', as an engine cuts it); its logprobs are NaN.
Wall time is the attempt's own time (must 1, codeact_episode.WALL_BASIS): the tool steps (each cell's round trip to the
episode process) plus the gen_s each act_model is given (run_episode times the policy call). The episode process's
start, the template, the setup, the opening (history, context turns), submit-time scoring and any queueing are
excluded; the real time is recorded as elapsed_s.

The session. RealSession is r2/drive.py's Episode (a verbatim e7 copy, never edited) with the real server behind its
srv and h: its act() parses the markup, runs python(code) cells and submit() exactly as E7 and R2 do, and keeps
turn_log, labels and messages in drive's shapes, so drive.structured_turns and drive.record read it unchanged, and
plans.Script.emit/bind run on it. Only __init__, setup, user, act (wrapped), close and the remote srv/h are the
runner's. Images: every image the model sees (a cell's renders, the target's references) is read from the file the
episode process published, encoded as JPEG q90 (codeact_episode.to_jpeg, D9) and carried by sha256 on its message item
({'type': 'image', 'size', 'sha256'}); the bytes the model saw are the bytes the record keeps. There is no stand-in
image on this path: an item without a known sha256 is refused.

Measures (after 09:09). EpisodeResult['measure_log'] holds each accepted measure's value exactly as the
reply handed to the agent's client carried it (from the S73 log; drive.undo_evidence reads it through
RealSession.world, S59, M4 exit 3's source). 'measure_priv_log' is the server-only privileged log (P12's ctx.log
channel; [] with a stand-in until P12 lands), fetched by its own op, marked under 'privileged', never merged into
measure_log and never in anything the model sees. 'h3_log' (the backend's G26 log of the agent's margin views; for
match: views the reference's camera yaw and pitch; a stand-in [] on a backend without P4's log, the real list on
main since P4, 53ed006) is privileged the same way
(from P4's review); P24b's exporter reads it locally (margin demos are excluded from SFT) and never
exports it. Both logs are paged (one control reply is one 1 MiB wire frame).

Fail closed. A second begin(), a second process on one link, a process seen before, a second open episode in one
runner process while RunConfig.one_episode, a world other than the run's (only scene_server's own Episode on its
BlenderBackend is 'real'), an unresolved reference, a cell label that drifts from the kernel's, a refused setup call, a
failed S73 fetch, and a decoded image whose size differs from the server's on a real world: each refuses or ends the
episode with an 'infra: ...' error, never a model stop. world and licence_tag come from the episode process and the run
config only, never from model or task text.

Review fix round (p24a_review_1027):
  - health (MUST 1): every 'rcell' and 'submit' reply carries worker_ok and the backend's infra_faults; a dead worker or
    any recorded infrastructure fault (e.g. kind 'measure_service') is infra at that turn (act_model raises). Before
    close, RealSession.fetch_final (shared by finish() and the pump's close) reads the logs, 'state' and 'stats': a
    worker that is down or fails 'stats', or any infra or rebuild fault, makes the episode 'infra: ...';
  - submit (MUST 2, re-ruled 16 Nov 14:0x after the final check): scene_proc wraps the backend's rebuild; every
    exception from it, WorkerRefused included, is recorded and the submit turn is infra (the episode is void: error
    set, invalid, no same=False and no score); the note carries a fixed text, never worker text or a path. The model's
    own failed rebuilds are rb['error'] or a program, scene or digest difference (same=False);
  - next_request returns a deep copy (SHOULD 3); an error reply to 'close', a process left in the episode's group,
    and a worker (pid, start time; registered like the process's, required on 'real') still there 10 s after close
    are infra (SHOULD 4); the worker is only watched, never signalled;
  - EpisodeResult carries validity_faults {history_mismatch, harness_errors, internal_errors}; any non-empty one (or
    one that could not be read) sets 'invalid', which P24b's exporter drops on (SHOULD 6). The keys in
    LOCAL_ONLY_KEYS are never exported (NIT 10);
  - mode 'r3a' takes no defaults: the spec's system text and a budget are required, caps overrides are refused and
    act_model needs gen_s (NIT 9); rinfo's budget is recorded in the result;
  - add-ons: 'h3_log' is privileged and local only; the 'close' reply's infra_faults, read after
    Episode.close(), make the episode infra (P12 v3's close-time guard); in mode 'r3a' the episode process refuses to
    start without P12's priv_source wired, and the runner refuses one that reports none (rinfo priv_wired). The
    runner passes its mode to the process (--mode; scene_proc's default is 'r3a').
P24b follow-ups (P24b design note Q5, ruled 17:4x):
  - recovered render retries: the backend's render retry loop (RENDER_RETRIES) records each failed attempt in
    infra_faults, even when a later attempt succeeds. scene_proc logs such an entry as recovered (runner side; the
    backend is unchanged) and leaves it out of the health fields, so a recovered retry is not infra; the result
    carries recovered_faults {n, kinds} (None when the process reported none), which records.py counts for the R4
    audit. An entry that is not exactly a retry of a call that returned stays infra;
  - the measure service: every 'rcell', 'submit', end 'state' and 'close' reply lists the service processes
    seen ([pid, start time]); each new one is registered like the episode process (a second sighting in this runner
    is M4 exit 4), one naming the episode process or its worker is infra, and after close each must be gone within
    SERVICE_GONE_S (a zombie counts as alive; it is only watched, never signalled), else the episode is infra;
  - SIGTERM before the Episode is built is deferred (scene_proc.build_episode), then turned into exit 143 with
    Episode.close() run, so no worker or service is left by a stop in that window.
P24c (the P26a design note's Q2, sections 4-5, as ruled; the P24c brief's items 1-10):
  - the gate before use: a mode 'r3a' RunConfig names two R3a G14 gates, each a table and its report with their
    sha256 pins (people_table*, people_report*: the target people's pass; pool_table*, pool_report*: the pooled
    mean's), and the start face {state, sha256, recipe_sha256} (the pooled mean's stored state and its record's
    shas). Before the episode process starts (r3a_prebegin), the runner checks: the template (mh:<char> or
    topo:r3a_pool_mean, item 10), the spec's meta (the three R-2 markers exactly, person_id, block, the target's
    shas, and adult_table_sha256 / adult_report_sha256 equal to the RunConfig's people pins), every reference (its
    G14 label as shot, a regular file whose JPEG q90 decodes to the stated size), r3a_gate's person check with the
    references' image_sha256 always passed (the sha256 of to_jpeg(file, 90), the bytes the model will see), the
    spec's start_face (r3a_target.start_face_ref's {library, id, sha256}) equal to the run's start, the start state's
    sha256, r3a_gate's pool_mean check and each reference's shot record (r3a_shot_records: the pinned file, the
    row at the reference's image_sha256). A refusal raises (r3a_gate.GateRefused or ValueError) before any process;
  - the start: after the process reports, before the setup, the runner calls the trusted op r3a_start_face with that
    ref (scene_proc), and each reference the opening shows must be the bytes the gate checked (else infra);
  - references may carry 'shot': in mode 'r3a' (p24c_f1, rulings (b1) and the shot records) the G14 label,
    which must equal the image_id (a shot record object in the spec is refused); the runner reads each reference's
    full worker shot record from the run's pinned shot_records file (the one file per run that prep collects from the
    released references' rows: plan.json → job → RunConfig; keyed by the published file's image_sha256;
    r3a_shot_records) and hands it to the episode process as the reference's shot, so
    match:<ref> and S57 run as P4 designed. In mode 'dev' a shot record object passes as given. A record never
    reaches a message or a record;
  - the end state's refused_calls (face.start_from and face.fit_measured, refused in mode 'r3a') is in the result;
  - (P3's rebase turn) mode 'r3a''s episode process builds scene_server/backend.R3A_BUILT (P3's: env
    built; scene_proc reads it, the runner never imports backend); right after rinfo the runner refuses a backend that
    built without 'env' or another set than the R3A_BUILT rinfo reports (built_problem), and the result's 'built' is
    the backend's own set;
  - (R2g-a's R3a help overlay) the episode's server serves the library view 'r3a' (proto/chargen_r3a as
    lib/chargen) in mode 'r3a' and 'full' otherwise; rinfo's view must be that, and the result carries it.
"""
import copy
import hashlib
import importlib
import importlib.util
import io
import math
import os
import shutil
import stat
import sys
import tempfile
import threading
import time

from . import link as L
from . import r3a_gate as GATE
from . import r3a_markers as MARKERS
from . import r3a_pins as PINS

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
R1C = os.path.join(ROOT, 'r1_codeact')
R2_DIR = os.path.join(ROOT, 'design', 'primitives', 'r2')
if R1C not in sys.path:
    sys.path.insert(0, R1C)
import chat as C  # noqa: E402  (r1_codeact)
import codeact_episode as CE  # noqa: E402

MODES = ('r3a', 'dev')
WORLDS = ('real', 'sim2', 'test')
KINDS = ('full', 'small')
SPEC_KEYS = {'task_id', 'kind', 'family', 'form', 'template', 'refs', 'setup', 'opening', 'max_turns', 'budget',
             'system', 'meta', 'start_face', 'start_state', 'start_seed'}
REF_KEYS = {'image_id', 'view', 'size', 'file'}
REF_PRIVATE = {'shot'}                  # P24c: the shot (r3a: the G14 label; the record never in a message or a record)
# P24c (the 17 Nov ruling): the target table's sha256 of the reference file (P26a's r3a_render stripped it once on the
# laptop at render time); required in mode 'r3a', where the file is published verbatim after this check
REF_OPTIONAL = {'image_sha256', 'light_noted'}      # light_noted (Round A): False where the task gives no light
# P24c item 1: the two gates' RunConfig fields (all required in mode 'r3a', none in 'dev'): (path field, pin field)
GATE_FIELDS = (('people_table', 'people_table_sha256'), ('people_report', 'people_report_sha256'),
               ('pool_table', 'pool_table_sha256'), ('pool_report', 'pool_report_sha256'))
START_KEYS = ('state', 'sha256', 'recipe_sha256')
# p24c_f1 (17 Nov rulings): RunConfig.shot_records {path, sha256} pins the run's shot records file (the one file per run
# that prep collects from the released references' rows, plan.json → job → RunConfig; whoever writes it writes this
# form, else every r3a episode refuses), one row per published reference: exactly SHOT_ROW_KEYS, image_sha256 the sha256
# of the published (stripped) file, shot its G14 label, record the worker's full shot record (img['shot'], JSON as is).
# A record must be one match:<ref> replays (SHOT_RECORD_VERSION and every SHOT_RECORD_NEED key:
# scene_server/prim/camera.py's RECORD_VERSION and MATCH_NEED, copied here because the runner never imports
# scene_server; a test pins the copies) and carry the scale compare_shape reads (measure/shape_body._scale:
# projection.mm_per_px_face_ctr > 0 and res [w, h] > 0).
SHOT_RECORDS_KEYS = ('path', 'sha256')
# p24c_f2: a row nests at most SHOT_ROW_DEPTH objects and lists (the row 1, its record 2): a worker record nests a few
# levels, and a deeper row would break the copies the runner makes of it (copy.deepcopy recurses) with no fixed text.
SHOT_ROW_DEPTH = 32
SHOT_ROW_KEYS = ('image_sha256', 'person_id', 'shot', 'record')
SHOT_RECORD_VERSION = 'shot_m1_v1'
SHOT_RECORD_NEED = ('version', 'view_dir', 'camera', 'camera10', 'held', 'wb', 'ev', 'ev_meter', 'eps', 'ev_offset',
                    'ev_clipped', 'light', 'shot_key', 'kelvin_applied', 'blender_temperature_k', 'blender_tint',
                    'env_spec', 'env_spec_sha256', 'world_kind', 'reference_k', 'colour_model', 'env_version',
                    'mh_env_commit')
R3A_TEMPLATE_RULE = ("mode 'r3a' runs on mh:<character folder> only (P24c item 10; 17 Nov: counted R3a is mh-only, "
                     "topo stays for dev and tests)")
# P24c (the 14 Nov must; R3a is a generator run making R3 data): the groom builder a run names, exactly this in mode
# 'r3a' (no default); recorded as meta.runner.groom_builder. R3a builds no hair, so P16's R6 gate never fires and the
# runner never imports hairlib.
GROOM_BUILDER_R3A = 'stable_v1'
# P24c fix round: a dry run (P26b's 18 Nov laptop run) is a mode 'r3a' run whose id starts DRY_RUN_PREFIX,
# made with RunConfig(dry_run=True); the id and the flag always agree (RunConfig refuses either alone, check_record a
# record where they differ). Recorded as meta.runner.dry_run, which replaces any not_for_training stamp on a dry record
# (the exporter refuses stamps at any depth); L2a and R2i-a's production modes refuse dry_run True.
DRY_RUN_PREFIX = 'r3a-dry-'
# P24c (P3's rebase turn): default_built() stays unchanged, so pinned start documents don't move; mode
# 'r3a''s episode process builds scene_server/backend.R3A_BUILT (P3: default_built of the mh template plus 'env'),
# which rinfo reports next to the backend's own set; the record carries the backend's own set as meta.runner.built.
R3A_ENV_TEXT = "mode 'r3a': the episode's backend was not built with 'env' (R3A_BUILT; P3's rebase ruling, 17 Nov)"
R3A_BUILT_REPORT_TEXT = ("mode 'r3a': the episode process reports no backend.R3A_BUILT (rinfo 'r3a_built': distinct "
                         "part names, sorted, 'env' among them)")
# P24c (R2g-a's R3a help overlay, approved 17 Nov): the library view the episode's server copies as lib/chargen ('r3a':
# proto/chargen_r3a, set by scene_proc in mode 'r3a' only; 'full' otherwise), checked from rinfo and recorded as
# meta.runner.library_view.
LIBRARY_VIEW_R3A, LIBRARY_VIEW_FULL = 'r3a', 'full'
R3A_START_OP = 'r3a_start_face'         # scene_proc's trusted op
# P24c (R2g-a): an r3a episode starts from the run's pooled mean (T-START) or from the task's own person face
# (P26a's small_start): the spec's start_face is that face's ref {library identity_v21, id, sha256}; a person start
# also names its state file (start_state). The record carries meta.runner.start_face {kind, sha256}.
START_POOL_MEAN, START_PERSON = 'pool_mean', 'person'
START_KINDS = (START_POOL_MEAN, START_PERSON)
# P24c (agreed with R2g-a): the trusted start is the whole R3a start: the start face, then the start rows as one
# trusted transaction before the model's first turn (scene_proc.r3a_start_face; never an agent tool). A full task
# starts from the pooled mean and the draws of Episode.start_calls(start_seed, task_id, calls, built), calls the
# spec's setup rows (the draws they leave; the setup rows run after, as the setup; the spec's start_seed: an int in
# 0..2^64-1, full tasks only); a small task from its own person's released state (r3a_target.character_rows +
# env_rows + camera_rows of the person's record, read from the block folder by the runner, never from the spec). The
# record's meta.runner.start_face gains source and rows_sha256 (R2g-a's canonical setup_sha256 of the rows applied).
START_SOURCE_CALLS, START_SOURCE_PERSON = 'start_calls', 'person'
START_SOURCES = (START_SOURCE_CALLS, START_SOURCE_PERSON)
KIND_START = {'full': (START_POOL_MEAN, START_SOURCE_CALLS), 'small': (START_PERSON, START_SOURCE_PERSON)}
START_SEED_END = 2 ** 64
OPENING_KEYS = ('user', 'history', 'context')
JPEG_QUALITY = 90                       # D9: the episode's codec, the bytes SFT decodes and evaluation encodes
CELL_TIMEOUT_S = 120.0                  # api.json: 120 s wall time per cell; drive.CELL_TIMEOUT_S (09:09)
PRIV_RULE = ("local only: no export carries these keys. measure_priv_log is server-only (P12's ctx.log channel, S59), "
             "never in model-visible text and never merged into measure_log (whose values are the agent-visible reply "
             "values only); h3_log (P4 G26) holds the reference's camera yaw and pitch for match: views, likewise never "
             "model-visible nor merged; scene.template holds MetaHuman template numbers; scene.stats.details holds the worker's "
             "refusal details (tracebacks, paths); validity_faults holds internal texts")


class InfraError(RuntimeError):
    """The infrastructure failed (episode process, wire, an image file, the S73 fetch): never the model's error."""


FINAL_STATUSES = ('ok', 'no_pair', 'differs', 'guard', 'infra', 'harness')
FINAL_SUMMARY_KEYS = ('version', 'status', 'differs_in', 'guard', 'front_why', 'shot_sha256', 'recovered_renders',
                      'n_rebuilds', 'pair_worker')
LOOK_MODES = ('neutral', 'measured')


class FinalPlan:
    """P25: what the final step takes from the run (ruled 16 Nov 22:0x, items 2, 4, 6, 8; the target table approved
    16 Nov 22:5x and its API ruled 17 Nov 00:2x: P26a part 3's runner/r3a_target_table.py).
    eval_shot  (path, sha256) of the pinned R3a eval shot (serverlib/data/r3a_eval_shot.json); in mode 'r3a' the
               sha256 must be r3a_pins.EVAL_SHOT_R3A_SHA256, and None there refuses (the pin waits for P3's manifest).
    targets    (path, sha256) of P26a's target table (<block_dir>/target_table.json; its sha256 pinned in the run's
               privileged inputs, never in the spec), or None for a run without full episodes. Opened ONLY as
               r3a_target_table.TargetTable(path, sha256), which checks the sha before parsing and then the whole
               table, its draw manifest and the state files; a refusal is ValueError (the run does not start).
    look_mode  S_look's mode: runner/reward.S_LOOK_MODE unless given ('measured': P13's compare_colour, ruled 17 Nov
               02:0x; 'neutral' is ruling 4's fallback).
    The eval shot file is loaded here once (review SHOULD 3): submit.load_eval_shot checks its bytes against the
    sha256 given and its shape, so a bad file refuses the plan (ValueError) before any episode runs; the episode
    process loads and checks it again at the final step.
    A full episode's target (target_of): TargetTable.row_for_refs(the sha256 of each reference file the episode
    published, in ref order: published_ref_shas), TargetTable.check_meta(row, the spec meta: face_state_sha256 and
    recipe_sha256), P25's own row_problems, then submit.bundle_of(row, TargetTable.registry(row)). Any refusal is
    HarnessError (the run stops). Ref bytes (ruled 17 Nov 00:2x): in mode r3a the canonical reference bytes
    are pngstrip.strip's output, made once at render time (r3a_render strips before hashing, so image_sha256 is the
    stripped bytes' sha256) and published verbatim (P24c's publish path); the lookup hashes the published bytes."""

    def __init__(self, eval_shot, targets=None, look_mode=None):
        from . import reward as R
        self.eval_shot = {'path': eval_shot[0], 'sha256': eval_shot[1]}
        self.look_mode = R.S_LOOK_MODE if look_mode is None else look_mode
        if self.look_mode not in LOOK_MODES:
            raise ValueError(f'FinalPlan: look_mode is one of {LOOK_MODES}')
        if not (isinstance(eval_shot[0], str) and isinstance(eval_shot[1], str) and len(eval_shot[1]) == 64):
            raise ValueError('FinalPlan: eval_shot is (path, sha256)')
        from . import submit as SUB
        try:
            SUB.load_eval_shot(eval_shot[0], eval_shot[1])
        except SUB.HarnessFault as e:            # the run does not start
            raise ValueError(f'FinalPlan: the eval shot was refused ({e.kind})') from None
        self.table, self.targets_sha256 = None, None
        if targets is not None:               # (stdlib only: no BLAS pin, so no r3a_module; see its docstring)
            from .r3a_target_table import TargetTable, TargetTableRefused
            path, want = targets
            try:
                self.table = TargetTable(path, want)
            except TargetTableRefused as e:      # the run does not start
                raise ValueError(f'FinalPlan: the target table was refused ({str(e)[:160]})') from None
            self.targets_sha256 = want

    def problems(self, mode):
        out = []
        if mode == 'r3a':
            pin = PINS.EVAL_SHOT_R3A_SHA256
            if pin is None:
                out.append('the R3a eval shot is not pinned (EVAL_SHOT_R3A_SHA256; P3\'s manifest first)')
            elif self.eval_shot['sha256'] != pin:
                out.append('the eval shot is not the pinned R3a eval shot')
        return out

    def target_of(self, refs, meta, session_root):
        """The final step's target bundle (runner/submit.py TARGET_KEYS) of a full episode, from its published
        references (rinfo's refs, in order) and its spec meta (the class docstring). HarnessError when the table
        has no row for them, the row is not the spec meta's, or P25 cannot use the row."""
        from .r3a_target_table import TargetTableRefused
        from . import submit as SUB
        if self.table is None:
            raise HarnessError('P25: a full episode needs the target table (FinalPlan targets=)')
        shas = published_ref_shas(refs, session_root)
        try:
            row = self.table.row_for_refs(shas)
        except TargetTableRefused as e:
            raise HarnessError(f'P25: the target table has no row for this episode\'s references ({str(e)[:80]})') \
                from None
        try:
            self.table.check_meta(row, meta)
        except TargetTableRefused as e:
            raise HarnessError(f'P25: the target row is not the spec meta\'s ({str(e)[:80]})') from None
        bad = SUB.row_problems(row)
        if bad:
            raise HarnessError('P25: the target row cannot be used: ' + '; '.join(bad)[:200])
        try:
            bundle = SUB.bundle_of(row, self.table.registry(row))
        except ValueError as e:
            raise HarnessError(f'P25: {e}') from None
        bad = SUB.target_problems(bundle)
        if bad:
            raise HarnessError('P25: the target bundle: ' + '; '.join(bad)[:200])
        return bundle


def published_ref_shas(refs, session_root):
    """The sha256 of each reference file the episode published (rinfo's refs), in ref order: the bytes as published
    (verbatim). Each file must be a regular file under the session root (not a link), else InfraError."""
    rr = os.path.realpath(session_root or '')
    shas = []
    for r in refs or []:
        p = r.get('path') if isinstance(r, dict) else None
        rp = os.path.realpath(p or '')
        if not p or os.path.islink(p) or not rp.startswith(rr + os.sep) or not os.path.isfile(rp):
            raise InfraError('infra: a published reference is not a regular file in the episode\'s session folder')
        with open(rp, 'rb') as f:
            shas.append(sha256(f.read()))
    return shas


# The result's keys no export carries (P24b's exporter excludes them): the server-only measure log (S59), the backend's
# h3_log (P4 G26: for match: views the reference's camera yaw and pitch), the template's
# frame numbers (MetaHuman-derived), the worker's refusal details (tracebacks with paths), the validity faults' texts.
LOCAL_ONLY_KEYS = ('measure_priv_log', 'h3_log', 'scene.template', 'scene.stats.details', 'validity_faults',
                   'reward_priv')            # P25: e_start, e_final (mm), S_look and the inputs: never in a record
PRIV_FETCH_TEXT = 'infra: the privileged measure log could not be fetched'
H3_FETCH_TEXT = 'infra: the privileged h3 log could not be fetched'
UNWIRED_RUNNER_TEXT = "infra: mode 'r3a': the episode process has no privileged measure log wired (priv_source)"


def infra_fault_text(faults, where):
    kinds = sorted({str(f.get('kind', '?'))[:32] if isinstance(f, dict) else '?' for f in faults})
    return f'infra: the backend recorded {len(faults)} infrastructure fault(s) by {where} ({", ".join(kinds)[:120]})'


def infra(e):
    s = str(e)
    return s if s.startswith('infra: ') else f'infra: {type(e).__name__}: {s[:400]}'


# ------------------------------------------------------------------------------------------------ r2 drive
_R2 = {}


def load_r2(r2_dir=R2_DIR):
    """r2's drive and plans by path (r2/__init__.py's recipe; never an e7/ module). drive's import activates r2_inputs
    (its sys.path rule and the LFM3 tokenizer and template md5s) and runs its no-E7 guard."""
    if 'drive' in _R2:
        return _R2['drive'], _R2['plans']
    r2_dir = os.path.abspath(r2_dir)
    have = sys.modules.get('r2')
    if have is not None:
        if os.path.realpath(os.path.dirname(getattr(have, '__file__', '') or '')) != os.path.realpath(r2_dir):
            raise RuntimeError(f"another r2 package is loaded ({getattr(have, '__file__', None)}), not {r2_dir}")
    else:
        spec = importlib.util.spec_from_file_location('r2', os.path.join(r2_dir, '__init__.py'),
                                                      submodule_search_locations=[r2_dir])
        mod = importlib.util.module_from_spec(spec)
        sys.modules['r2'] = mod
        try:
            spec.loader.exec_module(mod)
        except BaseException:
            sys.modules.pop('r2', None)
            raise
    drive = importlib.import_module('r2.drive')
    plans = importlib.import_module('r2.plans')
    if R1C not in sys.path:
        raise RuntimeError(f'r2_inputs dropped {R1C} from sys.path: runner/, r1_codeact/ and r2/ sit in one tree')
    _R2['drive'], _R2['plans'] = drive, plans
    return drive, plans


# ------------------------------------------------------------------------------------------------ the run config
class HarnessError(RuntimeError):
    """P24c (the 17 Nov ruling): the harness's own inputs disagree with their pins: a reference file whose bytes are not
    the target table's image_sha256 (the runner's check before any process, or the episode process's own check when it
    publishes the file verbatim). Not infra and not the model's: the episode never opens. P25: the run's own input to
    the final step is wrong (the eval shot, the target table, a target the authority refuses, S_look's mode, a start
    record the start document does not hold): not a void episode either; the run stops."""


class RunConfig:
    """What a run fixes for every episode. licence_tag has no default (ruled 16 Nov 09:09: R3a's value is
    PREREG_R3a's; tests use a test-only tag that P24b's exporter mode refuses). mode 'r3a' needs world 'real' and one
    episode per runner process, and the R3a pins (r3a_pins.pin_problems() empty: P24b fix round N2, so no
    episode runs before P24b's RecordWriter could start); 'dev' runs Sim2 or test worlds for dry runs and tests.
    dry_run (a bool, default False) is True exactly when run_id starts DRY_RUN_PREFIX, in mode 'r3a' only
    (P26b's R3a dry runs; recorded as meta.runner.dry_run)."""

    def __init__(self, run_id, model, seed, licence_tag, mode='r3a', world_required='real', template=None, budget=None,
                 threads=2, device='CPU', nice=None, python=None, env=None, base_dir=None, one_episode=True,
                 entry=L.SCENE_PROC, start_timeout=L.START_TIMEOUT_S, op_timeout=L.OP_TIMEOUT_S,
                 close_timeout=L.CLOSE_TIMEOUT_S, people_table=None, people_table_sha256=None, people_report=None,
                 people_report_sha256=None, pool_table=None, pool_table_sha256=None, pool_report=None,
                 pool_report_sha256=None, start_face=None, groom_builder=None, dry_run=False, shot_records=None):
        self.run_id, self.model, self.seed, self.licence_tag = run_id, model, seed, licence_tag
        self.mode, self.world_required, self.template, self.budget = mode, world_required, template, budget
        self.threads, self.device, self.nice, self.python, self.env = threads, device, nice, python, env
        self.base_dir, self.one_episode, self.entry = base_dir, one_episode, entry
        self.start_timeout, self.op_timeout, self.close_timeout = start_timeout, op_timeout, close_timeout
        self.people_table, self.people_table_sha256 = people_table, people_table_sha256      # P24c: the gates
        self.people_report, self.people_report_sha256 = people_report, people_report_sha256
        self.pool_table, self.pool_table_sha256 = pool_table, pool_table_sha256
        self.pool_report, self.pool_report_sha256 = pool_report, pool_report_sha256
        self.start_face = dict(start_face) if isinstance(start_face, dict) else start_face
        self.groom_builder = groom_builder
        self.dry_run = dry_run
        self.shot_records = dict(shot_records) if isinstance(shot_records, dict) else shot_records    # p24c_f1
        probs = self.problems()
        if probs:
            raise ValueError('RunConfig: ' + '; '.join(probs))

    def problems(self):
        out = []
        for k in ('run_id', 'model', 'licence_tag'):
            v = getattr(self, k)
            if not isinstance(v, str) or not v.strip():
                out.append(f'{k} is a non-empty string (no default)')
        if not isinstance(self.seed, int) or isinstance(self.seed, bool):
            out.append('seed is an int')
        if self.mode not in MODES:
            out.append(f'mode {self.mode!r}: one of {MODES}')
        if self.world_required not in WORLDS:
            out.append(f'world_required {self.world_required!r}: one of {WORLDS}')
        if self.mode == 'r3a':
            if self.world_required != 'real':
                out.append("mode 'r3a' runs on the real server only (world_required 'real'; ruling C7)")
            if not self.one_episode:
                out.append("mode 'r3a' runs one episode per container (R-10)")
            out += [f"mode 'r3a': {p}" for p in PINS.pin_problems()]   # P24b N2: no box time before a writer can exist
            for path, pin in GATE_FIELDS:                               # P24c item 1: two gates, four fields each
                v, h = getattr(self, path), getattr(self, pin)
                if not (isinstance(v, (str, os.PathLike)) and os.fspath(v)):
                    out.append(f"mode 'r3a': {path} is the path of the R3a G14 file (no default)")
                if not PINS._sha(h):
                    out.append(f"mode 'r3a': {pin} is its sha256 pin (no default)")
            sf = self.start_face
            if not (isinstance(sf, dict) and set(sf) == set(START_KEYS) and isinstance(sf['state'], str) and
                    os.path.isabs(sf['state']) and PINS._sha(sf['sha256']) and PINS._sha(sf['recipe_sha256'])):
                out.append(f"mode 'r3a': start_face is the pooled mean's {{state (an absolute path), sha256, "
                           f"recipe_sha256}} (no default)")
            if self.template is not None and r3a_template_problem(self.template):
                out.append(R3A_TEMPLATE_RULE)
            if not (isinstance(self.groom_builder, str) and self.groom_builder == GROOM_BUILDER_R3A):
                out.append(f"mode 'r3a': groom_builder is {GROOM_BUILDER_R3A!r} (the 14 Nov must; no default)")
            sr = self.shot_records
            if not (isinstance(sr, dict) and set(sr) == set(SHOT_RECORDS_KEYS) and isinstance(sr['path'], str) and
                    os.path.isabs(sr['path']) and PINS._sha(sr['sha256'])):
                out.append("mode 'r3a': shot_records is the R3a shot records file's {path (an absolute path), "
                           "sha256} (p24c_f1; no default)")
        else:
            out += [f"{k} is mode 'r3a''s only" for f in GATE_FIELDS for k in f if getattr(self, k) is not None]
            if self.start_face is not None:
                out.append("start_face is mode 'r3a''s only")
            if self.shot_records is not None:
                out.append("shot_records is mode 'r3a''s only")
            if self.groom_builder is not None and not (isinstance(self.groom_builder, str) and self.groom_builder):
                out.append('groom_builder is None or a builder name')
        if self.budget is not None and (not isinstance(self.budget, int) or self.budget < 1):
            out.append('budget is a positive int or None')
        if type(self.dry_run) is not bool:
            out.append('dry_run is a bool (default False)')
        elif self.dry_run != (isinstance(self.run_id, str) and self.run_id.startswith(DRY_RUN_PREFIX)):
            out.append(f"dry_run is True exactly when run_id starts {DRY_RUN_PREFIX!r} (a dry run's id and flag agree)")
        elif self.dry_run and self.mode != 'r3a':
            out.append("dry_run is mode 'r3a''s only (a dev record carries the not_for_training stamp instead)")
        return out

    def run(self):
        """The record's run fields, from this config only (never from model or task text; M4 exit 9's source)."""
        return {'run_id': self.run_id, 'model': self.model, 'seed': self.seed, 'licence_tag': self.licence_tag,
                'mode': self.mode}


def spec_problems(spec):
    """An episode spec's shape (P26 and R2g fill it): unknown keys are refused, never ignored."""
    out = []
    if not isinstance(spec, dict):
        return ['a spec is a dict']
    extra = sorted(set(spec) - SPEC_KEYS)
    if extra:
        out.append(f'unknown spec keys {extra}')
    if not isinstance(spec.get('task_id'), str) or not spec.get('task_id'):
        out.append('task_id is a non-empty string')
    if spec.get('kind') not in KINDS:
        out.append(f'kind is one of {KINDS}')
    if spec.get('form', 'code') != 'code':
        out.append("form is 'code' (R2 and R3 train CodeAct only)")
    mt = spec.get('max_turns')
    if mt is not None and (not isinstance(mt, int) or isinstance(mt, bool) or mt < 1):
        out.append('max_turns is a positive int')
    for c in spec.get('setup') or []:
        if not (isinstance(c, dict) and set(c) == {'name', 'args'} and isinstance(c['name'], str) and
                isinstance(c['args'], dict)):
            out.append(f'a setup call is {{name, args}}: {str(c)[:80]}')
    op = spec.get('opening')
    if not isinstance(op, list) or not op:
        out.append('opening is a non-empty list of {user | history | context} steps')
    else:
        for s in op:
            if not (isinstance(s, dict) and len(s) == 1 and next(iter(s)) in OPENING_KEYS):
                out.append(f'an opening step is one of {OPENING_KEYS}: {str(s)[:80]}')
        if not any('user' in s for s in op if isinstance(s, dict)):
            out.append('the opening holds at least one user turn')
    for r in spec.get('refs') or []:
        if not (isinstance(r, dict) and REF_KEYS <= set(r) and not set(r) - REF_KEYS - REF_PRIVATE - REF_OPTIONAL
                and (('shot' not in r) or isinstance(r['shot'], dict) or r['shot'] == r['image_id'])
                and (('image_sha256' not in r) or PINS._sha(r['image_sha256']))
                and r.get('light_noted', False) is False):
            keys = sorted(str(k)[:20] for k in r)[:8] if isinstance(r, dict) else type(r).__name__
            out.append(f'a reference is {{image_id, view, size, file}}, an optional shot (its G14 label, the '
                       f'image_id; or a shot record object in dev) and an optional image_sha256 (keys {keys})')
    sysd = spec.get('system')
    if sysd is not None and not (isinstance(sysd, dict) and set(sysd) == {'text', 'sha256'}):
        out.append('system is {text, sha256}')
    sf = spec.get('start_face')
    if sf is not None and not (isinstance(sf, dict) and set(sf) == {'library', 'id', 'sha256'}
                               and all(isinstance(v, str) for v in sf.values())):
        out.append('start_face is a face ref {library, id, sha256} (r3a_target.start_face_ref or P26a\'s small_start)')
    ss = spec.get('start_state')
    if ss is not None and not (isinstance(ss, str) and ss):
        out.append("start_state is a person start's state file path")
    if 'start_seed' in spec:                # P24c: a full task's start draws (Episode.start_calls)
        v = spec['start_seed']
        if spec.get('kind') != 'full':
            out.append("start_seed is a full task's only (a small task starts from its person's released state)")
        elif not (type(v) is int and 0 <= v < START_SEED_END):
            out.append('start_seed is an int in 0..2^64-1')
    return out


def r3a_template_problem(tpl):
    """P24c item 10, as ruled 17 Nov: None for mh:<character folder> (no face state); else the rule's text (any topo
    template, topo:r3a_pool_mean included: counted R3a is mh-only)."""
    kind, sep, arg = str(tpl).partition(':')
    if kind == 'mh' and sep and arg.strip():
        return None
    return R3A_TEMPLATE_RULE


def _sha_file(path):
    with open(path, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


R3A_BLAS_ENV = ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')
_R3A_IMPORT_LOCK = threading.Lock()


def r3a_module(name):
    """runner.r3a_faces or runner.r3a_target, imported without leaving their BLAS pins in this process's environment.
    Both set OPENBLAS/OMP/MKL_NUM_THREADS=1 at import (for their own CLIs), and the runner's later children (a trainer's
    model server, a screening tool) must not inherit one BLAS thread from an r3a episode (P24c review SHOULD 4): the
    three variables are put back as they were, set or unset, as before P24c imported these modules here."""
    with _R3A_IMPORT_LOCK:
        saved = {k: os.environ.get(k) for k in R3A_BLAS_ENV}
        try:
            return importlib.import_module(f'{__package__}.{name}')
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v


def rows_sha256(rows):
    """The start rows' sha256 in R2g-a's canonical form (r3a_target.setup_sha256): [{name, args}] as
    json.dumps(sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False), UTF-8."""
    import json
    return hashlib.sha256(json.dumps(rows, sort_keys=True, separators=(',', ':'), ensure_ascii=False,
                                     allow_nan=False).encode('utf-8')).hexdigest()


def start_rows_ok(rows):
    """True when rows is a start-row list as the trusted op applies it: [{name (str), args (dict)}]."""
    return isinstance(rows, list) and all(isinstance(x, dict) and set(x) == {'name', 'args'} and
                                          isinstance(x['name'], str) and isinstance(x['args'], dict) for x in rows)


def person_start_rows(path, start, meta):
    """A small task's start rows: its person's released state, read from the block folder by this trusted
    path, never from the spec: r3a_target.character_rows + env_rows + camera_rows of the shot small_start uses (its
    default ref), from the person's own target.json beside the state file (path, already checked against the start's
    sha256). The folder is checked as small_start reads it (check_block_dir: the stop marker, a finished clean draw,
    the person's manifest row, target.json and state.json at the pinned face sha256), and the record must be this
    person's: its face ref the start ref, its block and recipe the spec meta's. Returns (rows, rows_sha256)."""
    import inspect
    TGT = r3a_module('r3a_target')
    real = os.path.realpath(path)
    pdir = os.path.dirname(real)
    bdir = os.path.dirname(pdir)
    try:
        rec, row = TGT.block_record(bdir, start['id'])
        TGT.check_block_dir(bdir, start['id'], rec)
    except (TGT.TargetError, OSError, ValueError, KeyError, TypeError) as e:
        raise ValueError(f"mode 'r3a': the person start's block folder refuses ({type(e).__name__}: "
                         f"{str(e)[:160]})") from None
    if os.path.basename(real) != 'state.json' or row.get('dir') != os.path.basename(pdir):
        raise ValueError("mode 'r3a': start_state is not the person's state.json in its block folder")
    m = rec.get('meta') if isinstance(rec.get('meta'), dict) else {}
    if (rec.get('face') or {}).get('ref') != dict(start) or rec.get('block') != meta['block'] or \
            m.get('recipe_sha256') != meta['recipe_sha256'] or m.get('face_state_sha256') != start['sha256']:
        raise ValueError("mode 'r3a': the block's record is not this person start's (face ref, block, recipe)")
    ref = inspect.signature(TGT.small_start).parameters['ref'].default
    shot = next((x for x in rec.get('shots') or [] if isinstance(x, dict) and x.get('ref') == ref), None)
    try:
        if shot is None:
            raise TGT.TargetError(f'no shot {ref}')
        rows = TGT.character_rows(rec) + TGT.env_rows(rec['env']['record']) + TGT.camera_rows(shot)
    except (TGT.TargetError, KeyError, TypeError, ValueError) as e:
        raise ValueError(f"mode 'r3a': the person's record gives no start rows ({type(e).__name__}: "
                         f"{str(e)[:160]})") from None
    return rows, rows_sha256(rows)


def r3a_prebegin(spec, cfg):
    """P24c items 1, 2, 7, 10 (mode 'r3a'), before the episode process starts: the template, the spec's meta and
    start, the references, and both gates (see the module docstring). The start is the run's pooled mean or the task's
    own person face (R2g-a: its state file, start_state, and the people gate's check of that face). Each reference's
    file must hash to its image_sha256 (the target table's; the 17 Nov ruling: it is published verbatim), else
    HarnessError; the people gate gets those file sha256s. Returns {'images':
    {image_id: the sha256 of the JPEG q90 the model will see}, 'start': the start ref, 'kind': START_POOL_MEAN or
    START_PERSON, 'person': None or the person face {id, state, sha256, recipe_sha256, block} for scene_proc's
    registry, 'start_rows': the rows the trusted start applies after the face: {source 'start_calls', seed,
    episode_id, calls} for a full task (the pooled mean; the spec's start_seed, task_id and setup rows: scene_proc
    applies the draws start_calls returns after those calls), {source 'person', rows,
    rows_sha256} for a small one (person_start_rows: the person's released state from its block folder), 'shots':
    {image_id: its shot record} (p24c_f1: r3a_shot_records)}. A full task
    starts from the pooled mean and names its references; a small task starts from its own person and names none
    (P26a's ruling 2). Raises r3a_gate.GateRefused (the gates) or ValueError."""
    F = r3a_module('r3a_faces')                 # P26a part 2: the pooled mean's library and id
    tpl = spec.get('template') or cfg.template
    if r3a_template_problem(tpl):
        raise ValueError(R3A_TEMPLATE_RULE)
    meta = spec.get('meta')
    if not isinstance(meta, dict):
        raise ValueError("mode 'r3a': the spec's meta is r3a_target.release_target's (an object)")
    for k, want in (('library', MARKERS.library()), ('run', MARKERS.RUN), ('sampler', MARKERS.SAMPLER)):
        if meta.get(k) != want:
            raise ValueError(f"mode 'r3a': the spec's meta.{k} is not r3a_markers' (R-2)")
    for k in ('person_id', 'block'):
        if not (isinstance(meta.get(k), str) and meta[k]):
            raise ValueError(f"mode 'r3a': the spec's meta names no {k} (the gate's person check)")
    for k in ('face_state_sha256', 'recipe_sha256'):
        if not PINS._sha(meta.get(k)):
            raise ValueError(f"mode 'r3a': the spec's meta.{k} is not a sha256")
    if meta.get('adult_table_sha256') != cfg.people_table_sha256 or \
            meta.get('adult_report_sha256') != cfg.people_report_sha256:
        raise ValueError("mode 'r3a': the spec's adult_table_sha256 / adult_report_sha256 are not the run's people "
                         "gate pins")
    refs = spec.get('refs') or []
    if spec.get('kind') == 'full' and not refs:
        raise ValueError("mode 'r3a': a full task names its target's references (refs)")
    if spec.get('kind') != 'full' and refs:      # P26a's ruling 2: small tasks hand out no reference image
        raise ValueError("mode 'r3a': a small task hands out no reference image (P26a's ruling 2)")
    images, files = {}, {}
    for r in refs:
        rid = str(r['image_id'])[:40]
        if isinstance(r.get('shot'), dict):      # p24c_f1, ruling (b1): the record comes from the pinned file only
            raise ValueError(f"mode 'r3a': reference {rid}'s shot is a record object; in R3a it is the G14 label "
                             f"and the record comes from the run's shot_records (ruling (b1))")
        if r.get('shot') != r['image_id']:
            raise ValueError(f"mode 'r3a': reference {rid}'s shot is not its G14 label, the image_id (ruling (b1))")
        if not isinstance(r['image_id'], str) or r['image_id'] in images or not isinstance(r['file'], str) or \
                os.path.islink(r['file']) or not os.path.isfile(r['file']):
            raise ValueError(f"mode 'r3a': reference {rid} is repeated or not a regular file")
        if not PINS._sha(r.get('image_sha256')):
            raise ValueError(f"mode 'r3a': reference {rid} names no image_sha256 (the target table's sha256 of its "
                             f"file)")
        with open(r['file'], 'rb') as f:
            data = f.read()
        if sha256(data) != r['image_sha256']:   # the 17 Nov ruling: published verbatim, so the bytes are the pin
            raise HarnessError(f"mode 'r3a': reference {rid}'s file is not its image_sha256 (the target table's; "
                               f"published verbatim)")
        files[r['image_id']] = r['image_sha256']
        try:
            from PIL import Image
            src = Image.open(io.BytesIO(data))
            src.load()
            _b, h, im, _x = CE.to_jpeg(src, quality=JPEG_QUALITY)      # the bytes the model sees (put_file's)
        except Exception as e:                    # noqa: BLE001 - any decoder failure refuses the episode
            raise ValueError(f"mode 'r3a': reference {rid} does not decode ({type(e).__name__})") from None
        if not (isinstance(r['size'], list) and list(im.size) == list(r['size'])):
            raise ValueError(f"mode 'r3a': reference {rid} decodes to {list(im.size)}, not its stated size "
                             f"(the real world's strict size rule)")
        images[r['image_id']] = h
    people = GATE.Gate(cfg.people_table, cfg.people_table_sha256, cfg.people_report, cfg.people_report_sha256)
    prow = people.check(
        GATE.PERSON, {'person_id': meta['person_id'], 'block': meta['block'], 'face_sha256': meta['face_state_sha256'],
                      'recipe_sha256': meta['recipe_sha256'], 'image_sha256': [files[r['image_id']] for r in refs]})
    for r in refs:              # P24c review SHOULD 2: each image was screened as this reference (its G14 shot label,
        screened = {x.get('shot') for x in prow.get('shots') or []      # the ref name), as admit_release requires
                    if isinstance(x, dict) and x.get('image_sha256') == files[r['image_id']]
                    and x.get('verdict') == GATE.PASS}
        if screened != {r['image_id']}:
            raise ValueError(f"mode 'r3a': reference {r['image_id'][:40]}'s image was not screened as that reference "
                             f"(its G14 row's shot; r3a_target.admit_release's rule)")
    shots = r3a_shot_records(cfg, refs, meta['person_id'])     # p24c_f1: each reference's record, by its file
    sf = cfg.start_face                         # the run's pooled mean: always served (the laptop's topo template)
    try:
        same = _sha_file(sf['state']) == sf['sha256']
    except OSError:
        same = False
    if not same:
        raise ValueError("mode 'r3a': the start state file is missing or does not match its sha256")
    GATE.Gate(cfg.pool_table, cfg.pool_table_sha256, cfg.pool_report, cfg.pool_report_sha256).check(
        GATE.POOL_MEAN, {'face_sha256': sf['sha256'], 'recipe_sha256': sf['recipe_sha256'], 'image_sha256': []})
    start = spec.get('start_face')
    if not (isinstance(start, dict) and set(start) == {'library', 'id', 'sha256'} and
            start['library'] == F.LIBRARY_NAME and isinstance(start['id'], str) and PINS._sha(start['sha256'])):
        raise ValueError(f"mode 'r3a': the spec's start_face is a face ref {{library {F.LIBRARY_NAME}, id, sha256}}")
    person = None
    want_kind, source = KIND_START[spec.get('kind')]      # 17 Nov: full -> the pooled mean, small -> the person
    if (start['id'] == F.POOL_MEAN_FACE) != (want_kind == START_POOL_MEAN):
        raise ValueError(f"mode 'r3a': a {spec['kind']} task starts from "
                         f"{'the pooled mean' if want_kind == START_POOL_MEAN else 'its own person'} (17 Nov ruling)")
    if start['id'] == F.POOL_MEAN_FACE:
        if start['sha256'] != sf['sha256']:
            raise ValueError("mode 'r3a': the spec's start_face is not the run's pooled-mean start "
                             "(r3a_target.start_face_ref)")
        if spec.get('start_state') is not None:
            raise ValueError("mode 'r3a': start_state names a person start's state file only")
        kind = START_POOL_MEAN
    else:
        if start['id'] != meta['person_id']:
            raise ValueError("mode 'r3a': a person start is the task's own person (meta.person_id)")
        path = spec.get('start_state')
        if not (isinstance(path, str) and os.path.isabs(path)) or os.path.islink(path) or not os.path.isfile(path):
            raise ValueError("mode 'r3a': a person start names its state file (start_state: an absolute path to a "
                             "regular file)")
        try:
            same = _sha_file(path) == start['sha256']
        except OSError:
            same = False
        if not same:
            raise ValueError("mode 'r3a': the person start's state file does not match its sha256")
        people.check(GATE.PERSON, {'person_id': meta['person_id'], 'block': meta['block'],
                                   'face_sha256': start['sha256'], 'recipe_sha256': meta['recipe_sha256'],
                                   'image_sha256': []})
        person = {'id': start['id'], 'state': path, 'sha256': start['sha256'], 'recipe_sha256': meta['recipe_sha256'],
                  'block': meta['block']}
        kind = START_PERSON
    if source == START_SOURCE_CALLS:
        seed = spec.get('start_seed')
        if not (type(seed) is int and 0 <= seed < START_SEED_END):
            raise ValueError("mode 'r3a': a full task names its start_seed (an int in 0..2^64-1; R2g-a's spec)")
        rows = {'source': source, 'seed': seed, 'episode_id': spec['task_id'],
                'calls': copy.deepcopy(list(spec.get('setup') or []))}
    else:
        got, h = person_start_rows(person['state'], start, meta)
        rows = {'source': source, 'rows': got, 'rows_sha256': h}
    return {'images': images, 'start': dict(start), 'kind': kind, 'person': person, 'start_rows': rows,
            'shots': shots}


def r3a_shot_records(cfg, refs, person_id):
    """p24c_f1 (17 Nov rulings (b1) and the shot records): {image_id: the reference's full worker shot record}, read
    from the run's pinned shot_records file (RunConfig.shot_records {path, sha256}: the one file per run that prep
    collects from the released references' rows, keyed by the published file's image_sha256). The file is read once
    (_read_pinned: its own realpath, a regular file, opened without following a link) and its bytes must hash to the
    pin; every line is one JSON object of exactly SHOT_ROW_KEYS whose image_sha256 no other line repeats, with no key
    repeated in any object (p24c_f2), nesting at most SHOT_ROW_DEPTH, a str person_id and shot and a record that
    shot_record_problem admits. Each reference needs the row at its image_sha256 with its own label (shot == the
    image_id) and the task's person. Raises ValueError with fixed texts (a line number or a reference id, never a
    record value: a record holds the lighting the agent never sees)."""
    import json
    sr = cfg.shot_records
    raw = _read_pinned(sr['path'])                   # p24c_f2: read once; these bytes are hashed and parsed
    if raw is None or sha256(raw) != sr['sha256']:
        raise ValueError("mode 'r3a': the shot records file is missing or does not match its sha256 pin")
    try:
        lines = raw.decode('utf-8').split('\n')
    except UnicodeDecodeError:
        lines = None
    if lines is None or lines[-1] != '':
        raise ValueError("mode 'r3a': the shot records file is not UTF-8 JSON lines, each ending in a newline")
    rows = {}
    for n, line in enumerate(lines[:-1], 1):
        try:                                         # p24c_f2: a key repeated in any object, or too deep for json
            row = json.loads(line, object_pairs_hook=_unique_keys)
        except (ValueError, RecursionError):
            row = None
        if row is not None and _depth(row, SHOT_ROW_DEPTH) > SHOT_ROW_DEPTH:      # p24c_f2
            row = None
        if not (isinstance(row, dict) and set(row) == set(SHOT_ROW_KEYS) and PINS._sha(row['image_sha256'])
                and row['image_sha256'] not in rows and isinstance(row['person_id'], str)
                and isinstance(row['shot'], str) and shot_record_problem(row['record']) is None):
            raise ValueError(f"mode 'r3a': shot records line {n} is not {{image_sha256 (once in the file), person_id, "
                             f"shot, record}} with a record that match:<ref> replays and compare_shape scales")
        rows[row['image_sha256']] = row
    out = {}
    for r in refs:
        rid = r['image_id'][:40]
        row = rows.get(r['image_sha256'])
        if row is None:
            raise ValueError(f"mode 'r3a': reference {rid} has no row in the run's shot records (by its image_sha256)")
        if row['shot'] != r['image_id']:
            raise ValueError(f"mode 'r3a': reference {rid}'s shot record is labelled for another reference")
        if row['person_id'] != person_id:
            raise ValueError(f"mode 'r3a': reference {rid}'s shot record is another person's (meta.person_id)")
        out[r['image_id']] = copy.deepcopy(row['record'])
    return out


def shot_record_problem(rec):
    """None when rec is a shot record that match:<ref> replays (backend._match_record: SHOT_RECORD_VERSION and every
    SHOT_RECORD_NEED key) and compare_shape scales (shape_body._scale: projection.mm_per_px_face_ctr > 0 and res, two
    numbers > 0; finite here), else what is wrong (key names only, never a value)."""
    if not isinstance(rec, dict) or rec.get('version') != SHOT_RECORD_VERSION:
        return f'not a {SHOT_RECORD_VERSION} record'
    miss = [k for k in SHOT_RECORD_NEED if k not in rec]
    if miss:
        return f'lacks {miss[:4]}'
    proj, res = rec.get('projection'), rec.get('res')
    v = proj.get('mm_per_px_face_ctr') if isinstance(proj, dict) else None
    if not (_positive(v) and isinstance(res, list) and len(res) == 2 and all(_positive(x) for x in res)):
        return 'no scale (projection.mm_per_px_face_ctr and res)'
    return None


def _positive(x):
    try:
        return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x > 0
    except OverflowError:                            # p24c_f2: an int too large for a float is not a scale
        return False


def _read_pinned(path):
    """p24c_f2: the bytes of the file at path, read once, or None unless path is its own realpath (absolute, no
    symlink in any component, no . or ..), opens without following a link or blocking (O_NOFOLLOW, O_NONBLOCK: a
    link swapped in after the realpath check, a FIFO) and is a regular file (not a FIFO or a device)."""
    try:
        if os.path.realpath(path) != path:
            return None
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except (OSError, ValueError):
        return None
    with os.fdopen(fd, 'rb') as f:
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                return None
            return f.read()
        except OSError:
            return None


def _unique_keys(pairs):
    """p24c_f2: json's object_pairs_hook: an object whose key repeats raises ValueError (json keeps the last one, so
    another reader of the same pinned bytes could see another person or label)."""
    keys = [k for k, _ in pairs]
    if len(set(keys)) != len(keys):
        raise ValueError('a repeated key')
    return dict(pairs)


def _depth(x, cap):
    """p24c_f2: how deep x nests objects and lists (x itself 1; a scalar 0), counted without recursion and only up to
    cap + 1."""
    deepest, todo = 0, [(x, 1)]
    while todo:
        v, d = todo.pop()
        if isinstance(v, (dict, list)):
            if d > cap:
                return d
            deepest = max(deepest, d)
            todo.extend((c, d + 1) for c in (v.values() if isinstance(v, dict) else v))
    return deepest


def episode_refs(refs, pre):
    """The references as the episode process gets them (its refs.json; p24c_f1): in mode 'r3a' (pre: r3a_prebegin's)
    each reference's shot is its pinned record in place of the label; in 'dev' a record object passes as given and a
    label (no record behind it) is left out."""
    out = []
    for r in refs:
        r = dict(r)
        if pre is not None:
            r['shot'] = copy.deepcopy(pre['shots'][r['image_id']])
        elif not isinstance(r.get('shot'), dict):
            r.pop('shot', None)
        out.append(r)
    return out


def sha256(b):
    return hashlib.sha256(b).hexdigest()


# ------------------------------------------------------------------------------------------------ images
class ImageStore:
    """The images the model sees, content-addressed: sha256 -> (JPEG bytes, sha256, PIL decoded from them, 'jpg') (the
    tuple CodeActEpisode keeps). Shared by the sessions of a source; each session releases its own at close."""

    def __init__(self):
        self._d, self._n, self._lock = {}, {}, threading.Lock()

    def put_file(self, path, root, stated=None, strict=True):
        """A published file (inside the episode's session root) -> its JPEG q90 tuple, stored. strict: the decoded
        size must be the server's stated size (a real render's file is its stated size)."""
        rp, rr = os.path.realpath(path), os.path.realpath(root)
        if not rp.startswith(rr + os.sep) or os.path.islink(path) or not os.path.isfile(rp):
            raise InfraError(f'infra: an image file outside the episode\'s session folder or not a regular file')
        from PIL import Image
        with open(rp, 'rb') as f:
            im = Image.open(io.BytesIO(f.read()))
            im.load()
        t = CE.to_jpeg(im, quality=JPEG_QUALITY)
        if strict and stated is not None and list(t[2].size) != [int(x) for x in stated]:
            raise InfraError(f'infra: an image decodes to {list(t[2].size)}, not the server\'s {list(stated)}')
        with self._lock:
            self._d.setdefault(t[1], t)
            self._n[t[1]] = self._n.get(t[1], 0) + 1
        return self._d[t[1]]

    def resolve(self, item):
        """CodeActEpisode's image source: a message item -> its stored tuple. No stand-in: an item without a stored
        sha256 is refused."""
        h = item.get('sha256') if isinstance(item, dict) else None
        if not h:
            raise ValueError(f'an image item without sha256: the real server has no stand-in images '
                             f'({str(item)[:80]})')
        with self._lock:
            t = self._d.get(h)
        if t is None:
            raise ValueError(f'image {h[:12]}... is not in the store')
        return t

    def release(self, shas):
        with self._lock:
            for h in shas:
                n = self._n.get(h, 0) - 1
                if n <= 0:
                    self._n.pop(h, None)
                    self._d.pop(h, None)
                else:
                    self._n[h] = n

    def __len__(self):
        return len(self._d)


# ------------------------------------------------------------------------------------------------ the session
_OPEN = set()                            # sessions open in this runner process
_OPEN_LOCK = threading.Lock()


class _RemoteServer:
    """What drive.Episode reads from its srv, answered by the episode process."""

    def __init__(self, link):
        self.link = link
        self.closed = False
        self._calls = None
        self._priv = None
        self._h3 = None
        self.submit_errors = []
        self.fault = None                   # the first infrastructure fault seen inside a turn (drive swallows some)
        self.services = []                  # (pid, start time) of each measure service the process reported
        self.own = ()                       # identities a service may never have: the episode process, its worker

    def note_services(self, r, where):
        """P24a final check follow-up: every rcell, submit, state and close reply lists the episode's
        measure service identities ([[pid, start time]]; P12's service runs in its own session, so the link's group
        sweep never sees it). A new one is registered like the worker's (an identity seen before in this runner is
        refused: M4 exit 4) and waited for after close (RealSession.close; never signalled). A reply without the list,
        a malformed entry, or an identity that is the episode process's or its worker's is an infrastructure fault."""
        lst = r.get('measure_services') if isinstance(r, dict) else None
        if not isinstance(lst, list):
            raise self.set_fault(f'infra: the {where} reply lists no measure services')
        for x in lst:
            if not (isinstance(x, list) and len(x) == 2 and all(type(v) is int and v > 0 for v in x)):
                raise self.set_fault(f'infra: the {where} reply holds a malformed measure service identity')
            i = tuple(x)
            if i in self.services:
                continue
            if i in self.own or i[0] in {o[0] for o in self.own}:
                raise self.set_fault(f'infra: the {where} reply names the episode process or its worker as the '
                                     f'measure service')
            try:
                L.SceneLink._register(i)
            except L.LinkError:
                raise self.set_fault(f'infra: the measure service {i} was seen before in this runner (M4 exit 4)') \
                    from None
            self.services.append(i)

    def set_fault(self, text):
        if self.fault is None:
            self.fault = text
        return InfraError(self.fault)

    def submit(self):
        """Episode's submit (through scene_proc's wrap). drive's _submit catches every exception and records a failed
        rebuild (the model's outcome), so an infrastructure fault is also kept in self.fault, which RealSession.act
        raises after the turn: a rebuild that could not run (any exception, WorkerRefused included: re-ruled 16 Nov
        14:0x) or a submit op that raised in the episode process."""
        try:
            r = self.link.call('submit')
        except L.RemoteError as e:
            self.closed = True
            self.submit_errors.append(str(e).split(':', 2)[1].strip()[:60] if ':' in str(e) else 'error')
            raise self.set_fault('infra: the episode process raised at submit') from None
        self.closed = True
        if not (isinstance(r, dict) and isinstance(r.get('rebuild_faults'), list)
                and isinstance(r.get('worker_ok'), bool) and isinstance(r.get('infra_faults'), list)):
            raise self.set_fault('infra: the submit reply came back malformed')
        self.note_services(r, 'submit')
        if r['rebuild_faults']:             # ruled 16 Nov: a rebuild that could not run is infra at the submit turn
            raise self.set_fault('infra: the rebuild could not run '
                                 f'({", ".join(sorted(set(map(str, r["rebuild_faults"]))))[:120]})')
        if not r['worker_ok']:
            raise self.set_fault('infra: the scene worker is down after submit')
        if r['infra_faults']:
            raise self.set_fault(infra_fault_text(r['infra_faults'], 'submit'))
        return r['text'], r['same'], r['note']

    def _pages(self, op, key, what, **kw):
        """Every entry of a paged op (scene_proc.page): (entries, the first reply). The total must hold across pages
        and each page must move on; anything else is an infrastructure fault."""
        out, off, total, first = [], 0, None, None
        while True:
            r = self.link.call(op, offset=off, **kw)
            if not (isinstance(r, dict) and isinstance(r.get(key), list) and isinstance(r.get('total'), int)
                    and (total is None or r['total'] == total)):
                raise InfraError(f'infra: {what} came back malformed')
            first = first or r
            total = r['total']
            out += r[key]
            nxt = r.get('next')
            if nxt is None:
                if off + len(r[key]) != total:
                    raise InfraError(f'infra: {what}: the last page ends at {off + len(r[key])}, not {total}')
                break
            if not isinstance(nxt, int) or isinstance(nxt, bool) or nxt != off + len(r[key]) or nxt <= off:
                raise InfraError(f'infra: {what}: page offset {nxt!r} after {len(r[key])} entries at {off}')
            off = nxt
        if len(out) != total:
            raise InfraError(f'infra: {what}: {len(out)} entries for a total of {total}')
        return out, first

    def calls(self, final=False):
        if self._calls is not None:
            return self._calls
        c = {'accepted': self._pages('calls', 'items', 'the S73 call log', part='accepted')[0],
             'log': self._pages('calls', 'items', "the server's render log", part='log')[0]}
        if final:
            self._calls = c
        return c

    @property
    def accepted(self):
        return self.calls()['accepted']

    @property
    def log(self):
        return self.calls()['log']

    @property
    def n_render(self):
        return int(self.link.call('state')['n_render'])

    @property
    def used(self):
        return self.link.call('state')['used']

    @property
    def doc(self):
        raise AttributeError('the real server\'s document lives in the episode process; the runner never reads it '
                             '(family checks read the server\'s logged replies: P25 / R2g)')

    def priv(self, final=False):
        """The server-only privileged measure log (P12's ctx.log channel, S59; a stand-in until P12 lands): its own op
        and its own key, never merged into the S73 log or anything the model sees."""
        if self._priv is not None:
            return self._priv
        try:                                # a fixed text: no remote exception text (it may hold a privileged value)
            entries, first = self._pages('privlog', 'entries', 'the privileged measure log')
        except (L.LinkError, L.RemoteError, InfraError):
            raise InfraError(PRIV_FETCH_TEXT) from None
        if first.get('privileged') is not True:
            raise InfraError(PRIV_FETCH_TEXT)
        p = {'privileged': True, 'standin': first.get('standin'), 'entries': entries}
        if final:
            self._priv = p
        return p

    def h3(self, final=False):
        """The backend's h3_log (P4 G26: the agent's margin views; for match: views the reference's camera yaw and
        pitch). Privileged like the measure log: its own op and key, never in anything the model sees."""
        if self._h3 is not None:
            return self._h3
        try:
            entries, first = self._pages('h3log', 'entries', 'the h3 log')
        except (L.LinkError, L.RemoteError, InfraError):
            raise InfraError(H3_FETCH_TEXT) from None
        if first.get('privileged') is not True:
            raise InfraError(H3_FETCH_TEXT)
        h = {'privileged': True, 'standin': first.get('standin'), 'entries': entries}
        if final:
            self._h3 = h
        return h

    def close(self):
        pass


class _RemoteWorld:
    """What drive reads from its episode's world on the real server: the measure log (drive.undo_evidence, S59), from
    the S73 log's measure entries (each with the value the server replied). Nothing else of a world exists here."""

    def __init__(self, srv):
        self.srv = srv

    @property
    def measure_log(self):
        return [{'tx': e['tx'], 'name': e['name'], 'kw': copy.deepcopy(e['kwargs']), 'value': copy.deepcopy(e['value'])}
                for e in self.srv.accepted if 'value' in e]


class _RemoteHarness:
    """drive's CodeHarness, with the kernel in the episode process: 'rcell' runs a cell and returns the kernel's label,
    which must be the one predicted here (drive's turn labels and the S73 log's turns depend on it)."""
    form = 'code'

    def __init__(self, link, res, srv):
        self.link, self._res, self.srv = link, res, srv
        self.n = 0
        self.harness_errors = []
        self.opening = False                # P25 NIT 1: True while open_session acts the opening's context turns

    def next_label(self):
        return f'cell {self.n + 1}'

    def cell(self, code):
        want = self.next_label()
        self.n += 1
        r = self.link.call('rcell', code=code, **({'opening': True} if self.opening else {}))
        if not isinstance(r, dict) or r.get('label') != want:
            raise self.srv.set_fault(f'infra: the kernel labelled the cell {(r or {}).get("label")!r}, not {want!r}')
        if not isinstance(r.get('worker_ok'), bool) or not isinstance(r.get('infra_faults'), list):
            raise self.srv.set_fault('infra: the cell reply has no worker health (worker_ok, infra_faults)')
        self.srv.note_services(r, want)
        if not r['worker_ok']:              # review MUST 1: a dead worker is infra at this turn, not refusals after
            raise self.srv.set_fault(f'infra: the scene worker is down after {want}')
        if r['infra_faults']:               # ruled 16 Nov: any recorded infrastructure fault (e.g. measure_service)
            raise self.srv.set_fault(infra_fault_text(r['infra_faults'], want))
        return self._res(r['text'], bool(r['ok']), r.get('images') or [])


_CLASS = {}


def session_class(D):
    """RealSession: drive.Episode on the real server (made once per loaded drive: drive is loaded by path)."""
    if id(D) in _CLASS:
        return _CLASS[id(D)]

    class RealSession(D.Episode):
        """r2/drive.py's Episode with the episode process behind srv and h (see the module docstring)."""

        def __init__(self, link, info, form, kind, task_id, store, system_text, strict_images):
            # drive.Episode.__init__'s attributes, by name (tests check the list against drive's source)
            self.form, self.kind, self.task_id = form, kind, task_id
            self.srv = _RemoteServer(link)
            self.world = _RemoteWorld(self.srv)
            self.h = _RemoteHarness(link, D._res, self.srv)
            self.messages = [{'role': 'system', 'content': system_text}]
            self.turn_log, self.cells, self.requests, self.labels = [], [], [], {}
            self.n_model_turns, self.stop, self.last_outs = 0, None, []
            self.submitted, self.rebuild_ok, self.same, self.submit_text, self.export_text = \
                False, None, None, None, None
            self.t0, self.wall_s, self.tokens = None, 0.0, None
            self.history_tokens = self.final_tokens = None
            self.history_mismatch = []
            self.guard = None
            # the runner's own
            self.link, self.info, self.store, self.strict_images = link, info, store, strict_images
            self.world_label = info['world']
            self.root = info['session_root']
            self.refs = {r['image_id']: r for r in info['refs']}
            self.shas = []
            self.closed = False
            self.close_error = None
            self.worker_ident = None          # (pid, /proc start time) of the episode's scene worker (open_session)
            self.final_state = self.final_stats = None
            self.gated = None                 # P24c (r3a): {image_id: sha256} of the references the gate checked
            self.start_ref = None             # P24c (r3a): the start face r3a_start_face loaded
            self.start_source = self.start_rows_sha256 = None     # 17 Nov: the start rows it applied
            self.start_kind = None            # its kind: START_POOL_MEAN or START_PERSON
            # P25: the final step (final()), its plan, the start face's snapshot and the rebuild pair's worker
            self.final_plan = self.final_mode = self.target = None
            self.final_out = self.final_error = None
            self.start_info = None
            self.pair_workers = []

        # ---- images
        def _image(self, pub):
            t = self.store.put_file(pub.get('path') or '', self.root, pub.get('size'), self.strict_images)
            self.shas.append(t[1])
            return t

        def _resolve(self, content):
            if not isinstance(content, list):
                return content
            out = []
            for it in content:
                if isinstance(it, dict) and it.get('type') == 'image':
                    rid = it.get('ref')
                    if set(it) != {'type', 'ref'} or rid not in self.refs:
                        raise InfraError(f'infra: an image item names no published reference ({str(it)[:80]})')
                    pub = self.refs[rid]
                    t = self._image(pub)
                    if self.gated is not None and self.gated.get(rid) != t[1]:      # P24c: the bytes the gate read
                        raise InfraError(f'infra: reference {str(rid)[:40]} is not the image the R3a gate checked')
                    out.append({'type': 'image', 'size': list(pub['size']), 'sha256': t[1]})
                else:
                    out.append(copy.deepcopy(it))
            return out

        def user(self, content):
            self.messages.append({'role': 'user', 'content': self._resolve(content)})

        def start_face(self, ref, kind, rows):
            """P24c (r3a): the trusted op r3a_start_face (scene_proc) with the episode's start ref (the pooled mean or
            the task's person face), before the setup and the agent: that face loaded on the empty document, then
            the start rows (rows: r3a_prebegin's start_rows, also in the --r3a file) as one trusted
            transaction, all logged at turn -1. The reply must name the start ref (also as 'ref'), the rows' source,
            the rows exactly as applied ([{name, args}]) and their rows_sha256 (for a person start, the sha256 the
            runner read from the block, so the rows it read). A refusal refuses the episode."""
            try:
                r = self.link.call(R3A_START_OP, ref=dict(ref))
            except L.RemoteError as e:
                raise RuntimeError(f'{R3A_START_OP} refused: {str(e)[:300]}') from None
            if not (isinstance(r, dict) and {k: r.get(k) for k in ('library', 'face', 'sha256', 'kind')} ==
                    {'library': ref['library'], 'face': ref['id'], 'sha256': ref['sha256'], 'kind': kind}):
                raise RuntimeError(f'{R3A_START_OP}: the episode process loaded another face than the start ref')
            got, applied = r.get('rows_sha256'), r.get('rows')
            if r.get('ref') != dict(ref):
                raise RuntimeError(f'{R3A_START_OP}: the episode process loaded another face than the start ref')
            # rows_sha256(applied) != got also refuses a got that is no sha256 (the separate check went)
            if r.get('source') != rows['source'] or not start_rows_ok(applied) or \
                    rows_sha256(applied) != got or \
                    (rows['source'] == START_SOURCE_PERSON and got != rows['rows_sha256']):
                raise RuntimeError(f'{R3A_START_OP}: the episode process applied other start rows than the run\'s '
                                   f'({rows["source"]}; 17 Nov)')
            self.start_ref, self.start_kind = dict(ref), kind
            self.start_source, self.start_rows_sha256 = rows['source'], got
            return r

        def setup(self, calls):
            """The task's start calls: one silent transaction labelled 'setup' (turn -1), through the control endpoint
            (drive's setup, on the episode process). A refused call or an undone commit refuses the episode."""
            if not calls:
                return
            self.link.call('begin', label='setup')
            for c in calls:
                r = self.link.call('call', name=c['name'], kw=dict(c['args']))
                if not isinstance(r, dict) or 'error' in r:
                    self.link.call('end', ok=False)
                    raise RuntimeError(f'setup call refused: {c["name"]}: {(r or {}).get("error")}')
            e = self.link.call('end', ok=True)
            if not (isinstance(e, dict) and e.get('ok') is True):
                raise RuntimeError(f'the setup did not commit: {str((e or {}).get("notes"))[:300]}')

        def act(self, raw, role='assistant', results=None, keep_live=False):
            if self.closed:
                raise RuntimeError('act() on a closed session')
            if self.link.failed:
                raise InfraError(f'infra: the episode link failed earlier ({self.link.failed[:200]})')
            n0 = len(self.messages)
            try:
                rec = super().act(raw, role, results=results, keep_live=keep_live)
            except InfraError:
                raise
            except (L.LinkError, L.RemoteError) as e:
                raise InfraError(infra(e)) from e
            if self.link.failed:              # drive's submit catches every exception: a dead link is still infra
                raise InfraError(f'infra: the episode link failed during the turn ({self.link.failed[:200]})')
            if self.srv.fault:                # a fault drive swallowed (submit) or a cell's worker health
                raise InfraError(self.srv.fault)
            if role != 'probe':
                tools = self.messages[n0 + 1:]
                if len(tools) != len(self.last_outs):
                    raise InfraError(f'infra: {len(tools)} tool messages for {len(self.last_outs)} call outcomes')
                for j, (m, r) in enumerate(zip(tools, self.last_outs)):
                    if not r['images']:
                        continue
                    items = [x for x in m['content'] if x.get('type') == 'image']
                    if len(items) != len(r['images']):
                        raise InfraError('infra: the tool message\'s images differ from the call\'s')
                    for k, (it, pub) in enumerate(zip(items, r['images'])):
                        h = self._image(pub)[1]
                        it['sha256'] = h
                        rec['calls'][j]['result']['images'][k]['sha256'] = h
            return rec

        def server_calls(self):
            try:
                return super().server_calls()
            except (L.LinkError, L.RemoteError) as e:
                raise InfraError(infra(e)) from e

        def model_renders(self):
            try:
                return super().model_renders()
            except (L.LinkError, L.RemoteError) as e:
                raise InfraError(infra(e)) from e

        def start_record(self):
            """P25: the trusted start as the runner records it (meta.runner.start_face's form, records.start_face_of:
            {kind, sha256, source, rows_sha256}) for the 'final' op's start check, or None when the episode has no
            trusted start (dev). P24c's start_face() set its fields after r3a_start_face committed; the record is
            keyed on the start rows' sha256, so a start with no library face (start_ref None: a dev template's own
            face, decision 6) still sends its rows' record."""
            if self.start_rows_sha256 is None:
                return None
            return {'kind': self.start_kind, 'sha256': (self.start_ref or {}).get('sha256'),
                    'source': self.start_source, 'rows_sha256': self.start_rows_sha256}

        def start_snapshot(self):
            """P25: the episode process evaluates the start face (after the opening, before the model's first
            turn): e_start's face. In mode 'r3a' a full episode whose start face cannot be evaluated is infra."""
            try:
                r = self.link.call('p25start')
            except (L.LinkError, L.RemoteError) as e:
                raise InfraError(infra(e)) from e
            if not (isinstance(r, dict) and isinstance(r.get('taken'), bool)):
                raise InfraError('infra: the start face reply came back malformed')
            self.start_info = {'taken': r['taken'], 'why': r.get('why')}
            return self.start_info

        def final(self):
            """P25: the final step, once (memoized; the pump's score and fetch_final both come here): {'summary',
            'priv', 'front'}. Not submitted: nothing runs (summary None). The episode process re-checks equality,
            applies the guard, renders the eval-shot front on the kept pair and, for kind 'full', computes e_start,
            e_final and S_look against the target. 'infra' raises InfraError (the episode is void); 'harness' raises
            HarnessError (the run stops)."""
            if self.final_error is not None:
                raise self.final_error
            if self.final_out is not None:
                return self.final_out
            plan = self.final_plan
            if plan is None:
                raise RuntimeError('final(): this session has no final plan (P25)')
            if not self.submitted:
                self.final_out = {'summary': None, 'priv': None, 'front': None}
                return self.final_out
            try:
                self.final_out = self._final(plan)
            except (InfraError, HarnessError) as e:
                self.final_error = e
                raise
            return self.final_out

        def _final(self, plan):
            target = copy.deepcopy(self.target) if self.kind == 'full' else None
            if self.kind == 'full' and target is None:
                raise HarnessError(f'P25: no target for full task {self.task_id!r}')
            try:
                r = self.link.call('final', kind=self.kind, same=self.same is True, target=target,
                                   eval_shot=dict(plan.eval_shot), look_mode=plan.look_mode, mode=self.final_mode,
                                   start=self.start_record())
            except (L.LinkError, L.RemoteError) as e:
                raise InfraError(infra(e)) from e
            if not (isinstance(r, dict) and r.get('status') in FINAL_STATUSES and isinstance(r.get('worker_ok'), bool)
                    and isinstance(r.get('infra_faults'), list)):
                raise InfraError('infra: the final step\'s reply came back malformed')
            self.srv.note_services(r, 'the final step')
            pw = r.get('pair_worker')
            if pw is not None:
                if not (isinstance(pw, list) and len(pw) == 2 and all(type(v) is int and v > 0 for v in pw)):
                    raise InfraError('infra: the final step named a malformed rebuild-pair worker')
                i = tuple(pw)
                if i in self.srv.own or i[0] in {o[0] for o in self.srv.own}:
                    raise InfraError('infra: the final step named the episode process or its worker as the pair\'s')
                try:
                    L.SceneLink._register(tuple(pw))
                except L.LinkError:
                    raise InfraError('infra: the rebuild pair\'s worker was seen before in this runner') from None
                self.pair_workers.append(i)
            if r['status'] == 'harness':
                raise HarnessError(f'P25: the final step refused its inputs ({str(r.get("fault"))[:40]})')
            if r['status'] == 'infra':
                raise InfraError(f'infra: the final step could not run ({str(r.get("fault"))[:40]})')
            if not r['worker_ok']:
                raise InfraError('infra: the scene worker is down after the final step')
            if r['infra_faults']:
                raise InfraError(infra_fault_text(r['infra_faults'], 'the final step'))
            summary = {k: copy.deepcopy(r.get(k)) for k in FINAL_SUMMARY_KEYS}
            front = None
            if r.get('front') is not None:
                f = r['front']
                front = self._front(f.get('path') if isinstance(f, dict) else None,
                                    f.get('size') if isinstance(f, dict) else None)
                front['shot'] = r.get('shot_sha256')
            elif r['status'] == 'ok' and r.get('front_why') != 'refused':
                raise InfraError('infra: the final step reported ok with no front and no refusal')
            priv = copy.deepcopy(r.get('priv')) if self.kind == 'full' else None
            if self.kind == 'full' and r['status'] == 'ok' and not isinstance(priv, dict):
                raise InfraError('infra: the final step of a full episode returned no reward terms')
            return {'summary': summary, 'priv': priv, 'front': front}

        def _front(self, path, size):
            """The final front file (in the session's runner-only folder): JPEG q90 bytes (the episode's codec), its
            sha256 and size; strict: the decoded size must be the stated one."""
            rp, rr = os.path.realpath(path or ''), os.path.realpath(self.root)
            if not path or not rp.startswith(rr + os.sep) or os.path.islink(path) or not os.path.isfile(rp):
                raise InfraError('infra: the final front is not a regular file in the episode\'s session folder')
            from PIL import Image
            try:                                  # review NIT 2: a front that does not decode is infra, never a crash
                with open(rp, 'rb') as fh:
                    im = Image.open(io.BytesIO(fh.read()))
                    im.load()
                b, h, dec, _ = CE.to_jpeg(im, quality=JPEG_QUALITY)
            except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as e:
                raise InfraError(f'infra: the final front does not decode ({type(e).__name__})') from None
            if size is None or list(dec.size) != [int(x) for x in size]:
                raise InfraError(f'infra: the final front decodes to {list(dec.size)}, not {size}')
            return {'bytes': b, 'sha256': h, 'size': list(dec.size)}

        def fetch_final(self):
            """Before close, once (both the step API's finish and the pump's close come here; review MUST 1): the S73
            log and the privileged measure log (kept: server_calls() after close reads them), then the episode's
            'state' and 'stats'. Every fetch is tried; then the first problem is raised as InfraError: a fetch that
            failed, a worker that is down or fails 'stats', a recorded infrastructure or rebuild fault."""
            errs = []
            if self.final_plan is not None and self.final_out is None and self.final_error is None:
                try:                          # P25: before 'state' and 'stats' (the pair's worker goes first)
                    self.final()
                except InfraError as e:
                    errs.append(e)
            try:
                if self.srv._calls is None:
                    self.srv.calls(final=True)
            except InfraError as e:
                errs.append(e)
            except (L.LinkError, L.RemoteError) as e:
                errs.append(InfraError(infra(e)))
            try:
                if self.srv._priv is None:
                    self.srv.priv(final=True)
            except InfraError as e:
                errs.append(e)
            try:
                if self.srv._h3 is None:
                    self.srv.h3(final=True)
            except InfraError as e:
                errs.append(e)
            if self.final_state is None:
                try:
                    self.final_state = self.link.call('state')
                except (L.LinkError, L.RemoteError) as e:
                    errs.append(InfraError(f'infra: the end-of-episode state could not be read ({type(e).__name__})'))
                try:
                    self.final_stats = self.link.call('stats')
                except (L.LinkError, L.RemoteError) as e:
                    errs.append(InfraError(f'infra: the scene worker failed the end-of-episode health check '
                                           f'({type(e).__name__})'))
            if self.final_state is not None:
                h = health_problem(self.final_state)
                if h:
                    errs.append(InfraError(h))
                else:
                    try:
                        self.srv.note_services(self.final_state, 'end-of-episode state')
                    except InfraError as e:
                        errs.append(e)
            if errs:
                raise errs[0]
            return self.srv._calls

        def close(self):
            """Fetch the S73 log, close the episode process, release this session's images. Never swallows: a
            failure is raised after the clean-up (drive's own close swallows; this one does not)."""
            if self.closed:
                return
            self.closed = True
            err = harness = None
            try:
                if self.link.started and not self.link.failed and self.link.alive():
                    try:
                        self.fetch_final()
                    except InfraError as e:
                        err = e
                    except HarnessError as e:     # P25: the run stops, after this episode is cleaned up
                        harness = e
                sent = self.link.alive() and not self.link.failed
                try:
                    self.link.close()
                except L.LinkError as e:
                    err = err or InfraError(infra(e))
                if sent and err is None:        # P12 v3: faults recorded at Episode.close(), after 'stats'
                    err = close_fault(self.link.close_reply, self.final_state)
                if sent and err is None:        # P24b: a service the process started late is still registered
                    try:
                        self.srv.note_services(self.link.close_reply, 'close')
                    except InfraError as e:
                        err = e
                if self.worker_ident is not None and not worker_pool() and \
                        not wait_gone(self.worker_ident, WORKER_GONE_S):
                    err = err or InfraError('infra: worker outlived its episode')    # reported only, never signalled
                for i in self.pair_workers:     # P25: the rebuild pair's worker, closed by the final step
                    if not wait_gone(i, WORKER_GONE_S):
                        err = err or InfraError('infra: the rebuild pair\'s worker outlived its episode')
                for i in self.srv.services:     # P24b: P12's measure service, watched like the worker, never signalled
                    if not wait_gone(i, SERVICE_GONE_S):
                        err = err or InfraError('infra: the measure service outlived its episode')
            finally:
                with _OPEN_LOCK:
                    _OPEN.discard(id(self))
                self.store.release(self.shas)
                self.shas = []
            if harness is not None:
                self.close_error = str(harness)
                raise harness
            if err is not None:
                self.close_error = str(err)
                raise err

    RealSession.__name__ = RealSession.__qualname__ = 'RealSession'
    _CLASS[id(D)] = RealSession
    return RealSession


WORKER_GONE_S = 10.0                    # review 4c: how long the worker may take to go after its episode closes
SERVICE_GONE_S = 10.0                   # P24b: the same for the measure service (P12's ProcessTransport)


def worker_pool():
    """R3b pool (scene_server/backend.py POOL_ENV): the scene worker outlives its episode and comes back in the
    next one, so its identity is neither single-use nor watched to go."""
    return (os.environ.get('CHARGEN_WORKER_POOL') or '').lower() not in ('', '0', 'off')


def wait_gone(ident, limit):
    """True once the process (pid, /proc start time) no longer runs (within limit seconds): gone, its pid reused, or a
    zombie (L.proc_gone; P24a's final check: an exited, unreaped process counted as alive). It only looks."""
    t_end = time.monotonic() + limit
    while True:
        if L.proc_gone(ident):
            return True
        if time.monotonic() > t_end:
            return False
        time.sleep(0.1)


def recovered_count(st):
    """{'n', 'kinds' {kind: n}} of the end state's recovered render retries (scene_proc.wrap_render), or None."""
    lst = st.get('recovered_faults') if isinstance(st, dict) else None
    if not isinstance(lst, list):
        return None
    kinds = {}
    for e in lst:
        k = str(e.get('kind', '?'))[:32] if isinstance(e, dict) else '?'
        kinds[k] = kinds.get(k, 0) + 1
    return {'n': len(lst), 'kinds': dict(sorted(kinds.items()))}


def refused_count(st):
    """{call name: n} of the end state's refused_calls (scene_proc: mode 'r3a''s refusals), or None."""
    rc = st.get('refused_calls') if isinstance(st, dict) else None
    if not (isinstance(rc, dict) and all(isinstance(k, str) and type(v) is int and v >= 0 for k, v in rc.items())):
        return None
    return dict(sorted(rc.items()))


def close_fault(reply, st):
    """The 'close' reply's infrastructure problem: a malformed reply, or an infra fault the backend recorded at
    Episode.close() (an entry past those the end-of-episode state listed; P12 v3's close-time face-ID guard)."""
    f = reply.get('infra_faults') if isinstance(reply, dict) else None
    if not isinstance(f, list):
        return InfraError('infra: the close reply carries no infra_faults')
    seen = len(st.get('infra_faults') or []) if isinstance(st, dict) else 0
    if f[seen:]:
        return InfraError(infra_fault_text(f[seen:], 'close'))
    return None


def health_problem(st):
    """The end-of-episode 'state' reply's infrastructure problem (review MUST 1), or None."""
    if not (isinstance(st, dict) and isinstance(st.get('worker_ok'), bool) and
            all(isinstance(st.get(k), list) for k in ('infra_faults', 'internal_errors', 'rebuild_faults'))):
        return 'infra: the end-of-episode state came back malformed'
    if not st['worker_ok']:
        return 'infra: the scene worker is down at the end of the episode'
    if st['infra_faults']:
        return infra_fault_text(st['infra_faults'], 'the end of the episode')
    if st['rebuild_faults']:
        return f'infra: the rebuild could not run ({", ".join(sorted(set(map(str, st["rebuild_faults"]))))[:120]})'
    return None


def _link_args(spec, cfg, refs_file, r3a_file=None):
    tpl = spec.get('template') or cfg.template
    if not tpl:
        raise ValueError('no template: the spec or the run config names one (mh:<char> or topo:<L2 id>)')
    budget = spec.get('budget') or cfg.budget
    args = ['--template', tpl, '--threads', cfg.threads, '--device', cfg.device, '--label', 'episode',
            '--mode', cfg.mode]
    if budget:
        args += ['--budget', int(budget)]
    if cfg.nice is not None:
        args += ['--nice', int(cfg.nice)]
    if refs_file:
        args += ['--refs', refs_file]
    if r3a_file:
        args += ['--r3a', r3a_file]
    return args


def _names(v):
    return isinstance(v, list) and v and all(isinstance(p, str) and p for p in v) and v == sorted(set(v))


def built_problem(cfg, info):
    """P24c: None when the episode process's rinfo 'built' (its backend's own set, sorted) is what the run builds
    (mode 'r3a': rinfo's 'r3a_built', scene_server/backend.R3A_BUILT sorted, with 'env' among both; dev: any sorted
    list of names: the backend's default_built), else why not."""
    got = info.get('built')
    if not _names(got):
        return "the episode process reports no built set (rinfo 'built': its backend's parts, sorted)"
    if cfg.mode != 'r3a':
        return None
    want = info.get('r3a_built')
    if not _names(want) or 'env' not in want:
        return R3A_BUILT_REPORT_TEXT
    if 'env' not in got:
        return R3A_ENV_TEXT
    if got != want:
        return f"mode 'r3a': the episode's backend built {got}, not backend.R3A_BUILT {want}"
    return None


def r3a_file_data(cfg, pre):
    """scene_proc's --r3a file: the run's pooled mean (start), both gates, and the task's person start face
    (None for a pooled-mean start): the faces the episode's R3aFaceAuthority registers."""
    return {'start': {k: cfg.start_face[k] for k in START_KEYS},
            'pool_gate': {'table': os.fspath(cfg.pool_table), 'table_sha256': cfg.pool_table_sha256,
                          'report': os.fspath(cfg.pool_report), 'report_sha256': cfg.pool_report_sha256},
            'people_gate': {'table': os.fspath(cfg.people_table), 'table_sha256': cfg.people_table_sha256,
                            'report': os.fspath(cfg.people_report), 'report_sha256': cfg.people_report_sha256},
            'person': copy.deepcopy(pre['person']),
            'start_rows': copy.deepcopy(pre['start_rows'])}           # 17 Nov: the rows the trusted start applies


def open_session(spec, cfg, store, drive=None, final_plan=None):
    """A RealSession on a fresh episode process, ready for the first model turn: the process started (its world and
    identities checked), the setup run at turn -1, the opening shown. Returns (session, info).
    P25: final_plan (FinalPlan) sets up the final step: the start face is taken after the opening. Mode 'r3a' needs
    one (every kind gets the rebuild outcome and the final front: ruling 6), a pinned eval shot and a process that
    keeps the rebuild pair. A full episode's target is the table row of its published references (FinalPlan.target_of;
    HarnessError when there is none or it is not the spec meta's)."""
    probs = spec_problems(spec)
    if probs:
        raise ValueError('the episode spec: ' + '; '.join(probs))
    if cfg.mode == 'r3a':                       # review NIT 9: no silent defaults in r3a
        if spec.get('system') is None:
            raise ValueError("mode 'r3a': the spec names its system text {text, sha256} (no plans.SYSTEM default)")
        if not (spec.get('budget') or cfg.budget):
            raise ValueError("mode 'r3a': the spec or the run config names the budget (no default)")
        pre = r3a_prebegin(spec, cfg)           # P24c: both gates, before any process (raises on a refusal)
    else:
        pre = None
        if spec.get('start_face') is not None or spec.get('start_state') is not None or 'start_seed' in spec:
            raise ValueError("the spec's start_face, start_state and start_seed are mode 'r3a''s only (the trusted "
                             "start)")
    D, P = drive if drive is not None else load_r2()
    with _OPEN_LOCK:
        if cfg.one_episode and _OPEN:
            raise RuntimeError('one episode per container (R-10): another episode is open in this runner process')
        token = object()
        _OPEN.add(id(token))
    tmp = link = session = None
    try:
        refs_file = r3a_file = None
        if spec.get('refs') or pre is not None:
            import json
            tmp = tempfile.mkdtemp(prefix='cgr-refs-', dir=cfg.base_dir or (cfg.env or os.environ).get(
                'CHARGEN_SESSION_BASE') or None)
            os.chmod(tmp, 0o700)
            if spec.get('refs'):
                refs_file = os.path.join(tmp, 'refs.json')
                with open(refs_file, 'w', encoding='utf-8') as f:
                    json.dump(episode_refs(spec['refs'], pre), f)     # p24c_f1: r3a's records in place of labels
            if pre is not None:
                r3a_file = os.path.join(tmp, 'r3a.json')
                with open(r3a_file, 'w', encoding='utf-8') as f:
                    json.dump(r3a_file_data(cfg, pre), f)
        link = L.SceneLink(_link_args(spec, cfg, refs_file, r3a_file), entry=cfg.entry, python=cfg.python, env=cfg.env,
                           base_dir=cfg.base_dir, start_timeout=cfg.start_timeout, op_timeout=cfg.op_timeout,
                           close_timeout=cfg.close_timeout)
        link.start()
        try:
            info = link.call('rinfo')           # the first dirs(): every reference is published here
        except L.RemoteError as e:              # P24c: the process's own verbatim check (pngstrip.VerbatimRefused)
            if 'VerbatimRefused: ' in str(e):
                raise HarnessError(f"the episode process refused to publish a reference verbatim "
                                   f"({str(e).split('VerbatimRefused: ', 1)[1][:200]})") from None
            raise
        if info.get('pid') != link.proc.pid or (info.get('pid'), info.get('start_time')) != link.identity:
            raise InfraError('infra: the episode process\'s own report does not match the process the link started')
        if info.get('world') != cfg.world_required:
            raise RuntimeError(f"the episode's world is {info.get('world')!r}; this run requires "
                               f"{cfg.world_required!r} (ruling C7: training records come from the real server)")
        if cfg.mode == 'r3a' and info.get('priv_wired') is not True:       # ruled 16 Nov: never an empty priv log
            raise InfraError(UNWIRED_RUNNER_TEXT)
        why = built_problem(cfg, info)
        if why:                                 # P24c: before the trusted start, the setup or any turn
            raise RuntimeError(why)
        view = LIBRARY_VIEW_R3A if cfg.mode == 'r3a' else LIBRARY_VIEW_FULL
        if info.get('library_view') != view:    # P24c: R2g-a's R3a help overlay in r3a only
            raise RuntimeError(f"the episode serves the library view {str(info.get('library_view'))[:20]!r}, not "
                               f"{view!r} (mode {cfg.mode!r}; R2g-a's R3a help overlay)")
        how = 'verbatim' if cfg.mode == 'r3a' else 'strip'
        if info.get('reference_publish') != how:    # P24c: r3a's references go out as the laptop wrote them
            raise RuntimeError(f"the episode publishes references by {str(info.get('reference_publish'))[:20]!r}, "
                               f"not {how!r} (mode {cfg.mode!r}; the 17 Nov ruling)")
        if cfg.mode == 'r3a' or final_plan is not None:                     # P25
            if final_plan is None:
                raise ValueError("mode 'r3a': P25's final plan is required (the eval shot, the target table)")
            probs = final_plan.problems(cfg.mode)
            if probs:
                raise ValueError('P25: ' + '; '.join(probs))
            p25 = info.get('p25')
            if not isinstance(p25, dict):
                raise InfraError('infra: the episode process has no P25 final step')
            if cfg.mode == 'r3a' and p25.get('pair') is not True:
                raise InfraError('infra: the real episode process keeps no rebuild pair (P25)')
            target = final_plan.target_of(info.get('refs'), spec.get('meta'), info.get('session_root')) \
                if spec['kind'] == 'full' else None
        if info.get('kernel_timeout') != CELL_TIMEOUT_S:
            raise RuntimeError(f"the episode's cell timeout is {info.get('kernel_timeout')!r} s, not the registered "
                               f"{CELL_TIMEOUT_S:g} s")
        wid = (info.get('worker_pid'), info.get('worker_start_time'))
        if wid[0] is None or wid[1] is None:    # review 4c: the worker's identity, registered like the process's
            if info['world'] == 'real':
                raise InfraError('infra: the real episode process reported no scene worker identity')
            wid = None
        else:
            if wid[0] == info['pid']:
                raise InfraError('infra: the episode process reported itself as its scene worker')
            if not worker_pool():                # R3b pool: a pooled worker serves episode after episode
                L.SceneLink._register(tuple(wid))
            wid = tuple(wid)
        system = spec.get('system')
        text = P.SYSTEM['code'] if system is None else system['text']
        if system is not None and sha256(text.encode('utf-8')) != system['sha256']:
            raise ValueError('the spec\'s system text does not match its sha256')
        cls = session_class(D)
        session = cls(link, info, 'code', spec['kind'], spec['task_id'], store, text,
                      strict_images=info['world'] == 'real')
        session.worker_ident = wid
        session.srv.own = tuple(x for x in (link.identity, wid) if x is not None)
        with _OPEN_LOCK:
            _OPEN.discard(id(token))
            _OPEN.add(id(session))
        if pre is not None:                     # P24c: the trusted start, then the references the gate checked
            session.start_face(pre['start'], pre['kind'], pre['start_rows'])
            session.gated = dict(pre['images'])
        session.setup(spec.get('setup') or [])
        session.h.opening = True              # P25 NIT 1: the opening's cells are the runner's (scene_proc: opening=True)
        try:
            for step in spec['opening']:
                (k, v), = step.items()
                if k == 'user':
                    session.user(v)
                elif k == 'history':
                    session.history(v)
                else:
                    session.act(v, 'assistant_context')
        finally:
            session.h.opening = False
        if final_plan is not None:            # P25: e_start's face is the one the model's first turn starts from
            session.final_plan, session.final_mode, session.target = final_plan, cfg.mode, target
            st = session.start_snapshot()
            if cfg.mode == 'r3a' and spec['kind'] == 'full' and not st['taken']:
                raise InfraError(f'infra: the start face could not be evaluated ({str(st.get("why"))[:40]})')
        return session, info
    except BaseException as e:
        with _OPEN_LOCK:
            _OPEN.discard(id(token))
        if session is not None:
            try:
                session.close()
            except Exception:                     # noqa: BLE001 - the start's own error is the one raised
                pass
        elif link is not None:
            try:
                link.close()
            except Exception:                     # noqa: BLE001
                pass
        if isinstance(e, (L.LinkError, L.RemoteError)):
            raise InfraError(infra(e)) from e
        raise
    finally:
        if tmp:
            shutil.rmtree(tmp, ignore_errors=True)


def max_turns_of(spec):
    mt = spec.get('max_turns')
    if mt is not None:
        return int(mt)
    return CE.CAPS['turn_cap_full'] if spec['kind'] == 'full' else CE.CAPS['turn_cap_small']


# ------------------------------------------------------------------------------------------------ the step API
class StepEpisode:
    """TS13's step API (session_protocol.py) on the real server, over CodeActEpisode's stops (see the module
    docstring). One StepEpisode is one episode process: begin() runs once."""

    def __init__(self, spec, cfg, tok, clock=None, store=None, drive=None, caps=None, final_plan=None):
        probs = spec_problems(spec)
        if probs:
            raise ValueError('the episode spec: ' + '; '.join(probs))
        if not isinstance(cfg, RunConfig):
            raise TypeError('cfg is a RunConfig')
        if cfg.mode == 'r3a' and caps:             # review NIT 9: r3a runs the registered caps only
            raise ValueError("mode 'r3a': caps overrides are refused (the registered codeact_episode.CAPS)")
        self.spec, self.cfg = spec, cfg
        self.tok = tok if isinstance(tok, C.Tok) else C.Tok(tok)
        self.clock = clock or time.monotonic
        self.store = store or ImageStore()
        self.drive = drive
        self.final_plan = final_plan          # P25 (FinalPlan); required in mode 'r3a' (open_session)
        self.caps = dict(CE.CAPS, **(caps or {}))
        self.began = False
        self.session = self.info = self.ep = None
        self.error = None
        self.result = None
        self.start_s = None
        self.t_begin = None

    # ---- state
    @property
    def done(self):
        return self.began and (self.error is not None or self.ep is None or self.ep.done)

    @property
    def stop(self):
        if self.error:
            return 'error'
        return self.ep.end_reason if self.ep is not None else None

    @property
    def submitted(self):
        return bool(self.session is not None and self.session.submitted)

    def begin(self):
        if self.began:
            raise RuntimeError('begin() runs once: one StepEpisode is one episode process (M4 exit 4)')
        self.began = True
        self.t_begin = t0 = self.clock()
        try:
            self.session, self.info = open_session(self.spec, self.cfg, self.store, self.drive, self.final_plan)
            c = self.caps
            self.ep = CE.CodeActEpisode(self.tok, self.session, max_turns_of(self.spec),
                                        image_source=self.store.resolve, max_new_tokens=c['max_new_tokens'],
                                        max_len=c['max_model_len'], tokens_cap=c['tokens_cap'],
                                        image_limit=c['image_limit'], wall_cap_s=c['wall_cap_s'], clock=self.clock)
        except InfraError as e:
            self.error = infra(e)
            self._close_quietly()
            raise
        except BaseException:
            self._close_quietly()
            raise
        finally:
            self.start_s = self.clock() - t0

    def next_request(self):
        """The next model request, or None once a stop fired (the episode is done)."""
        if not self.began:
            raise RuntimeError('next_request() before begin()')
        if self.done:
            return None
        ep = self.ep                             # a deep copy: a caller that edits the request never edits the record
        return {'messages': copy.deepcopy(self.session.messages), 'max_tokens': ep.max_tokens(), 'stop': [C.IM_END],
                'n_prompt_tokens': ep.expanded_len(), 'n_images': len(ep.images), 'turn': ep.n_model_turns}

    def act_model(self, raw, usage=None, gen_s=None):
        """One model turn: raw = the reply text (cut at <|im_end|>); usage = the engine's usage, recorded beside the
        local count; gen_s = the generation call's wall time (the attempt's own time; required in mode 'r3a', 0.0
        when left out in 'dev')."""
        if not self.began:
            raise RuntimeError('act_model() before begin()')
        if self.done:
            raise RuntimeError('act_model() on a finished episode')
        if not isinstance(raw, str):
            raise TypeError('raw is the reply text')
        if gen_s is None and self.cfg.mode == 'r3a':
            raise ValueError("mode 'r3a': act_model needs gen_s, the generation call's wall time (own time, must 1)")
        g = float(gen_s or 0.0)
        if not math.isfinite(g) or g < 0:
            raise ValueError('gen_s is a finite, non-negative number of seconds')
        i = raw.find(C.IM_END)
        raw = raw[:i] if i >= 0 else raw
        ids = self.tok.encode(raw)[0]
        mx = self.ep.max_tokens()
        if len(ids) >= mx:                       # an engine stops at max_tokens without <|im_end|>
            ids, finish = ids[:mx], 'length'
        else:
            ids, finish = ids + [self.tok.eos_id], 'stop'
        try:
            self.ep.step(ids, [None] * len(ids), finish, gen_seconds=g, sampling=None)
        except InfraError as e:
            self.error = infra(e)
            raise
        except (L.LinkError, L.RemoteError) as e:
            self.error = infra(e)
            raise InfraError(self.error) from e
        turn = self.ep.turns[-1]
        turn['usage'] = copy.deepcopy(usage) if usage is not None else None
        return copy.deepcopy(turn)                  # the final check's NIT 3: the record's own dict stays the runner's

    def server_calls(self):
        return self.session.server_calls() if self.session is not None else []

    def image(self, sha):
        """(JPEG bytes, [w, h]) of an image this episode showed."""
        for b, h, im, _ in (self.ep.images if self.ep is not None else []):
            if h == sha:
                return b, list(im.size)
        raise KeyError(sha)

    def _close_quietly(self):
        if self.session is not None and not self.session.closed:
            try:
                self.session.close()
            except InfraError as e:
                self.error = self.error or infra(e)

    def finish(self):
        """The EpisodeResult: everything P24b's records and P25's reward read. Closes the episode process (once)."""
        if self.result is not None:
            return self.result
        if not self.began:
            raise RuntimeError('finish() before begin()')
        s, ep = self.session, self.ep
        if s is not None and not s.closed:
            try:                                 # fetch_final (logs and the health check), close, the worker's exit
                s.close()
            except InfraError as e:
                self.error = self.error or infra(e)
        stats = s.final_stats if s is not None else None
        st = s.final_state if s is not None else None
        calls = measures = None
        if s is not None and s.srv._calls is not None:
            calls = s.server_calls()
            measures = [{'turn': int(s.labels.get(m['tx'], -1)), 'name': m['name'], 'kw': m['kw'], 'value': m['value']}
                        for m in s.world.measure_log]
        rec = ep.record() if ep is not None else None
        images = {h: {'bytes': b, 'size': list(im.size), 'ext': e} for b, h, im, e in (ep.images if ep else [])}
        info = self.info or {}
        validity = {'history_mismatch': copy.deepcopy(s.history_mismatch) if s is not None else None,
                    'harness_errors': list(s.harness_errors) if s is not None else None,
                    'internal_errors': copy.deepcopy(st.get('internal_errors')) if isinstance(st, dict) else None}
        self.result = {
            'task_id': self.spec['task_id'], 'kind': self.spec['kind'], 'family': self.spec.get('family'),
            'world': info.get('world'), 'run': self.cfg.run(), 'error': self.error,
            'end_reason': 'error' if self.error else (ep.end_reason if ep is not None else None),
            'submitted': bool(s is not None and s.submitted),
            # a void episode carries no model outcome: drive's _submit records same=False for any raise, infra too
            'same': None if self.error else getattr(s, 'same', None),
            'rebuild_ok': None if self.error else getattr(s, 'rebuild_ok', None),
            'submit_text': getattr(s, 'submit_text', None),
            'export_text': getattr(s, 'export_text', None),
            'submit_errors': list(s.srv.submit_errors) if s is not None else [],
            'record': rec, 'turn_log': copy.deepcopy(s.turn_log) if s is not None else [],
            'messages': copy.deepcopy(s.messages) if s is not None else [], 'server_calls': calls,
            'measure_log': measures, 'images': images,
            'measure_priv_log': copy.deepcopy(s.srv._priv['entries']) if s is not None and s.srv._priv else None,
            'h3_log': copy.deepcopy(s.srv._h3['entries']) if s is not None and s.srv._h3 else None,
            'privileged': {'keys': list(LOCAL_ONLY_KEYS), 'measure_priv_standin':
                           s.srv._priv.get('standin') if s is not None and s.srv._priv else None,
                           'h3_log_standin': s.srv._h3.get('standin') if s is not None and s.srv._h3 else None,
                           'rule': PRIV_RULE},
            'timing': {'wall_s': round(ep.wall_s, 3) if ep else None, 'gen_s': round(ep.gen_s, 3) if ep else None,
                       'tool_s': round(ep.tool_s, 3) if ep else None,
                       'elapsed_s': round(ep.elapsed_s, 3) if ep else None,
                       'start_s': round(self.start_s, 3) if self.start_s is not None else None,
                       'wall_basis': CE.WALL_BASIS},
            'scene': {'episode_pid': info.get('pid'), 'episode_start_time': info.get('start_time'),
                      'worker_pid': info.get('worker_pid'), 'worker_start_time': info.get('worker_start_time'),
                      'episode_class': info.get('episode_class'), 'template': info.get('template'),
                      'kernel_timeout': info.get('kernel_timeout'), 'stats': stats,
                      'stopped_by_force': bool(s is not None and s.link.stopped_by_force),
                      'measure_services': [list(i) for i in s.srv.services] if s is not None else []},
            # P24b (ruled 16 Nov Q5): render retries that recovered, counted apart (never an infra fault); None when
            # the end-of-episode state could not be read
            'recovered_faults': recovered_count(st),
            # P24c: the calls mode 'r3a' refused ({name: n}; None when the end state could not be read) and the start
            'refused_calls': refused_count(st),
            'start_face': dict(copy.deepcopy(s.start_ref), kind=s.start_kind, source=s.start_source,
                               rows_sha256=s.start_rows_sha256) if s is not None and s.start_ref
            else None,
            'built': copy.deepcopy(info.get('built')),    # P24c: the backend's own built set (rinfo; sorted)
            'library_view': info.get('library_view'),       # P24c: the lib/chargen tree the agent was served
            'budget': info.get('budget'),
            # review SHOULD 6: e7's validity faults; any (or one that could not be read) marks the result invalid,
            # in every mode (the ruling's mode 'r3a' included; P24b's exporter drops a result on 'invalid'); so does
            # any error (an infra error is never exported)
            'validity_faults': validity,
            'invalid': self.error is not None or any(v is None or bool(v) for v in validity.values()),
            'meta': copy.deepcopy(self.spec.get('meta')),
        }
        self.result.update(self._p25(s, ep))
        return self.result

    def _p25(self, s, ep):
        """P25's result keys: 'final' (the final step's record-safe summary), 'final_front' {bytes, sha256, size,
        shot: the eval shot's sha256} (P24c stores sha256 and size, P25 adds shot), 'reward_priv' (local only: the
        reward inputs with e_start, e_final and S_look; kind 'full' only) and 'reward' (None here: a caller with a
        score function sets it with runner.reward.score_result). A void episode carries none of them."""
        out = {'final': None, 'final_front': None, 'reward_priv': None, 'reward': None}
        if self.error or s is None or self.final_plan is None or s.final_out is None:
            return out
        fo = s.final_out
        out['final'] = copy.deepcopy(fo['summary'])
        out['final_front'] = copy.deepcopy(fo['front'])
        if self.spec['kind'] == 'full' and ep is not None:
            from . import reward as R
            out['reward_priv'] = {
                'inputs': R.inputs_of(s.submitted, s.same, s.rebuild_ok, fo['summary'], fo['priv'], ep.usage_tokens,
                                      len(ep.turns), ep.max_turns, ep.wall_s, ep.wall_cap_s),
                'final_priv': copy.deepcopy(fo['priv']), 'start': copy.deepcopy(s.start_info),
                'look_mode': self.final_plan.look_mode}
        return out


def run_episode(spec, cfg, policy, tok, clock=None, store=None, drive=None, caps=None, final_plan=None):
    """The episode loop (the oracle's, the dataset mode's, any text policy's): policy(req, ep) -> raw or (raw, usage);
    its wall time is charged as the turn's generation time. policy.after_act(ep), when present, runs after each turn
    (a scripted solver binds its results there). An infrastructure failure ends the episode with result['error'];
    any other exception is re-raised after the episode process is closed."""
    clock = clock or time.monotonic
    ep = StepEpisode(spec, cfg, tok, clock=clock, store=store, drive=drive, caps=caps, final_plan=final_plan)
    try:
        ep.begin()
        after = getattr(policy, 'after_act', None)
        while not ep.done:
            req = ep.next_request()
            if req is None:
                break
            t0 = clock()
            out = policy(req, ep)
            dt = clock() - t0
            raw, usage = (out, None) if isinstance(out, str) else (out[0], out[1])
            ep.act_model(raw, usage=usage, gen_s=dt)
            if after is not None:
                after(ep)
    except InfraError as e:
        if ep.error is None:                     # raised by the policy (an engine's infrastructure), not the episode
            ep.error = infra(e)
    except BaseException:
        ep.finish()
        raise
    return ep.finish()


# ------------------------------------------------------------------------------------------------ the pump's source
class RealSource:
    """The rollout pump's episode source on the real server (rollout_pump.RolloutPump's source protocol): evaluation
    (L3a) and RL. specs: episode specs (P26 / R2g). score_fn(att, session, ep) -> the score dict (P25's reward);
    'none' only in mode 'dev'. In mode 'r3a' one episode is open at a time: a second
    start while one is open is refused, and check_settings refuses a pump with max_open != 1.
    Harness faults (P25 review MUST 1): the pump's _parallel turns every exception of start, score and close into an
    attempt's error, which would make a harness fault (the run must stop: not the model's, not a void episode) look
    like a void 'close error'. So start, score and close note each HarnessError here (and re-raise it as before), and
    the pump calls take_harness() after the window's close and raises the first one."""
    basis = 'real-server'

    def __init__(self, specs, cfg, score_fn, store=None, drive=None, final_plan=None):
        if not isinstance(cfg, RunConfig):
            raise TypeError('cfg is a RunConfig')
        self.final_plan = final_plan          # P25 (FinalPlan); required in mode 'r3a' (open_session)
        if score_fn == 'none':
            if cfg.mode != 'dev':
                raise ValueError("score_fn='none' is allowed only in mode 'dev'")
            score_fn = None
        elif not callable(score_fn):
            raise ValueError("score_fn is a callable (P25's reward), or 'none' in mode 'dev'")
        for s in specs:
            p = spec_problems(s)
            if p:
                raise ValueError(f'spec {s.get("task_id")!r}: ' + '; '.join(p))
        self.specs, self.cfg, self.score_fn = list(specs), cfg, score_fn
        self.store = store or ImageStore()
        self.drive = drive
        self._open = set()
        self._lock = threading.Lock()
        self._harness = []                    # HarnessErrors of start, score and close, in the order seen

    def _note(self, e):
        with self._lock:
            self._harness.append(e)

    def take_harness(self):
        """The first HarnessError noted since the last call (None if none); the pump raises it after the window's
        close (rollout_pump.RolloutPump.run_window). The rest are dropped with it: the run stops at the first."""
        with self._lock:
            out, self._harness = (self._harness[0] if self._harness else None), []
        return out

    def check_settings(self, r1):
        """Problems with the pump's settings for this source: R-10's one episode at a time in mode 'r3a'."""
        out = []
        if self.cfg.mode == 'r3a' and getattr(r1, 'max_open', None) != 1:
            out.append(f"mode 'r3a' runs one episode per container (R-10): max_open is "
                       f"{getattr(r1, 'max_open', None)!r}, not 1")
        return out

    def tasks(self):
        return [{'task_id': s['task_id'], 'kind': s['kind'], 'family': s.get('family'),
                 'recovery': any('history' in x for x in s['opening']), 'raw': s} for s in self.specs]

    def start(self, att):
        with self._lock:
            if self.cfg.mode == 'r3a' and self._open:
                raise RuntimeError('one episode per container (R-10): this source has an episode open')
            self._open.add(att['attempt_id'] if 'attempt_id' in att else id(att))
        try:
            session, info = open_session(att['task']['raw'], self.cfg, self.store, self.drive, self.final_plan)
        except BaseException as e:
            with self._lock:
                self._open.discard(att['attempt_id'] if 'attempt_id' in att else id(att))
            if isinstance(e, HarnessError):
                self._note(e)
            raise
        session.attempt_key = att['attempt_id'] if 'attempt_id' in att else id(att)
        return session, {'world': info['world'], 'episode_pid': info['pid'], 'worker_pid': info.get('worker_pid')}

    def max_turns(self, task):
        return max_turns_of(task['raw'])

    def score(self, att, session, ep):
        if self.score_fn is None:
            return {'scalar': None, 'success': False, 'gate': {'passed': False, 'why': "score_fn 'none' (mode dev)"}}
        try:
            return self.score_fn(att, session, ep)
        except HarnessError as e:
            self._note(e)
            raise

    def close(self, session):
        try:
            session.close()
        except HarnessError as e:
            self._note(e)
            raise
        finally:
            with self._lock:
                self._open.discard(getattr(session, 'attempt_key', None))

    def image_source(self):
        return self.store.resolve
