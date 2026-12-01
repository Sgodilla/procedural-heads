"""R3a's task families (package R2g-a, 16-17 Nov 2026): the small-task generator, the full episodes, the episode specs
the runner reads, the oracle tasks oracle_r2.small_plan_r3a solves, the family checks on the server's S73 log, and the
R3a system text. v2: the fix round's rulings (below). v3 (the v2 final check): M1 (a) plus a guard
(only the measures the registry marks 'built' are served, offered or read; help_r3a.measures_problems is the pre-run
check), S1 (train takes the whole test list; a test draw repeating an earlier test prompt is redrawn), N1-N3.

Rulings this follows: R-1 (label-free: no age or preset anywhere in a task, an instruction or a spec),
R-5 / cut C (undo only as instructed; no forks, no faults, no measured undo), C7 (the real scene server only: nothing
here builds an E7World or a Sim2, and no R3a task or spec ever reaches drive.sim2_task_check's worlds), C13 (the one
stratum definition is runner/keep_time.stratum_of: (task.kind, task.family), so the four recovery keys are one stratum,
('small', 'recovery'); family_of below names a key for reports only and decides nothing), and the phase-2 answers
Q1-Q10:
  Q1   undo kinds: instructed only (records.R3A_EVIDENCE; the exporter's INSTRUCTED_KINDS).
  Q2   a small task starts from its person's own released state: P26a's small_start(pid, gate, ledger, block_dir,
       ref='ref1') (part 3, main d84df20: runner/r3a_target.small_start, its 13 keys). Its setup is the skin rows as
       r3a_target writes them (skin_rows(): its skin calls, one redness row per REDNESS_REGIONS region: 10), the
       sclera row, the env rows (env ops and camera.set_white_balance, provisional until P26b) and ref1's 4 camera
       rows. The start is P24c's trusted op: r3a_start_face loads start['face'] and the runner reads
       the person's start rows from the block by the trusted path, so the spec carries none of them: spec['setup'] is
       the family's own turn -1 rows only. The S73 log's turn -1 is the start-face row, the start rows, then
       spec['setup'] (records only, never model-visible). Train people come from r3a_trn (each in at most one full
       episode and one small task), test people from the r3a_test small block. Every planned face state is
       pre-checked with P26a's precheck_adjust (runner/r3a_small.py) on small_start_authority's shared guard when the
       task is drawn; a plan the guard refuses is redrawn from the next seed and counted per family, and a reply that
       names a broken plan or evaluation (args, max_ops, library, error), or a control the server does not build
       (control: every drawn feature is a SERVED_FACE one), stops the build. A start whose rows hold R-1
       words is never used (fail closed): that person is refused, counted per family (start_r1_refused); so is a
       start check_start refuses (start_invalid, with its reasons: one bad start never stops the split). A refused
       test person is replaced by the next spare person; a refused train person drops its row (report['dropped']),
       and the family's next spare row takes its place in select_kept. A row that finds no draw in MAX_ATTEMPTS
       stops its family only (report['stopped']); the others go on. A small task hands out no image.
  Q3   recovery/fix_traceback: its value is stated only in the failed history cell (oracle_r2.history_cells).
  Q4   measured small tasks: none.
  Q5   set_texture's text in system_r3a_code.txt: "(153 indices of the 2K library)" (the age half of the old phrase
       came from a by-eye read: mh_trial/pilot/fix1_age_rule.py:23-29).
  Q6   find kind 'preset' is dropped from the R3a text (label-free, but it only serves the refused face.mix_region).
  Q7   every R3a build passes groom_builder='stable_v1' explicitly (refused when missing or other); it rides beside the
       spec as runner['groom_builder'] (meta.runner.groom_builder; P24c's RUNNER_KEYS), never in the spec's meta.
  Q8   face_delta: one call per task.  Q9: camera yaw |yaw| <= 25 deg.  Q10: refs as released (2-3); ref1 is front.

Families (record task family / recovery; the oracle solver in brackets):
  face_delta, skin_edit, eyes_edit, env_edit, camera_edit, partial_update          [instructed_edit]
  recovery / undo_replace  (variants plain and clamp: the same record name)         [undo_replace]
  recovery / undo_replace_keep  (the keep twin; outside INSTRUCTED_KINDS)          [keep]
  recovery / fix_traceback                                                          [instructed_edit, value in history]
  full_episode (kind 'full'; oracle_r2's full plan)
O22 (curl_class) is hair-only: no R3a family touches hair, so it does not apply (a test asserts no curl anywhere).

Full episodes (P26a part 3, v2; the start ruled 17 Nov): the start is P24c's trusted op, T-START's pooled mean
(r3a_faces' T_START_POOL_SHA, loaded by r3a_start_face) plus the rows scene_server's episode.start_calls(start_seed,
task_id, calls, built) draws at run time (on backend.R3A_BUILT, main 5bc72a6 with P3: the skin draw of texture and tone,
the eyes' sclera default, then the env's 4-row studio rig last). The spec carries start_seed (start_seed(task_id): the
first 8 bytes of sha256(SALT, 'start_seed', task_id), big-endian; never crc32) and no start rows (setup []); the episode
id start_calls takes is the spec's task_id, so (start_seed, task_id) fix the rows. The seed is recorded in the output
entry's start {face, seed} and in generate_full's report; the runner's task (records.TASK_IN_KEYS) does not hold it. The
R-1 check on those rows is the trusted op's. The released target is P26b's runner/r3a_light.release_bundle (coordinator
17 Nov): release_target's bundle plus 'light', the target's env class in find_norm's form, which the text names as
"(<light> light)" (never an HDRI id; match:ref1 renders in the ref's camera, env and ev). Each ref keeps its
image_sha256 and meta.block names the block (main 5bc72a6; table_row checks it against the table's block). The target
and its refs come from P25's TargetTable(path, sha256): the row is looked up by refs_sha256 of the released refs' image
sha256s and cross-checked with check_meta (face_state_sha256 and recipe_sha256, which the spec meta carries for P25).
The refs reach the model as the images in the opening and as cg.refs (P24c's runner publishes the spec's refs); there
are no /task/ref files. Each spec ref also carries image_sha256 (the release's) and shot, its image_id (ruling (b) of
17 Nov, P24c f1: the G14 label; the shot record comes from the run's pinned shot_records file, never the spec).

What R3a serves (coordinator, 17 Nov: the R3a system text describes exactly what the R3a server serves, no more; an
advertised op that always refuses wastes the model's turns). r3a_op_problem is R3a's own call check: S11 ops (api.json
tier1: ear, occiput and crown deltas, hair, expr, mix_region, the pupil) and the face controls the server does not
build (UNSERVED_FACE: face_length, eye_size, the four eye-placement controls, lip_fullness) are refused in every row,
start and log; oracle_r2.op_problem stays as it is for the other modes. The text drops those controls, mix_region,
the iris ops, hair, brows, lashes, beard, makeup, top, expr, every measure registry.py does not mark 'built'
(M1, ruled 17 Nov: the pending face_points, compare_edit, expression, skin_detail and segment, and the refused_r3a
hair, iris_colour and brows; served_measures() keeps compare_shape, skin_colour, compare_colour, light and camera_pose),
the find kinds other than hdri and skin (find('skin') shows Epic's levels and two measures, no R-1 token; 'preset'
names presets), the skills of parts R3a does not build, and render's close: views (SYSTEM_EDITS, SYSTEM_CUTS).
system_r3a() refuses the text on any R-1 token (r1_hits: split on [^A-Za-z]+, case-folded; API names included) and on
any measure it offers that is not served (help_r3a.offered_measures). family_check counts (i) a call R3a refuses and
(ii) a state change outside the row's scope; a read the server serves (find, the built measures, doc reads) is never a
problem, find('preset') excepted (fail closed).
cg.face.adjust(**d) stays: the client sends one face.adjust_<f> call per feature (proto/chargen/face.py adjust), so
the server clamps, counts (MAX_FACE_OPS) and guards each one as that primitive and the S73 log holds those calls.

Kelvin: camera_edit draws camera.set_white_balance(kelvin) and env_edit draws env.add_light(..., colour_k); both are
served, stated in the instruction and checked on the logged arguments.

Setup rows (a start's and the family's turn -1 rows) are trusted runner rows: their argument keys (camera.set_framing's
face_frac and face_y, say) are checked by P24c's setup schema, not here. The nested-key rule below is for task rows.

start_seed in the spec is in the runner's SPEC_KEYS since P24c (main 716156e; spec_problems: an int in
0 .. 2^64 - 1, kind full only). finish_spec checks the same rule itself and hands spec_problems the whole spec (the
temporary strip of start_seed went when P24c landed).

Task rows hold features and argument names only as values: an edit is {'call', 'args': [[arg, value], ...]}, never a
dict keyed by an argument (AW13's nested-key rule). The runner's spec is built from a row at run time (episode()): its
setup calls are the runner's {name, args} form, which the runner defines.

Kept rows (S4): select_kept(rows, kept_ids) applies the mix's spare rule: per family, rows in index order (spares in
order) fill its count; a family that runs out stops alone, recorded with its kept count. replay() counts cells as the
server's undo counts them (N5): by the S73 entry's 'cell' label when P24c records it, else one cell per turn.

The people source (P26a parts 3 and 3b with the people() spares fix, main f1cdbfd; the release patch, main 5bc72a6;
ruled 17 Nov): P26aSource binds generate and generate_full to r3a_target's people, small_start, block_record and
start_face_ref, r3a_light's release_bundle (a marked test seam until it is on main), r3a_small's
small_start_authority and precheck_adjust, and r3a_target_table.TargetTable; setup_sha256 is r3a_target.setup_sha256
everywhere. people(kind, block_dir, n, gate, ledger, table) gives the first n admissible people of the block's draw
folder in its manifest's order and the next up to n_spares(n) = (n + 4) // 5 as spares, with spares_short (how many
fewer) and its skip counts by cause ({split_guard, gate, table}); the build's report records them (report['people']). n
is the mix's:
  small train  n 150 (SMALL_N): the list fills the 150 listed rows and the spares the spare rows; when spares are
               short, the families' spare rows are cut in proportion (spare_rows()), and a family that runs out stops
               in select_kept. A person refused after people() drops its row (no person replaces it).
  small test   n 100 (the mix's n_test) from the block's 110 people: the spares replace refused people. A test draw
               whose prompt key equals an earlier test row's is redrawn and counted (repeat_redrawn; S1 of the v2
               final check, ruled 17 Nov), so a whole test list holds SMALL_N['test'] distinct prompt keys; train
               takes that list (avoid: the test rows, or {sha256, keys}) and refuses anything else (test_keys).
  small dev    n 10 (DEV_SMALL_N row per mix key; 17 Nov: the 18 Nov laptop dry run on r3a_dev): the spares
               replace refused people.
  full         FULL_SPLITS n + spare_n (train 100 + 20 = 120 slots, eval 50, test 25, dev 4), people with a row in the
               block's target table: the spares replace refused people; the entries are the pinned list's full
               slots, the primaries first and then the spare episodes, each marked {split, index, spare}.
A person is in at most one small and one full task (the kinds share a block: train has 180 small rows and 120 full
slots on 200 people); people_cover_problems() checks that each split's asks fit its ledger block (dev: 10 + 4 and
their spares within use_n 20) before any people() call. A person's refusal after people() (TargetError, GateRefused,
or a check here) is counted. Any refusal of people() itself, a stopped block (BlockStopped) or a target table that
does not open stops the build (SourceStop).

Keeping: select_kept(items, outcomes) is the single owner of the keep rules for the small rows and the
full entries alike (L2a and R2i-a re-derive the kept set only through it): per mix key the first kept rows by index
fill the mix's count, and the first FULL_SPLITS n kept full entries by index (primaries, then spares in order); the
outcomes are kept, not_run, stopped, void, refused:<reason> and pre_run:<reason>, and only kept counts.

Seeds: sha256 bytes of SALT and the row's coordinates (never crc32). Values are formatted first; the stored value is
float(text) (or int), so oracle_r2.stated() finds every number the task asks for.
"""
import ast
import collections
import copy
import hashlib
import importlib
import importlib.util
import inspect
import json
import math
import os
import random
import re
import sys

from . import r2_inputs as INP
from . import expr_switch as XS
from . import families as FAM
from . import plans as PL
from . import oracle_r2 as O
from . import help_r3a as H
from . import words_r3b as W
from . import words_expr as WX
from . import notes_r3b as N

INP.activate()
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))           # the tree: runner/ and photoreal/ live here
SYSTEM_FILE = 'system_r3a_code.txt'
SYSTEM_PATH = os.path.join(HERE, SYSTEM_FILE)

VERSION = 'families_r3a v6 (Round A: not-noted notes, place by kind or cue, offset fault, second-photo measure)'
SALT = 'chargen R3a R2g-a families v1'
GROOM_BUILDER = 'stable_v1'                       # Q7
MAX_ATTEMPTS = 40                                 # draws per row before the build stops (guard or overlap redraws)
SMALL_BUDGET = 4                                  # render units of a small task (one P2 view); the oracle renders none
TOKEN_BOUND = O.TOKEN_BOUND                       # C13, read by the run (oracle_r2)
SUM_SLACK_MM = 1e-9                               # proto/server.py SUM_SLACK_MM: an ulp over +-R is not a clamp

# ------------------------------------------------------------------------------------------------ the mix (PREREG)
# (family, recovery, variant, train, train spares, test). Train spares are used in order when a row is not kept, so
# the kept counts equal the mix; a family that runs out stops. The clamp variant has its own spares.
# Column 6 (n_test): scaled proportionally from 100 to 80 (19 Nov, user decision: 85 passing test-small faces in
# dev30400-dev30509 under pass_only, leaving 5 spares). Train counts (150 + 30 spares) are unchanged.
# R3b: two instructed families more, hair_edit and iris_edit, inside the same totals (150 train rows, 30 train
# spares, 80 test rows: one person per row, so the people of the blocks stay enough); the others shrink in proportion.
R3A_MIX = (
    # R3b kinds 2 (22 Nov, the approved table per 1,000 short tasks divided by 5; the driver scales the train column
    # to the people of the block): the plain-word kinds below take most rows; lookup is no stand-alone kind any more
    # (plain_words, style_and_colour, not_found and fix_lookup hold the look-ups); hair_edit and iris_edit stay small
    # so explicit values are still practised alone (coordinator).
    ('face_delta', None, None, 7, 1, 3),
    ('skin_edit', None, None, 6, 1, 2),
    ('eyes_edit', None, None, 2, 1, 1),
    ('hair_edit', None, None, 4, 1, 2),
    ('iris_edit', None, None, 3, 1, 1),
    ('env_edit', None, None, 6, 1, 2),
    ('camera_edit', None, None, 6, 1, 3),
    ('partial_update', None, None, 5, 1, 2),
    ('recovery', 'undo_replace', 'plain', 5, 1, 2),
    ('recovery', 'undo_replace', 'clamp', 2, 1, 1),
    ('recovery', 'undo_replace_keep', None, 4, 1, 2),
    ('recovery', 'fix_traceback', None, 4, 1, 2),
    ('multi_edit', None, None, 12, 2, 4),
    ('recovery', 'fix_lookup', None, 6, 1, 2),
    ('cannot_do', None, None, 10, 2, 4),           # pure requests outside the tools (the part case is mixed_part's)
    ('plain_words', None, None, 30, 6, 12),
    ('relative_change', None, None, 22, 4, 9),
    ('colour_word', None, None, 20, 4, 8),
    ('style_and_colour', None, None, 16, 3, 6),
    ('mixed_part', None, None, 19, 4, 8),
    ('not_found', None, None, 11, 2, 4),
)
assert (sum(r[3] for r in R3A_MIX), sum(r[4] for r in R3A_MIX), sum(r[5] for r in R3A_MIX)) == (200, 40, 80)
# Expressions (expr_switch.ON only: off, the mix is the one above). Two short kinds on cg.expr, about one
# short task in ten: a named expression at a strength word (expr_set); a dial, a stronger or weaker request read
# from the document first, or back to a neutral face (expr_change). What cg.expr cannot do is asked in cannot_do.
EXPR_FAMILIES = ('expr_set', 'expr_change')
EXPR_MIX = (('expr_set', None, None, 12, 2, 5), ('expr_change', None, None, 10, 2, 4))
if XS.ON:
    R3A_MIX = R3A_MIX + EXPR_MIX
# Round A (24 Nov; coordinator: about two NEW short tasks per train person beside the reused 22 Nov rows, weighted to
# the expression and look-up kinds). Same row form; the driver takes this table's train column for those tasks.
ROUND_A_SHORT_MIX = (
    ('expr_set', None, None, 40, 0, 0), ('expr_change', None, None, 34, 0, 0),
    ('plain_words', None, None, 24, 0, 0), ('env_edit', None, None, 20, 0, 0),
    ('recovery', 'fix_lookup', None, 16, 0, 0), ('style_and_colour', None, None, 14, 0, 0),
    ('not_found', None, None, 14, 0, 0), ('camera_edit', None, None, 14, 0, 0),
    ('mixed_part', None, None, 12, 0, 0), ('relative_change', None, None, 6, 0, 0),
    ('cannot_do', None, None, 6, 0, 0),
)
assert sum(r[3] for r in ROUND_A_SHORT_MIX) == 200
SOLVER = {'undo_replace': 'undo_replace', 'undo_replace_keep': 'keep', 'fix_traceback': 'instructed_edit',
          'fix_lookup': 'script'}
SCRIPT = 'script'                                 # a row whose cells the list wrote (oracle_r2.SCRIPT)
SCRIPT_FAMILIES = ('multi_edit', 'lookup', 'cannot_do', 'plain_words', 'relative_change', 'colour_word',
                   'style_and_colour', 'mixed_part', 'not_found') + EXPR_FAMILIES
FULL_FAMILY = 'full_episode'

# The ledger blocks (photoreal/block_ledger.json; a test checks these against it; use_n is the ledger's). people(kind,
# block, n) gives the first n admissible people of the block and up to n_spares(n) spares, all inside lo..hi. dev
#: the 18 Nov laptop dry run's list on r3a_dev, DEV_SMALL_N small row per mix key and 4 full episodes.
# R3b: R3b's own blocks (fresh ids: R3a's blocks are claimed and carry R3a's refusals), all pass_only.
SPLITS = {'train': {'kind': 'r3a_trn', 'block': 'dev51100-dev54699', 'lo': 51100, 'hi': 54699, 'use_n': 3600},
          'test': {'kind': 'r3a_test', 'block': 'dev50400-dev50759', 'lo': 50400, 'hi': 50759, 'use_n': 360},
          'dev': {'kind': 'r3a_dev', 'block': 'dev50100-dev50159', 'lo': 50100, 'hi': 50159, 'use_n': 60}}
# n: the full episodes a split keeps; spare_n: the spare episodes after them in the pinned list, marked
# spare and in order, run only when a primary one is not kept. R3b draw v3: blocks from dev40000. Round A
#: the same layout from dev50000 (runner/r3a_target.round_a: those people take camera draw 'a'); dev50000 to
# dev50099 are the sheet's and dev50200 to dev50299 the rehearsal's.
FULL_SPLITS = {'train': {'kind': 'r3a_trn', 'block': 'dev51100-dev54699', 'lo': 51100, 'hi': 54699, 'use_n': 3600,
                         'n': 3000, 'spare_n': 0},
               'eval': {'kind': 'r3a_eval', 'block': 'dev50300-dev50399', 'lo': 50300, 'hi': 50399, 'use_n': 100,
                        'n': 41, 'spare_n': 0},
               'test': {'kind': 'r3a_test', 'block': 'dev50800-dev51059', 'lo': 50800, 'hi': 51059, 'use_n': 260,
                        'n': 100, 'spare_n': 0},
               'dev': {'kind': 'r3a_dev', 'block': 'dev50100-dev50159', 'lo': 50100, 'hi': 50159, 'use_n': 60,
                       'n': 4, 'spare_n': 0}}
DEV_SMALL_N = 1                                   # dev: one small row per mix key (12), no spare rows


def mix_want(split, n, n_test):
    """A mix row's small rows (and kept count) in a split: train n (plus its spare rows), test n_test, dev
    DEV_SMALL_N."""
    return {'train': n, 'test': n_test, 'dev': DEV_SMALL_N}[split]


SMALL_N = {s: sum(mix_want(s, r[3], r[5]) for r in R3A_MIX) for s in SPLITS}   # people('small', block, n)
# select_kept's outcome values: kept; not_run (its key's quota filled first); stopped (its key or the
# run stopped first); void; refused:<reason>; pre_run:<reason>. Only kept counts.
OUTCOMES = ('kept', 'not_run', 'stopped', 'void')
OUTCOME_PREFIXES = ('refused:', 'pre_run:')

# ------------------------------------------------------------------------------------------------ scope
S11_REFUSED = tuple(n for n, p in FAM.PRIM.items() if p.get('tier1') and n not in O.HAIR_OPS)   # api.json tier1
#                                     (SPEC S11; O23), but R3b's three hair calls, which the R3b server serves
# The face controls the R3a server serves: E2's 23 anchored controls. scene_server/backend.py FaceAuthority.check_call
# refuses every other face.adjust_<f> ('this control is not built yet on the real server'); the list is
# e2_face/controls.npz's 'ctrl' (read 17 Nov; a change there is a new R3a text and a new draw).
SERVED_FACE = ('face_width_cheekbones', 'forehead_width', 'midcheek_width', 'jaw_width', 'chin_width',
               'forehead_height', 'chin_height', 'philtrum_length', 'nose_length', 'nose_width', 'nose_bridge_height',
               'nose_tip_projection', 'eye_spacing', 'eye_width', 'eye_height', 'mouth_width', 'upper_lip_height',
               'lower_lip_height', 'upper_lip_projection', 'chin_projection', 'brow_ridge_projection', 'brow_height',
               'cheek_projection')
FEATURES = tuple(f for f in FAM.DELTA_BOUND if f in SERVED_FACE)                 # 23 of 36
UNSERVED_FACE = tuple(f for f in FAM.DELTA_BOUND if f not in SERVED_FACE and f'face.adjust_{f}' not in S11_REFUSED)
SKIN_REQUIRED = ('skin.set_texture', 'skin.set_tone')       # AW13: every start sets its skin explicitly
NESTED_KEYS = ('eye_height_in_head', 'face_length', 'face_width_cheekbones', 'head_deg', 'head_mm', 'face_frac',
               'face_y')                                    # AW13: emitted only as values
# R-1 (review M2, N1): a text is split on [^A-Za-z]+, so underscored, hyphenated and digit-joined words split too, and
# each token is case-folded against R1_WORDS.
R1_WORDS = frozenset(('age', 'ages', 'aged', 'young', 'younger', 'middle', 'old', 'older', 'elderly', 'preset',
                      'presets'))
R1_SPLIT = re.compile(r'[^A-Za-z]+')
# A full episode (P26a part 3 v2): r3a_light.release_bundle's bundle (release_target's, no setup, plus light), the
# pooled-mean start (r3a_faces' T-START face: pool_face()), P25's target table. CHARACTER_OPS: a table row's character
# rows (skin and the sclera only). light (P26b's release_bundle adds it): the target's env class
# in prim/env.find_norm's form (lower case, '_' read as ' ': 'park nature', 'studio'), never an HDRI id; the task text
# names it as "(<light> light)".
RELEASE_KEYS = ('licence_tag', 'light', 'meta', 'person_id', 'refs')
# a full spec's ref (P24c f1): these keys of the released ref, plus shot = its image_id (the G14
# label; the shot record itself reaches the runner only from the run's pinned shot_records file)
SPEC_REF_KEYS = ('image_id', 'view', 'size', 'file', 'image_sha256')
LIGHT_RE = re.compile(r'[a-z0-9]+(?: [a-z0-9]+){0,5}')
FULL_ENTRY_KEYS = ('index', 'oracle', 'runner', 'spare', 'spec', 'split', 'start', 'task')   # generate_full's entries
RELEASE_REF_KEYS = ('file', 'image_id', 'image_sha256', 'shot', 'size', 'view')
FULL_START_KEYS = ('face',)        # the pooled mean; the rows are start_calls' at run time
START_SEED_BYTES = 8               # start_seed: 0 .. 2^64 - 1, scene_server prim/skin._start_inputs' range
CHARACTER_OPS = ('skin.set_texture', 'skin.set_tone', 'skin.set_tone_offset', 'skin.set_oiliness', 'skin.set_detail',
                 'skin.set_redness', 'eyes.set_sclera_brightness') + O.LOOKS_OPS     # R3b: plus hair and iris
# P26a's small_start (part 3, main d84df20: runner/r3a_target.small_start): every key of its return is required
START_KEYS = ('block', 'env_note', 'face', 'face_state_sha256', 'licence_tag', 'meta', 'person_id', 'recipe_sha256',
              'ref', 'registry_entry', 'setup', 'setup_sha256', 'version')
START_VERSION = 'r3a_small_start_v1'
START_REF = 'ref1'                                # Q10: the camera rows are ref1's (a small start hands out no image)
START_FACE_OP = 'r3a_start_face'                  # P24c's trusted start load: never an agent tool, never a setup row
SKIN_CALL_RE = re.compile(r"\('(skin\.set_\w+)'")   # the skin calls r3a_target.skin_spec writes, in its order
SCLERA_ROWS = ('eyes.set_sclera_brightness',)
# R3b: r3a_target.r3b_rows' rows of a start, after the sclera row: the style (or hair.remove), the colour, the iris
LOOKS_ROWS = (('hair.grow_style', 'hair.remove'), ('hair.set_colour',)) + tuple((n,) for n in O.IRIS_OPS)
CAMERA_ROWS = ('camera.set_view', 'camera.set_lens', 'camera.set_aperture', 'camera.set_framing')
REGISTRY_KEYS = ('block', 'path', 'recipe_sha256', 'sha256')
BIND_KEYS = ('block_dirs', 'gate', 'gates', 'ledger')
# P26a part 3's precheck_adjust reply (runner/r3a_small.py). A plan the guard refuses is redrawn; a reply that says
# the plan or the evaluation is broken (args, max_ops, library, error) stops the build.
PRECHECK_KEYS = ('call', 'code', 'n_evaluated', 'notes', 'ok', 'rest_key', 'sums', 'text')
REDRAW_CODES = ('geometry', 'anchor', 'other')    # plus r3a_reach.refused_by's '+'-joined guard codes
STOP_CODES = ('args', 'max_ops', 'library', 'error', 'control')     # control: a SERVED_FACE drift (stop, never redraw)
GUARD_CODE_RE = re.compile(r'(?:v1_\w+|edge|blink|eye_edges|flips)(?:\+(?:v1_\w+|edge|blink|eye_edges|flips))*')
ENV_SETUP_OPS = O.ENV_OPS + ('camera.set_white_balance',    # part 3's env_rows map camera.white_balance there
                             'camera.set_ev_offset')         # Round A: a photo's exposure offset (camera.ev_offset)
HEX64 = re.compile(r'[0-9a-f]{64}')
# What the R3a server serves to read (review S1): family_check never counts a read-only call it serves. find takes
# every api.json kind (proto/server.py FIND_KINDS); a measure is served only when scene_server/measure/registry.py
# marks it 'built' (served_measures(), read from that file; M1 of the v2 final check).
PRIM_NS = tuple(sorted({p['namespace'] for p in FAM.API['primitives']} | {'world'}))   # calls that change the character
FIND_KINDS_SERVED = tuple(next(a['range'] for e in FAM.API['library'] if e['name'] == 'cg.find'
                               for a in e['args'] if a['name'] == 'kind'))
API_MEASURES = tuple(m['name'] for m in FAM.API['measures'])
READ_DOC_OPS = ('doc.get', 'doc.show', 'doc.export', 'doc.checkpoint')
# session.zoom is out of R3a (coordinator 17 Nov, from P9's X1-real design: the real server's zoom returns a synthetic
# grey stand-in; P24c refuses it in library_view 'r3a'): not in the system text (SYSTEM_EDITS) or the help tree
# (help_r3a.DROP_FUNCS), and a refused read here.
R3A_OUT_READS = ('zoom',)
R1_FIND_KINDS = ('preset',)        # served; its reply names MetaHuman presets ("MetaHuman preset (face.mix_region)")
REGISTRY_PATH = os.path.join(ROOT, 'scene_server', 'measure', 'registry.py')
BLAS_VARS = ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')

# Drawn bands (inside api.json's range; a test checks): (lo, hi, decimals, smallest change from the current value).
NUM = {
    ('skin.set_tone_offset', 'lighter_share'): (-0.10, 0.10, 2, 0.02),
    ('skin.set_tone_offset', 'warmer_share'): (-0.07, 0.07, 2, 0.02),
    ('skin.set_oiliness', 'share'): (0.15, 0.85, 2, 0.05),
    ('skin.set_redness', 'share'): (0.09, 0.51, 2, 0.05),
    ('skin.set_detail', 'strength'): (0.65, 1.35, 2, 0.05),
    ('eyes.set_sclera_brightness', 'gain'): (0.76, 1.04, 2, 0.03),
    ('eyes.set_iris_melanin', 'od550'): (0.05, 4.5, 2, 0.4),        # R3b: blue .. dark brown
    ('eyes.set_iris_pheomelanin', 'share'): (0.1, 0.95, 2, 0.1),
    ('eyes.set_iris_scatter', 'strength'): (0.6, 3.4, 2, 0.4),
    ('eyes.set_iris_scatter', 'power'): (0.5, 4.0, 2, 0.4),
    ('hair.set_colour', 'melanin'): (0.35, 0.99, 2, 0.05),          # R3b: blond .. black
    ('hair.set_colour', 'redness'): (0.05, 0.9, 2, 0.05),
    ('hair.set_colour', 'grey_share'): (0.1, 0.8, 2, 0.1),
    ('env.set_hdri', 'rotation_deg'): (0, 359, 0, 30),
    ('env.set_hdri', 'strength'): (0.5, 2.0, 2, 0.2),
    ('env.add_light', 'power_w'): (20, 400, 0, 0),
    ('env.add_light', 'azimuth_deg'): (-150, 150, 0, 0),
    ('env.add_light', 'elevation_deg'): (-20, 60, 0, 0),
    ('env.set_grey_world', 'level'): (0.15, 0.85, 2, 0.05),
    ('camera.set_view', 'yaw_deg'): (-24, 24, 0, 4),            # Q9: |yaw| <= 25 deg (re-test on P4's band constants)
    ('camera.set_view', 'pitch_deg'): (-10, 15, 0, 3),
    ('camera.set_view', 'roll_deg'): (-10, 10, 0, 3),
    ('camera.set_lens', 'focal_mm'): (50, 170, 0, 10),
    ('camera.set_aperture', 'fstop'): (2.0, 16.0, 1, 1.0),
    ('camera.set_framing', 'face_frac'): (0.30, 0.60, 2, 0.04),
    ('camera.set_framing', 'face_y'): (0.35, 0.55, 2, 0.03),
    ('camera.set_framing', 'offset_x'): (-0.20, 0.20, 2, 0.04),
    ('env.add_light', 'colour_k'): (2200, 8000, 0, 0),
    ('camera.set_white_balance', 'tint_offset'): (-14, 14, 0, 3),
    # kelvin: inside the legal window of every scene white of 4,000 K or more (serverlib/wb_rule.valid_kelvin); a
    # warmer scene renders it clamped with a note, and the document keeps the asked kelvin (prim/camera.py wb_note)
    ('camera.set_white_balance', 'kelvin'): (2500, 7500, 0, 300),
    ('camera.set_ev_offset', 'ev'): (-1.4, 1.4, 1, 0.3),
}
CIRCULAR = (('env.set_hdri', 'rotation_deg'),)
LOG_SCALE = (('env.add_light', 'power_w'), ('env.add_light', 'colour_k'), ('camera.set_white_balance', 'kelvin'))

FACE_KINDS = tuple((f'face.adjust_{f}', 'delta_mm') for f in FEATURES)
SKIN_KINDS = (('skin.set_texture', 'index'), ('skin.set_tone', 'tone'), ('skin.set_tone_offset', 'lighter_share'),
              ('skin.set_tone_offset', 'warmer_share'), ('skin.set_oiliness', 'share'),
              ('skin.set_redness', 'share'), ('skin.set_detail', 'strength'))
EYES_KINDS = (('eyes.set_sclera_brightness', 'gain'),)
# R3b. hair.set_colour takes melanin and redness together (the library requires both): 'melanin' draws the two,
# 'grey_share' the two and a grey share. hair.remove is drawn only on a start that has a style.
HAIR_KINDS = (('hair.grow_style', 'style'), ('hair.set_colour', 'melanin'), ('hair.set_colour', 'name'),
              ('hair.grow_style', 'style'), ('hair.set_colour', 'grey_share'), ('hair.remove', None),
              ('hair.set_colour', 'name'))
IRIS_KINDS = (('eyes.set_iris_melanin', 'od550'), ('eyes.iris', 'name'), ('eyes.set_iris_pheomelanin', 'share'),
              ('eyes.set_iris_scatter', 'strength'), ('eyes.iris', 'name'), ('eyes.set_iris_scatter', 'power'))
NAMED = (('hair.set_colour', 'name'), ('eyes.iris', 'name'))     # a colour word: the calls and numbers are the table's
ENV_KINDS = (('env.set_hdri', 'rotation_deg'), ('env.set_hdri', 'strength'), ('env.add_light', 'power_w'),
             ('env.add_light', 'colour_k'), ('env.set_grey_world', 'level'))
CAMERA_KINDS = (('camera.set_view', 'yaw_deg'), ('camera.set_view', 'pitch_deg'), ('camera.set_view', 'roll_deg'),
                ('camera.set_lens', 'focal_mm'), ('camera.set_aperture', 'fstop'), ('camera.set_aperture', 'dof'),
                ('camera.set_framing', 'face_frac'), ('camera.set_framing', 'face_y'),
                ('camera.set_framing', 'offset_x'), ('camera.set_white_balance', 'tint_offset'),
                ('camera.set_white_balance', 'kelvin'), ('camera.set_ev_offset', 'ev'))
PARTIAL_KINDS = (('skin.set_tone_offset', 'lighter_share'), ('skin.set_tone_offset', 'warmer_share'),
                 ('camera.set_view', 'yaw_deg'), ('camera.set_view', 'pitch_deg'), ('camera.set_view', 'roll_deg'),
                 ('camera.set_framing', 'face_frac'), ('camera.set_framing', 'face_y'),
                 ('camera.set_framing', 'offset_x'), ('camera.set_aperture', 'fstop'))
PARTIAL_ROW = {'skin.set_tone_offset': ('lighter_share', 'warmer_share'),
               'camera.set_view': ('yaw_deg', 'pitch_deg', 'roll_deg'),
               'camera.set_framing': ('face_frac', 'face_y', 'offset_x'),
               'camera.set_aperture': ('fstop', 'dof')}
UNDO_OTHER_KINDS = (('skin.set_tone_offset', 'lighter_share'), ('camera.set_view', 'yaw_deg'))
KEEP_EDIT_KINDS = SKIN_KINDS + EYES_KINDS + ENV_KINDS + CAMERA_KINDS
FAMILY_KINDS = {'face_delta': FACE_KINDS, 'skin_edit': SKIN_KINDS, 'eyes_edit': EYES_KINDS, 'env_edit': ENV_KINDS,
                'hair_edit': HAIR_KINDS, 'iris_edit': IRIS_KINDS,
                'camera_edit': CAMERA_KINDS, 'partial_update': PARTIAL_KINDS}
EDIT_OPS = O.SKIN_OPS + O.EYES_OPS + O.HAIR_OPS + O.ENV_OPS + O.CAMERA_OPS   # state-changing ops besides face.adjust_*

# ------------------------------------------------------------------------------------------------ text
WHAT = {
    ('skin.set_tone_offset', 'lighter_share'): ('the skin lighter_share offset',
                                                'lighter_share of the skin tone offset'),
    ('skin.set_tone_offset', 'warmer_share'): ('the skin warmer_share offset', 'warmer_share of the skin tone offset'),
    ('skin.set_oiliness', 'share'): ('the skin oiliness share', 'the skin shine (oiliness share)'),
    ('skin.set_detail', 'strength'): ('the skin detail strength', 'the strength of the skin normal map'),
    ('eyes.set_sclera_brightness', 'gain'): ('the sclera brightness gain', 'the sclera brightness'),
    ('eyes.set_iris_melanin', 'od550'): ('the iris melanin (od550)', 'the iris pigment optical depth od550'),
    ('eyes.set_iris_pheomelanin', 'share'): ('the iris pheomelanin share', 'the pheomelanin share of the iris pigment'),
    ('eyes.set_iris_scatter', 'strength'): ('the iris scatter strength', 'the strength of the iris back-scatter'),
    ('eyes.set_iris_scatter', 'power'): ('the iris scatter power', 'the wavelength power of the iris scatter'),
    ('camera.set_view', 'yaw_deg'): ('the camera yaw', 'the camera orbit yaw'),
    ('camera.set_view', 'pitch_deg'): ('the camera pitch', 'the camera orbit pitch'),
    ('camera.set_view', 'roll_deg'): ('the camera roll', 'the camera roll angle'),
    ('camera.set_lens', 'focal_mm'): ('the lens focal length', 'the focal length'),
    ('camera.set_aperture', 'fstop'): ('the aperture f-number', 'the f-stop'),
    ('camera.set_framing', 'face_frac'): ('the framing face_frac', 'the face height share of the frame (face_frac)'),
    ('camera.set_framing', 'face_y'): ('the framing face_y', 'the vertical face position (face_y)'),
    ('camera.set_framing', 'offset_x'): ('the framing offset_x', 'the horizontal framing offset (offset_x)'),
    ('camera.set_white_balance', 'tint_offset'): ('the white-balance tint offset', 'the camera tint offset'),
    ('camera.set_white_balance', 'kelvin'): ('the white-balance kelvin', 'the camera white balance'),
    ('camera.set_ev_offset', 'ev'): ('the exposure offset', 'the EV offset'),
}
UNIT = {'deg': ' deg', 'focal_mm': ' mm', 'kelvin': ' K'}
OTHER = {'lighter_share': 'lighter_share', 'warmer_share': 'warmer_share', 'yaw_deg': 'the yaw',
         'pitch_deg': 'the pitch', 'roll_deg': 'the roll', 'face_frac': 'face_frac', 'face_y': 'face_y',
         'offset_x': 'offset_x', 'fstop': 'the f-number', 'dof': 'the depth of field setting'}
SET_TEMPLATES = ('Set {what} to {v}{u}.', 'Change {what} to {v}{u}.', 'Make {what} {v}{u}.', 'Put {what} at {v}{u}.',
                 'Bring {what} to {v}{u}.', '{What}: {v}{u}.', '{v}{u} for {what}.', 'I want {what} at {v}{u}.',
                 '{What} should be {v}{u}.', '{What} {v}{u}.')
SET_IMPERATIVE = 5                                # the first templates open with a verb (joined in multi_edit)
SPECIAL = {
    ('skin.set_texture', 'index'): ('Use skin texture index {v}.', 'Set the skin texture to index {v}.',
                                    'Switch the skin texture set to index {v}.'),
    ('skin.set_tone', 'tone'): ('Set the skin tone to {v}.', 'Use the {v} skin tone set.',
                                'Change the skin tone set to {v}.'),
    ('hair.grow_style', 'style'): ('Give the head the {v} hair style.', 'Set the hair style to {v}.',
                                   'Change the hair to the {v} style.'),
    ('hair.set_colour', 'melanin'): ('Set the hair colour to melanin {m} and redness {r}.',
                                     'Change the hair colour: melanin {m}, redness {r}.',
                                     'Make the hair colour melanin {m} with redness {r}.'),
    ('hair.set_colour', 'grey_share'): ('Set the hair colour to melanin {m}, redness {r} and grey share {g}.',
                                        'Change the hair colour: melanin {m}, redness {r}, grey_share {g}.',
                                        'Make the hair grey at a share of {g}, with melanin {m} and redness {r}.'),
    ('hair.remove', None): ('Remove the hair.', 'Make the head bald: no scalp hair.', 'Take the scalp hair off.'),
    ('skin.set_redness', 'share'): ('Set the redness on the {region} to {v}.', 'Make the {region} redness share {v}.',
                                    'Change the flush on the {region} region to {v}.'),
    ('camera.set_aperture', 'dof'): {False: ('Turn depth of field off so everything renders sharp.',
                                             'Switch off depth of field (dof False).',
                                             'Render with no depth of field: dof off.'),
                                     True: ('Turn depth of field on.', 'Switch depth of field back on (dof True).',
                                            'Render with depth of field: dof on.')},
    ('env.set_hdri', 'rotation_deg'): ('Turn the environment HDRI {hid} to {v} deg.',
                                       'Keep the HDRI {hid} and set its rotation to {v} deg.',
                                       'Rotate the environment light: HDRI {hid} at {v} deg.'),
    ('env.set_hdri', 'strength'): ('Keep the HDRI {hid} and set its strength to {v}.',
                                   'Set the strength of the environment HDRI {hid} to {v}.',
                                   'Make the light strength of the HDRI {hid} {v}.'),
    ('env.add_light', 'power_w'): ('Add a {kind} light of {p} W at azimuth {az} deg and elevation {el} deg.',
                                   'Add a practical {kind} light: power {p} W, azimuth {az} deg, elevation {el} deg.',
                                   'Put a {kind} light at azimuth {az} deg, elevation {el} deg, with {p} W.'),
    ('env.add_light', 'colour_k'): ('Add a {kind} light of {p} W at azimuth {az} deg and elevation {el} deg, colour '
                                    'temperature {k} K.',
                                    'Add a practical {kind} light: power {p} W, azimuth {az} deg, elevation {el} deg, '
                                    'colour {k} K.',
                                    'Put a {k} K {kind} light at azimuth {az} deg, elevation {el} deg, with {p} W.'),
    ('env.set_grey_world', 'level'): ('Replace the environment with a uniform grey surround at level {v}.',
                                      'Set a grey world at level {v}.',
                                      'Switch to a grey studio backdrop at level {v}.'),
}
FACE_TEMPLATES = ('Change {feat} by {v} mm.', 'Adjust {feat} by {v} mm.', 'Edit the face: {feat} {v} mm.',
                  'Make a {v} mm change to {feat}.', 'Shift {feat} by {v} mm.', '{v} mm on {feat}.', '{feat}: {v} mm.',
                  'Apply {v} mm to {feat}.', 'I want {feat} changed by {v} mm.', '{feat} {v} mm.')
FACE_IMPERATIVE = (0, 1, 3, 4, 7)                 # templates that open with a verb and hold no colon
PLAIN_SHARE = 0.45                                # face rows asked in plain words with the direction in the words
PARTIAL_TEMPLATES = ('Change only {what} to {v}{u}; leave {others} as they are.',
                     'Set {what} to {v}{u} and keep {others} unchanged.',
                     'Only {what} changes: make it {v}{u}. Keep {others}.')
UNDO_FACE = {'plain': ('The last edit went the wrong way. Undo it and change {feat} by {v} mm instead.',
                       'Undo the last change, then change {feat} by {v} mm.',
                       'That last edit was wrong: undo it, then adjust {feat} by {v} mm.'),
             'clamp': ('That last edit was too much. Undo it and change {feat} by {v} mm instead.',
                       'Undo the last edit, then change {feat} by {v} mm.',
                       'Take back the last edit and change {feat} by {v} mm instead.')}
UNDO_OTHER = ('Undo the last change, then set {what} to {v}{u}.',
              'The last edit was wrong. Undo it and set {what} to {v}{u} instead.',
              'Take back the last edit; then set {what} to {v}{u}.')
KEEP_TEMPLATES = ('Keep the last edit. Now also {edit}.', 'The last edit is right; keep it and also {edit}.',
                  'Leave the last edit in place and {edit}.')
FIX_TEMPLATES = ('Make the edit the last cell meant to make.',
                 'The last cell raised an error. Make the edit it was meant to make.',
                 'Fix the last cell and make its edit.')
FIX_KWARGS = ('delta', 'amount', 'value', 'mm', 'd')        # wrong keyword names (none names another unit)


class BuildError(RuntimeError):
    """The build cannot go on (a source that breaks its contract, a family out of draws or spares): fail closed."""


# ------------------------------------------------------------------------------------------------ small helpers
def seed_rng(*parts, salt=None):
    """random.Random seeded from sha256 bytes of the salt and the parts (never crc32: the affine subset trap)."""
    h = hashlib.sha256('\x00'.join([SALT if salt is None else salt] + [str(p) for p in parts]).encode()).digest()
    rng = random.Random(int.from_bytes(h, 'big'))
    rng._attempt = parts[3] if len(parts) == 4 and type(parts[3]) is int else 0
    return rng


def canon(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), ensure_ascii=False)


def sha_of(obj):
    return hashlib.sha256(canon(obj).encode('utf-8')).hexdigest()


def mix_sha256():
    """PREREG_R3a's pin of the mix: sha256 of R3A_MIX as canonical JSON."""
    return sha_of([list(r) for r in R3A_MIX])


def fam_key(family, recovery, variant=None):
    return '/'.join(x for x in (family, recovery, variant) if x)


def family_of(family, recovery):
    """A report name, 'family/recovery' (drive.family_of's form). Not C13's stratum: that is
    runner/keep_time.stratum_of, (task.kind, task.family), the one definition; nothing here decides
    C13 by this name."""
    return family + ('/' + recovery if recovery else '')


def api_range(call, arg):
    return FAM.ARGS[call][arg].get('range')


def api_default(call, arg):
    d = FAM.ARGS[call][arg].get('default')
    return d if isinstance(d, (bool, int, float, str)) else None


def lit(v):
    """A value as the cell's code writes it (strings double-quoted, as oracle_dev and E7 write them)."""
    if isinstance(v, bool):
        return repr(v)
    if isinstance(v, str):
        return json.dumps(v)
    return fmt_num(v)


def fmt_num(v, dp=None):
    if isinstance(v, int) and not isinstance(v, bool):
        return str(v)
    if dp is None:
        return repr(float(v))
    return f'{v:.{dp}f}'


def words(f):
    return f.replace('_', ' ')


def slot_key(call, args):
    """The document slot a call writes: set_redness is per region; every other set_* call is one slot."""
    if call == 'skin.set_redness':
        return f'{call}:{dict(args).get("region")}'
    return call


def state_of(calls):
    """{slot: {arg: value}} of the set_* rows of a call list ({name, args} dicts or (name, args) pairs)."""
    cur = {}
    for c in calls:
        name, args = (c['name'], c['args']) if isinstance(c, dict) else c
        if name in EDIT_OPS and name.split('.', 1)[1].startswith('set_'):
            k = slot_key(name, args)
            cur[k] = dict(cur.get(k, {}), **dict(args))
        elif name == 'hair.grow_style':                # R3b: the style slot (hair.remove empties it)
            cur[name] = dict(args)
        elif name == 'hair.remove':
            cur.pop('hair.grow_style', None)
    return cur


def current(cur, call, arg, region=None):
    k = slot_key(call, {'region': region}) if call == 'skin.set_redness' else call
    if arg in cur.get(k, {}):
        return cur[k][arg]
    return api_default(call, arg)


def r1_hits(text):
    """The R-1 tokens of a text (R1_WORDS; split on [^A-Za-z]+, case-folded)."""
    return [t for t in R1_SPLIT.split(text or '') if t.casefold() in R1_WORDS]


# ------------------------------------------------------------------------------------------------ runner modules
_RUN = {}


def runner():
    """(episode, records, r3a_markers) of this tree's runner/ (imported once; refused if another tree's is loaded)."""
    if not _RUN:
        if ROOT not in sys.path:
            sys.path.insert(0, ROOT)
        mods = [importlib.import_module(f'runner.{n}') for n in ('episode', 'records', 'r3a_markers')]
        for m in mods:
            if not os.path.realpath(m.__file__).startswith(os.path.realpath(ROOT) + os.sep):
                raise BuildError(f'{m.__name__} is not this tree\'s ({m.__file__})')
        _RUN['m'] = mods
    return _RUN['m']


def quiet_import(name):
    """importlib.import_module(name) with the BLAS variables put back afterwards (P26a's modules set one BLAS thread
    for their own processes at import; this process's environment does not change)."""
    runner()
    saved = {k: os.environ.get(k) for k in BLAS_VARS}
    try:
        return importlib.import_module(name)
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def small_module():
    """runner/r3a_small.py of this tree (P26a part 3: small_start_authority, precheck_adjust), imported once (BLAS
    variables put back) and refused if another tree's is loaded."""
    if 'small' not in _RUN:
        m = quiet_import('runner.r3a_small')
        if not os.path.realpath(m.__file__).startswith(os.path.realpath(ROOT) + os.sep):
            raise BuildError(f'{m.__name__} is not this tree\'s ({m.__file__})')
        _RUN['small'] = m
    return _RUN['small']


def setup_sha(setup):
    """r3a_target.setup_sha256 (P26a part 3: R2g-a's canonical JSON, NaN and Infinity refused): the one setup hash."""
    try:
        return target_module().setup_sha256(setup)
    except (TypeError, ValueError) as e:
        raise BuildError(f'the setup has no canonical JSON ({type(e).__name__})') from None


def target_module():
    """runner/r3a_target.py of this tree (P26a: where the start rows and T-START's face come from), imported once and
    refused if another tree's is loaded. Its import (r3a_faces) sets the one-BLAS-thread variables for P26a's own
    processes; they are put back here, so this process's environment does not change."""
    if 'tgt' not in _RUN:
        m = quiet_import('runner.r3a_target')
        for x in (m, m.F, m.TT):
            if not os.path.realpath(x.__file__).startswith(os.path.realpath(ROOT) + os.sep):
                raise BuildError(f'{x.__name__} is not this tree\'s ({x.__file__})')
        _RUN['tgt'] = m
    return _RUN['tgt']


LIGHT_FILE = os.path.join('runner', 'r3a_light.py')


def light_module():
    """runner/r3a_light.py of this tree (P26b, coordinator 17 Nov: release_bundle(rec, refs, gate, ledger, block_dir),
    release_target's bundle plus 'light'), imported once and refused if another tree's is loaded. Not in this tree
    (main 744a3f9 has none yet): SourceStop, so a full build stops; small builds never call it."""
    if 'light' not in _RUN:
        if not os.path.isfile(os.path.join(ROOT, LIGHT_FILE)):
            raise SourceStop(f'{LIGHT_FILE} (P26b) is not in this tree: a full build needs its release_bundle')
        m = quiet_import('runner.r3a_light')
        if not os.path.realpath(m.__file__).startswith(os.path.realpath(ROOT) + os.sep):
            raise BuildError(f'{m.__name__} is not this tree\'s ({m.__file__})')
        _RUN['light'] = m
    return _RUN['light']


def skin_rows():
    """The start's skin rows, as r3a_target writes them (review M1): skin_spec's skin calls in its order (read from its
    source; r3a_target keeps no constant for them), its last call skin.set_redness once per REDNESS_REGIONS region
    (5 on main: 10 rows). AW13: every start sets its skin explicitly."""
    T = target_module()
    calls = SKIN_CALL_RE.findall(inspect.getsource(T.skin_spec))
    if len(calls) < 2 or calls[-1] != 'skin.set_redness' or len(set(calls)) != len(calls) or \
            not set(SKIN_REQUIRED) <= set(calls):
        raise BuildError(f'r3a_target.skin_spec writes {calls}: not the skin calls ending with skin.set_redness')
    return tuple(calls[:-1]) + ('skin.set_redness',) * len(T.REDNESS_REGIONS)


def redness_regions():
    return tuple(target_module().REDNESS_REGIONS)


def face_library():
    return target_module().F.LIBRARY_NAME


def pool_face():
    """T-START's pooled-mean face ref, as start_face_ref returns it: {library, id, sha256} from runner/r3a_faces.py
    (LIBRARY_NAME, POOL_MEAN_FACE, T_START_POOL_SHA)."""
    F = target_module().F
    return {'library': F.LIBRARY_NAME, 'id': F.POOL_MEAN_FACE, 'sha256': F.T_START_POOL_SHA}


_MEASURE_STATUS = []


def measure_status():
    """{api.json measure: registry status} of scene_server/measure/registry.py (help_r3a.measure_statuses: the file's
    syntax tree, never imported; a row without a status is 'pending'; an api.json measure without a row is 'pending'
    too). A registry row that is not an api.json measure, or anything unreadable, stops the build."""
    if not _MEASURE_STATUS:
        try:
            st = H.measure_statuses(REGISTRY_PATH)
        except (OSError, ValueError, SyntaxError) as e:
            raise BuildError(f'measure/registry.py: {str(e)[:200]}') from None
        if not set(st) <= set(API_MEASURES):
            raise BuildError('measure/registry.py: a SPECS row is not an api.json measure')
        _MEASURE_STATUS.append({m: st.get(m, 'pending') for m in API_MEASURES})
    return dict(_MEASURE_STATUS[0])


def served_measures():
    """The measures the R3a server serves: status 'built' (M1). 'pending' is refused by the real
    server (client.py, service.py: not built yet on the real server); 'refused_r3a' is not served in R3a."""
    return tuple(sorted(m for m, s in measure_status().items() if s == 'built'))


def refused_measures():
    """Every api.json measure the R3a server refuses: its registry status is not 'built'."""
    return tuple(sorted(m for m in API_MEASURES if m not in served_measures()))


def changes_state(name):
    """True for a primitive (a namespace that changes the character) and doc.undo / doc.restore."""
    return name.split('.', 1)[0] in PRIM_NS or name in ('doc.undo', 'doc.restore')


def read_problem(name, args):
    """None, or why the R3a server refuses a read-only call: an unknown name, a find kind outside api.json's, a
    measure the registry does not mark 'built' (M1; review S1: find and the built measures are never problems; help()
    is local).
    One served read is still a problem, fail closed under R-1: find(kind='preset'), whose reply names presets. zoom
    (R3A_OUT_READS) is out of R3a: the real server's zoom is a synthetic grey stand-in."""
    if name in R3A_OUT_READS:
        return f'{name}: out of R3a (the real server\'s zoom is a synthetic grey stand-in; ruled 17 Nov)'
    if name in O.SESSION_OPS:
        kind = (args or {}).get('kind')
        if name == 'find' and kind not in FIND_KINDS_SERVED:
            return f'find(kind={kind!r}): not a find kind'
        if name == 'find' and kind in R1_FIND_KINDS:
            return f'find(kind={kind!r}): its reply carries R-1 words (fail closed)'
        return None
    if name in API_MEASURES:
        return None if name in served_measures() else \
            f'{name}: refused in R3a (registry status {measure_status()[name]!r}, not built)'
    if name in READ_DOC_OPS:
        return None
    return f'{name}: not an R3a call'


# ------------------------------------------------------------------------------------------------ the system text
# The R3a code-form system text: plans.system_text('code') with these replacements, each matching exactly once
# (they edit the R3a text only; cheatsheet.txt and api.json stay as built).
SYSTEM_EDITS = (
    ('FACE (order: start_from, fit_measured, deltas; deltas in mm hold', 'FACE (deltas in mm hold'),
    (' To check an edit, compare_edit two renders of one shot.', ''),      # compare_edit: pending (M1)
    ('cg.face.start_from()  # Reset the face to the mean face of the start pool of the '
     '1,199 v2.1 faces (L2_0865 held back); fit_measured is then centred on this face\n', ''),
    ('cg.face.fit_measured(**s["fit_args"])  # set the face from compare_shape\'s target estimates s (absolute; '
     'replaces an earlier fit, clears deltas)\n', ''),
    ("for the sum of a feature's deltas since the start or fit:", "for the sum of a feature's deltas since the start:"),
    ('cg.show(*images); cg.zoom(image, part) -> image. parts: eyes eye_left eye_right brows nose mouth ear hairline '
     'parting beard cheek hair_ends\n', 'cg.show(*images)\n'),          # zoom: out of R3a (R3A_OUT_READS)
    ('shape the face with fit_measured and the deltas', 'shape the face with the deltas'),
    ('cg.measure.compare_shape(refs, renders)  # References vs renders in matched views and light (P1 or P2; P0 '
     'refused)\n  -> per feature: target_mm, se_mm; form (abs / pair), light (abs only); fit_args (optional: the 26 '
     'keyword arguments of face.fit_measured, printed only when face.fit_measured is available on the renders\' '
     'face); views, tier',
     'cg.measure.compare_shape(refs, renders)  # References vs renders in matched front views and light (P1 or P2; P0 '
     'refused; |yaw| over 25 deg refused)\n  -> a table, one row per feature it can read (the vertical ones: chin, '
     'philtrum, lips): target_mm se_mm current_mm form; its last line gives the edit step'),                 # P13 batch 1: shape_body's rows; no fit_args row where no fit is served (r3a)
    #                           (re-anchored on main 744a3f9: P13 batch 2 reworded the fit_args text; the R3a text is
    #                           unchanged)
    ('(153 indices of the 2K library; the index is the age and wrinkle dial)', '(153 indices of the 2K library)'),
    ('kinds: hair_style hdri skin iris_pattern makeup_colour top_colour preset expression',
     'kinds: hair_style hdri skin'),                                    # R3b: the stored hair styles are listed
    # v2: only what the R3a server serves
    ('_mm, _deg, _k (kelvin), ev, _um, _cm2 (per cm2), _w, _m', '_mm, _deg, _k (kelvin), ev, _w, _m'),
    ('Full docs: help(cg.hair.part).', 'Full docs: help(cg.skin.set_tone).'),
    ('cg.refs: the reference images [ref1, ref2, ...];',
     'cg.refs: the reference images [ref1, ref2, ...] (empty in a task without references);'),
    (' match:<ref> close:<part>.', ' match:<ref>.'),
    ('Skills: from chargen.skills import hair_style. Shipped: studio_light, shot, hair_style, hairline_for, '
     'coily_style, brows_for, beard_style, clean_shaven, sideburn_blend, makeup_look, top_for, iris_for. Source: '
     'help(hair_style);',
     'Skills: from chargen.skills import shot. Shipped: studio_light, shot. Source: help(shot);'),
    ('  # several features at once; or cg.face.adjust_<feature>(delta_mm=d).',
     '  # several features at once (one adjust_<feature> call each); or cg.face.adjust_<feature>(delta_mm=d).'),
    ('lengths: face_length 27.4, forehead_height', 'lengths: forehead_height'),
    ('eye_height 1.8, eye_size ~2\n', 'eye_height 1.8\n'),
    ('lower_lip_height 3.06, lip_fullness ~4, upper_lip_projection', 'lower_lip_height 3.06, upper_lip_projection'),
    ('# F-number (depth of field)', '# f-number (depth of field)'),       # the R3a text's spelling
    ('-> de2000, dL, da, db, ratio_dL, ratio_da, ratio_db', '-> de2000, dL, da, db'),   # registry R3A_REFUSED keys
    ('# Flush on one region (cheeks, nose, chin, forehead)',
     '# Flush on one region (cheeks, nose, chin, forehead, ears)'),                  # N3: the enum serves ears too
)
# v2: whole blocks the R3a server never serves, cut from the start marker up to the end marker (each marker
# found exactly once, in that order):
#   the eye placement line   face_length, eye_size, eye_height_in_head, eye_depth, eye_spread, eyeball_size and
#                            lip_fullness are not among the 23 face controls it builds (SERVED_FACE)
#   face.mix_region          refused on every R3a face
#   the iris ops             no iris row in R3a (Q5: the sclera only; oracle_r2.op_problem); the R3a target has none
#   HAIR ... EXPRESSION      hair is S11-refused and no R3a family builds it (R6 gate); brows, lashes, beard, makeup
#                            and top are not built on the real server (backend.on_prim: 'hair and the rest in M3');
#                            expr.* is refused (every task is neutral)
#   measure.hair, measure.iris_colour, measure.brows   status refused_r3a (scene_server/measure/registry.py); fit.4
#                            serves measure.hair as the texture read (its line comes back in SYSTEM_HAIR)
#   measure.face_points, compare_edit; measure.expression, skin_detail, segment   status pending: not built on the
#                            real server (M1 of the v2 final check, ruled 17 Nov: (a), cut from the text)
SYSTEM_CUTS = (
    ('  eye placement: eye_height_in_head', '  mouth: mouth_width'),
    ('cg.face.mix_region  # refused until its redesign', 'EYES (one material for both eyes)'),
    ('cg.eyes.set_iris_ring(', 'cg.eyes.set_sclera_brightness('),      # R3b keeps melanin, pheomelanin, scatter
    ('HAIR (grow first, then ops;', 'LIGHT (exposure is metered for you'),
    ('cg.measure.hair(image)', 'cg.measure.light(image)'),
    ('cg.measure.face_points(image)', 'cg.measure.compare_shape(refs, renders)'),
    ('cg.measure.expression(image)', '\n<tools>'),
)


# R3b: text put in after the cuts, each before its anchor (found exactly once): the hair part's three calls
SYSTEM_INSERTS = (
    ('LIGHT (exposure is metered for you',
     'HAIR (one stored style and its colour; the brows take the hair colour)\n'
     'cg.hair.grow_style(style)  # Put a stored hair style on the head; cg.find(kind="hair_style") lists the styles\n'
     'cg.hair.set_colour(melanin=0.3..0.995, redness=0..1, grey_share=0..0.95)  # Hair colour: melanin concentration '
     '(0.35 light blond .. 0.99 black), red share, grey share\n'
     'cg.hair.remove()  # No scalp hair (bald)\n'
     '# hair colour words as melanin, redness, grey_share: black 0.98 0.13 0; jet black 0.99 0.08 0; '
     'dark brown 0.93 0.22 0; brown 0.85 0.32 0; chestnut 0.84 0.5 0; light brown 0.72 0.38 0; dark blond 0.6 0.4 0; '
     'blond 0.48 0.4 0; golden blond 0.47 0.5 0; light blond 0.37 0.35 0; platinum blond 0.31 0.25 0; '
     'strawberry blond 0.5 0.65 0; red 0.7 0.8 0; ginger 0.62 0.85 0; copper 0.72 0.9 0; auburn 0.82 0.7 0; '
     'grey 0.9 0.2 0.75; dark grey 0.96 0.15 0.6; silver 0.9 0.2 0.85; white 0.9 0.2 0.95; '
     'salt-and-pepper 0.96 0.15 0.4\n'
     '# also: redhead = red; brunette = brown; fair-haired = blond; raven = jet black\n'),
    ('cg.eyes.set_sclera_brightness(',
     '# eye colour words as od550, share, strength, power: dark brown 4.2 0.75 1.5 1; brown 1.9 0.8 2 1; '
     'hazel 0.75 0.95 2.2 3.5; amber 0.95 1 3 0.3; green 0.45 1 0.75 4; blue 0.02 0.5 0.65 4; grey 0.1 0.9 1.05 3.6; '
     'blue-grey 0.2 1 0.32 4.5\n'
     '# also: sky-blue = blue; emerald = green; chocolate = dark brown\n'),
    # R3b, after the first model's live tests: look names up; say what cannot be done
    ('\nSESSION\n',
     '\n- A name you do not know (a hair style, an HDRI, a skin): list the names with cg.find first, then use one it '
     'prints. Never guess a name; after a wrong-name error, look the name up.\n'
     '- If a request, or a part of it, has no call here (glasses, clothes, expressions, a beard, makeup, the body): do '
     'not invent a call. Do the part that can be done, say in one sentence what cannot be done, and submit.\n'
     # 22 Nov, after the second model's live tests (wording agreed with the short-task lists): colour words in
     # full, relative requests from the read value, an empty look-up, and a measured gap acted on
     '- A colour word sets every value of its row: hair in one cg.hair.set_colour call with melanin, redness and '
     'grey_share; eyes with all three iris calls.\n'
     '- A relative request (darker, a bit greyer, closer): read the current value with cg.doc.get(call=...), then set '
     'the current value plus or minus a step. If it is already at its limit, say so and change nothing.\n'
     '- If cg.find prints NOTHING FOUND, nothing matches: try once more with a nearer word or the class. If that '
     'finds nothing either, say that it does not exist and change nothing.\n'
     '- A measurement that prints a gap (cg.measure.compare_colour, cg.measure.compare_shape) is acted on the same '
     'way: change the value by a step computed from the printed difference, then measure again '
     '(cg.measure.compare_shape: one edit per row, as its last line says). Submit when the gaps are small.\n'
     '- An edit the face guards refuse is left out: write the cell again without it.\n'
     # 22 Nov (the user: the model looks at its render next to the photos and fixes what does not match)
     '- After each step, look at your picture next to the reference photos. If something does not match (the '
     'framing, the view, the light, the hair, the eyes, the skin, a part of the face), say in one sentence what does '
     'not match, fix only that, and look again. If it matches, go on.\n'
     '- Capture notes in a task (lens, framing, lights, place) say how the reference photo was taken: set them as '
     'written. A place given in words is looked up with cg.find(kind="hdri", query=...).\n'
     '- A skin texture is looked up by what the photo shows, one level per part: cg.find(kind="skin", query="low '
     'wrinkles no stubble medium marks"); take an index it lists with those levels.'),
)
# Expressions (expr_switch.ON only: off, the text is the one before). (old, new), each old found once in the
# text the tables above give. The call is cg.expr.set: api.json's own name for it holds an R-1 word.
SYSTEM_EXPR = (
    ('(glasses, clothes, expressions, a beard, makeup, the body)', '(glasses, clothes, a beard, makeup, the body)'),
    ('take an index it lists with those levels.',
     'take an index it lists with those levels.\n'
     '- If the other photos show an expression (the main photo, ref1, is neutral): match the neutral face first. As '
     'the last step set the expression with one cg.expr.set call and look at it under the camera of a photo that '
     'shows it: render views=["match:<that photo>"] for a close-up, else for a three-quarter view. With neither, look '
     'closely in your own camera: cg.camera.set_framing(face_frac=0.6), render views=["front"], then set the framing '
     'back. Submit with the expression set.'),
    ('LIGHT (exposure is metered for you',
     'EXPRESSION (of the shot, not of the person; the face and colour measures need a neutral face)\n'
     'cg.expr.set(name=neutral|smile|smile_teeth|laugh|surprise|fear|angry|sad|disgust|frown|squint|pucker|smirk, '
     'intensity=0..1)  # One named expression at a strength: 0.3 slight, 0.5 moderate, 0.9 strong\n'
     'cg.expr.blink(amount=0..1)  # Close both eyes by a share (1 = closed)\n'
     'cg.expr.open_jaw(mm=0..33)  # Open the jaw: mm between the front teeth\n'
     'cg.expr.set_gaze(yaw_deg=-30..30, pitch_deg=-20..20)  # Turn the eyes (+ yaw = toward the subject\'s left, '
     '+ pitch = up); the head does not turn\n'
     'cg.expr.reset()  # A neutral face again\n'
     'LIGHT (exposure is metered for you'),
)


# Round A (ROUND_A_TEXT only: off, the text is the one before). (old, new), each old found once in the
# text the tables above give with the expressions on.
ROUND_A_TEXT = True
SYSTEM_ROUND_A = (
    ('set them as written. A place given in words is looked up with cg.find(kind="hdri", query=...).\n',
     'set them as written. A place given by its kind and a word of its name is looked up with both in one query: '
     'cg.find(kind="hdri", query="<kind> <word>").\n'
     '- A fact the notes do not give ("not noted") is read from the photo or left alone. The framing: '
     'cg.measure.camera_pose(image=cg.refs[0]) reads face_frac, face_y and offset_x, set with cg.camera.set_framing '
     '(as it reads the view\'s yaw and roll). The lens: leave it as it is. The lights: cg.measure.light(image=cg.refs[0]) '
     'reads the side the key light is on; add one light there. The place: look up the kind of place the photo shows '
     'and set one of the places listed. Then compare its light with the photo\'s: cg.measure.light on cg.refs[0] and '
     'on a render of your own view (views=["front"]). If both read a key light and the two key_az_deg are more than '
     '40 apart, turn the place: rotation_deg = (the photo\'s key_az_deg - your view\'s) % 360. If one reads a key '
     'light and the other is refused for want of one, set another listed place of that kind, at most two more.\n'
     '- Before you submit, render your own view (views=["front"]) once more: the finished head in the camera, place '
     'and light you set (a match view shows it under the photo\'s).\n'
     '- A measure may refuse a photo (a face turned too far, a mouth that is not at rest, a light that was not '
     'noted) or print fewer rows. Do not ask it again for that photo. If another photo can give the rows (a front '
     'view with the mouth at rest), measure there once; else leave that fix out, go on, and submit.\n'),
    ('- If the other photos show an expression (the main photo, ref1, is neutral): match the neutral face first. As '
     'the last step set the expression with one cg.expr.set call and look at it under the camera of a photo that '
     'shows it: render views=["match:<that photo>"] for a close-up, else for a three-quarter view.',
     '- If the photos show an expression: match the face at rest first (the face and colour measures need your '
     'render at rest). As the last step set what the photo shows: a named expression with one cg.expr.set call, or '
     'an open mouth or lowered eyelids with cg.expr.open_jaw or cg.expr.blink: the main photo\'s (ref1) if it '
     'shows one, else the other photos\'. Look at it under the camera of a photo that shows it: render '
     'views=["match:ref1"] if ref1 shows it, else views=["match:<that photo>"] for a close-up, else for a '
     'three-quarter view.'),
    ('cg.find(kind, query) -> ids. kinds: hair_style hdri skin\n',
     'cg.find(kind, query, page=1) -> ids. kinds: hair_style hdri skin. A long hdri listing comes in pages: its last '
     'row says how many more match and names the next page\n'),
    ('cg.measure.camera_pose(image)  # Camera yaw and roll (deg) about the face\n'
     '  -> yaw_deg, pitch_deg (always None: not measured), roll_deg, distance_m (always None), focal_mm (always None)',
     'cg.measure.camera_pose(image)  # Camera yaw and roll (deg) about the face, and the face\'s framing in the '
     'picture\n'
     '  -> yaw_deg, pitch_deg (always None: not measured), roll_deg, distance_m (always None), focal_mm (always None), '
     'face_frac, face_y, offset_x (as cg.camera.set_framing takes them; None where the picture does not give them)'),
)


# Round B (ROUND_B_TEXT only, on top of Round A's text). (old, new), each old found once in the text the
# tables above give with Round A on.
ROUND_B_TEXT = True
SYSTEM_ROUND_B = (
    ('(as it reads the view\'s yaw and roll). The lens: leave it as it is.',
     '(as it reads the view\'s yaw and roll). The camera pitch: the same reading\'s pitch_deg, set with '
     'cg.camera.set_view; where it is None, leave the pitch as it is. The lens: leave it as it is.'),
    ('cg.measure.camera_pose(image)  # Camera yaw and roll (deg) about the face, and the face\'s framing in the '
     'picture\n'
     '  -> yaw_deg, pitch_deg (always None: not measured), roll_deg,',
     'cg.measure.camera_pose(image)  # Camera yaw, pitch and roll (deg) about the face, and the face\'s framing in '
     'the picture\n'
     '  -> yaw_deg, pitch_deg (None where the picture does not give it: a face turned over 20 deg, lips apart), '
     'roll_deg,'),
    # the light measure's side-only answer (light.py's ROUND B)
    ('reads the side the key light is on; add one light there. The place:',
     'reads the side the key light is on; add one light there: at its key_az_deg, or where that is None at '
     'azimuth_deg 45 for key_side left and -45 for right. The place:'),
    ('turn the place: rotation_deg = (the photo\'s key_az_deg - your view\'s) % 360. If one reads a key '
     'light and the other is refused for want of one, set another listed place of that kind, at most two more.\n',
     'turn the place: rotation_deg = (the photo\'s key_az_deg - your view\'s) % 360. Where a reading gives the side '
     'alone (key_az_deg None), the two differ only on opposite sides, left against right (a key_az_deg within 15 of '
     '0 is on neither): turn the place the same way, with 45 for left and -45 for right in place of the missing '
     'key_az_deg. If your view reads a key_az_deg and the photo is refused for want of a key light: a '
     'key_fill_ratio of at most 1.25 times the measure\'s floor (1.5 for |key_az_deg| up to 90, 3.0 beyond) counts '
     'as no key light, and the two agree. A key_az_deg beyond 90 (the key behind the face plane) in one and a '
     'refusal that says little direct light reaches the face in the other agree too. Else, where the photo\'s '
     'refusal says the key is behind the head, turn the '
     'place half round first (rotation_deg=180); where it says no one key fits, or the half turn did not help, set '
     'another listed place of that kind (of any page you read), at most two more; with no other place of the kind '
     'listed, turn the one you have half round once. If the photo reads a key light '
     'and your view is refused for want of one, set another listed place likewise. At most three turns and other '
     'places in a build, and none after the last look once you have sent 15 code cells.\n'),
    # 25 Nov, after the rehearsal: the head handed in looks as the main photo does
    ('then set the framing back. Submit with the expression set.',
     'then set the framing back. Submit with the expression set if the main photo (ref1) shows it. If ref1 shows '
     'the face at rest and only a later photo shows the expression, call cg.expr.reset() before the last render of '
     'your own view: the head you hand in is at rest, as in ref1.'),
    ('cg.measure.light(image)  # Key light azimuth (deg) and key/fill ratio from the face\'s shading\n'
     '  -> key_az_deg (-180 to 180: 0 = the key in front of the face, + = towards the subject\'s left), key_el_deg '
     '(always None: not measured), key_fill_ratio (key plus fill over fill; at most 50), fit_r2',
     'cg.measure.light(image)  # Key light azimuth (deg), key/fill ratio and side from the face\'s shading\n'
     '  -> key_az_deg (-180 to 180: 0 = the key in front of the face, + = towards the subject\'s left; None where '
     'no one key fits and only the side is read), key_el_deg (always None: not measured), key_fill_ratio (key plus '
     'fill over fill; at most 50; None with the azimuth), fit_r2, key_side (left, right: the subject\'s; front)'),
    # the face controls read from the photo's face points (measure/readout.py)
    ('Submit when the gaps are small.\n',
     'Submit when the gaps are small.\n'
     '- The face from the photo itself: cg.measure.face_points(image=cg.refs[0]) reads, from a front photo with the '
     'face at rest, the edit of each face control it can read: edit_mm, counted from the start head, with its error '
     'se_mm. Where it refuses the main photo, ask it for each later photo in turn until one gives rows. Set every row once, before the other face steps: cg.face.adjust_<control>(delta_mm=edit_mm). A control '
     'without a row stays as it is, and a control set from its row is not stepped again from compare_shape\'s '
     'table.\n'),
    ('cg.measure.compare_shape(refs, renders)  # References',
     'cg.measure.face_points(image)  # The face controls read from one front photo at rest (a face turned over 20 '
     'deg, lips apart or a smile: refused)\n'
     '  -> per control: edit_mm (the cg.face.adjust_<control> delta from the start head), se_mm\n'
     'cg.measure.compare_shape(refs, renders)  # References'),
)
# Round B: the scripted builds take their face edits from the read-out's printed rows (ReactivePolicy: oracle['face']
# = 'readout'), not from the fitted values no photo reading reaches (the coordinator's ruling of 24 Nov)
ROUND_B_READOUT = True
# The fitter round: the face of a scripted full build is the full shape (ReactivePolicy fit.1: oracle['face']
# = 'fit': measure.face_fit over the photos, face.set_shape, the read-out as a second opinion), with the photos at rest
# held at rest and a posed photo's mouth left out (face_fit_plan; what the photo shows). fit.3: the tool reads
# each photo's expression itself, so the call names the photos only (face_fit_plan stays in the entry: the true plan)
FACE_FIT = os.environ.get('CHARGEN_FACE_FIT', '1') != '0'     # '0': the Round B read-out builds (a comparison run)
# fit.4: the scripted full builds read the main photo's hair texture (measure.hair: tight, loose or none)
# and list that class's styles (find(kind="hair_style", query=<the read>)) before a style is grown (oracle_r2 fit.4);
# fit.5 (the same day): the read words carry tight hair's length: tight-crop, tight-longer, loose or none
HAIR_READ = True
# FIT_TEXT: the system text's face lines for those builds (SYSTEM_FIT, on top of Round B's)
FIT_TEXT = True
SYSTEM_FIT = (
    ('- The face from the photo itself: cg.measure.face_points(image=cg.refs[0]) reads, from a front photo with the '
     'face at rest, the edit of each face control it can read: edit_mm, counted from the start head, with its error '
     'se_mm. Where it refuses the main photo, ask it for each later photo in turn until one gives rows. Set every row '
     'once, before the other face steps: cg.face.adjust_<control>(delta_mm=edit_mm). A control without a row stays as '
     'it is, and a control set from its row is not stepped again from compare_shape\'s table.\n',
     '- The face from the photos: f = cg.measure.face_fit(images=[every photo]) fits one head shape to all the photos '
     'together. It reads each photo\'s expression itself (a photo at rest is held at rest; a smile or parted lips '
     'leave that photo\'s mouth out) and says so in one line per photo; it prints each photo\'s fit and shows an '
     'overlay image per photo (the photo with the fitted points and arrows to the photo\'s own). Where it refuses a photo (turned too far, or no face found), fit again without that '
     'photo; where a '
     'later photo prints a fit_pct over 4, fit once more without it. Set the shape in a cell of its own: '
     'cg.face.set_shape(weights=f["shape"]["weights"]). Then read the main photo with cg.measure.face_points (each '
     'later photo in turn where it refuses the main one) and move each control it gives halfway from the fit\'s '
     'reading to its own: cg.face.adjust_<control>(delta_mm=0.5 * (fp[control]["edit_mm"] - f[control]["fit_mm"])). '
     'After the shape, compare_shape\'s table is not used. Where no photo can be fitted, set the face points\' rows '
     'once instead: cg.face.adjust_<control>(delta_mm=edit_mm).\n'),
    ('cg.measure.face_points(image)  # The face controls read from one front photo at rest',
     'cg.measure.face_fit(images)  # One head shape fitted to 1-3 photos together (each its own camera and '
     'expression, the expression read from the photo itself; a photo turned over 60 deg: refused)\n'
     '  -> shape (weights: for cg.face.set_shape), per control fit_mm (from the start head), per photo (photo1-photo3): '
     'image, yaw_deg, expression, fit_pct and mouth_pct (% of the eye distance), overlay (an image, shown), and one '
     'line of what the photo shows and what the fit did with it\n'
     'cg.measure.face_points(image)  # The face controls read from one front photo at rest'),
    ('FACE (deltas in mm hold the other features and the eyeball placement; broken meshes refused)\n',
     'FACE (deltas in mm hold the other features and the eyeball placement; broken meshes refused)\n'
     'cg.face.set_shape(weights)  # The whole face shape at once: the weights cg.measure.face_fit prints (pass '
     'f["shape"]["weights"]). It replaces the face and clears the deltas set before it; deltas after it add on top. '
     'The face stays a blend of the library\'s heads (the same mesh), so expressions and blinks work on it\n'),
)


# fit.4: the hair texture read (measure.hair) and the look-up by its word (SYSTEM_HAIR, after SYSTEM_FIT);
# fit.5 (the same day): the read words carry tight hair's length (tight-crop, tight-longer)
SYSTEM_HAIR = (
    ('- A name you do not know (a hair style, an HDRI, a skin): list the names with cg.find first, then use one it '
     'prints. Never guess a name; after a wrong-name error, look the name up.\n',
     '- A name you do not know (a hair style, an HDRI, a skin): list the names with cg.find first, then use one it '
     'prints. Never guess a name; after a wrong-name error, look the name up.\n'
     '- The hair style: h = cg.measure.hair(image=cg.refs[0]) reads the hair\'s texture from the main photo, with the '
     'length of tight hair: tight-crop (curly or coily, cut close to the scalp), tight-longer (curly or coily, '
     'longer), loose (straight or wavy) or none. List the styles of that word with '
     'cg.find(kind="hair_style", query=h["texture"]) and grow the one whose length and look match the photos. Where '
     'it reads none, the head has no scalp hair (cg.hair.remove()). Where it refuses the main photo, look the style '
     'up by what the photo shows (its texture and length, e.g. "coily short").\n'),
    ('cg.hair.grow_style(style)  # Put a stored hair style on the head; cg.find(kind="hair_style") lists the styles\n',
     'cg.hair.grow_style(style)  # Put a stored hair style on the head; cg.find(kind="hair_style") lists the styles '
     '(query "tight" or "loose": every style of that texture; "tight-crop" or "tight-longer": the tight styles of '
     'that length)\n'),
    ('cg.measure.light(image)  # Key light azimuth',
     'cg.measure.hair(image)  # The hair\'s texture read from one photo, with tight hair\'s length: tight-crop or '
     'tight-longer (curly or coily hair cut close to the scalp, or longer), loose (straight or wavy) or none (no '
     'scalp hair seen); length: close crop, longer, not read (loose hair) or none; a photo turned over 45 deg: '
     'refused\n'
     '  -> texture length\n'
     'cg.measure.light(image)  # Key light azimuth'),
)


def system_text_r3a(base=None, expr=None):
    """The R3a text from the code-form system text (default plans.SYSTEM['code']): SYSTEM_EDITS, then SYSTEM_CUTS;
    ValueError unless every edit's old text, and every cut's two markers, occur exactly once."""
    s = PL.SYSTEM['code'] if base is None else base
    for old, new in SYSTEM_EDITS:
        n = s.count(old)
        if n != 1:
            raise ValueError(f'system edit {old[:50]!r}: found {n} times, not once')
        s = s.replace(old, new)
    for a, b in SYSTEM_CUTS:
        na, nb = s.count(a), s.count(b)
        if na != 1 or nb != 1 or s.index(a) >= s.index(b):
            raise ValueError(f'system cut {a[:40]!r} .. {b[:40]!r}: markers found {na} and {nb} times, or out of order')
        s = s[:s.index(a)] + s[s.index(b):]
    for anchor, text in SYSTEM_INSERTS:
        if s.count(anchor) != 1:
            raise ValueError(f'system insert before {anchor[:40]!r}: the anchor is found {s.count(anchor)} times')
        s = s[:s.index(anchor)] + text + s[s.index(anchor):]
    for old, new in SYSTEM_EXPR if (XS.ON if expr is None else expr) else ():
        if s.count(old) != 1:
            raise ValueError(f'system expression edit {old[:40]!r}: found {s.count(old)} times, not once')
        s = s.replace(old, new)
    for old, new in SYSTEM_ROUND_A if ROUND_A_TEXT and (XS.ON if expr is None else expr) else ():
        if s.count(old) != 1:
            raise ValueError(f'system Round A edit {old[:40]!r}: found {s.count(old)} times, not once')
        s = s.replace(old, new)
    for old, new in SYSTEM_ROUND_B if ROUND_A_TEXT and ROUND_B_TEXT and (XS.ON if expr is None else expr) else ():
        if s.count(old) != 1:
            raise ValueError(f'system Round B edit {old[:40]!r}: found {s.count(old)} times, not once')
        s = s.replace(old, new)
    for old, new in SYSTEM_FIT if ROUND_A_TEXT and ROUND_B_TEXT and FIT_TEXT and (XS.ON if expr is None else expr) \
            else ():
        if s.count(old) != 1:
            raise ValueError(f'system fit edit {old[:40]!r}: found {s.count(old)} times, not once')
        s = s.replace(old, new)
    for old, new in SYSTEM_HAIR if ROUND_A_TEXT and ROUND_B_TEXT and FIT_TEXT and HAIR_READ and \
            (XS.ON if expr is None else expr) else ():
        if s.count(old) != 1:
            raise ValueError(f'system hair edit {old[:40]!r}: found {s.count(old)} times, not once')
        s = s.replace(old, new)
    return s


def system_r3a():
    """{text, sha256} of system_r3a_code.txt (the pinned file), refused unless it equals system_text_r3a(), the
    whole text passes the token R-1 scan (review M2: no exemption, API names included) and every measure it offers is
    served (M1: help_r3a.offered_measures; registry status 'built')."""
    with open(SYSTEM_PATH, 'rb') as f:
        b = f.read()
    text = b.decode('utf-8')
    if text != system_text_r3a():
        raise BuildError(f'{SYSTEM_FILE} is not system_text_r3a() of this tree')
    hits = [(i, t) for i, line in enumerate(text.split('\n'), 1) for t in r1_hits(line)]
    if hits:
        raise BuildError(f'{SYSTEM_FILE}: R-1 tokens (line, token) {hits[:8]}')
    unserved = sorted(set(H.offered_measures({SYSTEM_FILE: text}, None, API_MEASURES)) - set(served_measures()))
    if unserved:
        raise BuildError(f'{SYSTEM_FILE}: offers measures the R3a server does not serve: {unserved}')
    return {'text': text, 'sha256': hashlib.sha256(b).hexdigest()}


# ------------------------------------------------------------------------------------------------ the people source
def check_groom(groom_builder):
    if groom_builder != GROOM_BUILDER:
        raise BuildError(f"groom_builder must be passed as {GROOM_BUILDER!r} (Q7), not {groom_builder!r}")
    return {'groom_builder': GROOM_BUILDER}


def dev_number(pid):
    m = re.fullmatch(r'dev(\d+)', pid) if isinstance(pid, str) else None
    return int(m.group(1)) if m else None


def counts_only(x):
    """True when x holds counts only: whole numbers >= 0, or dicts of them (people()'s spares_short and skip counts)."""
    if isinstance(x, dict):
        return all(isinstance(k, str) and counts_only(v) for k, v in x.items())
    return isinstance(x, int) and not isinstance(x, bool) and x >= 0


def people_of(source, kind, blk, n, table=None):
    """(list, spares, info) of a block from the source's people(kind, block, n, table) (r3a_target.people), checked:
    n listed people and at most n_spares(n) spares, spares_short the difference, all distinct and inside lo..hi.
    info: what people() says besides its people (spares_short and the skip counts by cause: counts only), for the
    report."""
    got = source.people(kind, blk['block'], n, table=table)
    if not (isinstance(got, dict) and {'list', 'spares', 'spares_short'} <= set(got)):
        raise BuildError('people() returns {list, spares, spares_short, ...}')
    lst, sp = list(got['list']), list(got['spares'])
    cap = target_module().n_spares(n)
    if len(lst) != n or len(sp) > cap or got['spares_short'] != cap - len(sp) or \
            len(set(lst + sp)) != len(lst) + len(sp):
        raise BuildError(f'{kind} people of {blk["block"]}: {len(lst)} listed and {len(sp)} spares (short '
                         f'{str(got["spares_short"])[:12]}) for n {n} and n_spares {cap}, or a repeat')
    for p in lst + sp:
        k = dev_number(p)
        if k is None or not blk['lo'] <= k <= blk['hi']:
            raise BuildError(f'{blk["kind"]}: a person outside the block {blk["block"]}: {str(p)[:20]}')
    info = {k: v for k, v in got.items() if k not in ('list', 'spares')}
    if not counts_only(info):
        raise BuildError('people() says more than counts besides its list and spares')
    return lst, sp, copy.deepcopy(info)


def spare_rows(n_people):
    """{family key: spare rows} of the train split when people() gave n_people spare people (up to n_spares(150) =
    30 = the mix's spare rows; ruled 17 Nov): each spare person in turn goes to the family with the highest
    sp / (2 x its spare rows so far + 1), ties in mix order (Sainte-Lague). So every family has its sp when none is
    short, never more, a share within one row of sp x n_people / 30, and never fewer rows for more spare people."""
    sps = [(fam_key(f, r, v), sp) for f, r, v, _n, sp, _t in R3A_MIX]
    total = sum(sp for _k, sp in sps)
    if isinstance(n_people, bool) or not isinstance(n_people, int) or not 0 <= n_people <= total:
        raise BuildError(f'{str(n_people)[:12]} spare people for {total} spare rows')
    got = {k: 0 for k, _sp in sps}
    for _ in range(n_people):
        got[max(sps, key=lambda x: x[1] / (2 * got[x[0]] + 1))[0]] += 1
    return got


class SourceStop(BuildError):
    """The people source stops the build (a stopped block, a target table that does not open, a full start with no
    pooled-mean record): never one person's refusal (get_start and generate_full re-raise it)."""


class RefShots(list):
    """A record's [(ref name, shot name)] pairs (source.ref_shots) with .expr: per pair the shot's expression rows
    ([] for a neutral shot). full_episode reads .expr; a plain list is a record without expressions."""
    expr = ()


EXPR_SET = 'expr.set'                      # the named expression's call (the server takes api.json's name for it too)
EXPR_SET_NAMES = (EXPR_SET, 'expr.set_preset')


EXPR_CLOSE_FRAC = 0.55                     # a photo framed at least this close is a close-up (the draw's is 0.60)
EXPR_TQ_YAW, EXPR_TQ_PITCH = (25.0, 45.0), 10.0     # a three-quarter view: |yaw| inside, |pitch| at most


def expr_view(cameras, names):
    """[ref name or None, kind]: the picture a build looks at its expression with (22 Nov, the coordinator: like with
    like). cameras: each photo's camera rows in ref order (the main photo first, neutral); names: their ref names.
    A close-up among the expression photos: its camera ('close'); else a three-quarter view: its camera
    ('threequarter'); else the build's own camera, framed closely ([None, 'face'])"""
    kinds = []
    for cam in cameras[1:]:
        kw = {a: v for n, args in ((c['name'], c['args']) for c in cam) for a, v in args.items()}
        yaw, pitch, frac = abs(float(kw.get('yaw_deg', 0.0))), abs(float(kw.get('pitch_deg', 0.0))), \
            float(kw.get('face_frac', 0.0))
        kinds.append('close' if frac >= EXPR_CLOSE_FRAC and yaw < EXPR_TQ_YAW[0] else
                     'threequarter' if EXPR_TQ_YAW[0] <= yaw <= EXPR_TQ_YAW[1] and pitch <= EXPR_TQ_PITCH else None)
    for want in ('close', 'threequarter'):
        if want in kinds:
            return [names[1 + kinds.index(want)], want]
    return [None, 'face']


def shot_expr(shot, pid=None):
    """The pose rows of a record shot ([[call, kwargs], ...]; runner/r3a_expr.expr_shot / pose_shot wrote them), [] of
    a neutral shot; anything else is refused. One named expression ([[EXPR_SET, {name, intensity}]]) and/or the dials
    (Round A: expr.open_jaw, expr.blink, expr.set_gaze), each call at most once."""
    x = shot.get('expr') if isinstance(shot, dict) else None
    if x is None and isinstance(shot, dict) and shot.get('expression', 'neutral') == 'neutral':
        return []
    calls = x.get('calls') if isinstance(x, dict) else None
    num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)    # noqa: E731
    ok = isinstance(calls, list) and 1 <= len(calls) <= len(O.EXPR_ROW_ARGS) and \
        all(isinstance(c, (list, tuple)) and len(c) == 2 and isinstance(c[1], dict) for c in calls) and \
        shot.get('expression') != 'neutral'
    out = []
    for name, kw in calls if ok else ():
        if name in EXPR_SET_NAMES:
            ok = ok and set(kw) == {'name', 'intensity'} and isinstance(kw['name'], str) and \
                kw['name'] == shot.get('expression') and num(kw['intensity']) and 0.0 < kw['intensity'] <= 1.0
            out.append([EXPR_SET, {'name': kw.get('name'), 'intensity': float(kw['intensity']) if ok else None}])
        else:
            ok = ok and name in O.EXPR_ROW_ARGS and set(kw) == set(O.EXPR_ROW_ARGS[name]) and \
                all(num(v) for v in kw.values())
            out.append([name, {a: float(v) for a, v in kw.items()} if ok else {}])
    if not ok or len({n for n, _kw in out}) != len(out):
        raise BuildError(f'{pid}: a record shot\'s expression is not one named call with a name and an intensity '
                         f'and/or dial calls, each once')
    return out


class P26aSource:
    """The people source on P26a parts 3 and 3b (main f1cdbfd; coordinator 17 Nov), for generate and generate_full:
      people(kind, block, n, table=None)               r3a_target.people on the block's folder (block_dirs), the gate
                                                       and the ledger; any refusal of it stops the build (SourceStop)
      small_start(pid, gate, ledger, block_dir, ref)   r3a_target.small_start (check_start recomputes its
                                                       setup_sha256 with r3a_target.setup_sha256)
      small_start_authority(start, gates)              r3a_small's; a start it cannot take (SmallStartError, or a face
                                                       r3a_faces does not admit: R3aFaceError) is that person's
                                                       invalid start (BuildError)
      precheck_adjust(authority, start, adjusts)       r3a_small's (a plan it cannot take stops the build)
      full_target(pid)                                 r3a_light.release_bundle (P26b: release_target's bundle plus
                                                       light) of the draw folder's record (block_record) and the
                                                       refs handed out, released[pid] (as r3a_target.target_table
                                                       took them; none: that person refused); no r3a_light in this
                                                       tree stops the build (SourceStop)
      ref_shots(pid)                                   [(ref, shot)] of the record full_target read (block_record):
                                                       each shot's ref name and shot name, in ref order
      full_start(pid)                                  {face: r3a_target.start_face_ref(pool_rec, ...)}, T-START's
                                                       pooled mean (the rows are start_calls' at run time; no
                                                       pool_rec stops the build)
      target_table(block)                              r3a_target_table.TargetTable(path, sha256), tables[block]
    refused: one person's refusal (r3a_target.TargetError, LedgerRefused among them; r3a_gate.GateRefused). A stopped
    block (BlockStopped) stops the build (SourceStop). full_block: the block whose draw folder (block_dirs) full_target
    and full_start read.
    TEST SEAM (coordinator 17 Nov; remove when P26b's runner/r3a_light.py is on main): release_bundle, a stand-in
    with r3a_light.release_bundle's signature, which only the tests pass; a run leaves it None, so full_target calls
    light_module().release_bundle."""

    def __init__(self, *, gate, ledger, gates, block_dirs, full_block=None, pool_rec=None, released=None,
                 tables=None, release_bundle=None):
        self.T, self.S = target_module(), small_module()
        self.release_bundle = release_bundle                     # TEST SEAM until P26b lands (see the docstring)
        self.shots = {}                                          # {pid: [(ref, shot)]} of the records full_target read
        self.bind = {'gate': gate, 'ledger': ledger, 'gates': gates, 'block_dirs': dict(block_dirs)}
        self.full_block, self.pool_rec = full_block, pool_rec
        self.released, self.tables = dict(released or {}), dict(tables or {})
        self.refused = (self.T.TargetError, self.T.GATE.GateRefused)

    def _go(self, fn, *a, **k):
        try:
            return fn(*a, **k)
        except self.T.BlockStopped as e:
            raise SourceStop(f'the block is stopped ({str(e)[:160]})') from None

    def people(self, kind, block, n, table=None):
        d = self.bind['block_dirs'].get(block)
        if d is None:
            raise SourceStop(f'people: no block folder for {str(block)[:30]!r}')
        try:
            return self.T.people(kind, d, n, self.bind['gate'], self.bind['ledger'], table=table)
        except self.refused as e:
            raise SourceStop(f'people({str(kind)[:10]}) of {block} refuses ({type(e).__name__}: {str(e)[:200]})') \
                from None

    def small_start(self, pid, gate, ledger, block_dir, ref='ref1'):
        return self._go(self.T.small_start, pid, gate, ledger, block_dir, ref=ref)

    def small_start_authority(self, start, gates):
        try:
            return self.S.small_start_authority(start, gates)
        except (self.S.SmallStartError, self.T.F.R3aFaceError) as e:
            raise BuildError(f'{start.get("person_id")}: small_start_authority refuses the start '
                             f'({type(e).__name__}: {str(e)[:120]})') from None

    def precheck_adjust(self, authority, start, adjusts):
        try:
            return self.S.precheck_adjust(authority, start, adjusts)
        except self.S.SmallStartError as e:
            raise BuildError(f'precheck_adjust takes no such plan ({str(e)[:120]})') from None

    def full_dir(self):
        d = self.bind['block_dirs'].get(self.full_block)
        if d is None:
            raise SourceStop(f'full_block {str(self.full_block)[:30]!r} names no block folder')
        return d

    def full_target(self, pid):
        d = self.full_dir()
        if pid not in self.released:
            raise self.T.TargetError(f'{pid}: no refs were handed out for this person')
        rec, _row = self._go(self.T.block_record, d, pid)
        self.shots[pid] = RefShots((s.get('ref'), s.get('shot')) if isinstance(s, dict) else (None, None)
                                   for s in (rec.get('shots') if isinstance(rec, dict) else None) or [])
        self.shots[pid].expr = [shot_expr(s, pid) for s in (rec.get('shots') if isinstance(rec, dict) else None) or []]
        bundle = self.release_bundle or light_module().release_bundle
        return self._go(bundle, rec, copy.deepcopy(self.released[pid]), self.bind['gate'], self.bind['ledger'], d)

    def ref_shots(self, pid):
        if pid not in self.shots:
            raise SourceStop(f'{pid}: ref_shots before full_target read the record')
        out = RefShots(self.shots[pid])
        out.expr = copy.deepcopy(getattr(self.shots[pid], 'expr', []))
        return out

    def full_start(self, pid):
        if self.pool_rec is None:
            raise SourceStop('a full start needs T-START\'s pooled-mean record')
        gates = self.bind['gates']
        pgate = (gates[self.T.GATE.POOL_MEAN]
                 if isinstance(gates, dict) and self.T.GATE.POOL_MEAN in gates else self.bind['gate'])
        face = self._go(self.T.start_face_ref, self.pool_rec, pgate, self.bind['ledger'], pid,
                        self.full_dir())
        return {'face': face}

    def target_table(self, block):
        if block not in self.tables:
            raise SourceStop(f'no target table pin for {block}')
        path, sha = self.tables[block]
        try:
            return self.T.TT.TargetTable(path, sha)
        except self.T.TT.TargetTableRefused as e:
            raise SourceStop(f'the target table of {block} does not open ({str(e)[:160]})') from None


def meta_of(meta, pid):
    """The spec's meta: the source's meta on records.SPEC_META's keys, with the R-2 markers and the person checked."""
    _E, R, M = runner()
    if not isinstance(meta, dict):
        raise BuildError(f'{pid}: the start has no meta')
    out = {k: meta[k] for k in R.SPEC_META if k in meta}
    want = M.meta(person_id=pid)
    for k in ('person_id',) + M.MARKER_KEYS:
        if out.get(k) != want[k]:
            raise BuildError(f'{pid}: meta.{k} is not {want[k]!r}')
    why = R.spec_meta_problem(out)
    if why:
        raise BuildError(f'{pid}: {why}')
    return out


def r3a_op_problem(name, args):
    """None, or why R3a never serves this call: an S11 op (api.json tier1, O23), a face control the R3a server does not
    build (UNSERVED_FACE), or oracle_r2.op_problem's reason. R3a's own check: oracle_r2.op_problem is shared with the
    other modes and is not changed here."""
    if name in S11_REFUSED and not (XS.ON and name in EXPR_ARGS):       # cg.expr is served with expressions on
        return f'{name}: S11-refused (O23)'
    if isinstance(name, str) and name.startswith('face.adjust_') and name[len('face.adjust_'):] not in SERVED_FACE:
        return f'{name}: not served on the R3a server (it builds {len(SERVED_FACE)} face controls)'
    return O.op_problem(name, args)


def rows_problems(setup):
    """[] or the first malformed row of a setup ({name str, args dict} rows, non-empty)."""
    if not isinstance(setup, list) or not setup:
        return ['the setup is a non-empty list of {name, args}']
    for c in setup:
        if not (isinstance(c, dict) and set(c) == {'name', 'args'} and isinstance(c['name'], str)
                and isinstance(c['args'], dict)):
            return [f'a setup row is {{name, args}}: {str(c)[:60]}']
    return []


def hex64(x):
    return isinstance(x, str) and HEX64.fullmatch(x) is not None


def start_layout_problems(setup):
    """P26a's small-start setup: the skin rows (skin_rows(): r3a_target's skin calls, one redness row per
    REDNESS_REGIONS region in that order: 10 rows on main), the sclera row, the env rows (part 3's env_rows,
    provisional until P26b: env ops and camera.set_white_balance), then the reference's 4 camera rows, in that order;
    every row an op R3a serves (r3a_op_problem). The face is never a setup row: P24c's trusted r3a_start_face op loads
    it before the agent attaches."""
    out = rows_problems(setup)
    if out:
        return out
    for c in setup:
        n = c['name']
        if n.startswith(('face.', 'doc.')) or n == START_FACE_OP:
            out.append(f'{n}: the face is not a setup row ({START_FACE_OP} loads it)')
        elif n not in EDIT_OPS or r3a_op_problem(n, c['args']):
            out.append(f'{n}: not an R3a start row')
    if out:
        return out
    names = [c['name'] for c in setup]
    skin = skin_rows()
    head = skin + SCLERA_ROWS
    n_head = len(head) + len(LOOKS_ROWS)
    n_env = len(names) - n_head - len(CAMERA_ROWS)
    env = names[n_head:n_head + n_env] if n_env >= 0 else []
    looks = names[len(head):n_head]
    if n_env < 0 or tuple(names[:len(head)]) != head or tuple(names[n_head + n_env:]) != CAMERA_ROWS or \
            not all(n in ENV_SETUP_OPS for n in env) or len(looks) != len(LOOKS_ROWS) or \
            not all(n in ok for n, ok in zip(looks, LOOKS_ROWS)):
        return [f'the setup is not the {len(skin)} skin rows, the sclera row, the {len(LOOKS_ROWS)} hair and iris '
                f'rows, the env rows and the 4 camera rows, in order']
    regions = tuple(c['args'].get('region') for c in setup if c['name'] == 'skin.set_redness')
    if regions != redness_regions():
        return [f'the redness rows name {regions}, not r3a_target.REDNESS_REGIONS in its order']
    return []


class StartR1(BuildError):
    """R-1 words in a start's rows (an env id, say): that start is never used (fail closed); the build takes the next
    spare and counts it per family."""


def check_start(start, pid, block):
    """P26a's small_start return, checked (fail closed): START_KEYS exactly, its version and ref1, this person and
    block, the face {library identity_v21, id the person, sha256} beside the setup (never in it), the setup's layout
    and sha256 (of its canonical JSON), the registry entry and recipe sha256, R3a's licence tag, the spec meta's
    markers and meta.block the block (P26a's release patch, main 5bc72a6; meta_of keeps records.SPEC_META's keys only,
    so the block never reaches the spec). R-1 words in the setup raise StartR1."""
    if not isinstance(start, dict) or set(start) != set(START_KEYS):
        raise BuildError(f'{pid}: a start is exactly {START_KEYS}')
    if start['version'] != START_VERSION or start['ref'] != START_REF:
        raise BuildError(f'{pid}: the start is not {START_VERSION} on {START_REF}')
    if start['person_id'] != pid or start['block'] != block:
        raise BuildError(f'{pid}: the start is another person\'s or another block\'s')
    if not (isinstance(start['env_note'], str) and start['env_note']):
        raise BuildError(f'{pid}: env_note is a non-empty text')
    face = start['face']
    if not (isinstance(face, dict) and set(face) == {'library', 'id', 'sha256'} and face['library'] == face_library()
            and face['id'] == pid and hex64(face['sha256'])):
        raise BuildError(f'{pid}: face is {{library {face_library()!r}, id the person, sha256}}')
    if not hex64(start['face_state_sha256']):
        raise BuildError(f'{pid}: face_state_sha256 is a sha256')
    probs = start_layout_problems(start['setup'])
    if probs:
        raise BuildError(f'{pid}: ' + '; '.join(probs[:3]))
    if start['setup_sha256'] != setup_sha(start['setup']):
        raise BuildError(f'{pid}: setup_sha256 is not the sha256 of the setup\'s canonical JSON')
    reg = start['registry_entry']
    if not (isinstance(reg, dict) and list(reg) == [pid] and isinstance(reg[pid], dict)
            and set(reg[pid]) == set(REGISTRY_KEYS) and reg[pid]['block'] == block
            and reg[pid]['sha256'] == face['sha256'] and reg[pid]['recipe_sha256'] == start['recipe_sha256']):
        raise BuildError(f'{pid}: registry_entry is {{person: {{path, sha256, block, recipe_sha256}}}} of this block, '
                         f'this face and this recipe')
    if not hex64(start['recipe_sha256']):
        raise BuildError(f'{pid}: recipe_sha256 is a sha256')
    _E, _R, M = runner()
    if start['licence_tag'] != M.LICENCE_TAG:
        raise BuildError(f'{pid}: the licence tag is not R3a\'s')
    meta = meta_of(start['meta'], pid)
    if start['meta'].get('block') != block:
        raise BuildError(f'{pid}: meta.block is not the start\'s block')
    for k in ('face_state_sha256', 'recipe_sha256'):
        if meta.get(k, start[k]) != start[k]:
            raise BuildError(f'{pid}: meta.{k} is not the start\'s')
    if r1_hits(canon(start['setup'])):
        raise StartR1(f'{pid}: R-1 words in the start')
    return start


def check_full_start(start, pid):
    """A full episode's start as the source gives it (start_face_ref's pooled mean): exactly {face}, T-START's pooled
    mean (pool_face(): r3a_faces' LIBRARY_NAME, POOL_MEAN_FACE and T_START_POOL_SHA; loaded by r3a_start_face, never
    a row). Its rows are start_calls' at run time, never a build-time row."""
    if not isinstance(start, dict) or set(start) != set(FULL_START_KEYS):
        raise BuildError(f'{pid}: a full start is exactly {FULL_START_KEYS}')
    if start['face'] != pool_face():
        raise BuildError(f'{pid}: a full start\'s face is T-START\'s pooled mean (T_START_POOL_SHA '
                         f'{pool_face()["sha256"][:8]}...)')
    return start


def start_seed(task_id):
    """A full episode's start_seed: the first START_SEED_BYTES bytes of sha256(SALT, 'start_seed',
    task_id), big-endian (never crc32): 0 .. 2^64 - 1, the range scene_server's skin draw takes."""
    if not isinstance(task_id, str) or not task_id:
        raise BuildError('start_seed needs the episode\'s task_id')
    h = hashlib.sha256('\x00'.join([SALT, 'start_seed', task_id]).encode()).digest()
    return int.from_bytes(h[:START_SEED_BYTES], 'big')


def u64(x):
    return isinstance(x, int) and not isinstance(x, bool) and 0 <= x < 2 ** (8 * START_SEED_BYTES)


def check_release(rel, pid):
    """P26a's released target of a full episode (release_target): exactly RELEASE_KEYS, this person, 2-3 refs ref1
    (front), ref2, ref3 in order, each {file, image_id, image_sha256, shot, size, view}, R3a's licence tag and meta
    (its meta.block is checked against the target table's block in table_row), and light: the target's env class in
    find_norm's form (LIGHT_RE: lower-case words, one space between), with no R-1 word."""
    if not isinstance(rel, dict) or set(rel) != set(RELEASE_KEYS):
        raise BuildError(f'{pid}: a released target is exactly {RELEASE_KEYS}')
    if rel['person_id'] != pid:
        raise BuildError(f'{pid}: the released target is another person\'s')
    refs = rel['refs']
    if not (isinstance(refs, list) and 2 <= len(refs) <= 3):
        raise BuildError(f'{pid}: 2-3 released refs (Q10)')
    for k, r in enumerate(refs, 1):
        if not (isinstance(r, dict) and set(r) == set(RELEASE_REF_KEYS) and hex64(r['image_sha256'])):
            raise BuildError(f'{pid}: a ref is {{{", ".join(RELEASE_REF_KEYS)}}} with a sha256')
        if r['image_id'] != f'ref{k}' or (k == 1 and r['view'] != 'front'):
            raise BuildError(f'{pid}: refs are ref1 (front), ref2, ref3 in order')
    _E, _R, M = runner()
    if rel['licence_tag'] != M.LICENCE_TAG:
        raise BuildError(f'{pid}: the licence tag is not R3a\'s')
    meta_of(rel['meta'], pid)
    light = rel['light']
    if not (isinstance(light, str) and LIGHT_RE.fullmatch(light)):
        raise BuildError(f'{pid}: light is the target\'s env class in find_norm\'s form (lower-case words), not '
                         f'{str(light)[:40]!r}')
    if r1_hits(light):
        raise BuildError(f'{pid}: R-1 words in the light class')
    return rel


def table_row(table, rel, pid, ref_shots):
    """P25's target-table row of a released target (P26a part 3, runner/r3a_target_table.py): looked up by refs_sha256
    (TargetTable.row_for_refs of the refs' image sha256s, in ref order) and cross-checked with check_meta (the meta's
    face_state_sha256 and recipe_sha256); the row is this person's face, with these refs (ref, shot, view, size,
    image_sha256) in this order, and the release's meta.block is the table's block (TargetTable.block; P26a's
    release patch, main 5bc72a6). Any refusal of the table stops the build (fail closed).
    ref_shots: [(ref name, shot name)] of the person's block record in ref order (source.ref_shots: each record shot's
    'ref' and 'shot'). A released ref names its ref on both sides (image_id, and shot: admit_release binds it to its
    record shot's ref name), while target_table writes each table ref as {ref: the ref name, shot: the record's shot
    name}, and real shot names are not ref names ('s1' for 'ref1'). So the table's ref is matched to the
    released image_id and shot, and the table's shot to the shot name the record maps that ref to."""
    given = list(ref_shots) if isinstance(ref_shots, (list, tuple)) else []
    pairs = [tuple(x) for x in given if isinstance(x, (list, tuple))]
    if not (len(pairs) == len(given) == len(rel['refs']) and
            all(len(x) == 2 and all(isinstance(v, str) and v for v in x) for x in pairs)):
        raise BuildError(f'{pid}: the block record\'s shots are one (ref name, shot name) pair per released ref')
    want = []
    for r, (ref, shot) in zip(rel['refs'], pairs):
        if r['image_id'] != ref or r['shot'] != ref:
            raise BuildError(f'{pid}: the released ref {str(r["image_id"])[:20]!r} (shot {str(r["shot"])[:20]!r}) is '
                             f'not the record\'s ref {ref[:20]!r} on both sides')
        want.append({'ref': ref, 'shot': shot, 'view': r['view'], 'size': r['size'],
                     'image_sha256': r['image_sha256']})
    shas = [r['image_sha256'] for r in rel['refs']]
    try:
        row = table.row_for_refs(list(shas))
        table.check_meta(row, copy.deepcopy(rel['meta']))
    except Exception as e:                       # noqa: BLE001  TargetTableRefused or anything else: never a guess
        raise BuildError(f'{pid}: the target table refuses the released refs ({type(e).__name__}: '
                         f'{str(e)[:120]})') from None
    blk = getattr(table, 'block', None)
    if not (isinstance(blk, str) and blk and rel['meta'].get('block') == blk):
        raise BuildError(f'{pid}: meta.block is not the target table\'s block')
    face = row.get('face') if isinstance(row, dict) else None
    if not (isinstance(face, dict) and row.get('person_id') == pid and face.get('face_id') == pid
            and face.get('library') == face_library()
            and face.get('face_state_sha256') == rel['meta'].get('face_state_sha256')):
        raise BuildError(f'{pid}: the table row is not this person\'s face')
    ch = row.get('character')
    if rows_problems(ch) or any(c['name'] not in CHARACTER_OPS for c in ch):
        raise BuildError(f'{pid}: the table row\'s character rows are not skin, sclera, hair and iris rows only')
    trefs = row.get('refs')
    if not (isinstance(trefs, list) and [{k: t.get(k) for k in want[0]} if isinstance(t, dict) else None
                                         for t in trefs] == want):
        raise BuildError(f'{pid}: the table row\'s refs are not the released refs')
    return row


def bind_of(source):
    """What P26a's calls take besides the person: source.bind = {gate, ledger, gates, block_dirs: {block: folder}}."""
    b = getattr(source, 'bind', None)
    if not (isinstance(b, dict) and set(b) == set(BIND_KEYS) and isinstance(b['block_dirs'], dict)):
        raise BuildError('source.bind is {gate, ledger, gates, block_dirs: {block: folder}} (P26a small_start)')
    return b


def code_ok(code):
    return isinstance(code, str) and (code in ('',) + REDRAW_CODES + STOP_CODES or
                                      GUARD_CODE_RE.fullmatch(code) is not None)


def precheck(source, auth, start, adjusts):
    """P26a's precheck_adjust(authority, start, adjusts) (part 3, runner/r3a_small.py), its reply checked: {ok, call,
    code, text, sums, notes, rest_key, n_evaluated}, ok exactly when code is '', the refused call's index and a text
    exactly when refused (any other shape stops the build). A STOP_CODES reply (the plan's arguments, the op count,
    the library, an evaluation error, a control the server does not build) is not a guard refusal: it stops the
    build."""
    r = source.precheck_adjust(auth, copy.deepcopy(start), copy.deepcopy(adjusts))
    if not (isinstance(r, dict) and set(r) == set(PRECHECK_KEYS) and type(r['ok']) is bool and code_ok(r['code'])
            and r['ok'] == (r['code'] == '') and isinstance(r['sums'], dict) and isinstance(r['notes'], list)
            and (r['rest_key'] is None or hex64(r['rest_key'])) and type(r['n_evaluated']) is int
            and r['n_evaluated'] >= 0):
        raise BuildError(f'precheck_adjust returns {{{", ".join(PRECHECK_KEYS)}}} (P26a part 3)')
    if r['ok'] != (r['call'] is None and r['text'] is None) or \
            not (r['ok'] or (type(r['call']) is int and 0 <= r['call'] < len(adjusts) and isinstance(r['text'], str))):
        raise BuildError('precheck_adjust: a refusal names its call and text; a pass names neither')
    if r['code'] in STOP_CODES:
        raise BuildError(f'precheck_adjust stops the build: {r["code"]} ({str(r["text"])[:120]})')
    return r


def unpid(text, pid):
    """A refusal's text without its person prefix (report counts group by reason, not by person)."""
    t = str(text)
    return t[len(pid) + 2:] if t.startswith(f'{pid}: ') else t


def get_start(source, pid, block):
    """(start, authority) of the person's released small start (P26a small_start(pid, gate, ledger, block_dir,
    ref='ref1'), checked; small_start_authority(start, gates): it reads, admits and gate-checks the start face), or
    {why, text}: why 'refused' (P26a refuses the person: its `refused` types), 'r1' (R-1 words in its rows: StartR1)
    or 'invalid' (check_start refuses it: review M1, one person's bad start never stops the split)."""
    b = bind_of(source)
    if block not in b['block_dirs']:
        raise BuildError(f'source.bind names no folder for block {block}')
    try:
        start = source.small_start(pid, b['gate'], b['ledger'], b['block_dirs'][block], ref=START_REF)
        start = check_start(copy.deepcopy(start), pid, block)
        auth = source.small_start_authority(copy.deepcopy(start), b['gates'])
    except SourceStop:
        raise
    except StartR1 as e:
        return {'why': 'r1', 'text': unpid(e, pid)}
    except BuildError as e:
        return {'why': 'invalid', 'text': unpid(e, pid)}
    except tuple(getattr(source, 'refused', ())) as e:
        return {'why': 'refused', 'text': f'{type(e).__name__}'}
    return start, auth


def guard(source, auth, start, states):
    """The shared guard on every planned face state (face deltas on top of the start, as precheck_adjust's adjusts
    [{name 'face.adjust_<f>', args {delta_mm}}]): None, or the code of the first state it refuses."""
    for st in states:
        if not all(n.startswith('face.adjust_') and set(a) == {'delta_mm'} for n, a in st):
            raise BuildError('a planned face state holds face.adjust_* deltas only')
        r = precheck(source, auth, start, [{'name': n, 'args': {'delta_mm': a['delta_mm']}} for n, a in st])
        if not r['ok']:
            return r['code']
    return None


# ------------------------------------------------------------------------------------------------ value draws
def hair_styles():
    """The hair styles of the run's licence lane (scene_server/prim/hair.py: $CHARGEN_HAIR_LANE, own styles by
    default), in the catalogue's order: what find(kind='hair_style') lists."""
    if 'hair' not in _RUN:
        path = os.path.join(ROOT, 'scene_server', 'prim', 'hair.py')
        spec = importlib.util.spec_from_file_location('r3b_prim_hair', path)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        _RUN['hair'] = m
    return tuple(_RUN['hair'].styles())


def draw_num(rng, call, arg, cur_v=None):
    """(value, text) in the arg's band, at least its smallest change away from the current value."""
    lo, hi, dp, step = NUM[(call, arg)]
    for _ in range(200):
        if (call, arg) in LOG_SCALE:
            x = math.exp(rng.uniform(math.log(lo), math.log(hi)))
        else:
            x = rng.uniform(lo, hi)
        text = f'{x:.{dp}f}'
        v = int(text) if dp == 0 else float(text)
        if text.startswith('-') and v == 0:
            continue
        if isinstance(cur_v, (int, float)) and not isinstance(cur_v, bool):
            d = abs(v - cur_v)
            if (call, arg) in CIRCULAR:
                d = min(d, 360 - d)
            if d < step:
                continue
        return v, text
    raise BuildError(f'{call}.{arg}: no draw away from the current value')


def draw_delta(rng, feature, lo_share=0.15, hi_share=0.85, sign=None):
    """(value, '+1.5' text) of one face delta: |d| in [max(0.3, lo*B), hi*B], 0.1 mm, rounded down (inside B)."""
    b = FAM.DELTA_BOUND[feature]
    lo, hi = max(0.3, lo_share * b), hi_share * b
    m = math.floor(rng.uniform(lo, hi) * 10) / 10
    m = max(m, 0.3)
    s = sign if sign is not None else rng.choice((-1, 1))
    v = round(s * m, 1)
    return v, f'{v:+.1f}'


def edit_of(call, pairs):
    return {'call': call, 'args': [[a, v] for a, v in pairs]}


def draw_set(rng, call, arg, cur, imperative=False):
    """One instructed set_* or add_light edit of (call, arg) on the current slots: (edit, sentence, template index)."""
    t = rng.randrange(3)
    if (call, arg) == ('skin.set_texture', 'index'):
        c = current(cur, call, arg)
        v = rng.choice([i for i in range(api_range(call, arg)[0], api_range(call, arg)[1] + 1) if i != c])
        return edit_of(call, [(arg, v)]), SPECIAL[(call, arg)][t].format(v=v), t
    if (call, arg) == ('skin.set_tone', 'tone'):
        c = current(cur, call, arg)
        v = rng.choice([x for x in api_range(call, arg) if x != c])
        return edit_of(call, [(arg, v)]), SPECIAL[(call, arg)][t].format(v=v), t
    if (call, arg) == ('hair.grow_style', 'style'):    # R3b: another style of the run's licence lane
        c = cur.get(call, {}).get('style')
        v = rng.choice([x for x in hair_styles() if x != c])
        return edit_of(call, [(arg, v)]), SPECIAL[(call, arg)][t].format(v=v), t
    if call == 'hair.set_colour':                      # R3b: melanin and redness together (both required)
        m, mt = draw_num(rng, call, 'melanin', cur.get(call, {}).get('melanin'))
        r, rt = draw_num(rng, call, 'redness')
        args, kw = [('melanin', m), ('redness', r)], {'m': mt, 'r': rt}
        if arg == 'grey_share':
            g, gt = draw_num(rng, call, 'grey_share', cur.get(call, {}).get('grey_share'))
            args.append(('grey_share', g))
            kw['g'] = gt
        return edit_of(call, args), SPECIAL[(call, arg)][t].format(**kw), t
    if call == 'hair.remove':
        return edit_of(call, []), SPECIAL[(call, arg)][t], t
    if (call, arg) == ('skin.set_redness', 'share'):
        region = rng.choice(api_range(call, 'region'))
        v, text = draw_num(rng, call, arg, current(cur, call, arg, region))
        return edit_of(call, [('region', region), (arg, v)]), SPECIAL[(call, arg)][t].format(region=region, v=text), t
    if (call, arg) == ('camera.set_aperture', 'dof'):
        c = current(cur, call, arg)
        v = not (c if isinstance(c, bool) else True)
        return edit_of(call, [(arg, v)]), SPECIAL[(call, arg)][v][t], t
    if call == 'env.set_hdri':
        hid = cur.get('env.set_hdri', {}).get('hdri_id')
        v, text = draw_num(rng, call, arg, current(cur, call, arg))
        return edit_of(call, [('hdri_id', hid), (arg, v)]), SPECIAL[(call, arg)][t].format(hid=hid, v=text), t
    if call == 'env.add_light':
        kind = rng.choice(api_range(call, 'kind'))
        p, pt = draw_num(rng, call, 'power_w')
        az, azt = draw_num(rng, call, 'azimuth_deg')
        el, elt = draw_num(rng, call, 'elevation_deg')
        args = [('kind', kind), ('power_w', p), ('azimuth_deg', az), ('elevation_deg', el)]
        k, kt = draw_num(rng, call, 'colour_k') if arg == 'colour_k' else (None, None)
        if arg == 'colour_k':
            args.append(('colour_k', k))
        text = SPECIAL[(call, arg)][t].format(kind=kind, p=pt, az=azt, el=elt, k=kt)
        return edit_of(call, args), text, t
    if (call, arg) == ('env.set_grey_world', 'level'):
        v, text = draw_num(rng, call, arg, current(cur, call, arg))
        return edit_of(call, [(arg, v)]), SPECIAL[(call, arg)][t].format(v=text), t
    v, text = draw_num(rng, call, arg, current(cur, call, arg))
    what = WHAT[(call, arg)][rng.randrange(2)]
    u = UNIT.get('deg' if arg.endswith('_deg') else arg, '')
    t = rng.randrange(SET_IMPERATIVE if imperative else len(SET_TEMPLATES))
    return edit_of(call, [(arg, v)]), SET_TEMPLATES[t].format(what=what, What=W.upper_first(what), v=text, u=u), t


def draw_face(rng, feature, templates=FACE_TEMPLATES, plain_share=0.0, imperative=False, **kw):
    """(edit, sentence, template, value, plain). plain: the direction is in the words and the number has no sign."""
    v, text = draw_delta(rng, feature, **kw)
    edit = edit_of(f'face.adjust_{feature}', [('delta_mm', v)])
    if rng.random() < plain_share:
        t = rng.randrange(len(W.FACE_PLAIN[feature]))
        return edit, W.FACE_PLAIN[feature][t][0 if v > 0 else 1].format(v=f'{abs(v):.1f}'), f'plain{t}', v, True
    t = rng.choice(FACE_IMPERATIVE) if imperative else rng.randrange(len(templates))
    named = rng.random() < 0.5
    text = templates[t].format(feat=feature if named else words(feature), v=text)
    return edit, text if named and text.startswith(feature) else W.upper_first(text), t, v, False


def eligible(kind, cur):
    call, _arg = kind
    if call == 'env.set_hdri':
        return isinstance(cur.get('env.set_hdri', {}).get('hdri_id'), str)
    if call == 'hair.remove':                          # R3b: only a head that has a style
        return isinstance(cur.get('hair.grow_style', {}).get('style'), str)
    return True


def cycled(kinds, i, cur, rng_parts):
    """The row's kind: a seeded permutation of the family's kinds, cycled round-robin, skipping kinds the start
    cannot take (set_hdri without an HDRI row)."""
    order = list(kinds)
    seed_rng(*rng_parts, 'kinds').shuffle(order)
    for k in range(len(order)):
        kind = order[(i + k) % len(order)]
        if eligible(kind, cur):
            return kind
    raise BuildError(f'{rng_parts}: no kind fits the start')


def cell_of(call, pairs):
    return f'cg.{call}(' + ', '.join(f'{a}={lit(v)}' for a, v in pairs) + ')'


def clause(text):
    """A sentence as a clause after 'and' (first letter lower case, no final period)."""
    return text[0].lower() + text[1:-1] if text.endswith('.') else text


def typo(feature, rng):
    """A misspelt feature name: two adjacent letters swapped, never another feature or the same name."""
    idx = [k for k in range(len(feature) - 1) if feature[k].isalpha() and feature[k + 1].isalpha()
           and feature[k] != feature[k + 1]]
    rng.shuffle(idx)
    for k in idx:
        t = feature[:k] + feature[k + 1] + feature[k] + feature[k + 2:]
        if t not in FAM.DELTA_BOUND:
            return t
    raise BuildError(f'{feature}: no misspelling')


# ------------------------------------------------------------------------------------------------ R3b script rows
def hair_module():
    hair_styles()
    return _RUN['hair']


HAIR_FIND_ROWS = 15                    # proto/server.py FIND_ROWS_HAIR (fit.4: a texture class in one listing)


def hair_find(query):
    """What find(kind='hair_style', query) lists on the server: [[name, text]], at most HAIR_FIND_ROWS (a query
    that matches nothing lists hair.nothing_found's entries, as scene_server/backend.py's find does)."""
    hm = hair_module()
    rows = hm.matches(hair_styles(), query)
    return (rows or hm.nothing_found('hair_style', query, hm.find(hair_styles(), '')))[:HAIR_FIND_ROWS]


def hdri_manifest():
    if 'hdri' not in _RUN:
        L = light_module()
        _RUN['hdri'] = (L.manifest(), L.env_mod())
    return _RUN['hdri']


def hdri_find(query, cap=8):
    """What find(kind='hdri', query) lists on the server: [[id, text]] (the server shows the first 8)."""
    mfst, PE = hdri_manifest()
    hits = PE.find_hdri(mfst, query)
    return hits if cap is None else hits[:cap]


def nearest_names(x, names):
    """The names the server's error text suggests for a wrong name x (proto/server.py nearest)."""
    text = FAM._server().nearest(x, list(names))
    m = re.search(r'\(nearest: (.*)\)', text)
    return m.group(1).split(', ') if m else []


def find_cell(kind, query):
    return f'print(cg.find(kind={lit(kind)}, query={lit(query)}))'


def script_cells(work):
    """The model's cells of a script row: a picture before; the work cells; a picture after, in the last one."""
    if not work:
        return []
    return [O.small_render_cell('r0')] + list(work[:-1]) + [work[-1] + '\n' + O.small_render_cell('r1')]


def edit_cell(edits):
    return '\n'.join(cell_of(e['call'], e['args']) for e in edits)


def named_edits(call, name):
    """The calls of a colour word (W.HAIR_COLOURS, W.IRIS_COLOURS)."""
    if call == 'hair.set_colour':
        m, r, g = W.HAIR_COLOURS[name]
        return [edit_of(call, [('melanin', m), ('redness', r), ('grey_share', g)])]
    od, ph, st, pw = W.IRIS_COLOURS[name]
    return [edit_of('eyes.set_iris_melanin', [('od550', od)]), edit_of('eyes.set_iris_pheomelanin', [('share', ph)]),
            edit_of('eyes.set_iris_scatter', [('strength', st), ('power', pw)])]


def differs(cur, edits):
    """True when the edits change something on the current slots."""
    for e in edits:
        have = cur.get(e['call'], {})
        if any(not same(have.get(a), v, tol_of(e['call'], a)) for a, v in e['args']):
            return True
    return False


def draw_named(rng, call, cur, key):
    table, tmpl = (W.HAIR_COLOURS, W.HAIR_COLOUR_TEMPLATES) if call == 'hair.set_colour' else \
        (W.IRIS_COLOURS, W.IRIS_COLOUR_TEMPLATES)
    names = [n for n in table if differs(cur, named_edits(call, n))]
    name = rng.choice(names)
    edits = named_edits(call, name)
    t = rng.randrange(len(tmpl))
    return {'solver': SCRIPT, 'edit': edits[0], 'edits': edits, 'cells': script_cells([edit_cell(edits)]), 'note': None,
            'instruction': tmpl[t].format(c=name, C=W.upper_first(name)), 'template': f'{key}/{call}.name/{t}',
            'states': []}


MULTI_POOLS = (('face', None), ('skin', SKIN_KINDS), ('eyes', EYES_KINDS), ('hair', HAIR_KINDS), ('iris', IRIS_KINDS),
               ('env', ENV_KINDS), ('camera', CAMERA_KINDS))


def draw_one(rng, pool, cur, used=()):
    """One imperative single-call edit of a pool: (edit, sentence, face value or None, plain)."""
    name, kinds = pool
    if name == 'face':
        f = rng.choice([k for k in FEATURES if f'face.adjust_{k}' not in used])
        edit, text, _t, v, plain = draw_face(rng, f, plain_share=PLAIN_SHARE, imperative=True)
        return edit, text, v, plain
    ok = [k for k in kinds if k not in NAMED and eligible(k, cur) and k[0] not in used]
    call, arg = rng.choice(ok)
    edit, text, _t = draw_set(rng, call, arg, cur, imperative=True)
    return edit, text, None, False


def draw_multi(rng, cur, key):
    n = 2 if rng.random() < 0.65 else 3
    pools = rng.sample(MULTI_POOLS, n)
    edits, texts, face = [], [], []
    for pool in pools:
        edit, text, v, _plain = draw_one(rng, pool, cur, [e['call'] for e in edits])
        edits.append(edit)
        texts.append(text)
        if v is not None:
            face.append((edit['call'], {'delta_mm': v}))
    return {'solver': SCRIPT, 'edit': edits[0], 'edits': edits, 'cells': script_cells([edit_cell(edits)]), 'note': None,
            'instruction': W.join_sentences(texts, rng), 'template': f'{key}/{n}/' + '+'.join(p[0] for p in pools),
            'states': [face] if face else [], 'plain': True}


STYLE_NOUNS = ('curls', 'afro', 'puff', 'braids', 'twists', 'coils', 'bob', 'fade', 'crop', 'wave', 'fringe', 'parting')


def pick_style(rng, cur):
    """(style, query, listing): a style other than the current one and a find query whose listing holds it. The query
    is a word of the style's plain description (its group word, or its noun), so it is a word the instruction holds."""
    hm = hair_module()
    with open(hm.STYLES_JSON) as f:
        rows = json.load(f)['styles']
    c = cur.get('hair.grow_style', {}).get('style')
    for _ in range(50):
        s = rng.choice([x for x in hair_styles() if x != c])
        ws = re.split(r'[\s\-]+', hm.PLAIN[s])
        qs = [w for w in ws if w == rows[s]['group'] or w in STYLE_NOUNS]
        if not qs:
            continue
        q = rng.choice(qs)
        got = hair_find(q)
        if s in [n for n, _t in got]:
            return s, q, got
    raise BuildError('no hair style with a find listing that holds it')


def pick_place(rng, cur):
    """(query word, phrase, the id to set, listing): a place word whose find listing holds an id other than the
    current HDRI; the id set is the first such entry."""
    c = cur.get('env.set_hdri', {}).get('hdri_id')
    words_ = list(W.PLACES)
    rng.shuffle(words_)
    for w in words_:
        got = hdri_find(w)
        ids = [i for i, _t in got if i != c]
        if ids:
            return w, W.PLACES[w], ids[0], got
    raise BuildError('no place word with a find listing')


def draw_lookup(rng, i, cur, key):
    if i % 2 == 0:
        s, q, _got = pick_style(rng, cur)
        d = hair_module().PLAIN[s]
        edits = [edit_of('hair.grow_style', [('style', s)])]
        if rng.random() < 0.5:
            cname = rng.choice([n for n in W.HAIR_COLOURS if differs(cur, named_edits('hair.set_colour', n))])
            edits += named_edits('hair.set_colour', cname)
            t = rng.randrange(len(W.HAIR_LOOKUP_COLOUR_TEMPLATES))
            text = W.HAIR_LOOKUP_COLOUR_TEMPLATES[t].format(d=d, c=cname)
        else:
            t = rng.randrange(len(W.HAIR_LOOKUP_TEMPLATES))
            text = W.HAIR_LOOKUP_TEMPLATES[t].format(d=d)
        find = ('hair_style', q)
    else:
        q, phrase, hid, _got = pick_place(rng, cur)
        edits = [edit_of('env.set_hdri', [('hdri_id', hid)])]
        t = rng.randrange(len(W.PLACE_TEMPLATES))
        text = W.PLACE_TEMPLATES[t].format(p=phrase)
        find = ('hdri', q)
    return {'solver': SCRIPT, 'edit': edits[0], 'edits': edits, 'note': None, 'find': list(find),
            'cells': script_cells([find_cell(*find), edit_cell(edits)]), 'instruction': text,
            'template': f'{key}/{find[0]}/{t}', 'states': []}


def draw_fix_lookup(rng, i, cur, key):
    """A failed cell with a guessed name whose first "nearest" suggestion is NOT the thing wanted; the fix is a
    look-up, then the edit with the name found."""
    for _ in range(200):
        if i % 2 == 0:
            s, q, _got = pick_style(rng, cur)
            guess = rng.choice(W.HAIR_GUESSES[s])
            near = nearest_names(guess, hair_styles())
            if guess in hair_styles() or (near and near[0] == s):
                continue
            t = rng.randrange(len(W.FIX_LOOKUP_HAIR))
            text = W.FIX_LOOKUP_HAIR[t].format(d=hair_module().PLAIN[s])
            bad, find = cell_of('hair.grow_style', [('style', guess)]), ('hair_style', q)
            edits = [edit_of('hair.grow_style', [('style', s)])]
        else:
            q, phrase, hid, _got = pick_place(rng, cur)
            guess = rng.choice(W.PLACE_GUESS).format(w=q)
            mfst, _PE = hdri_manifest()
            near = nearest_names(guess, mfst.ids)
            if guess in mfst.ids or (near and near[0] in [x for x, _t in hdri_find(q, cap=None)]):
                continue
            t = rng.randrange(len(W.FIX_LOOKUP_PLACE))
            text = W.FIX_LOOKUP_PLACE[t].format(p=phrase)
            bad, find = cell_of('env.set_hdri', [('hdri_id', guess)]), ('hdri', q)
            edits = [edit_of('env.set_hdri', [('hdri_id', hid)])]
        return {'solver': SCRIPT, 'edit': edits[0], 'edits': edits, 'note': None, 'find': list(find),
                'history': [{'cell': bad}], 'cells': script_cells([find_cell(*find), edit_cell(edits)]),
                'instruction': text, 'template': f'{key}/{find[0]}/{t}', 'states': []}
    raise BuildError('fix_lookup: no guess whose first suggestion is wrong')


def impossible(rows):
    """The (request, thing) rows a cannot-do task draws from. With expressions (expr_switch.ON) the requests cg.expr
    serves leave the table and two that it does not serve are named by their own thing (words_expr.SERVED, THING);
    off, the rows are returned as they are, so the draws are the ones before."""
    if not XS.ON:
        return rows
    return tuple((x, WX.THING.get(x, thing)) for x, thing in rows if x not in WX.SERVED)


def draw_cannot(rng, i, cur, key):
    """A request outside the tools: one sentence, nothing changed, submit. Every fifth row asks for one thing the
    tools can do and one they cannot: the first is done, the answer names the second."""
    if i % 5 == 4:
        x, thing = rng.choice(impossible(W.IMPOSSIBLE))
        ask = rng.choice(W.IMPOSSIBLE_TEMPLATES[:5]).format(x=x)
        pool = rng.choice(MULTI_POOLS)
        edit, text, v, _plain = draw_one(rng, pool, cur)
        parts = [text, ask] if rng.random() < 0.5 else [ask, text]
        return {'solver': SCRIPT, 'edit': edit, 'edits': [edit], 'cells': script_cells([edit_cell([edit])]),
                'note': W.NOTE_PART.format(t=thing), 'instruction': W.join_sentences(parts, rng),
                'template': f'{key}/part/{pool[0]}', 'states': [[(edit['call'], {'delta_mm': v})]] if v is not None else [],
                'plain': True}
    if rng.random() < 0.3:
        text, thing = rng.choice(W.IMPOSSIBLE_SENTENCES)
        t = 's'
    else:
        x, thing = rng.choice(impossible(W.IMPOSSIBLE))
        t = rng.randrange(len(W.IMPOSSIBLE_TEMPLATES))
        text = W.IMPOSSIBLE_TEMPLATES[t].format(x=x)
    note = W.NOTE_THAT if thing == 'that' else W.NOTE_NONE.format(t=thing)
    return {'solver': SCRIPT, 'edit': None, 'edits': [], 'cells': [], 'note': note, 'instruction': text,
            'template': f'{key}/none/{t}', 'states': []}


# ------------------------------------------------------------------------------------------------ R3b kinds 2
# The plain-word kinds, added after the second model's live test (words_r3b.py's second half holds the words):
#   plain_words       a possible request in words that match no call name: shave / bald (hair.remove), a place
#                     (find + env.set_hdri), a haircut (find + hair.grow_style), camera and light words, skin and eye
#                     words (read, step, set)
#   relative_change   "a bit greyer": read the value with cg.doc.get, set it plus or minus a step sized by the word;
#                     every REL_LIMIT_EVERY-th row is already at its limit and says so
#   colour_word       a colour name sets every value of its row (hair: one call, three values; eyes: three calls)
#   style_and_colour  a style and a colour in one request (find, grow, colour), or hair colour and eye colour
#   mixed_part        one or two possible parts and one impossible: the possible ones are done, the answer names the rest
#   not_found         find says NOTHING FOUND: a second look-up with a nearer word, or the answer that nothing like it
#                     exists and no change
# All are script rows. A row carries, besides a script row's keys: finds [[kind, query, 'hit' | 'none']] (the look-ups
# in order), reads [[call, region, the answer of cg.doc.get on the start]], words [[table, ...]] (where the numbers of
# its cells come from). script_problems runs the row's cells on a stand-in cg (sim_cells) and compares the calls with
# the row's edits; family_check compares the server's calls, look-ups and reads with the row's.
NEW_FAMILIES = ('plain_words', 'relative_change', 'colour_word', 'style_and_colour', 'mixed_part', 'not_found')


def spread(counts):
    """A cycle of names with the given counts, spread evenly (so any run of rows holds the shares)."""
    seq = sorted(((i + 0.5) / c, k, name) for k, (name, c) in enumerate(counts) for i in range(c))
    return tuple(name for _p, _k, name in seq)


PLAIN_SUBS = spread((('shave', 6), ('place', 8), ('haircut', 8), ('camera', 5), ('skin', 3)))   # 30 / 40 / 40 / 25 / 15
REL_SUBS = spread((('hair', 10), ('iris', 4), ('skin', 5), ('light', 3)))                       # 50 / 20 / 25 / 15
REL_LIMIT_EVERY = 11                  # about 10 of 110 relative rows are already at the limit
STYLE_SUBS = spread((('style', 3), ('eyes', 1)))                                                # 60 / 20
NOT_FOUND_SUBS = spread((('retry', 5), ('none', 6)))                                            # 25 / 30
SHAVE_ALREADY_EVERY = 150             # one "shave it" per 150 plain rows meets a head made bald by its own start
SHAVE_ALREADY_AT = PLAIN_SUBS.index('shave') + 60   # row (about 1 per 1,000 rows, beside the heads that start bald)
NONE_PLACE_SHARE = 0.6                # of the "nothing like it" rows: a place (the live fault), else a hair style
MIXED_SHAPES = ((1, 'last'), (1, 'first'), (2, 'last'), (1, 'last'), (2, 'mid'), (1, 'first'), (2, 'first'),
                (1, 'last'), (2, 'mid'), (1, 'first'))
REL_POOLS = {'hair': ('hair_grey', 'hair_grey', 'hair_red', 'hair_red', 'hair_dark'),      # greyer, redder: the faults
             'iris': ('iris_dark', 'iris_dark', 'iris_gold'), 'skin': ('skin_light', 'skin_light', 'skin_warm'),
             'light': ('light_ev', 'light_wb', 'turn'),
             'camera': ('cam_close', 'cam_close', 'cam_yaw', 'cam_yaw', 'light_ev', 'light_wb'),
             'skinp': ('skin_shine', 'skin_smooth', 'skin_red', 'eye_white')}
REL_NO_LIMIT = ('light_wb', 'cam_yaw', 'turn')     # no limit row: a white balance or a view at its range end is no head
CLASS_PLACES = ('home', 'studio', 'night')         # a place word that is an HDRI class: its first entry is taken
KITCHEN_SHARE = 0.35                               # of the "no such place" rows (the second model's exact fault)
PART_WEIGHTS = (('hair_colour', 3), ('iris_colour', 2), ('haircut', 2), ('place', 2), ('shave', 1), ('numeric', 2))
PART_SLOT = {'hair_colour': 'hair colour', 'iris_colour': 'eyes', 'haircut': 'hair style', 'place': 'place',
             'shave': 'hair style', 'numeric': 'numeric'}
PART_NUMERIC_POOLS = ('face', 'skin', 'eyes', 'camera')
_TEXT_ROWS = {}


class NoDraw(Exception):
    """This sub-kind has no draw on this start (a bald head asked to be shaved): the row takes the next one."""


def colour_rows(which):
    """({name: numbers}, {everyday word: name}) of the hair or iris colour words the SYSTEM TEXT prints (its colour
    line and the "# also:" line under it). A name of the word tables is used only when the model can read it there
    with the same numbers; a base name (W.HAIR_COLOURS, W.IRIS_COLOURS) that is missing or differs stops the build."""
    if which not in _TEXT_ROWS:
        head = {'hair': '# hair colour words as melanin, redness, grey_share: ',
                'iris': '# eye colour words as od550, share, strength, power: '}[which]
        base = W.HAIR_COLOURS if which == 'hair' else W.IRIS_COLOURS
        table = dict(base, **W.HAIR_COLOURS_MORE) if which == 'hair' else dict(base)
        also_t = W.HAIR_COLOUR_ALSO if which == 'hair' else W.IRIS_COLOUR_ALSO
        lines = system_r3a()['text'].split('\n')
        at = [j for j, ln in enumerate(lines) if ln.startswith(head)]
        if len(at) != 1:
            raise BuildError(f'the system text has {len(at)} lines "{head.strip()}"')
        rows = {}
        for part in lines[at[0]][len(head):].split('; '):
            m = re.fullmatch(r'(.+?)((?: -?\d+(?:\.\d+)?)+)', part.strip())
            if not m:
                raise BuildError(f'the system text\'s colour entry {part[:40]!r} is not a name and its numbers')
            name, nums = m.group(1), tuple(float(x) for x in m.group(2).split())
            if name in table:
                if tuple(float(x) for x in table[name]) != nums:
                    raise BuildError(f'{which} colour {name!r}: the system text says {nums}, the word table '
                                     f'{tuple(table[name])}')
                rows[name] = tuple(table[name])
        missing = sorted(set(base) - set(rows))
        if missing:
            raise BuildError(f'{which} colour words {missing} are not in the system text')
        also = {}
        nxt = lines[at[0] + 1] if at[0] + 1 < len(lines) else ''
        if nxt.startswith('# also: '):
            for part in nxt[len('# also: '):].split('; '):
                a, _eq, b = part.partition(' = ')
                if also_t.get(a.strip()) == b.strip() and b.strip() in rows:
                    also[a.strip()] = b.strip()
        _TEXT_ROWS[which] = (rows, also)
    return _TEXT_ROWS[which]


def colour_edits(which, name):
    """The calls of a colour word: hair in one call with its three values, eyes with all three iris calls."""
    row = colour_rows(which)[0][name]
    if which == 'hair':
        return [edit_of('hair.set_colour', [('melanin', row[0]), ('redness', row[1]), ('grey_share', row[2])])]
    return [edit_of('eyes.set_iris_melanin', [('od550', row[0])]), edit_of('eyes.set_iris_pheomelanin', [('share', row[1])]),
            edit_of('eyes.set_iris_scatter', [('strength', row[2]), ('power', row[3])])]


def colour_of_word(which, word):
    """The row a written colour word means: the name itself, another spelling, or an everyday word; None if none."""
    rows, also = colour_rows(which)
    spell = W.HAIR_COLOUR_SPELLINGS if which == 'hair' else W.IRIS_COLOUR_SPELLINGS
    name = word if word in rows else spell.get(word, also.get(word))
    return name if name in rows else None


def pick_colour(rng, which, cur, also_share=0.0, grows=False):
    """(the word as written, the row's name, its edits): a row that changes the head, the mixed rows more often."""
    rows, also = colour_rows(which)
    weight = W.HAIR_COLOUR_WEIGHT if which == 'hair' else W.IRIS_COLOUR_WEIGHT
    if which == 'hair' and not grows and not has_hair(cur):
        raise NoDraw('a hair colour on a head without hair shows nothing')
    names = [n for n in rows if differs(cur, colour_edits(which, n))]
    if also and rng.random() < also_share:
        word = rng.choice([a for a in sorted(also) if also[a] in names])
        return word, also[word], colour_edits(which, also[word])
    name = rng.choices(names, [weight.get(n, 1) for n in names])[0]
    spell = sorted(s for s, n in (W.HAIR_COLOUR_SPELLINGS if which == 'hair' else W.IRIS_COLOUR_SPELLINGS).items()
                   if n == name)
    word = rng.choice(spell) if spell and rng.random() < 0.15 else name
    return word, name, colour_edits(which, name)


def has_hair(cur):
    return isinstance(cur.get('hair.grow_style', {}).get('style'), str)


def find_listing(kind, query):
    """What cg.find(kind, query) prints on the server (scene_server/backend.py find, the first 8 entries): the
    matches, or one NOTHING FOUND entry and the nearest names when the query matches nothing."""
    hm = hair_module()
    if kind == 'hair_style':
        return hair_find(query)
    if kind != 'hdri':
        raise BuildError(f'find kind {kind!r} has no listing here')
    mfst, PE = hdri_manifest()
    rows = PE.find_hdri(mfst, query)
    if not rows and hm.query_words(query):
        classes = sorted({mfst.rows[i]['class'] for i in mfst.ids})
        rows = hm.nothing_found(kind, query, PE.find_hdri(mfst, ''),
                                'A place can also be found by its class: ' + ', '.join(classes) + '.')
    return rows[:8]


def found(listing):
    return bool(listing) and listing[0][0] != hair_module().NOTHING


def choose_style(listing, asked):
    """The style a listing gives for the words asked: the entry whose plain words are exactly those, else the first."""
    hm = hair_module()
    for n, _t in listing:
        if hm.PLAIN.get(n) == asked:
            return n
    return listing[0][0]


def haircuts(table):
    """The rows of W.HAIRCUTS or W.STYLE_COLOUR_PHRASES that hold on this lane's catalogue: the query finds
    something and the style named is the one choose_style gives."""
    key = ('haircuts', id(table))
    if key not in _RUN:
        ok = []
        for phrase, q, style in table:
            got = find_listing('hair_style', q)
            asked = phrase.replace('{c} ', '').replace(' {c}', '')
            if style in hair_styles() and found(got) and choose_style(got, asked) == style:
                ok.append((phrase, q, style))
        _RUN[key] = tuple(ok)
    return _RUN[key]


def place_id(q, cur):
    """The id a place word gives: the first entry of its listing whose name holds the word and that is not the current
    HDRI; for a class word (CLASS_PLACES) the first entry that is not the current one. None when the listing has none
    (a word that only matches a class lists that class in id order: its first entry need not be such a place)."""
    got = find_listing('hdri', q)
    if not found(got):
        return None
    _mfst, PE = hdri_manifest()
    c = cur.get('env.set_hdri', {}).get('hdri_id')
    ids = [i for i, _t in got if i != c and (q in CLASS_PLACES or PE.find_norm(q) in PE.find_norm(i))]
    return ids[0] if ids else None


def pick_place2(rng, cur):
    """(query word, 'in a forest', 'a forest', the id): a place word of W.PLACES_AT with an id to set."""
    words_ = list(W.PLACES_AT)
    rng.shuffle(words_)
    for q in words_:
        hid = place_id(q, cur)
        if hid is not None:
            return q, W.PLACES_AT[q][0], W.PLACES_AT[q][1], hid
    raise NoDraw('no place word with an id to set')


def pick_haircut(rng, cur, table=None):
    c = cur.get('hair.grow_style', {}).get('style')
    rows = [r for r in haircuts(W.HAIRCUTS if table is None else table) if r[2] != c]
    if not rows:
        raise NoDraw('no haircut row')
    return rng.choice(rows)


def script_row(key, sub, t, text, edits, work, note=None, finds=(), reads=(), words_=(), start_rows=(), states=(),
               picture=False):
    """A script row's draw. With edits: a picture, the work cells, a picture after. Without: a picture and the work
    cells (a look-up or a read that ends in an answer; picture=True: the picture alone), or no cell at all (a request
    outside the tools)."""
    cells = script_cells(work) if edits else ([O.small_render_cell('r0')] + list(work) if work or picture else [])
    d = {'solver': SCRIPT, 'edit': edits[0] if edits else None, 'edits': list(edits), 'cells': cells, 'note': note,
         'instruction': text, 'template': f'{key}/{sub}/{t}', 'states': list(states), 'plain': True}
    if finds:
        d['finds'] = [list(f) for f in finds]
    if reads:
        d['reads'] = [list(r) for r in reads]
    if words_:
        d['words'] = [list(w) for w in words_]
    if start_rows:
        d['start_rows'] = list(start_rows)
    return d


def code_num(v):
    return str(v) if isinstance(v, int) and not isinstance(v, bool) else repr(float(v))


def rel_read(cur, call, region=None):
    """What cg.doc.get(call=..., region=...) answers on the start: the slot; for a call never set, the documented
    default of each argument (proto/server.py doc.get), None when it has none (the server refuses)."""
    slot = cur.get(slot_key(call, {'region': region}))
    if slot is not None:
        return dict(slot)
    d = {a: v['default'] for a, v in FAM.ARGS[call].items() if a != 'region' and v.get('default') is not None}
    return dict(d, **({'region': region} if region else {})) if d else None


def rel_value(v0, step, up, lo, hi, dp):
    """The value the cell's expression gives (rel_cells writes the same arithmetic)."""
    x = min(hi, v0 + step) if up else max(lo, v0 - step)
    return round(x, dp) if dp else round(x)


def rel_cells(call, arg, region, read, step, up, lo, hi, dp):
    """(the read cell, the set cell) of a relative change: the read is printed, the new value is written as the
    arithmetic on what was read, so the record shows where the number came from."""
    get = f'c = cg.doc.get(call={lit(call)}' + (f', region={lit(region)}' if region else '') + ')\nprint(c)'
    expr = (f'min({code_num(hi)}, c[{lit(arg)}] + {code_num(step)})' if up else
            f'max({code_num(lo)}, c[{lit(arg)}] - {code_num(step)})')
    val = f'round({expr}, {dp})' if dp else f'round({expr})'
    if call == 'hair.set_colour':         # the call needs melanin and redness: every value is written, one changed
        args = [f'{a}={val}' if a == arg else f'{a}=c[{lit(a)}]' for a in ('melanin', 'redness', 'grey_share')]
    elif call == 'skin.set_redness':
        args = [f'region={lit(region)}', f'{arg}={val}']
    else:
        args = [f'{arg}={val}']
    return get, f'cg.{call}(' + ', '.join(args) + ')'


def rel_edit(call, arg, region, read, new):
    if call == 'hair.set_colour':
        return edit_of(call, [(a, new if a == arg else read[a]) for a in ('melanin', 'redness', 'grey_share')])
    if call == 'skin.set_redness':
        return edit_of(call, [('region', region), (arg, new)])
    return edit_of(call, [(arg, new)])


def rel_text(rng, k, spec, up, deg, region):
    """(sentence, template id) of a relative request."""
    own, comps = spec['up_own' if up else 'down_own'], spec['up' if up else 'down']
    a, z = rng.choice(W.DEGREES[deg]), rng.choice(W.DEGREES_AFTER[deg])
    n = len(W.REL_FRAMES) if comps else 0
    t = rng.randrange(n + 2 * len(own))                 # an own sentence counts double (the frames are many)
    kw = {'a': a, 'A': a, 'z': z, 'region': W.REDNESS_PLAIN.get(region, '')}
    if t < n:
        the = rng.choice(spec['the']).format(**kw)
        text = W.REL_FRAMES[t].format(the=the, The=W.upper_first(the), bare=spec['bare'].format(**kw),
                                      comp=rng.choice(comps), **kw)
        tid = f'f{t}'
    else:
        j = (t - n) % len(own)
        text, tid = own[j].format(**kw), f'o{j}'
    return W.wrap(W.upper_first(text), rng, 0.25), f'{k}/{"up" if up else "down"}/{deg}/{tid}'


def draw_turn(rng, cur, key, sub):
    read = cur.get('env.set_hdri')
    if not read or not isinstance(read.get('hdri_id'), str) or not isinstance(read.get('rotation_deg'), (int, float)):
        raise NoDraw('no HDRI row to turn')
    word, deg = rng.choice(W.TURN_WORDS)
    t = rng.randrange(len(W.TURN_TEMPLATES))
    new = round((read['rotation_deg'] + deg) % 360, 1)
    get = 'c = cg.doc.get(call="env.set_hdri")\nprint(c)'
    put = f'cg.env.set_hdri(hdri_id=c["hdri_id"], rotation_deg=round((c["rotation_deg"] + {deg}) % 360, 1))'
    edits = [edit_of('env.set_hdri', [('hdri_id', read['hdri_id']), ('rotation_deg', new)])]
    return script_row(key, sub, f'turn/{deg}/{t}', W.wrap(W.TURN_TEMPLATES[t].format(t=word), rng, 0.25), edits,
                      [get, put], reads=[('env.set_hdri', None, read)], words_=[('turn', word)])


def draw_rel(rng, cur, key, sub, pool, limit=False):
    """A relative request on one value: a picture, the read (printed), the value set to what was read plus or minus
    the step of the degree word, kept inside the call's range. limit: the value is already at its limit in the asked
    direction (as the start has it, else by the task's own start row): the read, then the answer, no change."""
    if pool == 'hair' and not has_hair(cur):
        raise NoDraw('a hair colour change on a head without hair shows nothing')
    for _ in range(80):
        k = rng.choice([x for x in REL_POOLS[pool] if not (limit and x in REL_NO_LIMIT)])
        if k == 'turn':
            try:
                return draw_turn(rng, cur, key, sub)
            except NoDraw:
                continue
        spec = W.REL[k]
        call, arg, lo, hi, dp = spec['call'], spec['arg'], spec['lo'], spec['hi'], spec['dp']
        region = rng.choice(sorted(W.REDNESS_PLAIN)) if call == 'skin.set_redness' else None
        read = rel_read(cur, call, region)
        v0 = (read or {}).get(arg)
        if isinstance(v0, bool) or not isinstance(v0, (int, float)):
            continue
        if call == 'hair.set_colour' and not all(isinstance(read.get(a), (int, float)) for a in
                                                 ('melanin', 'redness', 'grey_share')):
            continue
        deg = rng.choices([d for d, _s in W.DEGREE_SHARE], [s for _d, s in W.DEGREE_SHARE])[0]
        step = spec['steps'][('small', 'medium', 'large').index(deg)]
        up = rng.random() < 0.5
        start_rows = []
        if limit:
            if abs(v0 - lo) <= 1e-9:
                up = False
            elif abs(v0 - hi) <= 1e-9:
                up = True
            else:                         # the task's own start row puts the value at the limit
                read = dict(read, **{arg: hi if up else lo})
                start_rows = [edit_of(call, [(a, read[a]) for a in FAM.ARGS[call] if a in read])]
                v0 = read[arg]
        else:
            if not lo <= (v0 + step if up else v0 - step) <= hi:
                up = not up
                if not lo <= (v0 + step if up else v0 - step) <= hi:
                    continue
        text, tid = rel_text(rng, k, spec, up, deg, region)
        get, put = rel_cells(call, arg, region, read, step, up, lo, hi, dp)
        reads, words_ = [(call, region, read)], [('rel', k, deg)]
        if limit:
            note = rng.choice(W.NOTES_LIMIT).format(arg=arg, v=code_num(v0))
            return script_row(key, sub, f'limit/{tid}', text, [], [get], note=note, reads=reads, words_=words_,
                              start_rows=start_rows)
        new = rel_value(v0, step, up, lo, hi, dp)
        if same(new, v0, tol_of(call, arg)):
            continue
        return script_row(key, sub, tid, text, [rel_edit(call, arg, region, read, new)], [get, put], reads=reads,
                          words_=words_)
    raise NoDraw(f'no relative draw in pool {pool}')


def draw_shave(rng, cur, key, sub, already=False):
    t = rng.randrange(len(W.SHAVE_TEMPLATES))
    if already or not has_hair(cur):      # asked on a head without hair: a picture, no change, the answer says so
        return script_row(key, 'shave_already', t, W.wrap(W.SHAVE_TEMPLATES[t], rng, 0.25), [], [],
                          note=rng.choice(W.NOTES_NO_HAIR), picture=True,       # already: the task's own start row
                          start_rows=[edit_of('hair.remove', [])] if has_hair(cur) else [])
    edits = [edit_of('hair.remove', [])]
    return script_row(key, sub, t, W.wrap(W.SHAVE_TEMPLATES[t], rng, 0.25), edits, [edit_cell(edits)])


def draw_place(rng, cur, key, sub):
    q, at, noun, hid = pick_place2(rng, cur)
    t = rng.randrange(len(W.PLACE_PLAIN_TEMPLATES))
    text = W.PLACE_PLAIN_TEMPLATES[t].format(at=at, p=noun, P=W.upper_first(noun))
    edits = [edit_of('env.set_hdri', [('hdri_id', hid)])]
    return script_row(key, sub, t, W.wrap(text, rng, 0.25), edits, [find_cell('hdri', q), edit_cell(edits)],
                      finds=[('hdri', q, 'hit')], words_=[('place', q)])


def draw_haircut(rng, cur, key, sub):
    phrase, q, style = pick_haircut(rng, cur)
    t = rng.randrange(len(W.HAIRCUT_TEMPLATES))
    text = W.HAIRCUT_TEMPLATES[t].format(d=phrase, D=W.upper_first(phrase))
    edits = [edit_of('hair.grow_style', [('style', style)])]
    return script_row(key, sub, t, W.wrap(text, rng, 0.25), edits, [find_cell('hair_style', q), edit_cell(edits)],
                      finds=[('hair_style', q, 'hit')], words_=[('style', phrase)])


def first_draw(order, fns):
    """The first sub-kind of the order that has a draw on this start."""
    for sub in order:
        try:
            return fns[sub]()
        except NoDraw:
            continue
    raise BuildError(f'no sub-kind of {order} has a draw on this start')


def rotated(subs, i):
    """The row's sub-kind first, then the others in the cycle's order (used when the first has no draw)."""
    first = subs[i % len(subs)]
    return [first] + [s for s in dict.fromkeys(subs) if s != first]


def draw_plain(rng, i, cur, key):
    return first_draw(rotated(PLAIN_SUBS, i), {
        'shave': lambda: draw_shave(rng, cur, key, 'shave', i % SHAVE_ALREADY_EVERY == SHAVE_ALREADY_AT), 'place': lambda: draw_place(rng, cur, key, 'place'),
        'haircut': lambda: draw_haircut(rng, cur, key, 'haircut'),
        'camera': lambda: draw_rel(rng, cur, key, 'camera', 'camera'),
        'skin': lambda: draw_rel(rng, cur, key, 'skin', 'skinp')})


def draw_relative(rng, i, cur, key):
    limit = i % REL_LIMIT_EVERY == REL_LIMIT_EVERY // 2
    return first_draw(rotated(REL_SUBS, i), {p: (lambda p=p: draw_rel(rng, cur, key, p, p, limit))
                                              for p in ('hair', 'iris', 'skin', 'light')})


def draw_colour_word(rng, i, cur, key):
    which = 'hair' if i % 2 == 0 and has_hair(cur) else 'iris'
    word, name, edits = pick_colour(rng, which, cur, W.ALSO_SHARE)
    if which == 'hair' and word in W.HAIR_ALSO_TEMPLATES:
        t = rng.randrange(len(W.HAIR_ALSO_TEMPLATES[word]))
        text, tid = W.HAIR_ALSO_TEMPLATES[word][t], f'also{t}'
    else:
        tmpl = W.HAIR_COLOUR_TEMPLATES_2 if which == 'hair' else W.IRIS_COLOUR_TEMPLATES_2
        t = rng.randrange(len(tmpl))
        text, tid = tmpl[t].format(c=word, C=W.upper_first(word)), str(t)
    return script_row(key, which, tid, W.wrap(text, rng, 0.2), edits, [edit_cell(edits)], words_=[(which, name, word)])


def draw_style_colour(rng, i, cur, key):
    sub = STYLE_SUBS[i % len(STYLE_SUBS)] if has_hair(cur) else 'style'
    if sub == 'eyes':                     # hair colour and eye colour: every value of both rows, in the order asked
        hw, hn, he = pick_colour(rng, 'hair', cur)
        ew, en, ee = pick_colour(rng, 'iris', cur)
        t = rng.randrange(len(W.HAIR_AND_EYES_TEMPLATES))
        text, order = W.HAIR_AND_EYES_TEMPLATES[t]
        text = text.format(hc=hw, HC=W.upper_first(hw), ec=ew, EC=W.upper_first(ew))
        edits = he + ee if order == 'he' else ee + he
        return script_row(key, sub, t, text, edits, [edit_cell(edits)], words_=[('hair', hn, hw), ('iris', en, ew)])
    cw, cn, ce = pick_colour(rng, 'hair', cur, grows=True)
    if rng.random() < 0.55:               # one phrase: "long curly red hair", "a blond bob"
        phrase, q, style = pick_haircut(rng, cur, W.STYLE_COLOUR_PHRASES)
        x = phrase.format(c=cw)
        t = rng.randrange(len(W.STYLE_COLOUR_TEMPLATES))
        text, tid, asked = W.STYLE_COLOUR_TEMPLATES[t].format(x=x, X=W.upper_first(x)), f'one{t}', x
    else:                                 # the style in find's plain words, then the colour
        style, q, _got = pick_style(rng, cur)
        d = hair_module().PLAIN[style]
        t = rng.randrange(len(W.STYLE_THEN_COLOUR_TEMPLATES))
        text = W.STYLE_THEN_COLOUR_TEMPLATES[t].format(d=d, D=W.upper_first(d), c=cw, C=W.upper_first(cw))
        tid, asked = f'two{t}', d
    edits = [edit_of('hair.grow_style', [('style', style)])] + ce
    return script_row(key, sub, tid, text, edits, [find_cell('hair_style', q), edit_cell(edits)],
                      finds=[('hair_style', q, 'hit')], words_=[('style', asked), ('hair', cn, cw)])


def draw_part(rng, kind, cur, used_calls, grows=False):
    """One possible part of a mixed request: {kind, np (its noun phrase or None), text (its own sentence), finds,
    edits, words, face}."""
    p = {'kind': kind, 'np': None, 'finds': [], 'words': [], 'face': None}
    if kind in ('hair_colour', 'iris_colour'):
        which = 'hair' if kind == 'hair_colour' else 'iris'
        word, name, edits = pick_colour(rng, which, cur, grows=grows)
        p.update(np=f'{word} {"hair" if which == "hair" else "eyes"}', edits=edits, words=[(which, name, word)],
                 text=rng.choice(W.PART_SENTENCES[kind]).format(c=word))
    elif kind == 'haircut':
        phrase, q, style = pick_haircut(rng, cur)
        p.update(np=phrase, edits=[edit_of('hair.grow_style', [('style', style)])], finds=[('hair_style', q, 'hit')],
                 words=[('style', phrase)], text=rng.choice(W.PART_SENTENCES[kind]).format(d=phrase))
    elif kind == 'place':
        q, at, _noun, hid = pick_place2(rng, cur)
        p.update(edits=[edit_of('env.set_hdri', [('hdri_id', hid)])], finds=[('hdri', q, 'hit')],
                 words=[('place', q)], text=rng.choice(W.PART_SENTENCES[kind]).format(at=at))
    elif kind == 'shave':
        if not isinstance(cur.get('hair.grow_style', {}).get('style'), str):
            raise NoDraw('no hair to take off')
        p.update(np=rng.choice(W.SHAVE_NOUN), edits=[edit_of('hair.remove', [])],
                 text=rng.choice(W.PART_SENTENCES[kind]))
    else:
        name = rng.choice(PART_NUMERIC_POOLS)
        pool = next(x for x in MULTI_POOLS if x[0] == name)
        edit, text, v, _plain = draw_one(rng, pool, cur, used_calls)
        p.update(edits=[edit], text=text, face=(edit['call'], {'delta_mm': v}) if v is not None else None)
    return p


def draw_mixed(rng, i, cur, key):
    """One or two possible parts and one impossible part, the impossible one first, in the middle or last. The
    possible parts are done (look-ups first, then one cell with every edit in the order asked); the answer names what
    is missing."""
    n, pos = MIXED_SHAPES[i % len(MIXED_SHAPES)]
    for _ in range(60):
        kinds, slots = [], set()
        while len(kinds) < n:
            k = rng.choices([w[0] for w in PART_WEIGHTS], [w[1] for w in PART_WEIGHTS])[0]
            slot = PART_SLOT[k]
            if slot in slots or (k == 'shave' and 'hair colour' in slots) or \
                    (k == 'hair_colour' and 'shave' in kinds):
                continue
            kinds.append(k)
            slots.add(slot)
        try:
            parts = []
            for k in kinds:
                parts.append(draw_part(rng, k, cur, [e['call'] for p in parts for e in p['edits']],
                                       grows='haircut' in kinds))
        except NoDraw:
            continue
        sentence = rng.random() < 0.3
        if sentence:
            bad_text, thing = rng.choice([r for r in W.IMPOSSIBLE_SENTENCES + W.IMPOSSIBLE_SENTENCES_MORE
                                          if r[1] != 'that'])       # the answer names the part: no nonsense here
            bad = {'np': None, 'text': bad_text, 'x': bad_text, 'named': thing}
        else:
            items = impossible(W.IMPOSSIBLE + W.IMPOSSIBLE_MORE)    # facial hair more often ("brown hair and a moustache")
            x, thing = rng.choices(items, [W.PART_THING_WEIGHT.get(r[1], 1) for r in items])[0]
            bad = {'np': x, 'text': rng.choice(W.PART_IMPOSSIBLE).format(x=x), 'x': x, 'named': x}
        at = {'first': 0, 'mid': 1, 'last': len(parts)}[pos]
        seq = parts[:at] + [bad] + parts[at:]
        if all(p['np'] for p in seq) and rng.random() < 0.65:
            t = rng.randrange(len(W.GIVE_FRAMES))
            lst = W.noun_list([p['np'] for p in seq])
            text, tid = W.GIVE_FRAMES[t].format(list=lst, List=W.upper_first(lst)), f'give{t}'
        else:
            text, tid = W.join_sentences_2([p['text'] for p in seq], rng), 'join'
        edits = [e for p in parts for e in p['edits']]
        finds = [f for p in parts for f in p['finds']]
        work = [find_cell(k, q) for k, q, _e in finds] + [edit_cell(edits)]
        note = rng.choice(W.NOTES_PART).format(t=bad['named'], the=W.asked_the(bad['named']))   # the thing ASKED
        face = [p['face'] for p in parts if p['face']]
        return script_row(key, f'{n}{pos}', tid + '/' + '+'.join(kinds), text, edits, work, note=note, finds=finds,
                          words_=[w for p in parts for w in p['words']] + [('impossible', bad['x'])],
                          states=[face] if face else [])
    raise BuildError('mixed_part: no draw')


def not_found_rows(which, sub):
    """The rows of the not-found tables that hold on this catalogue: the first query finds nothing; a retry row's
    second query finds something."""
    key = ('not_found', which, sub)
    if key not in _RUN:
        kind = 'hdri' if which == 'place' else 'hair_style'
        table = {('place', 'retry'): W.PLACE_RETRY, ('place', 'none'): W.PLACE_NONE,
                 ('hair', 'retry'): W.HAIR_RETRY, ('hair', 'none'): W.HAIR_NONE}[(which, sub)]
        ok = []
        for r in table:
            q1 = r[-2] if sub == 'retry' else r[-1]
            if found(find_listing(kind, q1)):
                continue
            if sub == 'retry' and (not found(find_listing(kind, r[-1])) or
                                   (which == 'place' and r[-1] not in W.PLACES_AT)):
                continue
            ok.append(r)
        _RUN[key] = tuple(ok)
    return _RUN[key]


def draw_not_found(rng, i, cur, key):
    """cg.find prints NOTHING FOUND. retry: a second look-up with a nearer word finds it, and the edit follows.
    none: nothing like it exists: the answer says so and nothing is changed (no id of the listing is used)."""
    sub = NOT_FOUND_SUBS[i % len(NOT_FOUND_SUBS)]
    for _ in range(60):
        which = 'place' if rng.random() < (NONE_PLACE_SHARE if sub == 'none' else 0.5) else 'hair'
        rows = list(not_found_rows(which, sub))
        if not rows:
            continue
        if which == 'place':
            if sub == 'none' and rng.random() < KITCHEN_SHARE:
                rows = [r for r in rows if r[2] == 'kitchen'] or rows
            r = rng.choice(rows)
            at, noun, q1 = r[0], r[1], r[2]
            t = rng.randrange(len(W.PLACE_PLAIN_TEMPLATES))
            text = W.wrap(W.PLACE_PLAIN_TEMPLATES[t].format(at=at, p=noun, P=W.upper_first(noun)), rng, 0.25)
            if sub == 'none':
                return script_row(key, f'none_{which}', t, text, [], [find_cell('hdri', q1)],
                                  note=rng.choice(W.NOTES_NO_PLACE).format(p=noun), finds=[('hdri', q1, 'none')])
            q2 = r[3]
            hid = place_id(q2, cur)
            if hid is None:
                continue
            edits = [edit_of('env.set_hdri', [('hdri_id', hid)])]
            return script_row(key, f'retry_{which}', t, text, edits,
                              [find_cell('hdri', q1), find_cell('hdri', q2), edit_cell(edits)],
                              note=rng.choice(W.NOTES_RETRY).format(q=q1, d=W.PLACES_AT[q2][1]),
                              finds=[('hdri', q1, 'none'), ('hdri', q2, 'hit')], words_=[('place', q2)])
        r = rng.choice(rows)
        phrase, q1 = r[0], r[1]
        t = rng.randrange(len(W.HAIRCUT_TEMPLATES))
        text = W.wrap(W.HAIRCUT_TEMPLATES[t].format(d=phrase, D=W.upper_first(phrase)), rng, 0.25)
        if sub == 'none':
            return script_row(key, f'none_{which}', t, text, [], [find_cell('hair_style', q1)],
                              note=rng.choice(W.NOTES_NO_STYLE).format(d=phrase), finds=[('hair_style', q1, 'none')])
        q2 = r[2]
        style = find_listing('hair_style', q2)[0][0]
        if style == cur.get('hair.grow_style', {}).get('style'):
            continue
        edits = [edit_of('hair.grow_style', [('style', style)])]
        return script_row(key, f'retry_{which}', t, text, edits,
                          [find_cell('hair_style', q1), find_cell('hair_style', q2), edit_cell(edits)],
                          note=rng.choice(W.NOTES_RETRY).format(q=q1, d=hair_module().PLAIN[style]),
                          finds=[('hair_style', q1, 'none'), ('hair_style', q2, 'hit')], words_=[('style', phrase)])
    raise BuildError('not_found: no draw')


def draw_cannot2(rng, i, cur, key):
    """A request outside the tools: one sentence, nothing changed, no cell. (A request with a possible part is
    mixed_part's.)"""
    if rng.random() < 0.3:
        text, thing = rng.choice(W.IMPOSSIBLE_SENTENCES + W.IMPOSSIBLE_SENTENCES_MORE +
                                 (WX.IMPOSSIBLE if XS.ON else ()))      # what cg.expr cannot do
        t = 's'
    else:
        x, _class = rng.choice(impossible(W.IMPOSSIBLE + W.IMPOSSIBLE_MORE))
        t = rng.randrange(len(W.IMPOSSIBLE_TEMPLATES_2))
        text = W.IMPOSSIBLE_TEMPLATES_2[t].format(x=x, X=W.upper_first(x))
        thing = x                         # the answer names the thing asked, in the request's own word
    note = rng.choice(W.NOTES_THAT) if thing == 'that' else rng.choice(W.NOTES_NONE).format(t=thing)
    return {'solver': SCRIPT, 'edit': None, 'edits': [], 'cells': [], 'note': note, 'instruction': text,
            'template': f'{key}/none/{t}', 'states': []}


# ---- the list check of a script row: its cells run on a stand-in cg
class _SimName:
    def __init__(self, sim, path):
        self._sim, self._path = sim, path

    def __getattr__(self, name):
        if name.startswith('_'):
            raise AttributeError(name)
        return _SimName(self._sim, self._path + (name,))

    def __call__(self, *a, **kw):
        return self._sim.call('.'.join(self._path), a, kw)


class Sim:
    """A stand-in cg for a row's cells: an edit call is recorded, cg.find answers with find_listing (the server's
    code), cg.doc.get with the row's reads (the start's values), render and show do nothing."""

    def __init__(self, row):
        self.reads = {(c, r): dict(v) for c, r, v in row.get('reads') or []}
        self.calls, self.finds, self.gets = [], [], []

    def call(self, name, a, kw):
        if name == 'render':
            return [object()]
        if name == 'show':
            return None
        if a:
            raise ValueError(f'{name}: positional arguments')
        if name == 'find':
            self.finds.append((kw.get('kind'), kw.get('query')))
            return find_listing(kw.get('kind'), kw.get('query', ''))
        if name == 'doc.get':
            k = (kw.get('call'), kw.get('region'))
            if k not in self.reads or set(kw) - {'call', 'region'}:
                raise ValueError(f'doc.get{k}: not a read of the row')
            self.gets.append(k)
            return dict(self.reads[k])
        if not changes_state(name) or name.startswith('doc.'):
            raise ValueError(f'{name}: not a call of a script row')
        self.calls.append((name, dict(kw)))
        return None


def sim_cells(row):
    """The Sim after the row's cells (ValueError when a cell does not run)."""
    sim = Sim(row)
    env = {'__builtins__': {}, 'cg': _SimName(sim, ()), 'print': lambda *a, **k: None, 'round': round, 'min': min,
           'max': max}
    for cell in row.get('cells') or []:
        try:
            exec(compile(cell, '<cell>', 'exec'), env)       # noqa: S102 - the list's own scripted cells
        except Exception as e:                               # noqa: BLE001 - any failure is a list problem
            raise ValueError(f'a cell does not run on the stand-in ({type(e).__name__}: {str(e)[:120]})') from None
    return sim


def cell_numbers(row):
    """The numbers written in the row's cells (a picture cell and round()'s digits apart), with their sign."""
    skip = {O.small_render_cell('r0'), O.small_render_cell('r1')}
    out = []
    for cell in row.get('cells') or []:
        code = cell
        for s in skip:
            code = code.replace(s, '')
        tree = ast.parse(code)
        digits = {id(n.args[1]) for n in ast.walk(tree) if isinstance(n, ast.Call) and
                  isinstance(n.func, ast.Name) and n.func.id == 'round' and len(n.args) == 2}
        neg = {id(n.operand) for n in ast.walk(tree) if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub)}
        for n in ast.walk(tree):
            if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool) \
                    and id(n) not in digits:
                out.append(-n.value if id(n) in neg else n.value)
    return out


def word_numbers(row):
    """(the numbers the row's word tables give, problems): hair and iris colour rows, a relative step and the range
    ends of its call, a turn. A colour word must be written in the instruction and mean the row named."""
    nums, probs, text = [], [], row['instruction'].lower()
    for w in row.get('words') or []:
        if w[0] in ('hair', 'iris'):
            name, word = w[1], w[2]
            if colour_of_word(w[0], word) != name or word.lower() not in text:
                probs.append(f'the colour word {word!r} is not written, or is not the row {name!r}')
            else:
                nums += list(colour_rows(w[0])[0][name])
        elif w[0] == 'rel':
            spec = W.REL.get(w[1]) or {}
            if not spec or w[2] not in ('small', 'medium', 'large'):
                probs.append(f'no relative step {w[1:]}')
            else:
                nums += [spec['steps'][('small', 'medium', 'large').index(w[2])], spec['lo'], spec['hi']]
        elif w[0] == 'turn':
            deg = dict(W.TURN_WORDS).get(w[1])
            if deg is None or w[1] not in text:
                probs.append(f'no turn word {w[1]!r} in the instruction')
            else:
                nums += [deg, 360]
        elif w[0] == 'impossible':
            if w[1].lower().rstrip('.') not in text:
                probs.append('the part that cannot be done is not in the instruction')
        elif w[0] not in ('place', 'style'):
            probs.append(f'words entry {w[0]!r}')
    return nums, probs


def kinds2_problems(row):
    """The list check of a script row's cells (every script family): run on the stand-in, the calls made are the row's
    edits, the look-ups and reads are the row's, a NOTHING FOUND look-up and a hit are what the row says, a name set
    after a look-up is one the look-up printed. New families: every number in a cell is written in the instruction or
    comes from the row's word tables."""
    out = []
    try:
        sim = sim_cells(row)
    except ValueError as e:
        return [str(e)]
    want = edits_of(row)
    if len(sim.calls) != len(want):
        out.append(f'the cells make {len(sim.calls)} edit calls, the row has {len(want)}')
    for (name, kw), e in zip(sim.calls, want):
        exp = dict(e['args'])
        if name != e['call'] or set(kw) != set(exp) or not all(same(kw[a], exp[a], tol_of(name, a)) for a in exp):
            out.append(f'the cells\' call {name} is not the row\'s edit {e["call"]}')
    finds = row.get('finds') or ([row['find'] + ['hit']] if row.get('find') else [])
    if sim.finds != [(k, q) for k, q, _e in finds]:
        out.append('the cells\' look-ups are not the row\'s')
    if sorted(map(str, sim.gets)) != sorted(str((c, r)) for c, r, _v in row.get('reads') or []):
        out.append('the cells\' reads are not the row\'s')
    listed = {}
    for kind, q, expect in finds:
        got = find_listing(kind, q)
        if found(got) != (expect == 'hit'):
            out.append(f'find({kind}, {q!r}) is not {"a hit" if expect == "hit" else "NOTHING FOUND"}')
        if found(got):
            listed.setdefault(kind, set()).update(n for n, _t in got)
    for e in want:
        for kind, call, arg in (('hair_style', 'hair.grow_style', 'style'), ('hdri', 'env.set_hdri', 'hdri_id')):
            if e['call'] == call and any(k == kind for k, _q, _e in finds) and \
                    dict(e['args']).get(arg) not in listed.get(kind, ()):
                out.append(f'{call}: the name set is not one the look-up printed')
    if any(ex == 'none' for _k, _q, ex in finds) and not row.get('note'):
        out.append('a look-up that finds nothing has no answer')
    if row.get('reads') and not want and not row.get('note'):
        out.append('a read with no change has no answer')
    if row['family'] in NEW_FAMILIES:
        table, probs = word_numbers(row)
        out += probs
        for v in cell_numbers(row):
            if not (any(abs(float(v) - float(x)) < 1e-12 for x in table) or O.stated(v, row['instruction']) or
                    O.stated(abs(v), row['instruction'])):
                out.append(f'the number {v} in a cell has no source (instruction, word table, range end)')
    return out


def edits_of(row):
    """The edits a row asks for: a script row's list (none for a request outside the tools), else its one edit."""
    return list(row['edits']) if 'edits' in row else [row['edit']]


def stated_ok(v, texts, plain=False):
    """The number is written in one of the texts; plain: its size is (the direction is in the words)."""
    return any(O.stated(v, t) or (plain and O.stated(abs(v), t)) for t in texts)


# ---- expressions (expr_switch.ON): the two short kinds on cg.expr
# The calls as the R3a server serves them (scene_server/exprlib: cg.expr.set is the named expression; the jaw ends at
# the basis's 33 mm). Every named expression a short task shows stays inside what the photo draw makes
# (runner/r3a_expr.py: 0.3 .. 0.9 for every name since 24 Nov).
EXPR_ARGS = {
    'expr.set': {'name': {'range': ['neutral'] + list(WX.NAMES), 'default': 'neutral'},
                 'intensity': {'range': [0.0, 1.0], 'default': 1.0}},
    'expr.blink': {'amount': {'range': [0.0, 1.0], 'default': 0.0}},
    'expr.open_jaw': {'mm': {'range': [0.0, 33.0], 'default': 0.0}},
    'expr.set_gaze': {'yaw_deg': {'range': [-30.0, 30.0], 'default': 0.0},
                      'pitch_deg': {'range': [-20.0, 20.0], 'default': 0.0}},
    'expr.reset': {},
}
EXPR_LO, EXPR_HI = 0.3, 0.9
EXPR_CHANGE_SUBS = ('dial', 'stronger', 'dial', 'neutral', 'dial', 'weaker')      # by row index
EXPR_DIAL_START = {'expr.blink': [('amount', 1.0)], 'expr.open_jaw': [('mm', 12.0)],
                   'expr.set_gaze': [('yaw_deg', 15.0), ('pitch_deg', 0.0)]}       # the start of a "back to zero" dial


def expr_grid(name):
    """The strengths a short task may show for a named expression (the photo draw's grid and caps)."""
    return [round(0.1 * k, 1) for k in range(3, 10) if 0.1 * k <= EXPR_CAP.get(name, EXPR_HI) + 1e-9]


def draw_expr_set(rng, i, cur, key):
    """A named expression at a strength word: one cg.expr.set call."""
    name = WX.NAMES[i % len(WX.NAMES)]
    word, v = rng.choice([(w, k) for w, k in WX.STRENGTH if k in expr_grid(name)])
    t = rng.randrange(len(WX.SET[name]))
    edit = edit_of(EXPR_SET, [('name', name), ('intensity', v)])
    return script_row(key, name, t, WX.SET[name][t].format(s=word), [edit], [edit_cell([edit])],
                      words_=[('strength', word)])


def draw_expr_change(rng, i, cur, key):
    """A dial (eyelids, jaw, eye direction), the expression that is set made stronger or weaker (read from the
    document first, then set STEP higher or lower), or back to a neutral face. A request that takes something back
    starts from a face that has it (the task's own start row; the first picture shows it)."""
    sub = EXPR_CHANGE_SUBS[i % len(EXPR_CHANGE_SUBS)]
    if sub == 'dial':
        t = rng.randrange(len(WX.DIALS))
        text, call, args = WX.DIALS[t]
        v = rng.choice(WX.DIAL_VALUES.get(call, (0.0,)))
        val = lambda x: v if x == '{v}' else -v if x == '-{v}' else x              # noqa: E731
        edit = edit_of(call, [(a, val(args[a])) for a in EXPR_ARGS[call] if a in args])
        zero = all(x == 0.0 for _a, x in edit['args'])
        return script_row(key, sub, t, text.format(v=f'{v:g}'), [edit], [edit_cell([edit])],
                          start_rows=[edit_of(call, EXPR_DIAL_START[call])] if zero else ())
    name = rng.choice(WX.NAMES)
    if sub == 'neutral':
        start = edit_of(EXPR_SET, [('name', name), ('intensity', rng.choice(expr_grid(name)))])
        t = rng.randrange(len(WX.NEUTRAL))
        edit = edit_of('expr.reset', [])
        return script_row(key, sub, t, WX.NEUTRAL[t], [edit], [edit_cell([edit])], start_rows=[start])
    sign = 1 if sub == 'stronger' else -1
    grid = expr_grid(name)
    k0 = rng.choice([k for k in grid if WX.relative(k, sign) in grid])
    read = {'name': name, 'intensity': k0}
    texts = [x for x, sg in WX.RELATIVE if sg == sign]
    t = rng.randrange(len(texts))
    get = f'c = cg.doc.get(call={lit(EXPR_SET)})\nprint(c)'
    new = ('min(1.0, c["intensity"] + {s})' if sign > 0 else 'max(0.1, c["intensity"] - {s})').format(s=code_num(WX.STEP))
    put = f'cg.{EXPR_SET}(name=c["name"], intensity=round({new}, 2))'
    edit = edit_of(EXPR_SET, [('name', name), ('intensity', WX.relative(k0, sign))])
    return script_row(key, sub, t, texts[t], [edit], [get, put], reads=[(EXPR_SET, None, read)],
                      start_rows=[edit_of(EXPR_SET, [('name', name), ('intensity', k0)])])


def expr_row_problems(row):
    """An expression row's own checks: every named expression it sets or starts from is inside the photo draw's
    strengths, a strength word is written in the instruction and means the value set, a dial's number is written."""
    out = []
    for e in edits_of(row) + list(row['start_rows']):
        kw = dict(e['args'])
        if e['call'] == EXPR_SET and kw.get('intensity') not in expr_grid(kw.get('name')):
            out.append(f'{EXPR_SET}({kw.get("name")}, {kw.get("intensity")}) is outside the photo draw\'s strengths')
    for w in row.get('words') or []:
        k = dict(WX.STRENGTH).get(w[1]) if w[0] == 'strength' else None
        if k is None or w[1] not in row['instruction'] or k != dict(row['edit']['args']).get('intensity'):
            out.append(f'the strength word {w[1:]} is not written, or is not the value set')
    if row['family'] == 'expr_change' and not row.get('reads'):
        for _a, v in row['edit']['args']:
            if isinstance(v, float) and v and not O.stated(abs(v), row['instruction']) and \
                    (row['edit']['call'], v) not in (('expr.blink', 1.0), ('expr.blink', 0.5), ('expr.blink', 0.25)):
                out.append(f'the dial value {v} is not written in the instruction')
    return out


# ------------------------------------------------------------------------------------------------ one row
def draw_row(fam, rec, variant, i, cur, rng, split):
    """The family's draw for one row: {solver, edit, start_rows, history, planted, instruction, template, states}.
    states: the face call lists the guard must pass (each on top of the start)."""
    key = fam_key(fam, rec, variant)
    parts = (split, key)
    att = getattr(rng, '_attempt', 0)
    fi = i + att
    out = {'start_rows': [], 'history': [], 'planted': None}
    if fam == 'face_delta':
        call, _ = cycled(FACE_KINDS, fi, cur, parts)
        edit, text, t, v, plain = draw_face(rng, call[len('face.adjust_'):], plain_share=PLAIN_SHARE)
        out.update(solver='instructed_edit', edit=edit, instruction=text, template=f'{key}/{t}',
                   states=[[(call, {'delta_mm': v})]], plain=plain)
    elif fam in ('skin_edit', 'eyes_edit', 'hair_edit', 'iris_edit', 'env_edit', 'camera_edit'):
        call, arg = cycled(FAMILY_KINDS[fam], i, cur, parts)
        if (call, arg) in NAMED:
            out.update(draw_named(rng, call, cur, key))
        else:
            edit, text, t = draw_set(rng, call, arg, cur)
            out.update(solver='instructed_edit', edit=edit, instruction=text, template=f'{key}/{call}.{arg}/{t}',
                       states=[])
    elif fam == 'multi_edit':
        out.update(draw_multi(rng, cur, key))
    elif fam == 'lookup':
        out.update(draw_lookup(rng, i, cur, key))
    elif rec == 'fix_lookup':
        out.update(draw_fix_lookup(rng, i, cur, key))
    elif fam == 'cannot_do':
        out.update(draw_cannot2(rng, i, cur, key))
    elif fam == 'plain_words':
        out.update(draw_plain(rng, i, cur, key))
    elif fam == 'relative_change':
        out.update(draw_relative(rng, i, cur, key))
    elif fam == 'colour_word':
        out.update(draw_colour_word(rng, i, cur, key))
    elif fam == 'style_and_colour':
        out.update(draw_style_colour(rng, i, cur, key))
    elif fam == 'mixed_part':
        out.update(draw_mixed(rng, i, cur, key))
    elif fam == 'not_found':
        out.update(draw_not_found(rng, i, cur, key))
    elif fam == 'expr_set':
        out.update(draw_expr_set(rng, i, cur, key))
    elif fam == 'expr_change':
        out.update(draw_expr_change(rng, i, cur, key))
    elif fam == 'partial_update':
        call, arg = cycled(PARTIAL_KINDS, i, cur, parts)
        row = []
        for a in PARTIAL_ROW[call]:
            if a == 'dof':
                row.append((a, current(cur, call, a) if isinstance(current(cur, call, a), bool) else True))
            else:
                row.append((a, draw_num(rng, call, a)[0]))
        start = dict(row)
        v, vt = draw_num(rng, call, arg, start[arg])
        t = rng.randrange(len(PARTIAL_TEMPLATES))
        what = WHAT[(call, arg)][rng.randrange(2)]
        others = ' and '.join(OTHER[a] for a in PARTIAL_ROW[call] if a != arg)
        u = UNIT.get('deg' if arg.endswith('_deg') else arg, '')
        out.update(solver='instructed_edit', edit=edit_of(call, [(arg, v)]), start_rows=[edit_of(call, row)],
                   instruction=PARTIAL_TEMPLATES[t].format(what=what, v=vt, u=u, others=others),
                   template=f'{key}/{call}.{arg}/{t}', states=[])
    elif rec == 'undo_replace':
        face = variant == 'clamp' or i % 3 != 2
        if face:
            fcall, _ = cycled(FACE_KINDS, fi, cur, parts)
            f = fcall[len('face.adjust_'):]
            b = FAM.DELTA_BOUND[f]
            if variant == 'clamp':        # same sign; |wrong| + |right| > B: without the undo the sum is clamped
                s = rng.choice((-1, 1))
                for _ in range(200):
                    w, wt = draw_delta(rng, f, 0.55, 0.85, s)
                    r, rt = draw_delta(rng, f, 0.40, 0.85, s)
                    if abs(w) + abs(r) >= b + 0.2 and w != r:
                        break
                else:
                    raise BuildError(f'{f}: no clamp pair')
            else:                         # E7's form: the replacement goes the other way
                s = rng.choice((-1, 1))
                w, wt = draw_delta(rng, f, 0.3, 0.85, s)
                r, rt = draw_delta(rng, f, 0.3, 0.85, -s)
            # N2: the clamp variant's "too much" text (template 0) only when the replacement is smaller (|r| < |w|)
            t = rng.choice((0, 1, 2) if variant != 'clamp' or abs(r) < abs(w) else (1, 2))
            feat = words(f) if rng.random() < 0.5 else f
            out.update(solver='undo_replace', edit=edit_of(fcall, [('delta_mm', r)]),
                       history=[{'cell': cell_of(fcall, [('delta_mm', w)])}],
                       planted=edit_of(fcall, [('delta_mm', w)]),
                       instruction=UNDO_FACE[variant][t].format(feat=feat, v=rt), template=f'{key}/face/{t}',
                       states=[[(fcall, {'delta_mm': w})], [(fcall, {'delta_mm': r})]])
        else:
            call, arg = cycled(UNDO_OTHER_KINDS, i, cur, parts)
            c0 = current(cur, call, arg)
            w, _wt = draw_num(rng, call, arg, c0)
            for _ in range(200):          # the replacement differs from the planted value and from the start's
                r, rt = draw_num(rng, call, arg, w)
                if not isinstance(c0, (int, float)) or abs(r - c0) >= NUM[(call, arg)][3]:
                    break
            else:
                raise BuildError(f'{call}.{arg}: no replacement value')
            t = rng.randrange(3)
            what = WHAT[(call, arg)][rng.randrange(2)]
            u = UNIT.get('deg' if arg.endswith('_deg') else arg, '')
            out.update(solver='undo_replace', edit=edit_of(call, [(arg, r)]),
                       history=[{'cell': cell_of(call, [(arg, w)])}], planted=edit_of(call, [(arg, w)]),
                       instruction=UNDO_OTHER[t].format(what=what, v=rt, u=u), template=f'{key}/{call}.{arg}/{t}',
                       states=[])
    elif rec == 'undo_replace_keep':
        face = i % 3 != 2
        states = []
        if face:
            hcall, _ = cycled(FACE_KINDS, fi, cur, parts)
            w, _wt = draw_delta(rng, hcall[len('face.adjust_'):], 0.3, 0.85)
            planted = edit_of(hcall, [('delta_mm', w)])
            states.append([(hcall, {'delta_mm': w})])
        else:
            hcall, harg = cycled(UNDO_OTHER_KINDS, i, cur, parts)
            w, _wt = draw_num(rng, hcall, harg, current(cur, hcall, harg))
            planted = edit_of(hcall, [(harg, w)])
        after = state_of([(planted['call'], dict(planted['args']))])
        cur2 = dict(cur, **{k: dict(cur.get(k, {}), **v) for k, v in after.items()})
        if i % 2 == 0:                    # the second edit: another face feature, or a skin / eyes / camera edit
            feats = [k for k in FACE_KINDS if k[0] != planted['call']]
            ecall, _ = cycled(feats, (i // 2) + att, cur2, parts + ('face2',))
            edit, text, t2, v2, _pl = draw_face(rng, ecall[len('face.adjust_'):], imperative=True)
            if face:
                states.append([(hcall, {'delta_mm': w}), (ecall, {'delta_mm': v2})])
            else:
                states.append([(ecall, {'delta_mm': v2})])
        else:
            kinds = [k for k in KEEP_EDIT_KINDS if k[0] != planted['call']]
            ecall, earg = cycled(kinds, i // 2, cur2, parts + ('other2',))
            edit, text, t2 = draw_set(rng, ecall, earg, cur2, imperative=True)
        t = rng.randrange(3)
        out.update(solver='keep', edit=edit, history=[{'cell': cell_of(planted['call'], planted['args'])}],
                   planted=planted, instruction=KEEP_TEMPLATES[t].format(edit=clause(text)),
                   template=f'{key}/{t}/{t2}', states=states)
    elif rec == 'fix_traceback':
        fcall, _ = cycled(FACE_KINDS, fi, cur, parts)
        f = fcall[len('face.adjust_'):]
        w, _wt = draw_delta(rng, f, 0.3, 0.85)
        if rng.random() < 0.6:
            bad = rng.choice(FIX_KWARGS)
            cell = f'cg.face.adjust_{f}({bad}={lit(w)})'
            how = f'kwarg:{bad}'
        else:
            cell = f'cg.face.adjust_{typo(f, rng)}(delta_mm={lit(w)})'
            how = 'name'
        t = rng.randrange(3)
        out.update(solver='instructed_edit', edit=edit_of(fcall, [('delta_mm', w)]), history=[{'cell': cell}],
                   planted=None, instruction=FIX_TEMPLATES[t], template=f'{key}/{how}/{t}',
                   states=[[(fcall, {'delta_mm': w})]])
    else:
        raise BuildError(f'no family {key}')
    if fam in FAMILY_KINDS and out['solver'] != SCRIPT or fam == 'face_delta':     # R3b: other registers, units in words
        out['instruction'] = W.spell_units(W.wrap(out['instruction'], rng), rng)
    return out


SCRIPT_KEYS = ('edits', 'cells', 'note', 'find', 'plain', 'finds', 'reads', 'words')   # R3b keys, only when used


def prompt_key(row):
    """What the model reads of a small task: the planted cells and the instruction (the start differs per person)."""
    return canon([[h['cell'] for h in row['history']], row['instruction']])


def row_id(split, key, i):
    return f'r3a_{split}_{key.replace("/", "_")}_{i:03d}'


# ------------------------------------------------------------------------------------------------ the build
def test_keys(avoid):
    """(keys, sha256) of the test prompts a train build avoids (S1 of the v2 final check). avoid: the
    whole test list, its rows as generate('test') makes them (sha256: of jsonl(rows), the pinned list's bytes), or
    {'sha256': the test list's sha256, 'keys': its rows' prompt keys}. Refused (BuildError) unless it holds
    SMALL_N['test'] distinct keys, one per row: None, an empty, partial or repeating list, or a bare set of keys."""
    want = SMALL_N['test']
    if isinstance(avoid, dict):
        if set(avoid) != {'sha256', 'keys'} or not (
                isinstance(avoid['sha256'], str) and HEX64.fullmatch(avoid['sha256'])
                and isinstance(avoid['keys'], (list, tuple)) and all(isinstance(k, str) for k in avoid['keys'])):
            raise BuildError("avoid is the test rows or {'sha256': the test list's sha256, 'keys': its prompt keys}")
        keys, sha = list(avoid['keys']), avoid['sha256']
    elif isinstance(avoid, (list, tuple)) and all(isinstance(r, dict) for r in avoid):
        if any(r.get('split') != 'test' for r in avoid):
            raise BuildError('avoid: a row that is not a test row')
        try:
            keys = [prompt_key(r) for r in avoid]
        except (KeyError, TypeError):
            raise BuildError('avoid: a test row without its history and instruction') from None
        sha = hashlib.sha256(jsonl(avoid).encode()).hexdigest()
    else:
        raise BuildError('train needs the test prompts (avoid: the test rows, or {sha256, keys}) so that no train '
                         'prompt equals a test prompt')
    if len(keys) != want or len(set(keys)) != want:
        raise BuildError(f'avoid holds {len(set(keys))} distinct test prompt keys in {len(keys)}, not the {want} of '
                         f'a whole test list')
    return set(keys), sha


def generate(split, source, groom_builder=None, avoid=None):
    """(rows, report) of one split's small tasks. source (P26a's, or a test's fake): people(kind, block, n, table) ->
    {list, spares, spares_short, ...}; P26a's small_start(pid, gate, ledger, block_dir, ref='ref1'),
    small_start_authority(start, gates) and precheck_adjust(authority, start, adjusts); `refused`, the exception
    types that refuse a person; and bind, the {gate, ledger, gates, block_dirs} those calls take. avoid (train only,
    required): the whole test list (test_keys: its rows, or {sha256, keys}); no train prompt equals a test prompt (a
    train draw that does is redrawn and counted: overlap_redrawn). test: a draw whose prompt key equals an earlier
    test row's is redrawn and counted (repeat_redrawn), so the test list holds SMALL_N['test'] distinct keys."""
    runner_meta = check_groom(groom_builder)
    if split not in SPLITS:
        raise BuildError(f'split is one of {sorted(SPLITS)}')
    if split == 'train':
        avoid, avoid_sha = test_keys(avoid)
    elif avoid is not None:
        raise BuildError('avoid is for the train split only')
    else:
        avoid, avoid_sha = set(), None
    probs = people_cover_problems()
    if probs:
        raise BuildError('; '.join(probs))
    seen = set()                          # the prompt keys of this split's rows so far (test: no repeats)
    blk = SPLITS[split]
    lst, spares, pinfo = people_of(source, 'small', blk, SMALL_N[split])
    made = spare_rows(len(spares)) if split == 'train' else None
    plan = []
    for fam, rec, variant, n, _sp, n_test in R3A_MIX:
        total = n + made[fam_key(fam, rec, variant)] if split == 'train' else mix_want(split, n, n_test)
        for i in range(total):
            plan.append((fam, rec, variant, i, split == 'train' and i >= n))
    n_listed = sum(1 for p in plan if not p[4])
    if n_listed != len(lst) or len(plan) - n_listed != (len(spares) if split == 'train' else 0):
        raise BuildError(f'{len(plan)} rows for {len(lst)} listed people and {len(spares)} spares')
    order, sp_order = list(lst), (list(spares) if split == 'train' else [])
    seed_rng(split, 'people').shuffle(order)
    seed_rng(split, 'spare people').shuffle(sp_order)
    who = (iter(order), iter(sp_order))   # train: the list fills the listed rows, the spares the spare rows
    spare_q = [] if split == 'train' else list(spares)
    rows, report = [], {'split': split, 'version': VERSION, 'mix_sha256': mix_sha256(), 'rows': 0,
                        'people': {'n': SMALL_N[split], 'listed': len(lst), 'spares': len(spares), **pinfo},
                        'spare_rows': made, 'people_refused': 0, 'per_family': {}, 'stopped': {}, 'dropped': {},
                        'start_invalid_reasons': {}, 'runner': runner_meta,
                        'avoid': None if avoid_sha is None else {'test_sha256': avoid_sha, 'keys': len(avoid)}}
    reasons = collections.Counter()
    for fam, rec, variant, i, spare in plan:
        pid = next(who[spare])
        key = fam_key(fam, rec, variant)
        fr = report['per_family'].setdefault(key, {'rows': 0, 'spares': 0, 'guard_refused': 0, 'overlap_redrawn': 0,
                                                   'repeat_redrawn': 0, 'start_r1_refused': 0, 'start_invalid': 0,
                                                   'dropped': 0, 'attempts': 0})
        if key in report['stopped']:
            continue                      # S4: a family that ran out stops; the others go on
        got = get_start(source, pid, blk['block'])
        while not isinstance(got, tuple):
            report['people_refused'] += 1
            fr['start_r1_refused'] += int(got['why'] == 'r1')
            fr['start_invalid'] += int(got['why'] == 'invalid')
            if got['why'] == 'invalid':
                reasons[got['text'][:160]] += 1
            if split == 'train':
                break                     # train: no person replaces a refused one
            if not spare_q:
                raise BuildError(f'{split}: out of spare people')
            pid = spare_q.pop(0)
            got = get_start(source, pid, blk['block'])
        if not isinstance(got, tuple):    # the row is dropped: select_kept takes the family's next spare row
            fr['dropped'] += 1
            report['dropped'].setdefault(key, []).append(i)
            continue
        start, auth = got
        cur = state_of(start['setup'])
        for a in range(MAX_ATTEMPTS):
            fr['attempts'] += 1
            d = draw_row(fam, rec, variant, i, cur, seed_rng(split, key, i, a), split)
            why = guard(source, auth, start, d['states'])
            if why is not None:
                fr['guard_refused'] += 1
                continue
            row = {'id': row_id(split, key, i), 'split': split, 'family': fam, 'recovery': rec, 'variant': variant,
                   'index': i, 'spare': spare, 'person_id': pid, 'start_sha256': sha_of(start),
                   'solver': d['solver'], 'edit': d['edit'], 'start_rows': d['start_rows'], 'history': d['history'],
                   'planted': d['planted'], 'instruction': d['instruction'], 'template': d['template'],
                   'attempt': a, 'version': VERSION, **{k: d[k] for k in SCRIPT_KEYS if k in d}}
            if prompt_key(row) in avoid:
                fr['overlap_redrawn'] += 1
                continue
            if split == 'test' and prompt_key(row) in seen:
                fr['repeat_redrawn'] += 1
                continue
            break
        else:                             # S4: MAX_ATTEMPTS per row stops that family only, recorded with its count
            report['stopped'][key] = {'why': f'no draw in {MAX_ATTEMPTS} attempts (guard or overlap)', 'index': i,
                                      'rows': fr['rows']}
            continue
        fr['rows'] += 1
        fr['spares'] += int(spare)
        seen.add(prompt_key(row))
        rows.append(row)
    report['rows'] = len(rows)
    report['start_invalid_reasons'] = dict(sorted(reasons.items()))
    probs = static_problems(rows, split, {k: v['rows'] for k, v in report['stopped'].items()}, report['dropped'],
                            len(spares) if split == 'train' else None)
    if probs:
        raise BuildError(f'{split}: ' + '; '.join(probs[:5]))
    return rows, report


def jsonl(rows):
    return ''.join(canon(r) + '\n' for r in rows)


# ------------------------------------------------------------------------------------------------ episodes
def opening_of(row):
    if not row['history']:
        return [{'user': row['instruction']}]
    return ([{'user': PL.RECOVERY_OPENING}] +
            [{'context': PL.render_calls([{'name': 'python', 'args': {'code': h['cell']}}])} for h in row['history']] +
            [{'user': row['instruction']}])


def oracle_task(row):
    """The task oracle_r2.small_plan_r3a solves."""
    if row['solver'] == SCRIPT:
        t = {'id': row['id'], 'family': SCRIPT, 'cells': list(row['cells']), 'note': row.get('note'),
             'instruction': row['instruction']}
    else:
        t = {'id': row['id'], 'family': row['solver'], 'call': row['edit']['call'],
             'args': {a: v for a, v in row['edit']['args']}, 'instruction': row['instruction']}
        if row.get('plain'):
            t['plain'] = True
    if row['history']:
        t['history'] = [{'cell': h['cell']} for h in row['history']]
    return t


def record_task(family, recovery, env=None):
    t = {'family': family, 'recovery': recovery}
    if env is not None:
        t['env'] = dict(env)
    return t


def finish_spec(spec):
    E, R, _M = runner()
    extra = sorted(set(spec) - set(E.SPEC_KEYS))
    if extra:
        raise BuildError(f'spec keys {extra} are not the runner\'s SPEC_KEYS')
    if spec.get('kind') == 'full' and not u64(spec.get('start_seed')):
        raise BuildError(f'{spec.get("task_id")}: a full spec carries start_seed, an int in 0 .. 2^64 - 1')
    if spec.get('kind') != 'full' and 'start_seed' in spec:
        raise BuildError(f'{spec.get("task_id")}: only a full spec carries start_seed')
    probs = E.spec_problems(spec)            # the whole spec, start_seed included (main 716156e)
    if probs:
        raise BuildError('; '.join(probs))
    why = R.spec_meta_problem(spec['meta'])
    if why:
        raise BuildError(why)
    if spec['kind'] == 'small' and (spec.get('refs') or '"image"' in canon(spec['opening'])):
        raise BuildError(f'{spec["task_id"]}: a small task hands out no image (P26a section 3)')
    texts = [s.get('user') for s in spec['opening'] if 'user' in s] + [s.get('context') for s in spec['opening']
                                                                      if 'context' in s]
    body = {k: v for k, v in spec.items() if k != 'system'}
    if any(r1_hits(t if isinstance(t, str) else canon(t)) for t in texts) or r1_hits(canon(body)):
        raise BuildError(f'{spec["task_id"]}: R-1 words in the spec')
    return spec


def episode(row, source, groom_builder=None):
    """{spec, task, oracle, runner, start} of one small row. The person's start is fetched again (its sha must be the
    one the row was drawn on). The start is P24c's trusted op: r3a_start_face loads start['face']
    {library, id, sha256} and the runner reads the start rows from the block by the trusted path, so the spec's setup
    is the family's own turn -1 rows only; the checked start rides beside the spec (for family_check and
    small_start_authority), never in it. The
    opening: the instruction (a recovery's planted cells run live as 'context' steps); no image (P26a section 3); no
    template (the run config names it); the R3a system text."""
    runner_meta = check_groom(groom_builder)
    if row.get('split') not in SPLITS:
        raise BuildError(f'{row.get("id")}: split is one of {sorted(SPLITS)}')
    got = get_start(source, row['person_id'], SPLITS[row['split']]['block'])
    if not isinstance(got, tuple) or sha_of(got[0]) != row['start_sha256']:
        raise BuildError(f'{row["id"]}: the person\'s start is refused or changed since the draw')
    start = got[0]
    spec = {'task_id': row['id'], 'kind': 'small', 'family': row['family'], 'form': 'code',
            'setup': [{'name': r['call'], 'args': {a: v for a, v in r['args']}} for r in row['start_rows']],
            'opening': opening_of(row), 'budget': SMALL_BUDGET, 'system': system_r3a(),
            'meta': meta_of(start['meta'], row['person_id'])}
    return {'spec': finish_spec(spec), 'task': record_task(row['family'], row['recovery']),
            'oracle': oracle_task(row), 'runner': runner_meta, 'start': copy.deepcopy(start)}


FULL_TASK_R3A = ('Build the person in the reference photos as a photoreal head, then submit. The reference photos '
                 'are the images after this text, and the same images are in cg.refs: {refs}. All of them are lit '
                 'the same way ({light} light). Budget: {budget} renders.')


def full_text(n_refs, light, budget=O.BUDGET):
    """The full task's text: it names the target's light class as "(<light> light)", the form
    oracle_r2.light_query parses (it returns <light> unchanged: the find('hdri') query of the oracle's plan). The refs'
    camera, env and ev are matched by render(views=['match:ref1']) (S57)."""
    refs = ', '.join('ref1 (front)' if k == 1 else f'ref{k}' for k in range(1, n_refs + 1))
    return FULL_TASK_R3A.format(refs=refs, light=light, budget=budget)


def row_hdri_ids(row):
    """The HDRI ids a target-table row's env rows name (env.set_hdri's hdri_id), for the never-an-HDRI-id check."""
    env = row.get('env') if isinstance(row, dict) else None
    return [c['args']['hdri_id'] for c in env or () if isinstance(c, dict) and c.get('name') == 'env.set_hdri'
            and isinstance(c.get('args'), dict) and isinstance(c['args'].get('hdri_id'), str)]


SLIP_SHARE = 0.5                      # R3b reactive builds: the share whose first skin guess is off
SLIP_KINDS = (('tone1', 0.6), ('tone2', 0.15), ('lighter', 0.25))
MH_LIB_DEFAULT = '/data/chargen_data/metahuman/lib_2026-11-10/mh_lib'       # scene_server/backend.py's MH_LIB


def skin_table():
    """find('skin')'s table (scene_server/prim/skin_find.py on the skin library: $CHARGEN_MH_LIB or the laptop's)."""
    if 'skin' not in _RUN:
        path = os.path.join(ROOT, 'scene_server', 'prim', 'skin_find.py')
        spec = importlib.util.spec_from_file_location('r3b_prim_skin_find', path)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        root = os.path.join(os.environ.get('CHARGEN_MH_LIB') or MH_LIB_DEFAULT, 'skins2k')
        _RUN['skin'] = (m, m.load_table(root))
    return _RUN['skin']


def skin_query(index):
    """The look-up words of a skin texture: its three levels, as a photo shows them ("low wrinkles no stubble
    medium marks"). The build's find(kind='skin') lists the textures with these levels first."""
    m, table = skin_table()
    r = table[int(index)]
    lv = lambda f: 'no' if r[f] == 'None' else r[f].lower()                 # noqa: E731
    q = f"{lv('wrinkles')} wrinkles {lv('stubble')} stubble {lv('marks')} marks"       # find takes no commas
    want = O.skin_query_levels(q)
    listed = O.skin_levels('\n'.join(f'{n}: {t}' for n, t in m.find(table, q)))
    if not listed or listed[0][1] != want:
        raise BuildError(f'skin {index}: find lists no texture with the levels of {q!r} first')
    return q


# R3b check-and-fix (22 Nov; the user: the model renders the head, looks at it next to the photos, sees what does not
# match and fixes it; triggered by pictures AND by a measure where one exists). FAULT_SHARE of the full builds carry
# one planted fault, FAULT_TWO of those a second one in another stage. Each kind is large enough to see at the size
# the model gets its pictures; the tone kinds are the measured ones (draw_slip: the cheek colour reading shows them).
FAULT_SHARE = 0.40
OFFSET_FAULT = 0.2                     # Round A: a wrong sideways offset, as a share of the frame width
YAW_FRONT_SAY = 12.0                   # Round A: a main photo turned further is not "taken from the front"
FAULT_TWO = 0.30
FAULT_HAIR_LEN = {'short': ('buzz_straight', 'fade_straight', 'fade_4c', 'twa_4c', 'short_straight', 'short_wavy',
                            'short_wavy_b', 'short_curly', 'curly_3c_short', 'short_4a'),
                  'mid': ('mid_straight', 'mid_wavy', 'mid_curly', 'curly_3c_medium', 'afro_4b', 'twists', 'puff_4a'),
                  'long': ('bob_straight', 'bob_straight_b', 'lob_wavy', 'long_straight', 'long_straight_b',
                           'long_wavy', 'long_wavy_b', 'long_wavy_c', 'curly_3b_long')}
FAULT_HAIR_PICK = {'short': ('buzz_straight', 'fade_straight', 'short_straight', 'short_curly'),
                   'long': ('long_straight_b', 'long_wavy_c', 'curly_3b_long', 'lob_wavy')}
FAULT_FACE_MM = {'nose_width': 7.0, 'jaw_width': 9.0, 'nose_length': 8.0}
FAULT_SAY = {
    'framing_small': ('The head is smaller in the frame than in the photo.', 'The framing is too wide.',
                      'The face fills less of the picture than in the photo.'),
    'framing_large': ('The head is larger in the frame than in the photo.', 'The framing is too tight.',
                      'The face fills more of the picture than in the photo.'),
    'offset_left': ('The head sits further left in the frame than in the photo.',
                    'The face is too far to the left of the picture.'),
    'offset_right': ('The head sits further right in the frame than in the photo.',
                     'The face is too far to the right of the picture.'),
    'yaw': ('The view is turned to the side, the photo is taken from the front.', 'The camera is too far to the side.',
            'The head is seen from the side here, not from the front as in the photo.'),
    'yaw_turned': ('The view is not turned as in the photo.', 'The camera\'s turn does not match the photo.',
                   'The head is seen from another side than in the photo.'),
    'light_side': ('The place is turned the wrong way: the background and the light do not match the photo.',
                   'The light comes from the wrong side.', 'The background does not match the photo.'),
    'light_bright': ('The picture is much brighter than the photo.', 'The light is too strong.'),
    'light_dark': ('The picture is much darker than the photo.', 'The light is too weak.'),
    'hair_longer': ('The hair is longer than in the photos.', 'The photos show shorter hair.',
                    'The hair style does not match: it is too long.'),
    'hair_shorter': ('The hair is shorter than in the photos.', 'The photos show longer hair.',
                     'The hair style does not match: it is too short.'),
    'hair_darker': ('The hair is darker than in the photos.', 'The hair came out too dark.',
                    'The photos show lighter hair.'),
    'hair_lighter': ('The hair is lighter than in the photos.', 'The hair came out too light.',
                     'The photos show darker hair.'),
    'hair_greyer': ('The hair is greyer than in the photos.', 'The photos show no grey hair.'),
    'hair_less_grey': ('The hair is less grey than in the photos.', 'The photos show grey hair.'),
    'hair_missing': ('The head has no hair, the photos show hair.', 'The hair is missing.'),
    'hair_present': ('The head has hair, the photos show a bald head.', 'The photos show no hair.'),
    'iris_darker': ('The eyes are darker than in the photos.', 'The photos show lighter eyes.'),
    'iris_lighter': ('The eyes are lighter than in the photos.', 'The photos show darker eyes.'),
    'texture_older': ('The skin looks older than in the photos.', 'The skin has more wrinkles than the photos show.'),
    'nose_width+': ('The nose is wider than in the photos.', 'The nose came out too wide.'),
    'nose_width-': ('The nose is narrower than in the photos.', 'The nose came out too narrow.'),
    'jaw_width+': ('The jaw is wider than in the photos.', 'The jaw came out too wide.'),
    'jaw_width-': ('The jaw is narrower than in the photos.', 'The jaw came out too narrow.'),
    'nose_length+': ('The nose is longer than in the photos.', 'The nose came out too long.'),
    'nose_length-': ('The nose is shorter than in the photos.', 'The nose came out too short.'),
    'expr_name': ('The expression is not the one in the photos.', 'The face shows another expression than the photos.',
                  'The photos show a different expression.'),
    'expr_stronger': ('The expression is stronger than in the photos.', 'The expression came out too strong.'),
    'expr_weaker': ('The expression is weaker than in the photos.', 'The photos show a stronger expression.'),
}


# Expressions. A planted expression fault is the stage's one call written wrong: another expression (one of
# another kind, so the picture differs in more than degree), or the right one clearly too weak or too strong. Every wrong
# value stays inside what the photo draw itself makes (runner/r3a_expr.py: the twelve names, 0.3 to 0.9).
EXPR_KINDS = (('smile', 'smile_teeth', 'laugh', 'smirk'), ('angry', 'sad', 'disgust', 'frown'), ('surprise', 'fear'),
              ('squint', 'pucker'))
EXPR_CAP = {}                                    # r3a_expr.EXPR_CAPS (a test holds the two together); none since 24 Nov
EXPR_FAULT_STEP = 0.3                            # a strength fault: this far from the photo's, inside 0.3 .. the cap
EXPR_WRONG_MIN = 0.6                             # a wrong expression is written at least this strong (it must show)
# A fault is planted only where the wrong picture and the fixed one differ clearly in the picture the stage looks at
# (the coordinator, the exporter's rule for every other fault). EXPR_SEEN is measured: four people of today's
# pass lists in the grey studio at P1, every name at 0.3 / 0.6 / 0.9 (measured again 24 Nov, the cap lifted), under a
# close camera (face_frac 0.60: a close-up photo's, and the build's own close framing) and a three-quarter one (0.36,
# yaw 33). Score: the exporter's (fault_vis: 32 x 32 cells, mean of the 4 most different, visible from 15); kept here
# from EXPR_SEEN_MARGIN times that, at the least favourable person and strength. 'strength': the names whose
# EXPR_FAULT_STEP shows; 'wrong': per expression of the photo, the wrong names that show.
EXPR_SEEN_MARGIN = 1.5
EXPR_SEEN = {
    'close': {'strength': ('smile_teeth', 'laugh', 'surprise', 'fear'),
        'wrong': {
            'smile': ('smile_teeth', 'laugh', 'surprise', 'fear', 'disgust', 'pucker'),
            'smile_teeth': ('laugh', 'surprise', 'fear', 'angry', 'disgust'),
            'laugh': ('smile', 'smile_teeth', 'surprise', 'fear', 'angry', 'sad', 'disgust', 'frown', 'squint', 'pucker', 'smirk'),
            'surprise': ('smile', 'smile_teeth', 'laugh', 'fear', 'angry', 'sad', 'disgust', 'frown', 'squint', 'pucker', 'smirk'),
            'fear': ('smile', 'smile_teeth', 'laugh', 'surprise', 'angry', 'sad', 'disgust', 'frown', 'squint', 'smirk'),
            'angry': ('smile_teeth', 'laugh', 'surprise', 'fear', 'sad', 'disgust'),
            'sad': ('smile_teeth', 'laugh', 'surprise', 'fear', 'angry', 'disgust', 'frown'),
            'disgust': ('smile', 'smile_teeth', 'laugh', 'surprise', 'fear', 'sad', 'smirk'),
            'frown': ('smile', 'smile_teeth', 'laugh', 'surprise', 'fear', 'disgust'),
            'squint': ('smile', 'smile_teeth', 'laugh', 'surprise', 'fear', 'angry', 'disgust'),
            'pucker': ('smile', 'smile_teeth', 'laugh', 'surprise', 'fear', 'angry', 'sad', 'disgust', 'smirk'),
            'smirk': ('smile_teeth', 'laugh', 'surprise', 'fear', 'angry', 'disgust'),
        }},
    'threequarter': {'strength': (),
        'wrong': {
            'smile': ('laugh', 'surprise', 'fear'),
            'smile_teeth': ('surprise', 'fear'),
            'laugh': ('surprise',),
            'surprise': ('smile', 'smile_teeth', 'laugh', 'angry', 'disgust'),
            'fear': ('smile_teeth', 'laugh', 'disgust'),
            'angry': ('laugh', 'surprise', 'fear'),
            'sad': ('smile_teeth', 'laugh', 'surprise', 'fear'),
            'disgust': ('laugh', 'surprise'),
            'frown': ('smile_teeth', 'laugh', 'surprise'),
            'squint': ('smile_teeth', 'laugh', 'surprise'),
            'pucker': ('smile_teeth', 'laugh', 'surprise', 'disgust'),
            'smirk': ('laugh', 'surprise', 'fear'),
        }},
}


def expr_fault_options(rng, truth):
    """The planted expression faults a build with an expression allows (fault_options' rows): those that show in the
    picture its stage looks at (EXPR_SEEN; expr_view)."""
    rows = truth.get('expr') or []
    if not rows or (truth.get('expr_view') or [None, 'face'])[1] == 'far':    # Round A: a small or turned main
        return []                                                              # photo: no fault measured to show
    named = next((kw for n, kw in rows if n == EXPR_SET), None)
    if named is None:                                         # a dial pose (Round A): no fault measured to show
        return []
    name, k = named['name'], float(named['intensity'])
    seen = EXPR_SEEN['threequarter' if (truth.get('expr_view') or [None, 'face'])[1] == 'threequarter' else 'close']
    out = []
    others = [n for kind in EXPR_KINDS if name not in kind for n in kind if n in seen['wrong'][name]]
    if others:
        wrong = rng.choice(others)
        out.append(('expr', 'expr_name', {'call': 'expr.set', 'set': {
            'name': wrong, 'intensity': round(min(EXPR_CAP.get(wrong, 0.9), max(k, EXPR_WRONG_MIN)), 1)}}, 'expr_name'))
    up, down = round(k + EXPR_FAULT_STEP, 1), round(k - EXPR_FAULT_STEP, 1)
    if name not in seen['strength']:
        pass
    elif up <= EXPR_CAP.get(name, 0.9) + 1e-9:
        out.append(('expr', 'expr_strength', {'call': 'expr.set', 'set': {'intensity': up}}, 'expr_stronger'))
    elif down >= 0.3 - 1e-9:
        out.append(('expr', 'expr_strength', {'call': 'expr.set', 'set': {'intensity': down}}, 'expr_weaker'))
    return out


def fault_options(rng, truth, looks, ra=False):
    """Every planted fault this build allows: [(stage, kind, fault without its sentence, sentence key)]. ra (Round
    A): the face may sit off the middle of the photo, so a wrong sideways offset is one more fault of the shot stage
    (OFFSET_FAULT of the frame width, towards the other side; no draw of its own, so the other draws stay)."""
    out = []
    row = lambda rows, call: next((dict(kw) for n, kw in rows if n == call), None)    # noqa: E731
    ff = row(truth['camera'], 'camera.set_framing')['face_frac']
    lo, hi = O.api_range('camera.set_framing', 'face_frac')
    for k, key in ((0.55, 'framing_small'), (1.6, 'framing_large')):
        v = round(min(hi, max(lo, ff * k)), 2)
        if not 0.7 < v / ff < 1.4:
            out.append(('shot', 'framing', {'call': 'camera.set_framing', 'set': {'face_frac': v}}, key))
    if ra:
        ox = float(row(truth['camera'], 'camera.set_framing').get('offset_x', 0.0))
        v = round(ox - OFFSET_FAULT if ox >= 0 else ox + OFFSET_FAULT, 2)
        out.append(('shot', 'offset', {'call': 'camera.set_framing', 'set': {'offset_x': v}},
                    'offset_left' if v < ox else 'offset_right'))
    yaw = row(truth['camera'], 'camera.set_view')['yaw_deg']
    side = rng.choice((-1, 1))
    side = side if abs(yaw + side * 28.0) <= 38.0 else -side
    out.append(('shot', 'yaw', {'call': 'camera.set_view', 'set': {'yaw_deg': round(yaw + side * 28.0, 1)}},
                'yaw_turned' if ra and abs(yaw) > YAW_FRONT_SAY else 'yaw'))     # Round A: the photo itself may be turned
    place = row(truth['env'], 'env.set_hdri')
    if place:
        out.append(('shot', 'light_side', {'call': 'env.set_hdri', 'set': {
            'rotation_deg': round((place['rotation_deg'] + 180.0) % 360.0, 1)}}, 'light_side'))
        # 22 Nov, after the second rehearsal's 90 builds: no light_strength fault any more. The exposure is metered,
        # so a place's strength alone changes nothing in the picture (5 of 7 such faults were invisible, 3 at the
        # noise of two equal renders), and the fix sentence then described nothing one can see.
    style, col = row(looks, 'hair.grow_style'), row(looks, 'hair.set_colour')
    if style:
        cls = next((c for c, names in FAULT_HAIR_LEN.items() if style['style'] in names), None)
        to = {'short': 'long', 'long': 'short', 'mid': rng.choice(('short', 'long'))}.get(cls)
        if to:
            out.append(('looks', 'hair_style', {'call': 'hair.grow_style', 'set': {
                'style': rng.choice(FAULT_HAIR_PICK[to])}}, 'hair_longer' if to == 'long' else 'hair_shorter'))
        out.append(('looks', 'hair_missing', {'call': 'hair.grow_style', 'swap': ['hair.remove', {}]}, 'hair_missing'))
        if col and col.get('grey_share', 0.0) <= 0.3:         # mostly pigmented strands (the export drops a build
            dark = col['melanin'] >= 0.65                     # whose fault does not show in the pictures)
            out.append(('looks', 'hair_colour', {'call': 'hair.set_colour', 'set': {
                'melanin': 0.32 if dark else 0.98}}, 'hair_lighter' if dark else 'hair_darker'))
        if col and not 0.0 < col.get('grey_share', 0.0) < 0.5:
            grey = col.get('grey_share', 0.0) >= 0.5
            out.append(('looks', 'hair_grey', {'call': 'hair.set_colour', 'set': {
                'grey_share': 0.0 if grey else 0.85}}, 'hair_less_grey' if grey else 'hair_greyer'))
    elif row(looks, 'hair.remove') is not None:
        out.append(('looks', 'hair_present', {'call': 'hair.remove', 'swap': [
            'hair.grow_style', {'style': rng.choice(FAULT_HAIR_PICK['short'] + FAULT_HAIR_PICK['long'])}]},
            'hair_present'))
    # 22 Nov: no iris fault any more either: at the looks picture's size the iris is a few pixels, and even the
    # largest jump (0.15 against 4.0) stayed under the visibility rule in 3 of 3 builds.
    m, table = skin_table()
    true = table[int(row(truth['skin'], 'skin.set_texture')['index'])]
    older = [r['index'] for r in table if r['wrinkles'] == 'High' and r['stubble'] == true['stubble']]
    if true['wrinkles'] == 'Low' and older:                   # only towards older: a wrong picture never looks younger
        out.append(('skin', 'texture', {'call': 'skin.set_texture', 'set': {'index': int(rng.choice(older))}},
                    'texture_older'))
    for kind in ('tone1', 'tone2'):
        out.append(('skin', kind, None, None))
    out += expr_fault_options(rng, truth)
    # 22 Nov, after the review set's rebuild: no planted face-feature fault in this run. 5 of 8 changed the picture
    # too little to see (7 to 9 mm on nose width, jaw width, nose length) and those builds were dropped at export.
    for f, mm in ():
        d = row(truth['face'], 'face.adjust_' + f)
        if d is None:
            continue
        lo, hi = O.api_range('face.adjust_' + f, 'delta_mm')
        sign = rng.choice((-1, 1))
        sign = sign if lo < d['delta_mm'] + sign * mm < hi else -sign
        if lo < d['delta_mm'] + sign * mm < hi:
            out.append(('face', 'feature', {'call': 'face.adjust_' + f, 'add_mm': sign * mm},
                        f + ('+' if sign > 0 else '-')))
    return out


# ------------------------------------------------------------------------------------------------ Round A
# Round A (the user: references as a real photo could be). A full build of a Round A person (the draw
# from ROUND_A_FROM_K: runner/r3a_target.round_a) is listed with the capture facts a real photo may lack and with
# measures that refuse for a real reason; shares as the coordinator accepted them on 24 Nov.
ROUND_A_UNKNOWN = (('framing', 0.30), ('lens', 0.20), ('light', 0.20),    # each on its own: any combination
                   ('pitch', 0.30))    # Round B: the camera pitch, read with the pose measure (pose.py: PITCH)
ROUND_A_PLACE_KIND = 0.25              # the place not noted: any place of the kind the photo shows will do
# fv2 (the coordinator, after the fv1 model's Obama build): a share of the builds is noted as a real upload
# is on the Try page: every capture fact above not noted, the place not noted (where the person has one), the
# aperture as usual. Drawn on its own seed, so the other draws of a build stay as they were.
ROUND_A_UPLOAD = 0.5
ROUND_A_PLACE_WORDS = 0.55             # of the rest, where a word of the name finds it (about half the places):
#                                        its kind and that word. Together about 20 % of the builds with a place
SHAPE_REF_MAX = (25.0, 15.0)           # |yaw| (the shape measure's limit) and |pitch| of a photo it can read
TONE_FAULT_SAY = {'darker': ('The skin is darker than in the photos.', 'The skin came out too dark.',
                             'The photos show lighter skin.'),
                  'lighter': ('The skin is lighter than in the photos.', 'The skin came out too light.',
                              'The photos show darker skin.')}


def round_a_person(pid):
    return bool(target_module().round_a(pid))


def place_cues(true_id, light):
    """The words of a place's name that, with its kind, find that place alone (what the server's look-up lists for
    "<kind> <word>"), in the name's order. Words of 3 letters or more without a digit; never the whole name (a place
    whose name is one word has no cue: the word would name it)."""
    mfst, PE = hdri_manifest()
    out = []
    for w in PE.find_norm(true_id).split():
        if len(w) >= 3 and w.isalpha() and w not in out and w not in light.split() and true_id not in w and \
                [r[0] for r in PE.find_hdri(mfst, f'{light} {w}')] == [true_id]:
            out.append(w)
    return out


def _cam_args(cam):
    return {a: v for n, args in ((c['name'], c['args']) for c in cam) for a, v in args.items()}


def hair_query(style):
    """fit.3: the words a build looks its hair style up with before it names one (what the photo shows: the style's
    group and length, e.g. "straight short"); refused unless the server's listing for them holds the style."""
    hm = hair_module()
    with open(hm.STYLES_JSON) as f:
        row = json.load(f)['styles'].get(style) or {}
    q = f'{row.get("group")} {row.get("length")}'
    if style not in [n for n, _t in hair_find(q)]:
        raise BuildError(f'hair style {style!r}: the look-up {q!r} does not list it')
    return q


HAIR_LEN_POS = {'very short': 0.0, 'short': 1.0, 'medium': 2.0, 'long': 3.0, 'tied back': 3.25}   # fit.4's nearness
HAIR_GROUP_POS = {'straight': 0, 'wavy': 1, 'curly': 2, 'coily': 3}


def hair_read_plan(style):
    """fit.4 (the coordinator's ruling), fit.5 (the same day: tight hair's length): the style a build grows
    for each word measure.hair may read on its main photo. {'truth': the true style's read word (prim/hair READ_WORDS:
    'tight-crop' / 'tight-longer' / 'loose'; 'none' for no hair), and for each read word a style}: for the true word
    the true style; for another word (the read was wrong) the style of that word nearest the true one in length (then
    the nearer texture group, then the catalogue's order). Each is a style the server lists for the word
    (find(kind="hair_style", query=<word>)); refused otherwise."""
    hm = hair_module()
    if style is None:
        return {'truth': 'none'}
    with open(hm.STYLES_JSON) as f:
        rows = json.load(f)['styles']
    row = rows.get(style) or {}
    mine = hm.read_class(style, row)
    if mine is None or row.get('length') not in HAIR_LEN_POS:
        raise BuildError(f'hair style {style!r}: no texture class or length')
    out = {'truth': mine}
    for word in hm.READ_WORDS:
        listed = [n for n, _t in hair_find(word)]
        if word == mine:
            pick = style
        else:
            def near(n):
                r = rows.get(n) or {}
                return (abs(HAIR_LEN_POS.get(r.get('length'), 9.0) - HAIR_LEN_POS[row['length']]),
                        abs(HAIR_GROUP_POS.get(r.get('group'), 9) - HAIR_GROUP_POS[row['group']]), listed.index(n))
            pick = min(listed, key=near) if listed else None
        if pick not in listed:
            raise BuildError(f'hair style {style!r}: the look-up {word!r} does not list {pick!r}')
        out[word] = pick
    return out


def face_fit_plan(names, xrows):
    """fit.1's {rest, exclude} for measure.face_fit (what each photo shows): a photo at rest is held at rest, and a
    photo that shows an expression (any expression row: a smile, an open jaw, ...) has its mouth left out."""
    posed = [bool(xrows[i]) if i < len(xrows) else False for i in range(len(names))]
    return {'rest': [n for n, p in zip(names, posed) if not p],
            'exclude': [f'{n}:mouth' for n, p in zip(names, posed) if p]}


def shape_ref(cameras, names, xrows):
    """The first photo after the main one that the shape measure can read with every row: within SHAPE_REF_MAX and
    with no expression; None without one."""
    for i in range(1, len(names)):
        kw = _cam_args(cameras[i])
        if abs(float(kw.get('yaw_deg', 0.0))) <= SHAPE_REF_MAX[0] and \
                abs(float(kw.get('pitch_deg', 0.0))) <= SHAPE_REF_MAX[1] and not (xrows[i] if i < len(xrows) else None):
            return names[i]
    return None


def round_a_expr(cameras, names, xrows):
    """(the expression rows a Round A build sets, its expr_view) from each photo's rows ([] at rest): the main
    photo's expression where it shows one (looked at under the main photo's own camera), else the first later
    photo's (looked at as before: expr_view over the photos that show that one)."""
    i = next(k for k, x in enumerate(xrows) if x)
    if i == 0:
        kw = _cam_args(cameras[0])
        yaw, pitch, frac = abs(float(kw.get('yaw_deg', 0.0))), abs(float(kw.get('pitch_deg', 0.0))), \
            float(kw.get('face_frac', 0.0))
        kind = 'close' if frac >= EXPR_CLOSE_FRAC and yaw < EXPR_TQ_YAW[0] else \
            'threequarter' if EXPR_TQ_YAW[0] <= yaw <= EXPR_TQ_YAW[1] and pitch <= EXPR_TQ_PITCH else 'far'
        return copy.deepcopy(xrows[0]), [names[0], kind]
    show = [k for k, x in enumerate(xrows) if k and x == xrows[i]]
    view = expr_view([cameras[0]] + [cameras[k] for k in show], [names[0]] + [names[k] for k in show])
    return copy.deepcopy(xrows[i]), view


def round_a_draw(task_id, truth, light):
    """{unknown, place, cue, place_kind, place_seed} of a Round A build, drawn from its task id."""
    rng = seed_rng('round_a', task_id)
    unknown = [k for k, share in ROUND_A_UNKNOWN if rng.random() < share]
    hid = next((kw['hdri_id'] for n, kw in truth['env'] if n == 'env.set_hdri'), None)
    u, v, seed = rng.random(), rng.random(), rng.randrange(2 ** 31)
    out = {'unknown': unknown, 'place': 'given', 'cue': None}
    plan = os.environ.get('R3A_ROUND_A_PLAN')                 # a laptop test: "unknown+unknown/place,..." by build
    want = None                                               # number ('-': none / as drawn), as R3B_FAULT_PLAN
    if plan:
        un, _, want = plan.split(',')[int(task_id.rsplit('_', 1)[1]) % len(plan.split(','))].partition('/')
        out['unknown'] = [k for k, _share in ROUND_A_UNKNOWN if k in un.split('+')]
        want = want if want in ('given', 'words', 'kind') else None
    elif seed_rng('round_a_upload', task_id).random() < ROUND_A_UPLOAD:    # fv2: noted as a real upload
        out.update(unknown=[k for k, _share in ROUND_A_UNKNOWN], upload=True)
        want = 'kind'
    if hid is None:
        return out
    cues = place_cues(hid, light)
    if want:
        u, v = {'kind': 0.0, 'words': 1.0, 'given': 1.0}[want], {'kind': 0.0, 'words': 0.0, 'given': 1.0}[want]
    if u < ROUND_A_PLACE_KIND:
        mfst, _PE = hdri_manifest()
        out.update(place='kind', place_kind=mfst.rows[hid]['class'], place_seed=seed)
    elif cues and v < ROUND_A_PLACE_WORDS:
        out.update(place='words', cue=cues[seed % len(cues)])
    return out


def tone_fault(slip, truth, rng):
    """A build without light notes cannot repair a wrong tone class from the cheeks' colour gap (that compare refuses
    its photo): the wrong class is planted as a fault of the skin stage, seen in the picture and set back. None for a
    slip of another kind."""
    if not slip or slip.get('arg') != 'tone':
        return None
    ts = O.tones()
    true = next(kw['tone'] for n, kw in truth['skin'] if n == 'skin.set_tone')
    # the enum runs from light to dark (api.json's order)
    key = 'darker' if ts.index(slip['wrong']) > ts.index(true) else 'lighter'
    return {'stage': 'skin', 'kind': 'tone', 'call': 'skin.set_tone', 'set': {'tone': slip['wrong']},
            'say': rng.choice(TONE_FAULT_SAY[key])}


def draw_faults(task_id, truth, looks, ra=False):
    """(faults, slip) of a full build: with FAULT_SHARE one planted fault, with FAULT_TWO of those a second one in
    another stage; kinds drawn evenly among the build's options. A tone kind is the slip (the measured repair)."""
    rng = seed_rng('fault', task_id)
    plan = os.environ.get('R3B_FAULT_PLAN')                   # a laptop test: "kind+kind,kind,..." by build number
    if plan:
        plan = plan.split(',')[int(task_id.rsplit('_', 1)[1]) % len(plan.split(','))].split('+')
    elif rng.random() >= FAULT_SHARE:
        return [], None
    n = len(plan) if plan else 2 if rng.random() < FAULT_TWO else 1
    opts = fault_options(rng, truth, looks, ra)
    faults, slip = [], None
    for i in range(n):
        left = [o for o in opts if o[0] not in {f['stage'] for f in faults} and not (slip and o[0] == 'skin')
                and (not plan or o[1] == plan[i])]
        if not left:
            continue
        stage, kind, f, key = rng.choice(left)
        if f is None:
            slip = draw_slip(task_id, truth, kind)
            opts = [o for o in opts if o[0] != 'skin']
            continue
        faults.append(dict(f, stage=stage, kind=kind, say=rng.choice(FAULT_SAY[key])))
    return faults, slip


def draw_slip(task_id, truth, kind):
    """A reactive build's slip (oracle_r2.check_reactive's form) or None: the first skin guess is off by one tone
    class (kind 'tone1') or two ('tone2'). Only the skin: its fault shows in the cheek colour reading that follows,
    so the repair has a printed cause."""
    rng = seed_rng('slip', task_id)
    first = lambda call: next(kw for n, kw in truth['skin'] if n == call)    # noqa: E731
    kinds = [k for k, _ in SLIP_KINDS]
    tones, t = O.tones(), first('skin.set_tone')['tone']
    for kind in [kind] + kinds:
        if kind in ('tone1', 'tone2'):
            d = 1 if kind == 'tone1' else 2
            far = [x for x in tones if abs(tones.index(x) - tones.index(t)) == d]
            if far:
                return {'part': 'skin', 'call': 'skin.set_tone', 'arg': 'tone', 'wrong': rng.choice(far)}
        else:
            v = first('skin.set_tone_offset')['lighter_share']
            lo, hi = O.api_range('skin.set_tone_offset', 'lighter_share')
            far = [x for x in (round(lo + (hi - lo) * k / 30, 2) for k in range(31)) if abs(x - v) >= 0.12]
            if far:
                return {'part': 'skin', 'call': 'skin.set_tone_offset', 'arg': 'lighter_share',
                        'wrong': rng.choice(far)}
    return None


def full_episode(rel, start, table, task_id, groom_builder=None, *, ref_shots):
    """{spec, task, oracle: None, runner, start} of one full episode (P26a part 3): rel the released target
    (check_release), start the pooled-mean start (check_full_start), table P25's TargetTable of the block (the row is
    looked up by refs_sha256 and cross-checked with check_meta: table_row), ref_shots the person's record (ref name,
    shot name) pairs (source.ref_shots; table_row matches the table's shots to them). The start is P24c's trusted op
   : the face rides beside the spec for r3a_start_face, and the spec carries start_seed(task_id) and no
    start rows (setup []): start_calls draws them at run time from (start_seed, task_id). The opening: the text (E7's
    without its person clause, R-1) and the reference images; the refs reach the model only as those images and cg.refs
    (P24c's runner publishes the spec's refs). ref1 is the front reference. Each spec ref is {image_id, view, size,
    file} plus image_sha256 (the release's: the target table's sha256 of the file, which P24c's r3a_prebegin checks
    against the bytes) and shot, the ref's image_id (its G14 label: ruling (b) of 17 Nov, P24c f1; the runner reads
    the shot record from the run's pinned shot_records file by image_sha256, and refuses a record object here)."""
    runner_meta = check_groom(groom_builder)
    pid = rel.get('person_id') if isinstance(rel, dict) else None
    rel = check_release(copy.deepcopy(rel), pid)
    start = check_full_start(copy.deepcopy(start), pid)
    row = table_row(table, rel, pid, ref_shots)
    if start['face']['sha256'] == rel['meta'].get('face_state_sha256'):
        raise BuildError(f'{pid}: the start face is the target\'s face')
    out = [dict({x: copy.deepcopy(r[x]) for x in SPEC_REF_KEYS}, shot=r['image_id']) for r in rel['refs']]
    # R3b reactive builds: the task text carries the capture notes (notes_r3b); the oracle entry carries
    # the true rows, the skin look-up words and, in a share of the builds, a place given in words only
    pair = lambda c: [c['name'], copy.deepcopy(c['args'])]         # noqa: E731
    looks = [[c['name'], {k: v for k, v in copy.deepcopy(c['args']).items() if k != 'seed'}]
             for c in row['character'] if c['name'] in O.LOOKS_OPS]            # no hair seed: it only moves strands
    truth = {'camera': [pair(c) for c in row['refs'][0]['camera']],            # ref1's camera, as it was taken
             'env': [[n, {k: v for k, v in kw.items() if not (n == 'env.add_light' and k == 'name')}]
                     for n, kw in (pair(c) for c in row['env'])],              # a light's name is the server's own
             'skin': [pair(c) for c in row['character'] if c['name'] in O.TRUTH_OPS['skin']],
             'face': [pair(c) for c in row.get('face_fit') or []]}             # r3a_facefit.py's deltas
    xrows = getattr(ref_shots, 'expr', None) or []    # expressions: source.ref_shots' RefShots.expr
    ra = round_a_person(pid)
    names_, cams_ = [r['image_id'] for r in rel['refs']], [r['camera'] for r in row['refs']]
    if ra and any(xrows):                  # Round A: any photo may show an expression, the main one too
        if not XS.ON:
            raise BuildError(f'{pid}: the record\'s photos carry an expression and expressions are switched off')
        if len(xrows) != len(rel['refs']):
            raise BuildError(f'{pid}: one expression entry per photo')
        truth['expr'], truth['expr_view'] = round_a_expr(cams_, names_, list(xrows))
    elif any(xrows):                       # the other photos' expression (the main one is neutral)
        if not XS.ON:
            raise BuildError(f'{pid}: the record\'s photos carry an expression and expressions are switched off')
        shown = [x for x in xrows[1:] if x]
        if len(xrows) != len(rel['refs']) or xrows[0] or len(shown) != len(xrows) - 1 or \
                any(x != shown[0] for x in shown):
            raise BuildError(f'{pid}: the photos\' expression is one, on every photo after the main one')
        truth['expr'] = copy.deepcopy(shown[0])
        truth['expr_view'] = expr_view([r['camera'] for r in row['refs']], [r['image_id'] for r in rel['refs']])
    rng = seed_rng('notes', task_id)
    has_place = any(n == 'env.set_hdri' for n, _ in truth['env'])
    if ra:
        rd = round_a_draw(task_id, truth, rel['light'])
        place, unknown, cue = rd['place'], rd['unknown'], rd['cue']
        if 'light' in unknown:             # the colour compares refuse a photo whose task gives no light
            out = [dict(r, light_noted=False) for r in out]
    else:
        rd, unknown, cue = None, [], None
        place = 'words' if has_place and rng.random() < N.PLACE_WORDS_SHARE else 'given'
        if place == 'words' and not [x for x in hdri_find(rel['light']) if x[0] != hair_module().NOTHING]:
            place = 'given'
    note = N.notes(truth['camera'], truth['env'], rel['light'], rng, place, unknown, cue)
    probs = N.problems(note, truth['camera'], truth['env'], place, unknown, cue)
    if probs:
        raise BuildError(f'{pid}: capture notes: ' + '; '.join(probs[:4]))
    text = N.task_text(len(out), O.BUDGET, note, rng)
    meta = meta_of(rel['meta'], pid)
    if not all(hex64(meta.get(k)) for k in ('face_state_sha256', 'recipe_sha256')):
        raise BuildError(f'{pid}: the spec meta carries face_state_sha256 and recipe_sha256 (P25\'s check_meta)')
    seed = start_seed(task_id)
    spec = {'task_id': task_id, 'kind': 'full', 'family': FULL_FAMILY, 'form': 'code', 'refs': out, 'setup': [],
            'start_seed': seed,
            'opening': [{'user': [{'type': 'text', 'text': text}] + [{'type': 'image', 'ref': r['image_id']}
                                                                     for r in out]}],
            'max_turns': O.TURN_CAP_FULL, 'budget': O.BUDGET, 'system': system_r3a(), 'meta': meta}
    index = next(kw['index'] for n, kw in truth['skin'] if n == 'skin.set_texture')
    oracle = {'looks': looks, 'truth': truth, 'plan': 'reactive', 'skin_query': skin_query(index), 'place': place}
    style = next((kw.get('style') for n, kw in looks if n == 'hair.grow_style'), None)
    if style is not None:                  # fit.3: the hair styles are listed before the style is named
        oracle['hair_query'] = hair_query(style)
    if HAIR_READ and any(n in ('hair.grow_style', 'hair.remove') for n, _kw in looks):
        oracle['hair_read'] = hair_read_plan(style)     # fit.4: measure.hair reads the main photo's hair texture
    if place == 'words':
        oracle['place_query'] = f'{rel["light"]} {cue}' if cue else rel['light']
    faults, slip = draw_faults(task_id, truth, looks, ra)         # check-and-fix: planted faults and the tone slip
    if ra:
        oracle.update(round_a=True, unknown=list(unknown))
        if rd.get('upload'):
            oracle['upload'] = True        # fv2: noted as a real upload (every fact and the place not noted)
        if FACE_FIT:
            oracle['face'] = 'fit'
            if len(names_) > 1:
                oracle['face_refs'] = list(names_[1:])            # the later photos, fitted together
            oracle['face_fit'] = face_fit_plan(names_, list(xrows))
        elif ROUND_B_READOUT:
            oracle['face'] = 'readout'
            if len(names_) > 1:
                oracle['face_refs'] = list(names_[1:])            # the later photos, tried in order
        if truth.get('expr') and not list(xrows)[0]:
            oracle['expr_reset'] = True    # 25 Nov: the main photo is at rest: the hand-in is too (oracle_r2 rb.2)
        ref2 = shape_ref(cams_, names_, list(xrows))
        if ref2:
            oracle['shape_ref'] = ref2
        if place == 'kind':
            oracle.update(place_query=rel['light'], place_kind=rd['place_kind'], place_seed=rd['place_seed'])
        if slip and 'light' in unknown:    # no colour gap to repair it from: seen in the picture and set back
            tf = tone_fault(slip, truth, seed_rng('tone_fault', task_id))
            faults, slip = ([f for f in faults if f['stage'] != 'skin'] + [tf] if tf else faults), None
    if slip:
        oracle['slip'] = slip
    if faults:
        oracle['faults'] = faults
    try:
        O.check_reactive(oracle)
    except ValueError as e:
        raise BuildError(f'{pid}: {e}') from None
    return {'spec': finish_spec(spec), 'task': record_task(FULL_FAMILY, None),
            'oracle': oracle,                                      # the rows the solver writes and reacts from
            'runner': runner_meta,
            'start': {'face': dict(start['face']), 'seed': seed}}


def people_cover_problems():
    """P26b: each split's people() asks fit its ledger block, fail closed. Per kind, the listed people fit
    the ledger's list (small: SMALL_N plus, in train, the spare rows' people; full: n + spare_n; each at most use_n); a
    person is in at most one small and one full task, so the two kinds share a block (train: 180 small rows and 120
    full slots on 200 people). dev: its small and full people with their spares fit use_n together (10 + 2 + 4 + 1 <=
    20). people() itself refuses below n (SourceStop), and a split out of spare people stops the build."""
    out = []
    for split, blk in SPLITS.items():
        rows = SMALL_N[split] + (sum(r[4] for r in R3A_MIX) if split == 'train' else 0)
        if rows > blk['use_n']:
            out.append(f'{split}: {rows} small people over the ledger\'s use_n {blk["use_n"]}')
    for split, blk in FULL_SPLITS.items():
        if blk['n'] + blk['spare_n'] > blk['use_n']:
            out.append(f'full {split}: {blk["n"]} + {blk["spare_n"]} people over the ledger\'s use_n {blk["use_n"]}')
    sm, fu, cap = SMALL_N['dev'], FULL_SPLITS['dev']['n'] + FULL_SPLITS['dev']['spare_n'], target_module().n_spares
    if SPLITS['dev']['block'] != FULL_SPLITS['dev']['block'] or sm + cap(sm) + fu + cap(fu) > SPLITS['dev']['use_n']:
        out.append(f'dev: {sm} small and {fu} full people with their spares do not fit the block\'s use_n '
                   f'{SPLITS["dev"]["use_n"]}')
    return out


def generate_full(split, source, groom_builder=None):
    """(entries, report) of the split's full episodes: people('full', block, n + spare_n, the block's target table) in
    order, a refused person replaced by the next of its spares. The entries are the pinned list's full slots (P26b, 17
    Nov): n primary episodes, then spare_n spare ones (train 100 + 20), each full_episode's {spec, task, oracle, runner,
    start} plus {split, index (0 .. n + spare_n - 1, its order), spare (index >= n)}. source: people(kind, block, n,
    table); full_target(pid), P26a's released target with its refs' image sha256s and its light; ref_shots(pid), the
    (ref name, shot name) pairs of the record full_target read; full_start(pid), the pooled-mean start;
    target_table(block), P25's TargetTable of the block (P26a part 3); `refused`, the exception types that refuse a
    person. A person whose release, start or table row the checks refuse (BuildError) is refused and counted
    (people_invalid, with the reasons), and the next spare takes its place. report['start_seeds']: {task_id: start_seed}
    of the episodes."""
    check_groom(groom_builder)
    if split not in FULL_SPLITS:
        raise BuildError(f'full split is one of {sorted(FULL_SPLITS)}')
    probs = people_cover_problems()
    if probs:
        raise BuildError('; '.join(probs))
    blk = FULL_SPLITS[split]
    n_all = blk['n'] + blk['spare_n']
    table = source.target_table(blk['block'])
    lst, spares, pinfo = people_of(source, 'full', blk, n_all, table=table)
    out, queue, spare_q = [], list(lst), list(spares)
    report = {'split': split, 'version': VERSION, 'episodes': 0, 'primary': blk['n'], 'spare_episodes': blk['spare_n'],
              'people': {'n': n_all, 'listed': len(lst), 'spares': len(spares), **pinfo}, 'people_refused': 0,
              'people_invalid': 0, 'invalid_reasons': {}, 'start_seeds': {}}
    reasons = collections.Counter()
    while queue:
        pid = queue.pop(0)
        try:
            rel, start = source.full_target(pid), source.full_start(pid)
            ep = full_episode(rel, start, table, f'r3a_{split}_full_{len(out):03d}', groom_builder,
                              ref_shots=source.ref_shots(pid))
        except SourceStop:
            raise
        except (BuildError,) + tuple(getattr(source, 'refused', ())) as e:
            report['people_refused'] += 1
            if isinstance(e, BuildError):
                report['people_invalid'] += 1
                reasons[unpid(e, pid)[:160]] += 1
            if not spare_q:
                raise BuildError(f'{split}: out of spare people') from None
            queue.append(spare_q.pop(0))
            continue
        ep.update(split=split, index=len(out), spare=len(out) >= blk['n'])
        out.append(ep)
        report['start_seeds'][ep['spec']['task_id']] = ep['spec']['start_seed']
    pids = [e['spec']['meta']['person_id'] for e in out]
    if len(out) != n_all or len(set(pids)) != len(pids):
        raise BuildError(f'{split}: {len(out)} full episodes of {len(set(pids))} people, not {n_all} of {n_all}')
    report['episodes'] = len(out)
    report['invalid_reasons'] = dict(sorted(reasons.items()))
    return out, report


# ------------------------------------------------------------------------------------------------ static checks
def nested_key_hits(x):
    if isinstance(x, dict):
        return [k for k in x if k in NESTED_KEYS] + [h for v in x.values() for h in nested_key_hits(v)]
    if isinstance(x, (list, tuple)):
        return [h for v in x for h in nested_key_hits(v)]
    return []


def value_problems(call, pairs):
    out = []
    args = EXPR_ARGS[call] if XS.ON and call in EXPR_ARGS else FAM.ARGS.get(call)
    if args is None:
        return [f'{call}: not in api.json']
    for a, v in pairs:
        spec = args.get(a)
        if spec is None:
            out.append(f'{call}: no argument {a}')
            continue
        r = spec.get('range')
        if isinstance(v, bool):
            if r != [False, True]:
                out.append(f'{call}.{a}: a bool for a non-bool')
        elif isinstance(v, (int, float)):
            if not (isinstance(r, list) and len(r) == 2 and r[0] <= v <= r[1]):
                out.append(f'{call}.{a}: {v} outside {r}')
            if call.startswith('face.adjust_') and abs(v) > FAM.DELTA_BOUND[call[len('face.adjust_'):]]:
                out.append(f'{call}: |{v}| over the summed bound')
        elif isinstance(v, str):
            if isinstance(r, list) and v not in r:
                out.append(f'{call}.{a}: {v!r} not in its enum')
        else:
            out.append(f'{call}.{a}: a value of type {type(v).__name__}')
    return out


def script_problems(row, calls):
    """A script row (R3b): its calls are R3b's and in range, each edit is written in its cells, a row without an
    edit carries a note, no R-1 words, and the oracle takes it."""
    out = []
    for c in calls:
        why = r3a_op_problem(c['call'], dict(c['args']))
        if why or c['call'].startswith(('measure.', 'doc.')) or c['call'] in O.SESSION_OPS:
            out.append(f'{row["id"]}: {why or c["call"]}')
        out += [f'{row["id"]}: {p}' for p in value_problems(c['call'], c['args'])]
    code = '\n'.join(row.get('cells') or [])
    for e in edits_of(row):               # a row with reads writes its value as arithmetic on what it read
        if not row.get('reads') and cell_of(e['call'], e['args']) not in code:
            out.append(f'{row["id"]}: the edit {e["call"]} is not in the cells')
    out += [f'{row["id"]}: {p}' for p in kinds2_problems(row)]
    if row['family'] in EXPR_FAMILIES:
        out += [f'{row["id"]}: {p}' for p in expr_row_problems(row)]
    if 'doc.undo' in code or 'doc.restore' in code:
        out.append(f'{row["id"]}: an undo or a restore in a script row')
    if not edits_of(row) and not row.get('note'):
        out.append(f'{row["id"]}: no edit and no note')
    if row['family'] in ('cannot_do', 'mixed_part') and not row.get('note'):
        out.append(f'{row["id"]}: a request outside the tools has no answer')
    if row['family'] == 'cannot_do' and (row.get('cells') or edits_of(row)):
        out.append(f'{row["id"]}: a request outside the tools changes nothing and runs no cell')
    for t in [row['instruction'], row['id'], row['template'], row.get('note') or ''] + [h['cell'] for h in row['history']]:
        if r1_hits(t):
            out.append(f'{row["id"]}: R-1 words')
    try:
        O.small_cells(oracle_task(row))
    except ValueError as e:
        out.append(f'{row["id"]}: the oracle refuses it ({e})')
    return out


def row_problems(row):
    out = []
    edit, calls = row['edit'], edits_of(row) + row['start_rows'] + ([row['planted']] if row['planted'] else [])
    if row['solver'] == SCRIPT:
        return script_problems(row, calls)
    for c in calls:
        why = r3a_op_problem(c['call'], dict(c['args']))
        if why or c['call'].startswith(('measure.', 'doc.')) or c['call'] in O.SESSION_OPS:
            out.append(f'{row["id"]}: {why or c["call"]}')
        out += [f'{row["id"]}: {p}' for p in value_problems(c['call'], c['args'])]
    if row['planted'] and row['planted']['call'].startswith('face.adjust_') and row['solver'] == 'keep' and \
            edit['call'] == row['planted']['call']:
        out.append(f'{row["id"]}: the keep edit repeats the planted feature')
    texts = [row['instruction']] + [h['cell'] for h in row['history']]
    seen = texts if row['recovery'] == 'fix_traceback' else [row['instruction']]
    for a, v in edit['args']:
        if isinstance(v, bool):
            if not any(w in row['instruction'] for w in (('off', 'False') if not v else ('on', 'True'))):
                out.append(f'{row["id"]}: {a}={v} is not stated')
        elif isinstance(v, (int, float)):
            if not stated_ok(v, seen, row.get('plain')):
                out.append(f'{row["id"]}: {a}={v} is not stated')
        elif not any(v in t for t in seen):
            out.append(f'{row["id"]}: {a}={v!r} is not stated')
    if row['recovery'] == 'fix_traceback':
        if any(O.stated(v, row['instruction']) for _a, v in edit['args']):
            out.append(f'{row["id"]}: fix_traceback states its value in the instruction')
        if row['history'][0]['cell'] == cell_of(edit['call'], edit['args']):
            out.append(f'{row["id"]}: the failed cell is the correct call')
    if row['solver'] == 'undo_replace' and row['planted']['args'] == edit['args']:
        out.append(f'{row["id"]}: undo_replace redoes the planted edit')
    if row['variant'] == 'clamp':
        f = edit['call'][len('face.adjust_'):]
        if abs(edit['args'][0][1]) + abs(row['planted']['args'][0][1]) <= FAM.DELTA_BOUND[f] + 1e-9 or \
                (edit['args'][0][1] > 0) != (row['planted']['args'][0][1] > 0):
            out.append(f'{row["id"]}: the clamp variant would not clamp without the undo')
    for t in texts + [row['id'], row['template']]:
        if r1_hits(t):
            out.append(f'{row["id"]}: R-1 words')
    if nested_key_hits(row):
        out.append(f'{row["id"]}: nested feature keys {sorted(set(nested_key_hits(row)))}')
    if row['family'] != 'hair_edit' and 'curl' in canon(row):       # (R3b: a hair style's name may hold the word)
        out.append(f'{row["id"]}: a curl value (O22 is hair-only)')
    try:
        O.small_cells(oracle_task(row))
    except ValueError as e:
        out.append(f'{row["id"]}: the oracle refuses it ({e})')
    return out


def static_problems(rows, split, stopped=None, dropped=None, spare_people=None):
    """The split's rows: the mix, ids, people, scope, values, stated numbers, R-1 words, nested keys, the oracle.
    The mix: per family, the (index, spare) of its rows are exactly the planned ones. stopped: {family key: rows made}
    of the families generate stopped (S4): such a family has exactly that many rows, its first ones. dropped: {family
    key: [row index]} of the train rows generate dropped (their person refused after people()). spare_people: the
    train split's spare people from people() (None: none short), whose spare_rows() the families have."""
    out = []
    stopped, dropped = dict(stopped or {}), {k: set(v) for k, v in (dropped or {}).items()}
    if split != 'train' and dropped:
        out.append('only train rows are dropped (a refused test or dev person is replaced by a spare)')
    made = spare_rows(sum(r[4] for r in R3A_MIX) if spare_people is None else spare_people) \
        if split == 'train' else {}
    want = {}
    for fam, rec, variant, n, _sp, n_test in R3A_MIX:
        k = fam_key(fam, rec, variant)
        total = n + made[k] if split == 'train' else mix_want(split, n, n_test)
        idx = [(i, split == 'train' and i >= n) for i in range(total) if i not in dropped.get(k, ())]
        if k in stopped:
            idx = idx[:stopped[k]]
        if idx:
            want[k] = idx
    got = {}
    for r in rows:
        got.setdefault(fam_key(r['family'], r['recovery'], r['variant']), []).append((r['index'], bool(r['spare'])))
    got = {k: sorted(v) for k, v in got.items()}
    for k in sorted(set(want) | set(got)):
        g, w = got.get(k, []), want.get(k, [])
        if g != w:
            out.append(f'the mix: {k} has {len(g)} rows ({sum(sp for _i, sp in g)} spares), not the planned '
                       f'{len(w)} ({sum(sp for _i, sp in w)} spares)')
    ids = [r['id'] for r in rows]
    if len(set(ids)) != len(ids):
        out.append('repeated row ids')
    pids = [r['person_id'] for r in rows]
    if len(set(pids)) != len(pids):
        out.append('a person in two small tasks')
    if split == 'test' and len({prompt_key(r) for r in rows}) != len(rows):
        out.append('a repeated test prompt key (the test list is the train build\'s avoid set)')
    blk = SPLITS[split]
    if any(not (dev_number(p) is not None and blk['lo'] <= dev_number(p) <= blk['hi']) for p in pids):
        out.append(f'a person outside {blk["block"]}')
    for r in rows:
        if r['split'] != split:
            out.append(f'{r["id"]}: split {r["split"]}')
        exp = SOLVER.get(r['recovery'], 'instructed_edit')
        if r['family'] in SCRIPT_FAMILIES:
            exp = SCRIPT
        if r['solver'] not in (exp, SCRIPT):
            out.append(f'{r["id"]}: solver {r["solver"]}, not {exp}')
        out += row_problems(r)
    return out


# ------------------------------------------------------------------------------------------------ the family check
def is_edit(name):
    """A call that changes the character, besides doc.undo and doc.restore: any primitive (S1: an out-of-scope one,
    an iris op say, counts as an edit too)."""
    return changes_state(name) and name not in ('doc.undo', 'doc.restore')


def tol_of(call, arg):
    spec = NUM.get((call, arg))
    dp = 1 if call.startswith('face.adjust_') else (spec[2] if spec else 2)
    return min(0.01, 0.5 * 10 ** -dp) if dp else 0.01


def same(a, b, tol):
    if isinstance(a, bool) or isinstance(b, bool) or isinstance(a, str) or isinstance(b, str):
        return a == b and type(a) is type(b)
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) <= tol
    return a == b


def cells_of(calls):
    """The accepted non-setup calls grouped into cells, in log order: [(turn, [call])]. A cell is one server
    transaction: S73 entries carry its label as 'cell' when the runner records it; without it each turn is one
    cell (the log then cannot tell two cells of one turn apart)."""
    out = []
    for c in calls:
        if c['turn'] < 0:
            continue
        k = (c['turn'], c.get('cell'))
        if not out or out[-1][0] != k:
            out.append((k, []))
        out[-1][1].append(c)
    return [(k[0], cs) for k, cs in out]


def replay(calls):
    """(live, problems): the accepted non-setup cells that changed the character, after every doc.undo, as
    [(turn, [call])], counted in cells as the server counts them (review N5; proto/server.py doc.undo): the undo stack
    holds the completed cells that changed the character; doc.undo(cells=n) inside a cell pops the last n of them and
    sets the document to the state before them, so that cell's own earlier edits are gone too, and only its edits after
    the undo can form a new entry. A doc.restore is a problem (none in an R3a small task)."""
    live, probs = [], []
    for turn, cs in cells_of(calls):
        mine = []
        for c in cs:
            if c['name'] == 'doc.undo':
                n = c['args'].get('cells', 1)
                if not (type(n) is int and n >= 1) or n > len(live):
                    probs.append(f'turn {turn}: doc.undo(cells={n!r}) with {len(live)} cells to undo')
                    live = []
                else:
                    live = live[:-n]
                mine = []
            elif c['name'] == 'doc.restore':
                probs.append(f'turn {turn}: doc.restore')
            elif is_edit(c['name']):
                mine.append(c)
        if mine:
            live.append((turn, mine))
    return live, probs


IGNORED_ARGS = {'env.add_light': ('name',)}       # a light's label: it changes no pixel


def served_defaults(name):
    """{arg: api.json default} of a call (args with no default left out): what the server fills in."""
    return {a: v['default'] for a, v in FAM.ARGS.get(name, {}).items() if v.get('default') is not None}


def call_matches(c, edit, before):
    """The S73 call c makes the stated edit (the row's), compared as the effective call (review N4): the served
    defaults filled in for the arguments a call leaves out (face.adjust_*, env.add_light: api.json's defaults; a
    set_* call: the slot as it stood before it, else the defaults: an argument left out keeps its value), and a light's
    name not compared."""
    name, want = edit['call'], dict(edit['args'])
    if c['name'] != name:
        return False
    got = dict(c['args'])
    base = served_defaults(name)
    if name.split('.', 1)[1].startswith('set_'):
        if slot_key(name, got) != slot_key(name, want):
            return False
        base = dict(base, **before.get(slot_key(name, want), {}))
    exp, res = dict(base, **want), dict(base, **got)
    for a in IGNORED_ARGS.get(name, ()):
        exp.pop(a, None)
        res.pop(a, None)
    return set(exp) == set(res) and all(same(res[a], exp[a], tol_of(name, a)) for a in exp)


def clamp_problems(model_calls, live):
    out = []
    for c in model_calls:
        if is_edit(c['name']):
            for a, v in c['args'].items():
                r = (FAM.ARGS.get(c['name'], {}).get(a) or {}).get('range')
                if isinstance(v, (int, float)) and not isinstance(v, bool) and isinstance(r, list) and \
                        len(r) == 2 and isinstance(r[0], (int, float)) and not r[0] <= v <= r[1]:
                    out.append(f'{c["name"]}.{a} {v} is clamped to its range')
    sums = {}
    for _turn, cs in live:
        for c in cs:
            if c['name'].startswith('face.adjust_'):
                f = c['name'][len('face.adjust_'):]
                sums[f] = sums.get(f, 0.0) + float(c['args'].get('delta_mm', 0.0))
    for f, s in sums.items():
        if f in FAM.DELTA_BOUND and abs(s) > FAM.DELTA_BOUND[f] + SUM_SLACK_MM:
            out.append(f'{f}: the summed delta {s:g} is clamped to {FAM.DELTA_BOUND[f]:g}')
    return out


def family_check(row, spec, server_calls, start):
    """[] when the episode did what the row asks, read only from the S73 log (the runner's result['server_calls']:
    {turn, name, args} of every accepted call; turn -1 = the trusted start (the start-face row, then the start rows) and
    the spec's setup, then the opening's context turns, then the model's turns), never from replies or the row's own
    values. start: the episode's start (episode()['start']; its sha256 is the row's start_sha256). Submit is the
    runner's status, checked there. Problems (review S1): (i) a call R3a refuses (a primitive r3a_op_problem refuses; a
    read-only call the R3a server refuses: read_problem), and (ii) a state change outside the row's scope (exactly one
    edit, the stated one; the undo rules of its solver). A read-only call the server serves (render, show, find,
    budget, the built measures (served_measures(); M1), doc.get / show / export / checkpoint) is never a problem;
    zoom is out of R3a (read_problem); help() is local and never logged."""
    if not (isinstance(server_calls, list) and all(isinstance(c, dict) and set(c) >= {'turn', 'name', 'args'} and
                                                   type(c['turn']) is int and isinstance(c['name'], str) and
                                                   isinstance(c['args'], dict) for c in server_calls)):
        return ['the S73 log is not a list of {turn, name, args}']
    if spec.get('kind') != 'small' or spec.get('task_id') != row['id']:
        return ['not this row\'s small spec']
    out = []
    if not isinstance(start, dict) or sha_of(start) != row.get('start_sha256'):
        return ['the start is not the one the row was drawn on']
    n_ctx = sum(1 for s in spec['opening'] if 'context' in s)
    setup = [{'name': c['name'], 'args': c['args']} for c in server_calls if c['turn'] == -1]
    if not setup or setup[0]['name'] != START_FACE_OP:    # ruled 17 Nov: the trusted start op's rows are logged
        out.append(f'turn -1 does not open with the {START_FACE_OP} row')
    elif canon(setup[1:1 + len(start['setup'])]) != canon(start['setup']):
        out.append('the start rows the server ran are not the person\'s')
    elif canon(setup[1 + len(start['setup']):]) != canon(spec['setup']):
        out.append('the setup the server ran is not the spec\'s')
    if any(c['turn'] < -1 for c in server_calls):
        out.append('a turn below -1')
    ctx = [c for c in server_calls if 0 <= c['turn'] < n_ctx]
    model = [c for c in server_calls if c['turn'] >= n_ctx]
    if row['recovery'] in ('fix_traceback', 'fix_lookup'):
        if ctx:
            out.append('the planted failing cell changed something')
    elif row['planted'] is not None:
        if [(c['name'], canon(c['args'])) for c in ctx] != [(row['planted']['call'],
                                                             canon({a: v for a, v in row['planted']['args']}))]:
            out.append('the planted history did not land as written')
    for c in model:                       # S1: (i) what R3a refuses; (ii) state changes outside the scope (below)
        if changes_state(c['name']):
            why = None if c['name'] in ('doc.undo', 'doc.restore') else r3a_op_problem(c['name'], c['args'])
        else:
            why = read_problem(c['name'], c['args'])
        if why:
            out.append(f'turn {c["turn"]}: {why}')
    live, probs = replay(server_calls)
    out += probs
    undos = [c for c in model if c['name'] == 'doc.undo']
    edits = [c for c in model if is_edit(c['name'])]
    before = state_of([(c['name'], c['args']) for c in server_calls if c['turn'] < n_ctx])
    if row['solver'] == SCRIPT:           # R3b: the row's edits, in order, and nothing else; no undo
        want = edits_of(row)
        if len(edits) != len(want):
            out.append(f'{len(edits)} edits in the model\'s turns, not {len(want)}')
        else:
            out += [f'edit {k + 1} is not the stated one ({c["name"]})' for k, (c, e) in enumerate(zip(edits, want))
                    if not call_matches(c, e, before)]
        if undos:
            out.append(f'{len(undos)} doc.undo calls in a task without an instructed undo')
        if row.get('find') and not any(c['name'] == 'find' and c['args'].get('kind') == row['find'][0]
                                       for c in model):
            out.append('no look-up before the edit')
        # R3b kinds 2: the row's look-ups, in order, each before the first edit; the row's reads before it too
        first = model.index(edits[0]) if edits else len(model)
        got_f = [(c['args'].get('kind'), c['args'].get('query')) for c in model[:first] if c['name'] == 'find']
        want_f = [(k, q) for k, q, _e in row.get('finds') or []]
        if want_f and got_f != want_f:
            out.append(f'the look-ups before the edit are not the row\'s ({len(got_f)} of {len(want_f)})')
        for call, region, _v in row.get('reads') or []:
            if not any(c['name'] == 'doc.get' and c['args'].get('call') == call and
                       c['args'].get('region') == region for c in model[:first]):
                out.append(f'no read of {call} before the change')
        return out + clamp_problems(model, live)
    if len(edits) != 1:
        out.append(f'{len(edits)} edits in the model\'s turns, not 1')
    elif not call_matches(edits[0], row['edit'], before):
        out.append(f'the edit is not the stated one ({edits[0]["name"]})')
    live_edits = [c for _t, cs in live for c in cs]
    if edits and not any(c is edits[0] for c in live_edits):
        out.append('the edit was undone')
    if row['solver'] == 'undo_replace':
        if len(undos) != 1:
            out.append(f'{len(undos)} doc.undo calls, not 1')
        else:
            u = undos[0]
            if u['args'] not in ({}, {'cells': 1}):
                out.append('the undo is not cells=1')
            if u['turn'] != n_ctx:
                out.append('the undo is not in the first turn after the instruction')
            if edits and model.index(u) > model.index(edits[0]):
                out.append('the undo comes after the edit')
        if any(c['turn'] < n_ctx for _t, cs in live for c in cs if c['turn'] >= 0):
            out.append('the planted edit is still in the document')
    else:
        if undos:
            out.append(f'{len(undos)} doc.undo calls in a task without an instructed undo')
        if row['solver'] == 'keep' and not any(c['turn'] < n_ctx for _t, cs in live for c in cs):
            out.append('the kept edit is gone')
    out += clamp_problems(model, live)
    return out


# ------------------------------------------------------------------------------------------------ kept rows (S4)
def outcome_kind(v):
    """The kind of a run's outcome for an item: one of OUTCOMES, or 'refused' / 'pre_run' for
    refused:<reason> / pre_run:<reason> with a non-empty reason; None for anything else."""
    if isinstance(v, str):
        if v in OUTCOMES:
            return v
        for p in OUTCOME_PREFIXES:
            if v.startswith(p) and v[len(p):].strip():
                return p[:-1]
    return None


def item_fields(x):
    """(id, kind, key, index, spare, person, split) of a pinned-list item: a small row (generate's: kind 'small', key
    its fam_key) or a full entry (generate_full's FULL_ENTRY_KEYS: kind 'full', key FULL_FAMILY, id its task_id).
    BuildError for anything else."""
    try:
        if isinstance(x, dict) and set(x) == set(FULL_ENTRY_KEYS):
            f = (x['spec']['task_id'], 'full', FULL_FAMILY, x['index'], x['spare'], x['spec']['meta']['person_id'],
                 x['split'])
        elif isinstance(x, dict) and 'spec' not in x:
            f = (x['id'], 'small', fam_key(x['family'], x['recovery'], x['variant']), x['index'], x['spare'],
                 x['person_id'], x['split'])
        else:
            f = None
    except (KeyError, TypeError):
        f = None
    if f is None or not (isinstance(f[0], str) and isinstance(f[3], int) and not isinstance(f[3], bool)
                         and isinstance(f[4], bool) and isinstance(f[5], str) and isinstance(f[6], str)):
        raise BuildError('an item is a small row (generate) or a full entry (generate_full)')
    return f


def select_kept(items, outcomes):
    """The items a run keeps: the single owner of the keep rules (S4's spare rule in code; P26b, 17 Nov; L2a and R2i-a
    re-derive the kept set only here). items: one split's pinned list, its small rows (generate) and/or its full
    entries (generate_full), in any order. outcomes: {item id: outcome} for exactly those items (a small row's id, a
    full entry's spec task_id), each one of kept, not_run (its key's quota filled first), stopped (its key or the run
    stopped first), void, refused:<reason> or pre_run:<reason>; only kept counts.
    Small rows, per mix key (fam_key): the rows in index order (its listed rows, then its spare rows in order) and the
    first kept fill the key's count (train n, test n_test, dev DEV_SMALL_N); a key whose rows run out first stops (that
    key only) while the others go on. A train row generate dropped (its person refused after people()) or never
    planned (short spares: spare_rows()) is absent, so the key's next row takes its place.
    Full entries: the first FULL_SPLITS n kept in index order, the primaries first and then the spare_n spares in
    order (train: the first 100 kept of 120).
    The mix keys here are the mix's quotas, not C13's strata (runner/keep_time.stratum_of's (task.kind, task.family)).
    Fail closed: one split, ids unique, outcomes for exactly these ids, every value an outcome, indexes unique per key,
    the spare marks as planned (a full entry is spare from index n on, a small row from the mix's n on in train), each
    person in at most one small and one full item. Returns (kept items in items' order, report {split, small: {key:
    {want, kept, not_kept, spares_used, stopped, outcomes {kind: count}}} for the small keys given, full: the same for
    the full entries or None, kept: {small, full} counts})."""
    items = list(items)
    got = [item_fields(x) for x in items]
    splits = {g[6] for g in got}
    if len(splits) != 1 or not splits <= set(SPLITS) | set(FULL_SPLITS):
        raise BuildError(f'select_kept takes the items of one split, not {sorted(map(str, splits))}')
    split = splits.pop()
    ids = [g[0] for g in got]
    if len(set(ids)) != len(ids):
        raise BuildError('repeated item ids')
    if not isinstance(outcomes, dict) or set(outcomes) != set(ids):
        raise BuildError('outcomes is {item id: outcome} for exactly the items given')
    bad = sorted(str(i)[:40] for i, v in outcomes.items() if outcome_kind(v) is None)
    if bad:
        raise BuildError(f'not an outcome ({", ".join(OUTCOMES)}, refused:<reason>, pre_run:<reason>): {bad[:3]}')
    for kind in ('small', 'full'):
        pids = [g[5] for g in got if g[1] == kind]
        if len(set(pids)) != len(pids):
            raise BuildError(f'a person in two {kind} items')
    kinds = {g[1] for g in got}
    if ('small' in kinds and split not in SPLITS) or ('full' in kinds and split not in FULL_SPLITS):
        raise BuildError(f'{split} has no {"small" if "small" in kinds and split not in SPLITS else "full"} tasks')
    plan = []                                             # (kind, key, want, the index from which an item is spare)
    if 'small' in kinds:
        plan += [('small', fam_key(f, r, v), mix_want(split, n, nt), n if split == 'train' else None)
                 for f, r, v, n, _sp, nt in R3A_MIX]
    if 'full' in kinds:
        plan.append(('full', FULL_FAMILY, FULL_SPLITS[split]['n'], FULL_SPLITS[split]['n']))
    outside = {(g[1], g[2]) for g in got} - {(k, key) for k, key, _w, _s in plan}
    if outside:
        raise BuildError(f'items of keys outside the mix: {sorted(map(str, outside))[:3]}')
    take, report = set(), {'split': split, 'small': {}, 'full': None, 'kept': {'small': 0, 'full': 0}}
    for kind, key, want, spare_from in plan:
        mine = sorted((g for g in got if (g[1], g[2]) == (kind, key)), key=lambda g: g[3])
        if len({g[3] for g in mine}) != len(mine):
            raise BuildError(f'{key}: repeated indexes')
        if any(g[4] != (spare_from is not None and g[3] >= spare_from) for g in mine):
            raise BuildError(f'{key}: an item\'s spare mark is not its place in the plan')
        chosen = [g for g in mine if outcomes[g[0]] == 'kept'][:want]
        last = chosen[-1][3] if len(chosen) == want and chosen else None
        seen = [g for g in mine if last is None or g[3] <= last]
        take.update(g[0] for g in chosen)
        rep = {'want': want, 'kept': len(chosen), 'not_kept': sum(1 for g in seen if outcomes[g[0]] != 'kept'),
               'spares_used': sum(1 for g in chosen if g[4]), 'stopped': len(chosen) < want,
               'outcomes': dict(sorted(collections.Counter(outcome_kind(outcomes[g[0]]) for g in mine).items()))}
        if kind == 'full':
            report['full'] = rep
        else:
            report['small'][key] = rep
        report['kept'][kind] += len(chosen)
    return [x for x, g in zip(items, got) if g[0] in take], report
