"""P25: submit, the kept rebuild pair, the start face and the 'final' step, in the episode process.
Package P25; rulings of 16 Nov 22:0x on the P25 design note (items 1-9).

Loaded by path by runner/scene_proc.py (the episode process runs it as a script under `python -I`); the runner process
imports it as runner.submit only for row_problems, bundle_of and target_problems (FinalPlan's target lookup). Pure
standard library at import; numpy, the scene server's modules and runner/reward.py come in through the objects
scene_proc hands over; runner/r3a_faces.py is loaded by path for a dev run's target authority.

What it adds to an Episode (instance attributes, as scene_proc's other ops; no edit to scene_server/*.py):
  - the kept rebuild (ruling 1): backend.rebuild is replaced by fork_rebuild, a copy of BlenderBackend.rebuild's body
    (every changed line is marked P25). REBUILD_SOURCE_SHA256 pins the source it was copied from (read with ast from
    backend.py): a changed rebuild refuses the episode process at start, so a backend change forces a re-check of the
    fork. The fork returns the same dict; on success it keeps the pair (fresh server, backend, worker) in the Holder
    instead of closing the worker. An error return or an exception closes the pair's worker at once, as before.
    scene_proc.wrap_rebuild wraps the fork, so every exception from it is still infra (re-ruled 14:0x).
  - the trusted start (the start-rows ruling): the trusted start op (P24c's scene_proc.r3a_start_face: the
    start face through backend.load_face, then the start rows as one trusted transaction; recorded as
    meta.runner.start_face {kind, sha256, source, rows_sha256}) hands its document (scene_proc.start_document: the face
    ref as loaded, the rows exactly as applied, their rows_sha256) to Holder.set_start, in scene_proc.attach, once,
    after the rows committed and before p25start. Every kept rebuild replays the start before the model's document,
    and only the part of it the model's document does not hold (ruled 17 Nov, decision 4; a model action never voids
    an episode):
    the face (the live backend's load_face record, state sha256 checked, as before), then the start rows outside
    the character namespaces (start_replay_rows: the env world and lights, the camera; in order; fork_rebuild's
    'P25 start' lines; a refused one is StartReplayFault, kept on the Holder). The start's character rows are not
    replayed: the model's document (the character namespaces' program) holds them as slots and brings back exactly
    the ones the model kept, changed or did not remove, so a removed or reset start slot rebuilds state-equal.
    'final' checks the start first (start_check): the record's rows_sha256 against the start document (the turn -1
    snapshot, all its rows), and what the kept pair replayed, face and rows sha256, else harness.
  - the start face ('p25start', which the runner sends after the opening, before the model's first turn): the live
    document's face evaluated by the episode's own authority (no update_face, no side effect). e_start reads it. In
    the agent mode the start face itself is placed by P24c's trusted r3a_start_face op (ruled 17 Nov 00:2x, item 5;
    P25 builds no start face of its own): p25start only snapshots the face that op left on the live document (mode
    'r3a' refuses p25start before the op, and set_start refuses after p25start: SHOULD 5).
  - 'final' (run_final), once, after submit. The runner sends {kind, same, target (full only), eval_shot {path,
    sha256}, look_mode, mode, start (meta.runner.start_face, or None)}. In order: the start check (above), then
      a. same False: status 'differs' (the model's). same True: the pair must exist (on the real world a missing
         pair is infra), and its program, scene key and digests must equal the live server's and the rebuild's own
         reply, byte-exact, with the pair's face key equal to face_rest32 (recheck). This is STATE equality (the
         document's program and scene key, backend.digests(); env and camera are in none of them), never an
         image's: GPU renders are not byte-reproducible, and no step here compares a re-rendered
         image's sha256 with another. A difference after a same submit is not the model's: infra;
      b. the submit guard: NOT_FOR_TRAINING_KEY in the pair's digests ('not_for_training'), or in mode 'r3a' a
         face.fit_measured / face.start_from row in the program ('r3a_op': a second fence behind the call-time
         refusal): status 'guard';
      c. the pinned eval shot (ruling 2; its file's bytes must hash to the sha256 sent). The eval shot defines the
         whole env AND the whole camera (ruled 17 Nov 00:2x, camera 17 Nov, decision 3): the pair's shot
         parts are reset (shot_reset: no env or camera slot, the light counter at 0), then the eval shot's env rows
         and its explicit fixed front camera (camera_rows: every camera row once with every argument, P4's default
         front values from prim/camera.py, EVAL_CAMERA_ROWS) go in, one transaction; so no model camera edit and no
         start camera row reaches the front. For kind 'full' the target (bundle_of a row of P26a's target table,
         runner/r3a_target_table.py) is built in a fresh generator-mode server on the SAME worker (target_authority:
         an R3aFaceAuthority with that one face; doc.load_face by library, id and state sha; the character rows;
         never the row's own env rows or its ref's camera), its shot parts reset and the same eval shot rows
         applied; the two shot states (shot_state: env and camera slots, the light counter, the backend's env and
         camera specs) must be equal, else harness ('shot_state'). Env and camera are never in the state checks a
         and d (backend.SHOT_PARTS). The target renders first; the candidate then replays the target's shot record
         (camera, EV, white balance), so the two images differ only in the character. The
         candidate's front at P1 (ruling 3: 384x512) is the final front AND S_look's image: one render (ruling 2).
         S_look reads both renders' lossless PNG files (the worker's own output, through the measure service); the
         runner keeps the final front as JPEG q90 bytes (runner/episode.py _front), which S_look never reads. A
         refused candidate render is the model's (front_why 'refused'; S_look scores it worst); a render that
         recorded an infrastructure fault is infra; a refused target render or eval row is harness;
      d. post-check: the pair's character digests (env and camera are never in them) equal step a's (state, never
         the render's bytes; the front's sha256 is the runner's record of the one file, meta.runner.final_front);
      e. kind 'full' only (ruling 6): e_start and e_final (runner/reward.face_p95_mm, METRIC, over ONE fixed face
         mask: the pooled mean's head_regions face set, pinned by reward.E_MASK_SHA256; review MUST 2) and S_look
         (look_mode 'measured': look_compare, measure.compare_colour of the target's front against
         the candidate's through the episode's measure service, ruled 17 Nov 02:0x; 'neutral': 0.0, ruling 4's
         fallback). Nothing is filled in: a missing face stays None; S_look's refusals are look_compare's rules;
      f. the pair's worker closes (finally); its identity (pid, start time) is in the reply for the runner to watch.
    Statuses: 'ok', 'no_pair' (a world without pairs: Sim2 dev runs), 'differs', 'guard', 'infra' and 'harness'
    (with a fault kind). The reply holds no worker text and no exception text; the front file is copied into a
    runner-only folder of the live session root (0700) and named by path for the runner to read.
"""
import ast
import copy
import hashlib
import json
import os
import shutil

VERSION = 'p25_submit_v1'
REBUILD_SOURCE_SHA256 = 'af9ae038715fbfc39869eed2cdee2268d64acf5264b8595f8d56fd6e4971f0fb'   # 9f1ab68's (P3) rebuild
FINAL_DIR = 'runner_final'                 # inside the live session root, mode 0700
FRONT_NAME = 'front.png'
KINDS = ('full', 'small')
STATUSES = ('ok', 'no_pair', 'differs', 'guard', 'infra', 'harness')
R3A_GUARD_CALLS = ('face.fit_measured', 'face.start_from')
EVAL_SHOT_VERSION = 'r3a_eval_shot_v2'       # v2: the explicit fixed front camera
EVAL_TIER = 'P1'                           # ruling 3: P1, 384x512
EVAL_VIEW = 'front'
FRONT_SIZE = [384, 512]
# S_look's measure (ruled 17 Nov 02:0x): P13's measure.compare_colour (built since d48b2de), one region per call,
# ref = the target's eval-shot front, render = the candidate's; its flat value's de2000 (the pinned lab.de2000) is
# read, nothing else. scene_proc.look_ready opens 'measured' only on this layout with de2000 served (not deferred).
LOOK_MEASURE = 'measure.compare_colour'
LOOK_LAYOUT = 'flat'
LOOK_KEY = 'de2000'
LOOK_TARGET_ID, LOOK_CAND_ID = 'p25_target', 'p25_cand'      # the shim's image ids (never an agent's: r1, ref1 ...)
# compare_colour's fixed refusals that one image's own pixels give (scene_server/measure/colour_body.py, P13 D2;
# m4_submit_test checks they are that file's texts): the only refusals S_look scores. {name} is 'compare_colour'.
LOOK_TEXT_NO_FACE = ('{name}: no face was found reliably in {iid}; the colour is read on the face, so render it '
                     'in view')
LOOK_TEXT_FEW = ('{name}: too few {region} pixels in {iid} to read (hidden, covered or out of frame); the region is '
                 'not measured in this image')
LOOK_TEXT_SCLERA = ('{name}: too few sclera pixels in {iid} (both eyes, iris and lid margins left out); the sclera '
                    'is not measured in this image')
TARGET_KEYS = ('library', 'face_id', 'face_state_sha256', 'state_path', 'block', 'recipe_sha256', 'person_id',
               'character')                # no env: the eval shot defines the whole env (ruled 17 Nov 00:2x)
ROW_KEYS = ('person_id', 'face', 'recipe_sha256', 'state_file', 'character', 'env', 'refs', 'refs_sha256')
ROW_REFUSED_KEYS = ('face_edits', 'target_face_sha256')    # the coordinator's edit: full-episode targets only


class FinalFault(RuntimeError):
    """The final step could not run (infrastructure: a worker fault, a render's infrastructure fault every time, the
    post-check, a measure service that went down). The episode is void; kind names it, never a worker's text."""

    def __init__(self, kind):
        super().__init__(f'the final step could not run ({kind})')
        self.kind = kind


class StartReplayFault(RuntimeError):
    """The kept rebuild could not replay the trusted start's rows (ours: the start is the harness's). Raised inside
    the rebuild (scene_proc.wrap_rebuild records it as a rebuild fault, never the model's replay refusal) and kept on
    the Holder, so the 'final' op reports it as harness (the run stops)."""

    def __init__(self, kind):
        super().__init__(f'the rebuild could not replay the start ({kind})')
        self.kind = kind


class HarnessFault(RuntimeError):
    """The harness's own input is wrong (the eval shot or the target bundle): the run stops; never the model's."""

    def __init__(self, kind):
        super().__init__(f'the final step refuses its inputs ({kind})')
        self.kind = kind


# ------------------------------------------------------------------------------------------------ the source pin
def rebuild_source(backend_path):
    """BlenderBackend.rebuild's source text, read with ast (no import): the lines of the def, as inspect.getsource
    gives them."""
    with open(backend_path, encoding='utf-8') as f:
        src = f.read()
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == 'BlenderBackend':
            for fn in node.body:
                if isinstance(fn, ast.FunctionDef) and fn.name == 'rebuild':
                    lines = src.splitlines(True)
                    return ''.join(lines[fn.lineno - 1:fn.end_lineno])
    return None


def rebuild_source_problem(backend_path, pinned=None):
    """None when backend.py's BlenderBackend.rebuild is the source this fork was made from, else why not. pinned:
    REBUILD_SOURCE_SHA256, read at call time."""
    pinned = REBUILD_SOURCE_SHA256 if pinned is None else pinned
    try:
        s = rebuild_source(backend_path)
    except (OSError, SyntaxError, ValueError) as e:
        return f'backend.rebuild could not be read ({type(e).__name__})'
    if s is None:
        return 'backend.py has no BlenderBackend.rebuild'
    h = hashlib.sha256(s.encode('utf-8')).hexdigest()
    if h != pinned:
        return (f'backend.rebuild changed (sha256 {h[:12]}..., the fork was made from {pinned[:12]}...): P25\'s '
                f'kept-rebuild fork must be re-checked (ruling 1)')
    return None


# ------------------------------------------------------------------------------------------------ the pair
class BlenderPair:
    """A kept rebuild pair on the real backend: the rebuild-mode BlenderBackend `b`, its fresh replay Server and the
    pair's own worker (closed by close(), once). The protocol run_final uses (tests' fake pair has the same):
    program, scene_key, digests, face_key, rest, head_slice, face_mask, apply_rows, render_front, build_target,
    reset_shot, shot_state, compare, ident, close, worker, refused (the proto Refused class)."""

    def __init__(self, B, S, b, server, tok, worker, rb, shared=False, start_replay=None):
        self.B, self.S, self.b, self.server, self.tok, self.worker, self.rb = B, S, b, server, tok, worker, rb
        self.start_replay = start_replay  # what this pair's rebuild replayed of the trusted start (start_replayed)
        self.refused = S.Refused
        self.shared = shared              # a target built on this pair's worker: closing it closes nothing
        self.closed = False

    def ident(self, start_time):
        """[pid, /proc start time] of the pair's worker process (the runner watches it go after close), or None."""
        pid = getattr(self.worker, 'pid', None)
        if getattr(self.worker, 'pooled', False):     # R3b pool: the pair runs on the live, pooled worker, which
            return None                               # stays after the episode: nothing for the runner to watch go
        if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
            return None
        st = start_time(pid)
        return [pid, st] if isinstance(st, int) else None

    def program(self):
        return self.server.doc.program(self.B.SD.CHAR_NS)

    def scene_key(self):
        return self.server.scene.key()

    def digests(self):
        return self.b.digests()

    def face_key(self):
        ev = self.b.live
        return ev.key if ev is not None else None

    def rest(self):
        ev = self.b.live
        return None if ev is None else self.b.face.rest64(ev)

    def head_slice(self):
        return self.B.MESH_COUNTS[self.B.HEAD_MESH]

    def face_mask(self, R, n_head):
        """e's ONE fixed face mask (review MUST 2, ruled 17 Nov 02:2x): runner/reward.face_mask, the pooled mean's
        head_regions face set pinned by E_MASK_SHA256, never a mask made on a target's or a candidate's rest. A
        file that is not the pin is HarnessFault('face_mask') (our input)."""
        try:
            return R.face_mask(n_head)
        except (OSError, ValueError):
            raise HarnessFault('face_mask') from None

    def apply_rows(self, rows, label):
        """Rows [{name, args}] into this pair's server, one transaction; a refused row is HarnessFault (our input)."""
        self.server.begin(label, client=self.tok)
        for r in rows:
            out = self.server.handle(r['name'], copy.deepcopy(r['args']), client=self.tok)
            if not isinstance(out, dict) or 'error' in out:
                self.server.end(False)
                raise HarnessFault(f'{label}_row_refused')
        out = self.server.end(True)
        if not (isinstance(out, dict) and out.get('ok') is True):
            raise HarnessFault(f'{label}_uncommitted')

    def reset_shot(self):
        """The env and the camera to the server default before the eval shot's rows (17 Nov 00:2x, item 4; camera:
        decision 3): shot_reset on this pair's own server (a throwaway pair, never the live episode)."""
        shot_reset(self.server)

    def shot_state(self):
        """The env and camera inputs of this pair's next render: shot_state of its document and the backend's env
        and camera specs."""
        sp = self.b.specs()
        return shot_state(self.server, sp.get('env'), sp.get('camera'))

    def render_front(self, record=None):
        """The front at P1 under the env applied, optionally replaying a shot record (camera, EV, white balance).
        Returns (file, [w, h], shot, n_recovered). A render that raised after recording an infrastructure fault is
        FinalFault('render_infra'); one that raised without is the proto Refused (re-raised: the caller decides)."""
        b = self.b
        if record is not None:
            try:
                b.replay_shot(copy.deepcopy(record))
            except self.refused:
                raise HarnessFault('shot_record_refused') from None
        n0 = len(b.infra_faults)
        try:
            out = b.render([EVAL_VIEW], EVAL_TIER, server=self.server)
        except self.refused:
            if len(b.infra_faults) > n0:
                raise FinalFault('render_infra') from None
            raise
        f = out[0]
        return f['file'], list(f['size']), f.get('shot'), len(b.infra_faults) - n0

    def build_target(self, target, ep, r3a):
        """The target in a fresh generator-mode server on this pair's worker (ruled: no cache; the coordinator's
        rebuild steps, 16 Nov 22:5x): target_authority (an R3aFaceAuthority with that one face registered),
        doc.load_face(face_id, library, sha256=face_state_sha256) in generator mode (new work: a held-back face is
        refused), the loaded face's sha checked, then the character rows. The row's own env rows and its ref's camera
        never run (17 Nov 00:2x, item 4, and decision 3: the eval shot defines the whole env and camera; run_final
        resets both and applies the eval shot's rows). A BlenderPair sharing this worker."""
        B, S = self.B, self.S
        lb = ep.backend
        auth = target_authority(lb.face, target, r3a)
        bt = B.BlenderBackend(worker=self.worker, face=auth, mode='generator', template=lb.template,
                              built=lb.built, patterns_dir=lb.patterns_dir, gen={}, details=lb.details,
                              hdri_manifest=lb.hdri_manifest)        # P3: the live server's drawable manifest
        bt.skin_root = lb.skin_root
        srv = S.Server(bt, budget=0, publish=False)
        bt.bind(srv)
        try:
            out = bt.load_face(target['face_id'], target['library'], sha256=target['face_state_sha256'])
        except S.Refused:
            raise HarnessFault('target_face_refused') from None
        if not isinstance(out, dict) or out.get('sha256') != target['face_state_sha256']:
            raise HarnessFault('target_face_sha')
        t = BlenderPair(B, S, bt, srv, srv.attach('target'), self.worker, None, shared=True)
        t.apply_rows(target['character'], 'target_character')
        bt.update_face()
        return t

    def compare(self, ep, images, ref_id, render_id, region):
        return compare_by_service(ep, images, ref_id, render_id, region, self.refused)

    def close(self):
        if self.closed:
            return
        self.closed = True
        if not self.shared and self.worker is not None:
            self.worker.close()


def look_image(file, size, shot):
    """An eval-shot front as the shim server's image record (the measure client's _image reads it): a P1 render with
    its shot record (compare_colour's S57 pre-check: light and ev equal, which the candidate's replay of the target's
    record gives)."""
    return {'kind': 'render', 'file': file, 'size': list(size), 'tier': EVAL_TIER, 'view': EVAL_VIEW, 'version': None,
            'shot': copy.deepcopy(shot)}


PNG_MAGIC = b'\x89PNG\r\n\x1a\n'


def _is_png(path):
    try:
        with open(path, 'rb') as f:
            return f.read(len(PNG_MAGIC)) == PNG_MAGIC
    except (OSError, TypeError, ValueError):
        return False


def compare_by_service(ep, images, ref_id, render_id, region, refused):
    """measure.compare_colour(ref, render, region) through the live backend's measure client, on a shim server that
    holds only `images` (the agent's processes are gone: the agent never sees it; the entry goes to the local-only
    measure_priv_log, tx None). ('ok', de2000) or ('refused', the refusal text). The service going down (a new
    infra_faults entry) is FinalFault('measure_service'); a value without a finite de2000 >= 0 is
    FinalFault('look_malformed'); an exception other than the proto Refused propagates. Both images must be the
    renders' lossless PNG files (review SHOULD 1: never the JPEG q90 front the runner keeps), else
    FinalFault('look_not_png')."""
    import math
    import types
    for iid in (ref_id, render_id):
        if not _is_png(images[iid]['file']):
            raise FinalFault('look_not_png')
    b = ep.backend
    n0 = len(getattr(b, 'infra_faults', None) or [])
    shim = types.SimpleNamespace(images=copy.deepcopy(images), tx=None)
    try:
        out = b.measure(LOOK_MEASURE, {'ref': ref_id, 'render': render_id, 'region': region}, shim)
    except refused as e:
        if len(getattr(b, 'infra_faults', None) or []) > n0:
            raise FinalFault('measure_service') from None
        return 'refused', str(e)
    v = out.get('value') if isinstance(out, dict) else None
    d = v.get(LOOK_KEY) if isinstance(v, dict) else None
    if not (isinstance(d, (int, float)) and not isinstance(d, bool) and math.isfinite(d) and d >= 0):
        raise FinalFault('look_malformed')
    return 'ok', float(d)


def image_limit(text, iid, region):
    """True when `text` is one of compare_colour's fixed refusals that image `iid`'s own pixels give for `region`:
    no reliable face, too few region pixels, too few sclera pixels. Any other refusal is not the image's."""
    name = LOOK_MEASURE.split('.', 1)[1]
    few = LOOK_TEXT_SCLERA.format(name=name, iid=iid) if region == 'sclera' else \
        LOOK_TEXT_FEW.format(name=name, region=region, iid=iid)
    return isinstance(text, str) and text in (LOOK_TEXT_NO_FACE.format(name=name, iid=iid), few)


def target_fault(kind, recovered):
    """30 Nov 2026 (the fa1 box, dev 006): the final step's target render hit GPU out of memory, the retry returned a
    frame, and the target then read as unmeasured. A target that cannot be measured after its own render needed an
    infrastructure retry is a render fault (FinalFault 'target_render_infra'), not the target's limit; every other
    kind is unchanged. recovered: the target render's recovered retries (render_front's n)."""
    return 'target_render_infra' if kind == 'look_target_unmeasured' and recovered else kind


def look_compare(compare, timg, cimg, R):
    """S_look of one full episode (ruled 17 Nov 02:0x; R: runner/reward.py). compare(images, ref_id, render_id,
    region) -> ('ok', de2000) or ('refused', text); timg, cimg: the target's and the candidate's look_image (cimg None:
    the candidate's front was refused). Built so a refusal can never raise S_look:
      1. compare_colour(target, target) per region of R.LOOK_REGIONS. A region refused there with the target's own
         fixed refusal is the target's limit: dropped for this episode (look_target_dropped). A self-read that is
         not 0.0 is ours: FinalFault (infra, void). A refusal whose text is not one of the fixed texts for that image
         and region (image_limit's table) is HarnessFault('look_refusal_unknown') (decision 2, 17 Nov: fail closed;
         the run stops, the region is never counted for either side).
      2. No region left: FinalFault('look_target_unmeasured') (infra, void, counted), never 0.
      3. compare_colour(target, candidate) per region left. A refusal with the CANDIDATE's own fixed refusal (or no
         candidate front) scores R.DE_SCALE, the worst a region can score (look_cand_refused). The target's own
         refusal here (it passed step 1) is our nondeterminism: FinalFault('look_target_drift'). Any other refusal
         text (S57, tier, a defect, a new text) is HarnessFault('look_refusal_unknown'), never counted.
      4. Each region's de2000 is capped at R.DE_SCALE (min(d, DE_SCALE)), so a refused region scores exactly the
         worst value and making a region unmeasurable never helps; s_look = R.look_value(the capped values).
    Returns {'s_look', 'look_regions', 'look_target_dropped', 'look_cand_refused'} (lists of region names)."""
    images = {LOOK_TARGET_ID: timg}
    if cimg is not None:
        images[LOOK_CAND_ID] = cimg
    passed, dropped = [], []
    for r in R.LOOK_REGIONS:
        how, v = compare(images, LOOK_TARGET_ID, LOOK_TARGET_ID, r)
        if how == 'ok':
            if v != 0.0:
                raise FinalFault('look_target_self')
            passed.append(r)
        elif image_limit(v, LOOK_TARGET_ID, r):
            dropped.append(r)
        else:
            raise HarnessFault('look_refusal_unknown')
    if not passed:
        raise FinalFault('look_target_unmeasured')
    des, refused = [], []
    for r in passed:
        if cimg is None:
            how, v = 'refused', None
        else:
            how, v = compare(images, LOOK_TARGET_ID, LOOK_CAND_ID, r)
        if how == 'ok':
            des.append(min(v, R.DE_SCALE))
        elif cimg is None or image_limit(v, LOOK_CAND_ID, r):
            refused.append(r)
            des.append(R.DE_SCALE)
        elif image_limit(v, LOOK_TARGET_ID, r):
            raise FinalFault('look_target_drift')
        else:
            raise HarnessFault('look_refusal_unknown')
    return {'s_look': R.look_value(des), 'look_regions': passed, 'look_target_dropped': dropped,
            'look_cand_refused': refused}


def fork_rebuild(backend, text, B, S, start=None):
    """backend.rebuild's body (backend.py; REBUILD_SOURCE_SHA256), with the pair kept: (rb, BlenderPair or None).
    The lines that differ are marked P25 (m4_submit_test undoes them and compares with the source).
    start (the start-rows ruling): the trusted start op's document (Holder.set_start: the face ref and the
    start rows). The face is replayed as before (the live backend's load_face record, its state sha256 checked);
    then the start rows outside the character namespaces (start_replay_rows: the part the model's document does not
    hold; decision 4), in their order, in the replay transaction BEFORE the model's document (lines marked 'P25 start');
    a refused one is StartReplayFault (ours). The pair records the start it rebuilt from (start_replayed: the
    face's state sha256 and the start document's rows sha256), which the 'final' op checks against the runner's
    record (meta.runner.start_face)."""
    SD, E = B.SD, B.E
    calls = SD.parse_program(text)
    srows = start_replay_rows(start, SD.CHAR_NS)                                       # P25 start
    worker = backend.worker_factory() if (backend.worker is not None and backend.worker_factory) else None
    keep = False                                                                       # P25
    try:
        if worker is not None and backend.template:
            worker.call('begin', episode='rebuild')
            backend.load_template(worker)
        gen0 = {k: v for k, v in backend.gen.items() if k != E.GEN_KEY}   # P5 Q1: the occlusion is replayed, below
        b = B.BlenderBackend(worker=worker, face=backend.face, mode='rebuild', template=backend.template,
                             built=backend.built, patterns_dir=backend.patterns_dir, gen=gen0, details=backend.details,
                             hdri_manifest=backend.hdri_manifest)
        b.skin_root = backend.skin_root                  # the same skin library as the live server (P6)
        fresh = S.Server(b, budget=0, publish=False, replay=True)     # applies the file's face.set_delta sums
        b.bind(fresh)
        ref = backend.gen.get('load_face')
        if ref:                               # a replay of the record's face: its state sha256 must match
            b.load_face(ref['id'], ref['library'], sha256=ref['sha256'], replay=True)
        tok = fresh.attach('replay')
        fresh.begin('replay', client=tok)
        occ = backend.gen.get(E.GEN_KEY)
        if occ is not None:                   # gen's world.set_eye_occlusion through REPLAY_CALLS (P5 Q1)
            r = fresh.handle(E.OCC_CALL, dict(occ), client=tok)
            if 'error' in r:
                fresh.end(False)
                return {'error': f'replay refused {E.OCC_CALL} (from gen): {r["error"]}'}, None      # P25: , None
        for sr in srows:                                                               # P25 start
            if 'error' in replay_start_row(fresh, b, sr, tok, SD.CHAR_NS):             # P25 start
                fresh.end(False)                                                       # P25 start
                raise StartReplayFault('start_row_refused')                            # P25 start
        for i, (n, kw) in enumerate(calls):
            r = fresh.handle(n, kw, client=tok)
            if 'error' in r:
                fresh.end(False)
                return {'error': f'replay refused call {i + 1} ({n}): {r["error"]}'}, None           # P25: , None
        fresh.end(True)
        b.update_face()
        rb = {'program': fresh.doc.program(SD.CHAR_NS), 'scene_key': fresh.scene.key(),
              'digests': b.digests(), 'calls': len(calls)}
        keep = True                                                                    # P25
        return rb, BlenderPair(B, S, b, fresh, tok, worker, rb, start_replay=start_replayed(ref, start))   # P25
    finally:
        if worker is not None and not keep:                                            # P25: and not keep
            worker.close()


# ------------------------------------------------------------------------------------------------ the start
def start_rows_sha256(rows):
    """The start rows' sha256 in R2g-a's canonical form (runner/r3a_target.setup_sha256: json.dumps sort_keys,
    separators (',', ':'), ensure_ascii False, allow_nan False, UTF-8): the form of meta.runner.start_face's
    rows_sha256."""
    return hashlib.sha256(json.dumps(rows, sort_keys=True, separators=(',', ':'), ensure_ascii=False,
                                     allow_nan=False).encode('utf-8')).hexdigest()


def start_problems(face, rows, rows_sha256):
    """[] when (face, rows, rows_sha256) is a trusted start document: face None or {library, id, sha256 (64 hex)};
    rows a list of {name (str), args (dict)}; rows_sha256 the rows' start_rows_sha256."""
    out = []
    if face is not None and not (isinstance(face, dict) and set(face) == {'library', 'id', 'sha256'}
                                 and isinstance(face['library'], str) and isinstance(face['id'], str)
                                 and _hex64(face['sha256'])):
        out.append('face')
    if not (isinstance(rows, list) and all(isinstance(r, dict) and set(r) == {'name', 'args'}
                                           and isinstance(r['name'], str) and isinstance(r['args'], dict)
                                           for r in rows)):
        return out + ['rows']
    try:
        same = start_rows_sha256(rows) == rows_sha256
    except (TypeError, ValueError):
        same = False
    if not same:
        out.append('rows_sha256')
    return out


def start_replay_rows(start, char_ns):
    """The start rows a rebuild replays (decision 4, 17 Nov: only the start rows the model's document does not hold):
    the rows outside the character namespaces char_ns (the env world and lights, the camera; expr on a proto world),
    in order. Its character rows come back through the model's document (doc.program of char_ns holds them as
    slots), so a start slot the model removed or reset stays removed or reset in the rebuild: a model action never
    voids the episode."""
    return [r for r in (start or {}).get('rows', ()) if r['name'].split('.', 1)[0] not in tuple(char_ns)]


def replay_start_row(fresh, b, sr, tok, char_ns):
    """Replay one non-character start row on `fresh` before the character document is replayed. While the start's
    non-character rows (env, camera) run, the character parts (skin) are not in `fresh.doc` yet, so `b.built` hides
    `char_ns` for the call (preventing `camera.set_white_balance`'s `b.specs()['env']` from running `b.skin_spec()`
    on an empty character document) and restores `b.built` immediately after."""
    hide = sr['name'].split('.', 1)[0] not in tuple(char_ns) and isinstance(getattr(b, 'built', None),
                                                                            (set, frozenset, list, tuple))
    if hide:
        old = b.built
        b.built = type(old)(x for x in old if x not in tuple(char_ns))
    try:
        return fresh.handle(sr['name'], copy.deepcopy(sr['args']), client=tok)
    finally:
        if hide:
            b.built = old


def start_replayed(ref, start):
    """What a rebuild replayed the trusted start from: {face_sha256 (the replayed load_face record's), rows_sha256
    (of the start document's rows, all of them: the rows outside the character namespaces are replayed, the character
    rows come back through the model's document)}; None when the episode has no trusted start."""
    if start is None:
        return None
    return {'face_sha256': (ref or {}).get('sha256'), 'rows_sha256': start_rows_sha256(start['rows'])}


def start_check(holder, pair, rec):
    """The trusted start against the runner's record (rec: meta.runner.start_face {kind, sha256, rows_sha256,
    source}, or None when the runner recorded no start; sha256 None: a start with no library face, which the start
    document's face and the pair's replay must then match as None too). Raises HarnessFault (ours, the run stops): a
    start the rebuild could not replay ('start_row_refused'); a record without a start document here
    ('start_missing') or the reverse ('start_unrecorded'); a start document whose face or rows sha256 is not the
    record's ('start_record'); a kept pair whose rebuild replayed anything else ('start_replay')."""
    if holder.start_fault is not None:
        raise HarnessFault(holder.start_fault)
    doc = holder.start_doc
    if rec is None:
        if doc is not None:
            raise HarnessFault('start_unrecorded')
        return
    if doc is None:
        raise HarnessFault('start_missing')
    if doc['rows_sha256'] != rec['rows_sha256'] or (doc['face'] or {}).get('sha256') != rec['sha256']:
        raise HarnessFault('start_record')
    if pair is not None and pair.start_replay != {'face_sha256': rec['sha256'], 'rows_sha256': rec['rows_sha256']}:
        raise HarnessFault('start_replay')


# ------------------------------------------------------------------------------------------------ the holder
class Holder:
    """One episode's P25 state in the episode process: the kept pair, the start face, the final reply (once)."""

    def __init__(self):
        self.pair = None
        self.rb = None
        self.start = None                 # the start face's FaceEval (None: no face, or start_why says why)
        self.start_why = 'not_taken'
        self.started = False
        self.final = None
        self.n_rebuilds = 0
        self.start_doc = None             # the trusted start op's document (set_start): face, rows, rows_sha256
        self.start_fault = None           # a start the rebuild could not replay (StartReplayFault's kind)

    def set_start(self, face, rows, rows_sha256):
        """Once, by the trusted start op (P24c's r3a_start_face: the start face through backend.load_face, then the
        start rows as one trusted transaction; scene_proc.attach hands it start_document(reply)), after its rows
        committed and before p25start or any submit: the document every kept rebuild replays before the model's
        (fork_rebuild's start). ValueError when it is malformed or rows_sha256 is not its rows'."""
        if self.start_doc is not None:
            raise RuntimeError('the start document is set once per episode')
        if self.pair is not None or self.final is not None or self.n_rebuilds:
            raise RuntimeError('the start document comes before any submit')
        if self.started:                  # SHOULD 5: e_start's face is taken after the trusted start, never before
            raise RuntimeError('the start document comes before p25start')
        bad = start_problems(face, rows, rows_sha256)
        if bad:
            raise ValueError(f'set_start: a malformed start document ({", ".join(bad)})')
        self.start_doc = {'face': copy.deepcopy(face), 'rows': copy.deepcopy(rows), 'rows_sha256': rows_sha256}

    def keep(self, rb, pair):
        if self.pair is not None:
            self.pair.close()
        self.n_rebuilds += 1
        self.rb, self.pair = rb, pair

    def snapshot_start(self, ep):
        """Once ('p25start', which the runner sends after the opening, before the model's first turn): the live
        document's face, evaluated by the episode's own authority (no side effect on the backend). A world without
        an authority (Sim2) keeps None ('no_authority'); a face that cannot be evaluated keeps None and the reason's
        kind. Returns {'taken', 'why'} (no value: the face is privileged)."""
        if self.started:
            raise RuntimeError('p25start runs once per episode')
        if self.final is not None or self.pair is not None:
            raise RuntimeError('p25start after submit')
        self.started = True
        b = getattr(ep, 'backend', None)
        face = getattr(b, 'face', None)
        if face is None or not callable(getattr(face, 'evaluate', None)):
            self.start, self.start_why = None, 'no_authority'
        else:
            try:
                ev = face.evaluate(face.canonical(ep.server.doc, b.gen))
            except Exception as e:        # noqa: BLE001 - kept as a kind; e_start is then None (N1 if valid)
                ev, self.start_why = None, f'start_unevaluated:{type(e).__name__}'
            else:
                self.start_why = None if ev is not None else 'no_face'
            self.start = ev
        return {'taken': self.start is not None, 'why': self.start_why}

    def close(self):
        p, self.pair = self.pair, None
        if p is not None:
            p.close()


def keep_rebuild(ep, holder, B, S, make=fork_rebuild):
    """Install the kept rebuild on ep.backend (before scene_proc.wrap_rebuild wraps it): ep.backend.rebuild becomes
    make(backend, text, B, S) -> (rb, pair or None), the pair kept in holder. False when there is no backend."""
    b = getattr(ep, 'backend', None)
    if b is None:
        return False

    def rebuild(text):
        try:
            rb, pair = make(b, text, B, S, start=holder.start_doc)
        except StartReplayFault as e:      # ours: wrap_rebuild records the rebuild fault; 'final' reports harness
            holder.start_fault = e.kind
            raise
        if pair is not None:
            holder.keep(rb, pair)
        return rb
    b.rebuild = rebuild
    return True


# ------------------------------------------------------------------------------------------------ the eval shot
def eval_shot_problems(shot):
    """[] when shot is an R3a eval shot (EVAL_SHOT_VERSION): view 'front', tier 'P1', env rows (env.* calls, at least
    env.set_hdri), camera rows (the explicit fixed front camera: EVAL_CAMERA_ROWS, each row once, in order, with
    exactly its arguments), shot_record a dict or None, nothing else."""
    out = []
    if not isinstance(shot, dict):
        return ['the eval shot is an object']
    want = {'version', 'view', 'tier', 'env_rows', 'camera_rows', 'shot_record', 'pick'}
    if set(shot) != want:
        out.append(f'the eval shot holds exactly {sorted(want)}')
    if shot.get('version') != EVAL_SHOT_VERSION:
        out.append(f'version is {EVAL_SHOT_VERSION}')
    if shot.get('view') != EVAL_VIEW or shot.get('tier') != EVAL_TIER:
        out.append(f'view {EVAL_VIEW!r} at tier {EVAL_TIER!r} (ruling 3)')
    for key, ns in (('env_rows', 'env.'), ('camera_rows', 'camera.')):
        rows = shot.get(key)
        if not isinstance(rows, list) or not all(
                isinstance(r, dict) and set(r) == {'name', 'args'} and isinstance(r['name'], str)
                and r['name'].startswith(ns) and isinstance(r['args'], dict) for r in rows):
            out.append(f'{key} is a list of {{name, args}} {ns}* rows')
    er = shot.get('env_rows')
    hd = [r for r in (er if isinstance(er, list) else []) if isinstance(r, dict) and r.get('name') == 'env.set_hdri']
    if len(hd) != 1 or not isinstance(hd[0].get('args'), dict) or not (
            isinstance(hd[0]['args'].get('hdri_id'), str) and hd[0]['args']['hdri_id']):
        out.append('env_rows set the pinned eval HDRI once (env.set_hdri with an hdri_id)')
    cr = shot.get('camera_rows')
    if not (isinstance(cr, list) and [(r.get('name'), tuple(sorted(r.get('args') or ())))
                                      for r in cr if isinstance(r, dict)] ==
            [(n, tuple(sorted(a))) for n, a in EVAL_CAMERA_ROWS]):
        out.append('camera_rows set the whole front camera explicitly (every camera row once, every argument)')
    pk = shot.get('pick')
    if not (isinstance(pk, dict) and isinstance(pk.get('rule'), str) and pk['rule']):
        out.append('pick names the selection rule')
    if shot.get('shot_record') is not None and not isinstance(shot['shot_record'], dict):
        out.append('shot_record is a P4 shot record or null')
    return out


def load_eval_shot(path, pinned):
    """(shot, sha256) of the pinned eval shot file: the file's bytes must hash to pinned (None refuses: ruling 2,
    the pin stays None until P3's manifest is on main)."""
    if pinned is None:
        raise HarnessFault('eval_shot_unpinned')
    try:
        with open(path, 'rb') as f:
            raw = f.read()
    except OSError:
        raise HarnessFault('eval_shot_missing') from None
    h = hashlib.sha256(raw).hexdigest()
    if h != pinned:
        raise HarnessFault('eval_shot_sha')
    try:
        shot = json.loads(raw.decode('utf-8'))
    except ValueError:
        raise HarnessFault('eval_shot_parse') from None
    if eval_shot_problems(shot):
        raise HarnessFault('eval_shot_shape')
    return shot, h


SHOT_NS = ('env', 'camera')             # backend.SHOT_PARTS: not in the character file, never in the state checks
# The eval shot's explicit fixed front camera (decision 3): every camera row once, with every argument, in
# this order. The names and arguments are prim/camera.py's ROWS (m4_submit_test checks they are equal); the pinned
# file's values are its DEFAULTS, the template's default front camera (taken from code, never by viewing).
EVAL_CAMERA_ROWS = (('camera.set_view', ('yaw_deg', 'pitch_deg', 'roll_deg')), ('camera.set_lens', ('focal_mm',)),
                    ('camera.set_aperture', ('fstop', 'dof')),
                    ('camera.set_framing', ('face_frac', 'face_y', 'offset_x')),
                    ('camera.set_white_balance', ('kelvin', 'tint_offset')), ('camera.set_ev_offset', ('ev',)))


EXPR_NS = ('expr',)                     # expressions: shot state too (dsl.SHOT_NS), with no worker part, so
#                                         not in SHOT_PARTS: the eval shot is taken on a neutral face. No document
#                                         holds a cg.expr row unless its server builds 'expr'.


def _shot_slot(k):
    return k[0].split('.', 1)[0] in SHOT_NS + EXPR_NS


def shot_reset(server):
    """The proto server's document with no env or camera slot and the light counter at 0: a fresh server's env and
    camera (the server default). Replaces server.doc (copy-on-write); the character slots, the face and the version
    line are kept."""
    d = server.doc
    if d.seq == 0 and not any(_shot_slot(k) for k in d.slots):
        return
    nd = d.copy()
    nd.slots = {k: v for k, v in d.slots.items() if not _shot_slot(k)}
    nd.seq = 0
    server.doc = nd


def shot_state(server, env_spec, camera_spec):
    """The env and camera inputs of a render, JSON values only: the document's env and camera slots (name, selector,
    args; sorted), the light counter and the backend's env and camera specs. Equal states give the same env and the
    same camera (framing, lens, white balance, EV) to the worker."""
    slots = sorted([k[0], [list(x) for x in k[1]], copy.deepcopy(v)] for k, v in server.doc.slots.items()
                   if _shot_slot(k))
    return json.loads(json.dumps({'slots': slots, 'seq': server.doc.seq, 'env': env_spec, 'camera': camera_spec},
                                 sort_keys=True, default=repr))


def eval_hdri_pick(classes, people):
    """The eval shot's HDRI (ruling 2 as amended 17 Nov 00:2x): the first id, in id order, among the drawable rows
    (classes: {id: class}, P3's drawable manifest; until it is on main hdri_rule.drawable_ids()) whose class is
    'studio' AND whose people-detect record (people: {id: record}, hdri_rule.people()[0]) says people_detected is
    False (a missing record or flag is not clean). None when no row qualifies (the pin is then not set). Flags only:
    nothing is viewed, and the caller never prints the id."""
    if not isinstance(classes, dict) or not isinstance(people, dict):
        return None
    for hid in sorted(classes):
        rec = people.get(hid)
        if classes[hid] == 'studio' and isinstance(rec, dict) and rec.get('people_detected') is False:
            return hid
    return None


# ------------------------------------------------------------------------------------------------ the target
def _hex64(h):
    return isinstance(h, str) and len(h) == 64 and all(c in '0123456789abcdef' for c in h)


def _rows_problem(rows, what, env_only):
    if not isinstance(rows, list) or not all(isinstance(r, dict) and set(r) == {'name', 'args'}
                                             and isinstance(r['name'], str) and isinstance(r['args'], dict)
                                             for r in rows):
        return f'{what} is a list of {{name, args}}'
    if env_only:
        if not all(r['name'].startswith('env.') or r['name'] in ('camera.set_white_balance', 'camera.set_ev_offset')
                   for r in rows):               # camera.set_ev_offset: Round A (a photo's exposure offset)
            return f'{what} holds env.* rows only (or camera.set_white_balance, camera.set_ev_offset)'
    elif any(r['name'].split('.', 1)[0] in ('env', 'camera', 'face') or r['name'] == 'doc.load_face' for r in rows):
        return f'{what} holds character rows only (no env, camera, face or doc.load_face rows: the face is the state)'
    return None


def row_problems(row):
    """[] when row is a row of P26a's target table P25 can use, on top of TargetTable's own checks (P26a part 3,
    runner/r3a_target_table.py): person_id, face {library, face_id, face_state_sha256}, recipe_sha256, state_file
    {path (relative to the block folder, no '..'), sha256 == face_state_sha256}, character rows (the skin and eyes
    calls: no env, camera, face or doc.load_face row), env rows (env.* or camera.set_white_balance from r3a_target.env_rows;
    P25 never runs them), refs, refs_sha256;
    no face_edits and no target_face_sha256 (full-episode targets only)."""
    if not isinstance(row, dict):
        return ['a target row is an object']
    missing = [k for k in ROW_KEYS if k not in row]
    if missing:
        return [f'a target row holds {", ".join(missing)}']
    out = []
    bad = [k for k in ROW_REFUSED_KEYS if k in row]
    if bad:
        out.append(f'full-episode targets only: no {", ".join(bad)}')
    if not (isinstance(row['person_id'], str) and row['person_id']):
        out.append('person_id is a non-empty string')
    f = row['face']
    if not (isinstance(f, dict) and set(f) == {'library', 'face_id', 'face_state_sha256'}
            and isinstance(f['library'], str) and f['library'] and isinstance(f['face_id'], str) and f['face_id']
            and _hex64(f['face_state_sha256'])):
        out.append('face is {library, face_id, face_state_sha256}')
    if not _hex64(row['recipe_sha256']):
        out.append('recipe_sha256 is a sha256 hex string')
    sf = row['state_file']
    if not (isinstance(sf, dict) and set(sf) == {'path', 'sha256'} and isinstance(sf['path'], str) and sf['path']
            and not os.path.isabs(sf['path']) and '..' not in sf['path'].replace('\\', '/').split('/')
            and _hex64(sf['sha256'])):
        out.append('state_file is {path (inside the block folder), sha256}')
    elif isinstance(f, dict) and sf['sha256'] != f.get('face_state_sha256'):
        out.append('state_file.sha256 is the face\'s face_state_sha256')
    for key, env_only in (('character', False), ('env', True)):
        why = _rows_problem(row[key], key, env_only)
        if why:
            out.append(why)
    if not (isinstance(row['refs'], list) and all(isinstance(r, dict) and _hex64(r.get('image_sha256'))
                                                  for r in row['refs'])):
        out.append('refs is a list of objects with image_sha256')
    if not _hex64(row['refs_sha256']):
        out.append('refs_sha256 is a sha256 hex string')
    return out


def bundle_of(row, registry):
    """The final step's target bundle (TARGET_KEYS) of a checked row and TargetTable.registry(row) (P26a part 3: the
    R3aFaceAuthority registry entry {face_id: {path, sha256, block, recipe_sha256}}): the face the target loads and
    the character rows it is built with. The row's env rows are not in it (the eval shot defines the whole env).
    ValueError when the registry is not the row's face's."""
    f = row['face']
    ent = registry.get(f['face_id']) if isinstance(registry, dict) and len(registry) == 1 else None
    if not (isinstance(ent, dict) and ent.get('sha256') == f['face_state_sha256']
            and ent.get('recipe_sha256') == row['recipe_sha256']):
        raise ValueError('the registry entry is not the row\'s face')
    return {'library': f['library'], 'face_id': f['face_id'], 'face_state_sha256': f['face_state_sha256'],
            'state_path': ent.get('path'), 'block': ent.get('block'), 'recipe_sha256': row['recipe_sha256'],
            'person_id': row['person_id'], 'character': copy.deepcopy(row['character'])}


def target_problems(target):
    """[] when target is a bundle_of() bundle (the 'final' message's target)."""
    if not isinstance(target, dict) or set(target) != set(TARGET_KEYS):
        return [f'the target holds exactly {TARGET_KEYS}']
    out = []
    for k in ('library', 'face_id', 'block', 'person_id'):
        if not (isinstance(target[k], str) and target[k]):
            out.append(f'{k} is a non-empty string')
    for k in ('face_state_sha256', 'recipe_sha256'):
        if not _hex64(target[k]):
            out.append(f'{k} is a sha256 hex string')
    if not (isinstance(target['state_path'], str) and os.path.isabs(target['state_path'])):
        out.append('state_path is an absolute path')
    why = _rows_problem(target['character'], 'character', False)
    if why:
        out.append(why)
    return out


def r3a_authority_class():
    """runner/r3a_faces.py's R3aFaceAuthority (P26a part 2, on main since 86f0983), loaded by path as r3a_faces in the
    episode process (backend is imported there first)."""
    import importlib.util
    import sys
    m = sys.modules.get('r3a_faces')
    if m is None:
        spec = importlib.util.spec_from_file_location(
            'r3a_faces', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'r3a_faces.py'))
        m = importlib.util.module_from_spec(spec)
        sys.modules['r3a_faces'] = m
        try:
            spec.loader.exec_module(m)
        except BaseException:
            sys.modules.pop('r3a_faces', None)
            raise
    return m.authority_class()


def target_authority(live, target, r3a, dev_class=None):
    """The face authority the target is built with: always an R3aFaceAuthority with that one face registered (the
    coordinator's rebuild step 1; the bundle's state file, sha, block and recipe), on the live authority's lib and
    e2out. On an R3a live authority (it has r3a_faces): its class, gates and screening. In mode 'r3a' any other live
    authority is refused (HarnessFault 'target_authority'). In a dev run: dev_class() ungated, screening=True. The
    authority refusing our input is HarnessFault 'target_authority'. dev_class: r3a_authority_class unless given."""
    ent = {'path': target['state_path'], 'sha256': target['face_state_sha256'], 'block': target['block'],
           'recipe_sha256': target['recipe_sha256']}
    if isinstance(getattr(live, 'r3a_faces', None), dict):
        cls, gates, screening = type(live), getattr(live, 'r3a_gates', None), getattr(live, 'r3a_screening', False)
    elif r3a:
        raise HarnessFault('target_authority')
    else:
        cls, gates, screening = None, None, True
    try:
        cls = (dev_class or r3a_authority_class)() if cls is None else cls
        return cls(faces={target['face_id']: ent}, gates=gates, screening=bool(screening), lib=live.lib,
                   e2out=live.e2out)
    except Exception:                            # noqa: BLE001 - the authority refuses our input: never the model's
        raise HarnessFault('target_authority') from None


# ------------------------------------------------------------------------------------------------ final
CORE_KEYS = ('face_W', 'face_rest32', 'face', 'gen', 'spec_keys', 'meshes', 'materials', 'parts', 'tint_attrs',
             'mask_source')


def core_digests(d):
    """The character's part of digests() (env and camera are never in them: SHOT_PARTS)."""
    d = d if isinstance(d, dict) else {}
    return {k: copy.deepcopy(d.get(k)) for k in CORE_KEYS if k in d}


def recheck(pair, ep, B):
    """verify_replay's tests 2-4 again, byte-exact (the pair's program, scene key and digests against the live
    server's and against the rebuild's own reply), and test 5 (the pair's face key is the face_rest32 digest).
    None, or the first test that fails."""
    live_prog = ep.server.doc.program(B.SD.CHAR_NS)
    if pair.program() != live_prog or (pair.rb is not None and pair.rb.get('program') != live_prog):
        return 'program'
    if pair.scene_key() != ep.server.scene.key():
        return 'scene'
    dig = getattr(ep.backend, 'digests', None)
    mine, theirs = (dig() if callable(dig) else None), pair.digests()
    if mine != theirs or (pair.rb is not None and pair.rb.get('digests') != theirs):
        return 'digests'
    if not isinstance(theirs, dict) or pair.face_key() != theirs.get('face_rest32'):
        return 'face_key'
    return None


def guard_of(pair, B, r3a):
    """The submit guard on the rebuilt scene: 'not_for_training' (the digests carry NOT_FOR_TRAINING_KEY; every mode)
    or, in mode 'r3a', 'r3a_op' (a face.fit_measured or face.start_from row in the program: a second fence behind
    the call-time refusal; dev runs start Sim2 tasks from face.start_from)."""
    if B.NOT_FOR_TRAINING_KEY in (pair.digests() or {}):
        return 'not_for_training'
    if r3a and any(n in R3A_GUARD_CALLS for n, _ in pair.program()):
        return 'r3a_op'
    return None


def _copy_front(ep, file):
    """The front file copied into the runner-only folder of the live session root (0700), for the runner to read."""
    root = ep.server.dirs()['root']
    d = os.path.join(root, FINAL_DIR)
    os.makedirs(d, mode=0o700, exist_ok=True)
    if os.path.islink(d) or os.path.realpath(d) != os.path.join(os.path.realpath(root), FINAL_DIR):
        raise FinalFault('final_dir')
    if not isinstance(file, str) or os.path.islink(file) or not os.path.isfile(file):
        raise FinalFault('front_file')
    dst = os.path.join(d, FRONT_NAME)
    if os.path.lexists(dst):
        raise FinalFault('front_exists')
    shutil.copyfile(file, dst)
    return dst


def msg_problems(msg):
    out = []
    if msg.get('kind') not in KINDS:
        out.append('kind')
    if not isinstance(msg.get('same'), bool):
        out.append('same')
    t = msg.get('target')
    if msg.get('kind') == 'full' and target_problems(t):
        out.append('target')
    if msg.get('kind') != 'full' and t is not None:
        out.append('target_for_small')
    es = msg.get('eval_shot')
    if not (isinstance(es, dict) and set(es) == {'path', 'sha256'} and isinstance(es['path'], str)
            and isinstance(es['sha256'], str)):
        out.append('eval_shot')
    if msg.get('look_mode') not in LOOK_MODES:
        out.append('look_mode')
    if msg.get('mode') not in MODES:
        out.append('mode')
    st = msg.get('start')                # sha256 None: a start with no library face (the topo template's; laptop
    #                                      tests only: mode 'r3a' refuses it, decision 6, 17 Nov)
    if st is not None and not (isinstance(st, dict) and (_hex64(st.get('sha256')) or (
            st.get('sha256') is None and msg.get('mode') != 'r3a')) and _hex64(st.get('rows_sha256'))):
        out.append('start')
    return out


LOOK_MODES = ('neutral', 'measured')
MODES = ('r3a', 'dev')


def run_final(ep, holder, msg, B, S, R, start_time, need_pair):
    """The 'final' op (see the module docstring). msg: {kind, same, target (full only), eval_shot {path, sha256},
    look_mode, mode}. R: runner/reward.py. need_pair: a submit that said same must have kept a pair (the real world).
    Returns the reply (JSON values only, no worker text). Faults are statuses: 'infra' (the episode is void) and
    'harness' (our input is wrong: the run stops), with a kind."""
    if holder.final is not None:
        raise RuntimeError('final runs once per episode')
    bad = msg_problems(msg)
    if bad:
        raise ValueError(f'final: malformed message ({", ".join(bad)})')
    kind, same, target = msg['kind'], msg['same'], msg.get('target')
    reply = {'version': VERSION, 'status': None, 'fault': None, 'differs_in': None, 'guard': None, 'front': None,
             'front_why': None, 'shot_sha256': None, 'recovered_renders': 0, 'pair_worker': None, 'priv': None,
             'n_rebuilds': holder.n_rebuilds}
    holder.final = reply
    pair = holder.pair
    t = None
    try:
        if pair is not None:
            reply['pair_worker'] = pair.ident(start_time)
        start_check(holder, pair, msg.get('start'))     # the start-rows ruling: ours before any verdict
        if same is not True:
            reply.update(status='differs', differs_in='submit', front_why='differs')
            return reply
        if pair is None:
            if need_pair:
                raise FinalFault('no_pair')
            reply.update(status='no_pair', front_why='no_pair')
            return reply
        why = recheck(pair, ep, B)
        if why is not None:                  # the submit said same; a later difference is not the model's
            raise FinalFault(f'recheck_{why}')
        g = guard_of(pair, B, msg['mode'] == 'r3a')
        if g is not None:
            reply.update(status='guard', guard=g, front_why='guard')
            return reply
        if pair.worker is None:
            raise FinalFault('no_worker')
        shot, shot_sha = load_eval_shot(msg['eval_shot']['path'], msg['eval_shot']['sha256'])
        reply['shot_sha256'] = shot_sha
        before = core_digests(pair.digests())
        rows = shot['env_rows'] + shot['camera_rows']
        pair.reset_shot()                    # item 4 / decision 3: env and camera are the server default,
        pair.apply_rows(rows, 'eval_shot')   # then the eval shot's (its explicit fixed front camera included)
        record = shot['shot_record']
        if kind == 'full':                   # the target first: the candidate replays its camera, EV and white balance
            t = pair.build_target(target, ep, msg['mode'] == 'r3a')
            t.reset_shot()
            t.apply_rows(rows, 'eval_shot_target')
            if t.shot_state() != pair.shot_state():
                raise HarnessFault('shot_state')
            try:
                tfile, tsize, tshot, n = t.render_front(record)
            except pair.refused:
                raise HarnessFault('target_render_refused') from None
            reply['recovered_renders'] += n
            t_recovered = n
            if tsize != FRONT_SIZE:
                raise FinalFault('target_size')
            record = tshot
        cand = None
        try:
            file, size, cshot, n = pair.render_front(record)
            reply['recovered_renders'] += n
            if size != FRONT_SIZE:
                raise FinalFault('front_size')
            reply['front'] = {'path': _copy_front(ep, file), 'size': size}
            cand = (file, size, cshot)
        except pair.refused:
            reply['front_why'] = 'refused'
        if core_digests(pair.digests()) != before:
            raise FinalFault('post_check')
        if kind == 'full':
            try:
                reply['priv'] = reward_parts(ep, holder, pair, t, cand, (tfile, tsize, tshot), R, msg['look_mode'])
            except FinalFault as e:          # 30 Nov: an unmeasured target after a retried render is a render fault
                k = target_fault(e.kind, t_recovered)
                if k == e.kind:
                    raise
                raise FinalFault(k) from None
        reply['status'] = 'ok'
        return reply
    except HarnessFault as e:
        reply.update(status='harness', fault=e.kind, front=None, priv=None)
        return reply
    except FinalFault as e:
        reply.update(status='infra', fault=e.kind, front=None, priv=None)
        return reply
    finally:
        if t is not None:
            t.close()
        if pair is not None:
            pair.close()
        holder.pair = None


def _finite_rest(rest, nh):
    """A head rest (N, 3) of at least nh rows whose first nh rows are finite numbers."""
    import numpy as np
    try:
        a = np.asarray(rest, np.float64)
    except (TypeError, ValueError):
        return False
    return a.ndim == 2 and a.shape[1] == 3 and a.shape[0] >= nh and bool(np.isfinite(a[:nh]).all())


def expr_part(ep):
    """The expression term of a full episode, privileged like the rest of reward_parts: {want, got,
    same_name, d_strength}. want: the pose the person's other photos show (their shot records' own; the main photo
    is neutral), got: the pose of the document at submit (the live episode's cg.expr rows), each None when neutral;
    d_strength: got minus want when both are the same named expression. None when neither side has a pose, so an
    episode without expressions has the reply it had. It is recorded; the reward does not read it yet."""
    b = ep.backend
    pose = getattr(b, 'expr_pose', None)
    got = pose() if callable(pose) else None
    want = None
    for r in list(getattr(b, '_refs', None) or [])[1:]:
        rec = r.get('shot') if isinstance(r, dict) else None
        xp = ((rec.get('expression') or {}) if isinstance(rec, dict) and isinstance(rec.get('expression'), dict)
              else {}).get('pose')
        if xp is not None:
            want = dict(xp)
            break
    if want is None and got is None:
        return None
    same = None if want is None or got is None else want.get('name') == got.get('name')
    d = round(float(got.get('strength', 0.0)) - float(want.get('strength', 0.0)), 4) if same else None
    return {'want': want, 'got': None if got is None else dict(got), 'same_name': same, 'd_strength': d}


def reward_parts(ep, holder, pair, t, cand, timg, R, look_mode):
    """e_start, e_final (R.METRIC) and S_look of a full episode: privileged (the runner's reward_priv only).
    face_fail (NIT 4, ruled 17 Nov 02:2x): 'final_face_none' or 'final_face_nonfinite' when the candidate's own face
    cannot be measured: the model's, so the runner scores the episode R_FAIL (reward.inputs_of: rebuild_ok False).
    A target face that is missing or not finite is HarnessFault('target_face'); a start face that is not finite
    leaves e_start None ('start_face_nonfinite': ours, N1)."""
    out = {'metric': R.METRIC, 'e_start': None, 'e_final': None, 's_look': None, 'look_mode': look_mode,
           'look_regions': None, 'look_target_dropped': None, 'look_cand_refused': None, 'face_fail': None, 'why': []}
    nh = pair.head_slice()
    trest = t.rest()
    if trest is None or not _finite_rest(trest, nh):
        raise HarnessFault('target_face')                   # the target is ours: the run stops
    mask = pair.face_mask(R, nh)
    crest = pair.rest()
    if crest is None:                                       # NIT 4: the model's face cannot be measured
        out['face_fail'] = 'final_face_none'
    elif not _finite_rest(crest, nh):
        out['face_fail'] = 'final_face_nonfinite'
    else:
        out['e_final'] = R.face_p95_mm(crest[:nh], trest[:nh], mask)
    if out['face_fail']:
        out['why'].append(out['face_fail'])
    if holder.start is None:
        out['why'].append(holder.start_why or 'start_face_none')
    else:
        srest = ep.backend.face.rest64(holder.start)
        if _finite_rest(srest, nh):
            out['e_start'] = R.face_p95_mm(srest[:nh], trest[:nh], mask)
        else:
            out['why'].append('start_face_nonfinite')
    xp = expr_part(ep)                       # expressions: only when a photo or the build has one
    if xp is not None:
        out['expr'] = xp
    if look_mode == 'neutral':               # ruling 4's fallback: s_look = 0, like s_hair
        out['s_look'] = 0.0
        return out
    if cand is None:                          # a refused candidate front: every region the target passes scores worst
        out['why'].append('look_no_render')
    out.update(look_compare(lambda im, a, b, r: pair.compare(ep, im, a, b, r), look_image(*timg),
                            None if cand is None else look_image(*cand), R))
    return out
