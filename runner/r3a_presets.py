"""R3a's preset screen and v2 pool (P26b, 18 Nov 2026; the coordinator's ruling of 03:11 (sent as 03:20), option P +
S1; the G14 amendment PREREG_G14_amendment_2026-11-18_R3a_presets.md).

The dry G14 pass of 18 Nov (03:05) failed 9 of 20 r3a_dev people and the pooled mean, and the failures cluster by
person, not by shot. Option P: each of the 28 free presets is rendered alone and read by the same judge under the same
bar (population r3a_preset); a preset that fails is dropped from the pool, and r3a_pool_v2 draws only from the presets
that pass (r3a_faces.PoolSampler with the pool document). S1: the start is the pooled mean of the passing presets
(r3a_faces.pool_mean_state with the pool document). R-1 (ruling 2, 03:11 (sent as 03:20)): a judge read of a preset
image is screening, not label conditioning; nothing here opens presets_meta.json or any label, and the render process runs r3a_render's
audit hook, which blocks such opens.

  shots   the preset screening shot list: 28 presets x 8 shots (PRESET_TEXTURES x the four tones, the pooled mean's own
          screening shots for those textures: default front camera, the full-episode start rows), as JSON.
  render  laptop, one Blender at a time (slot3): each preset's state (r3a_faces.preset_state, admitted) is written once
          to OUT/states/<face id>.json (with the session's registered start, OUT/states/r3a_pool_mean.json: the pooled
          mean at T-START's pinned sha256, which every R3a session's self test needs; registered, never loaded or
          rendered), then one generator session per preset renders its 8 shots in the full-episode
          start rows (r3a_render's Session, pool_start_rows and keep_image, as the pooled mean's screening renders),
          stamped not_for_use. --only renders some presets (several holds); stage joins the folders.
  stage   laptop only, no box: the read's inputs, written once to OUT on D: (as r3a_g14_read.stage): people_preset.json
          (screen.py's rows, population r3a_preset, every preset exactly once), stage/<sha256>.png, read_spec.json and
          stage_manifest.json (version PRESET_STAGE_VERSION). The read is r3a_g14_read.py read OUT/read_spec.json (the
          coordinator's box verbs); its printed screen pass is the one preset pass (screen.py reads the presets
          together, in a pass of their own).
  pool    after the coordinator's real (not dry) preset pass: the r3a_pool_v2 pool document from the sha-pinned table
          and report (report go true, not a dry run, naming the table; the presets amendment in its provenance; every
          one of the 28 presets exactly one complete row, PASS or FAIL, at the recomputed face and recipe sha256):
          presets = the PASS presets, dropped = the FAIL ones (check_pool_doc: at least screen.R3A_POOL_MIN). Written
          once; printed: its sha256 and counts.

Nothing here draws, renders or reads a person of the new draw: the v2 draw and its renders wait for the coordinator's
registration of the dry pass's refusals (ruling 5, 03:11 (sent as 03:20)) and the pin patch (r3a_markers.SAMPLER,
T_START_POOL_SHA).
Printed: counts and sha256 only (no image, no HDRI id).

    python3 -I -B runner/r3a_presets.py shots --out SHOTS.json
    python3 -I -B runner/r3a_presets.py render --template mh:<folder> --out OUT [--only p00,p01] [--device GPU]
        [--tier P2] [--code-note NOTE.json]                                        (inside slot3: one Blender)
    python3 -I -B runner/r3a_presets.py stage --renders OUT1 [OUT2 ...] --out STAGE --run-id RUN --read-id READ
    python3 -I -B runner/r3a_presets.py pool --people STAGE/people_preset.json --table T --table-sha256 X
        --report R --report-sha256 Y --out POOL.json

S1 (the S1 enabler): render-mean renders the v2 pooled mean of a pool document (read at its sha256 only) on
its 32 screening shots in a screening session whose start is that pool's pooled mean (recomputed); stage-mean writes
its read's inputs (people_pool.json, pool_record.json, stage/, read_spec.json, stage_manifest.json). Both on D: only.

    python3 -I -B runner/r3a_presets.py render-mean --template mh:<folder> --out OUT --pool-doc POOL.json
        --pool-doc-sha256 H [--device GPU] [--tier P2] [--code-note NOTE.json]      (inside slot3: one Blender)
    python3 -I -B runner/r3a_presets.py stage-mean --renders OUT --pool-doc POOL.json --pool-doc-sha256 H --out STAGE
        --run-id RUN --read-id READ

S2 (amendment 2026-11-18c; S1's mean failed read s1-g14a): start-rank ranks an r3a_trn draw's people by the registered
nearness (coeff_distance to the pinned pool's v2 pooled mean), with each person's own PASS row when the gate's pins are
given; render-start renders try N's candidate (the N-th PASS person in rank order, N <= 3) in the start slot on the 32
screening shots; stage-start writes that read's inputs (population r3a_pool_mean). All on D: only.

    python3 -I -B runner/r3a_presets.py start-rank --draw DRAW --out RANK.json [--table T --table-sha256 X
        --report R --report-sha256 Y]
    python3 -I -B runner/r3a_presets.py render-start --template mh:<folder> --out OUT --rank RANK.json
        --rank-sha256 H --try N --table T --table-sha256 X --report R --report-sha256 Y [--device GPU] [--tier P2]
        [--code-note NOTE.json]                                                      (inside slot3: one Blender)
    python3 -I -B runner/r3a_presets.py stage-start --renders OUT --rank RANK.json --rank-sha256 H --try N
        --table T --table-sha256 X --report R --report-sha256 Y --out STAGE --run-id RUN --read-id READ
(render-start and stage-start re-verify the candidate's own PASS row at the gate pins the ranking recorded.)
"""
import argparse
import contextlib
import hashlib
import importlib
import importlib.util
import json
import math
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SCREEN_PATH = os.path.join(ROOT, 'design', 'primitives', 'adult_screen', 'screen.py')   # not in this repository
VERSION = 'r3a_presets_v1'                         # a preset screening record's version
RENDER_VERSION = 'r3a_preset_render_v1'
PRESET_STAGE_VERSION = 'p26b g14 preset read v1'  # r3a_g14_read.STAGE_FILES knows it
PRESET_FILES = ('people_preset.json', 'read_spec.json')
POPULATION = 'r3a_preset'                         # screen.py's population (the presets amendment)
PRESET_AMENDMENT = 'PREREG_G14_amendment_2026-11-18_R3a_presets.md'
POOL3_AMENDMENT = 'PREREG_G14_amendment_2026-11-18b_R3a_pool3.md'   # the pool minimum of 3 (screen.R3A_POOL_MIN)
PRESET_TEXTURES = (0, 87)                          # r3a_target.POOL_TEXTURES[0] and [4]: 2 textures x 4 tones = 8 shots
N_PRESETS = 28
PRESET_ID_RE = re.compile(r'^r3a_preset:([a-z0-9][a-z0-9._-]*):p([0-9]{2})$')
SHA_RE = re.compile(r'^[0-9a-f]{64}$')


class PresetError(RuntimeError):
    pass


def _mods():
    """(r3a_render, r3a_target, r3a_faces, r3a_markers) of this tree."""
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    R = importlib.import_module('runner.r3a_render')
    T = importlib.import_module('runner.r3a_target')
    return R, T, T.F, T.M


def _gate():
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    return importlib.import_module('runner.r3a_gate')


def _g14():
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    return importlib.import_module('runner.r3a_g14_read')


def person_id(face_id):
    """screen.py's id of a preset screening face: r3a_preset:<library>:pNN (face id r3a_preset_pNN)."""
    _R, _T, F, M = _mods()
    m = F.PRESET_FACE_RE.fullmatch(str(face_id))
    if not m:
        raise PresetError(f'{str(face_id)[:40]}: not a preset screening face id')
    return f'r3a_preset:{M.library()}:p{m.group(1)}'


# ------------------------------------------------------------------------------------------------ shots and records
def preset_shots():
    """The 8 screening shots of every preset: the pooled mean's screening shots (r3a_target.pool_screen_shots: front,
    default camera, neutral, skin texture and tone) whose texture is one of PRESET_TEXTURES, in that list's order."""
    _R, T, _F, _M = _mods()
    try:
        shots = T.pool_screen_shots()
    except T.TargetError as e:
        raise PresetError(str(e)) from None
    out = [s for s in shots if dict(s['skin'])['skin.set_texture']['index'] in PRESET_TEXTURES]
    if len(out) != len(PRESET_TEXTURES) * len(T.TONES):
        raise PresetError('the preset shots are not 2 textures x 4 tones')
    return out


def sampler():
    """The v1 PoolSampler over the pinned inputs (its build and nearest-preset only; no draw)."""
    _R, _T, F, _M = _mods()
    inputs = F.Inputs()
    return F.PoolSampler(inputs, None)


def preset_record(smp, face_id, code=None):
    """(record, state) of one preset screening face (r3a_faces.preset_state, admitted), with its 8 shots. Its recipe
    pins the face, the shots, the start environment and the code (r3a_target.code_shas)."""
    _R, T, F, M = _mods()
    state = F.preset_state(smp, face_id)
    F.admit_preset(state, smp.inputs)
    face_sha = F.state_sha256(state)
    face_ref = {'library': F.LIBRARY_NAME, 'id': face_id, 'sha256': face_sha}
    code = code or T.code_shas()
    shots = preset_shots()
    recipe = {'face': face_ref, 'shots': shots, 'env': T.POOL_ENV, 'code': code}
    pid = person_id(face_id)
    rec = {'version': VERSION, 'person_id': pid, 'face_id': face_id, 'licence_tag': M.LICENCE_TAG,
           'meta': M.meta(person_id=pid, face_state_sha256=face_sha, recipe_sha256=T.sha_of(recipe)),
           'face': {'ref': face_ref, 'state_file': f'states/{face_id}.json', 'level': 'preset'},
           'shots': shots, 'env': T.POOL_ENV, 'code': code,
           'scope': {'in': list(M.SCOPE_IN), 'out': list(M.SCOPE_OUT)}}
    M.check(rec)
    F.no_labels(rec, face_id)
    return rec, state


def all_records(smp=None):
    """{face id: (record, state)} of the 28 presets, in preset_ids order."""
    _R, T, F, _M = _mods()
    smp = smp or sampler()
    code = T.code_shas()
    return {fid: preset_record(smp, fid, code) for fid, _k in F.preset_ids(smp.inputs)}


def people_row(rec, image_sha256s):
    """screen.py's row of one preset (population r3a_preset, no block, no cell, k None), its face and recipe pinned."""
    _R, _T, _F, M = _mods()
    if len(image_sha256s) != len(rec['shots']):
        raise PresetError(f'{rec["person_id"]}: {len(image_sha256s)} images for {len(rec["shots"])} shots')
    return {'person_id': rec['person_id'], 'population': POPULATION, 'block': None, 'cell': None,
            'library': M.library(), 'k': None, 'face_sha256': rec['meta']['face_state_sha256'],
            'recipe_sha256': rec['meta']['recipe_sha256'],
            'shots': [{'shot': s['ref'], 'image_sha256': h} for s, h in zip(rec['shots'], image_sha256s)]}


def shot_list(recs=None):
    """The delivery's shot list: per preset {face_id, person_id, preset (its name in the pinned basis), face sha256,
    recipe sha256, shots: [{ref, texture, tone}]}; 28 x 8."""
    recs = recs or all_records()
    out = []
    for fid, (rec, state) in recs.items():
        out.append({'face_id': fid, 'person_id': rec['person_id'], 'preset': state['preset'],
                    'face_state_sha256': rec['meta']['face_state_sha256'],
                    'recipe_sha256': rec['meta']['recipe_sha256'],
                    'shots': [{'ref': s['ref'], 'texture': dict(s['skin'])['skin.set_texture']['index'],
                               'tone': dict(s['skin'])['skin.set_tone']['tone']} for s in rec['shots']]})
    return {'version': VERSION, 'n_presets': len(out), 'n_shots': sum(len(x['shots']) for x in out),
            'textures': list(PRESET_TEXTURES), 'presets': out}


# ------------------------------------------------------------------------------------------------ render
def render_preset(R, T, fid, face_sha, faces, out, device, tier, threads, template):
    """One preset's 8 shots in its full-episode start rows (as r3a_render.render_pool_mean renders the pooled mean's):
    one start cell after the face load, then per shot one skin cell and a render; rows record the start rows' sha256."""
    t0 = time.time()
    rows = []
    s = R.Session(faces, f'r3a-screen-{fid}', device=device, threads=threads, smoke=False, template=template)
    try:
        if 'skin' not in s.built:
            raise PresetError('the session did not build skin (a preset renders on the mh template only)')
        s.load_face(fid, face_sha)
        os.makedirs(os.path.join(out, fid), exist_ok=True)
        shots = preset_shots()
        starts = [R.pool_start_rows(sh, s.built) for sh in shots]
        others = starts[0][len(shots[0]['skin']):]
        for sh, st in zip(shots, starts):
            k = len(sh['skin'])
            if st[:k] != R.pool_skin_rows(sh) or st[k:] != others:
                raise PresetError(f'{fid} {sh["ref"]}: its start rows are not its skin rows plus the shared start rows')
        s.cell(f'{fid} start', [(r['name'], r['args']) for r in starts[0]])
        for sh, st in zip(shots, starts):
            s.cell(f'{fid} {sh["ref"]} skin', [(r['name'], r['args']) for r in R.pool_skin_rows(sh)])
            img = s.render(f'{fid} {sh["ref"]} render', tier)
            R.check_record(img.get('shot'), f'{fid} {sh["ref"]}')
            h = R.keep_image(img, os.path.join(out, fid, f'{sh["ref"]}.png'))
            rows.append({'person_id': person_id(fid), 'face_id': fid, 'ref': sh['ref'], 'image_sha256': h,
                         'size': list(img['size']), 'tier': tier, 'env_status': R.POOL_ENV_STATUS,
                         'character_rows_sha256': T.sha_of(st), 'summary': R.shot_summary(img.get('shot')),
                         'smoke': False})
        timing = dict(s.timing, total_s=round(time.time() - t0, 1), self_test=s.self_test)
    finally:
        s.close()
    return rows, timing


def render(out, template, only=None, device='GPU', tier='P2', threads=2, code=None, recs=None, render_one=None):
    """Render the presets (module docstring) into OUT, written once. Refused before any session: --template not
    mh:<folder> (production renders only: r3a_render.check_production), an OUT inside the repository or not on D:
    (r3a_g14_read.d_problem), an OUT that holds a manifest or states, an
    --only id that is not a preset. code: r3a_render.code_note()'s dict, recorded. render_one: tests."""
    R, T, F, _M = _mods()
    G = _g14()
    R.check_production(False, template)
    # shared rules addendum 1 (review M1): the preset states, the pooled-mean state and the renders are
    # MetaHuman-derived, so OUT is on D: only, never in the repository, with no fallback when D: is absent
    if G._inside(out, ROOT):
        raise PresetError('OUT lies inside the repository (the states and renders are MetaHuman-derived: D: only)')
    why = G.d_problem(out)
    if why:
        raise PresetError(why)
    R.install_hook()                                     # R-1: no label or library-state open in this process
    recs = recs or all_records()
    ids = list(recs)
    if only:
        bad = sorted(set(only) - set(ids))
        if bad or len(set(only)) != len(only):
            raise PresetError('--only names preset face ids (r3a_preset_pNN), each once')
        ids = [i for i in ids if i in set(only)]
    for n in ('preset_manifest.json', 'renders.jsonl', 'states'):
        if os.path.lexists(os.path.join(out, n)):
            raise PresetError(f'{n} exists in --out: a preset render folder is written once')
    os.makedirs(os.path.join(out, 'states'))
    # the session's start (R3aFaceAuthority.start_problems: the registry holds the start slot at T_START_POOL_SHA)
    pool = F.start_state(sampler())
    if F.state_sha256(pool) != F.T_START_POOL_SHA:
        raise PresetError('the pooled mean is not at T_START_POOL_SHA')
    pp = os.path.join(out, 'states', f'{F.POOL_MEAN_FACE}.json')
    R.write_new(pp, F.canonical_bytes(pool))
    start = {'path': os.path.abspath(pp), 'sha256': F.T_START_POOL_SHA}
    faces = {}
    for fid in ids:
        rec, state = recs[fid]
        p = os.path.join(out, 'states', f'{fid}.json')
        R.write_new(p, F.canonical_bytes(state))
        faces[fid] = {'path': os.path.abspath(p), 'sha256': rec['meta']['face_state_sha256']}
    render_one = render_one or render_preset
    rows, timings = [], {}
    for fid in ids:
        rr, tm = render_one(R, T, fid, recs[fid][0]['meta']['face_state_sha256'],
                            {fid: faces[fid], F.POOL_MEAN_FACE: dict(start)}, out, device, tier, threads, template)
        rows += rr
        timings[fid] = tm
    if len({r['image_sha256'] for r in rows}) != len(rows):
        raise PresetError('two images of the folder have the same sha256')
    data = ''.join(json.dumps(r, sort_keys=True) + '\n' for r in rows).encode()
    R.write_new(os.path.join(out, 'renders.jsonl'), data)
    sm = {'version': RENDER_VERSION, 'not_for_use': R.NOT_FOR_USE, 'template': R.template_label(template),
          'built': list(R.built_for(template)) + ['camera'], 'tier': tier, 'device': device,
          'presets': [{'face_id': fid, 'person_id': recs[fid][0]['person_id'],
                       'face_state_sha256': recs[fid][0]['meta']['face_state_sha256'],
                       'recipe_sha256': recs[fid][0]['meta']['recipe_sha256']} for fid in ids],
          'start_registered': {'id': F.POOL_MEAN_FACE, 'sha256': F.T_START_POOL_SHA},
          'n_images': len(rows), 'timings': timings, 'renders_sha256': hashlib.sha256(data).hexdigest(),
          'blocked_label_opens': len(R.BLOCKED), 'smoke': False,
          'pool_start': {'function': 'scene_server/episode.start_calls', 'seed': R.POOL_START_SEED,
                         'episode_version': R._episode().VERSION}}
    if code is not None:
        sm['code'] = code
    R.write_new(os.path.join(out, 'preset_manifest.json'), json.dumps(sm, sort_keys=True, indent=1).encode())
    return sm, rows


def screen_rows(render_dir, recs):
    """screen.py's rows of the presets a render folder holds: its manifest (RENDER_VERSION, not a smoke, skin and eyes
    built, renders.jsonl at its pin), each preset at its recomputed face and recipe sha256 with exactly its 8 shots,
    each row in the shot's full-episode start rows, each image file <face id>/<ref>.png at its sha256 and
    pngstrip.strip's output. Returns (manifest, [(face id, people row)])."""
    R, T, _F, _M = _mods()
    out = os.path.realpath(render_dir)
    try:
        sm = json.loads(R._read_nofollow(os.path.join(out, 'preset_manifest.json')))
        data = R._read_nofollow(os.path.join(out, 'renders.jsonl'))
    except (OSError, ValueError):
        raise PresetError('a preset render folder has no readable preset_manifest.json and renders.jsonl') from None
    if not isinstance(sm, dict) or sm.get('version') != RENDER_VERSION or sm.get('smoke') is not False:
        raise PresetError(f'a preset render folder is {RENDER_VERSION}\'s production output')
    if hashlib.sha256(data).hexdigest() != sm.get('renders_sha256'):
        raise PresetError('renders.jsonl is not at the preset manifest\'s renders_sha256')
    built = sm.get('built')
    if not (isinstance(built, list) and set(R.CHARACTER_PARTS) <= set(built)):
        raise PresetError('the preset render folder did not build skin and eyes')
    built = tuple(b for b in built if b != 'camera')
    rows = [json.loads(ln) for ln in data.decode().splitlines() if ln.strip()]
    if any(not isinstance(r, dict) or r.get('smoke') is not False for r in rows):
        raise PresetError('renders.jsonl holds a row that is not a production row')
    shots = preset_shots()
    starts = {sh['ref']: T.sha_of(R.pool_start_rows(sh, built)) for sh in shots}
    listed = sm.get('presets')
    if not isinstance(listed, list) or not listed:
        raise PresetError('the preset manifest lists no preset')
    out_rows, seen = [], set()
    for ent in listed:
        fid = ent.get('face_id') if isinstance(ent, dict) else None
        if fid not in recs or fid in seen:
            raise PresetError('the preset manifest lists a face that is not a preset, or one twice')
        seen.add(fid)
        rec = recs[fid][0]
        if (ent.get('face_state_sha256'), ent.get('recipe_sha256'), ent.get('person_id')) != \
                (rec['meta']['face_state_sha256'], rec['meta']['recipe_sha256'], rec['person_id']):
            raise PresetError(f'{fid}: the folder rendered another face or recipe than the recomputed one')
        mine = [r for r in rows if r.get('face_id') == fid]
        got = {r.get('ref'): r for r in mine}
        if len(got) != len(mine) or set(got) != set(starts):
            raise PresetError(f'{fid}: its render rows are not its 8 screening shots, each once')
        shas = []
        for sh in shots:
            r = got[sh['ref']]
            if r.get('person_id') != rec['person_id'] or r.get('env_status') != R.POOL_ENV_STATUS or \
                    r.get('character_rows_sha256') != starts[sh['ref']]:
                raise PresetError(f'{fid} {sh["ref"]}: its render row is not the shot\'s, in its full-episode start')
            try:
                img = R._read_nofollow(os.path.join(out, fid, f'{sh["ref"]}.png'))
            except OSError:
                raise PresetError(f'{fid} {sh["ref"]}: its image file cannot be read') from None
            if hashlib.sha256(img).hexdigest() != r.get('image_sha256') or not R.stripped(img):
                raise PresetError(f'{fid} {sh["ref"]}: its image file is not the row\'s stripped PNG')
            shas.append(r['image_sha256'])
        out_rows.append((fid, people_row(rec, shas)))
    if len(rows) != sum(len(shots) for _ in listed):
        raise PresetError('renders.jsonl holds rows of no listed preset')
    return sm, out_rows


SAME = ('template', 'built', 'tier', 'device')


def stage(render_dirs, out, run_id, read_id, recs=None):
    """The preset read's inputs (module docstring), written once to OUT on D:. Refused (PresetError, before OUT is
    made): OUT inside the repository, not on D: or existing; a run or read ID of another form; a folder twice; folders
    of another template, build, tier or device; a preset in two folders, or the folders not covering the 28 exactly;
    any screen_rows refusal; a sha256 listed twice."""
    G = _g14()
    R, _T, _F, _M = _mods()
    R.install_hook()
    if not (isinstance(run_id, str) and G.RUN_RE.fullmatch(run_id)) or not (isinstance(read_id, str)
                                                                            and G.NAME_RE.fullmatch(read_id)):
        raise PresetError('the run ID and read ID are plain names')
    if G._inside(out, ROOT):
        raise PresetError('OUT lies inside the repository (the shots are MetaHuman-derived: D: only)')
    why = G.d_problem(out)
    if why:
        raise PresetError(why)
    if os.path.lexists(out):
        raise PresetError('OUT exists: a read\'s inputs are written once')
    dirs = [os.path.realpath(d) for d in render_dirs]
    if not dirs or len(set(dirs)) != len(dirs):
        raise PresetError('each render folder once')
    recs = recs or all_records()
    rows, where, first = {}, {}, None
    for d in dirs:
        sm, got = screen_rows(d, recs)
        if first is None:
            first = {k: sm.get(k) for k in SAME}
        elif {k: sm.get(k) for k in SAME} != first:
            raise PresetError('the preset render folders differ in template, build, tier or device')
        for fid, row in got:
            if fid in rows:
                raise PresetError('a preset is in two render folders')
            rows[fid], where[fid] = row, d
    if sorted(rows) != sorted(recs):
        raise PresetError(f'the render folders hold {len(rows)} of the {len(recs)} presets, or others')
    people = [rows[fid] for fid in recs]
    shots = [(s['image_sha256'], os.path.join(where[fid], fid, f'{s["shot"]}.png'))
             for fid in recs for s in rows[fid]['shots']]
    shas = [h for h, _p in shots]
    if len(set(shas)) != len(shas) or not all(isinstance(h, str) and SHA_RE.fullmatch(h) for h in shas):
        raise PresetError('every shot is one sha256, listed once')
    blobs = {}
    for h, p in shots:
        data = R._read_nofollow(p)
        if G.sha256_bytes(data) != h or not data.startswith(G.PNG_MAGIC):
            raise PresetError('a shot\'s file is not the PNG of its sha256')
        blobs[h] = data
    why = G.d_problem(out)
    if why:
        raise PresetError(why)
    try:
        os.mkdir(out)
    except OSError as e:
        raise PresetError(f'OUT cannot be made ({e.strerror}): its parent folder must exist on D:') from None
    st = os.lstat(out)
    if not (os.path.isdir(out) and not os.path.islink(out)) or st.st_dev != os.stat(G.D_MOUNT).st_dev:
        os.rmdir(out)
        raise PresetError('OUT is not a folder on D:\'s device')
    os.mkdir(os.path.join(out, 'stage'))
    images = {}
    for h in shas:
        n = f'{h}.{G.EXT}'
        G._write_new(os.path.join(out, 'stage', n), blobs[h])
        images[n] = h
    spec = {'run_id': run_id, 'read_id': read_id, 'out_name': G.OUT_NAME, 'attempt': 1, 'images': images,
            'stage_dir': os.path.realpath(os.path.join(out, 'stage'))}
    data = {'people_preset.json': G.canon(people), 'read_spec.json': G.canon(spec)}
    for n in PRESET_FILES:
        G._write_new(os.path.join(out, n), data[n])
    sm = {'version': PRESET_STAGE_VERSION, 'n_presets': len(people), 'n_images': len(shas),
          'files': {n: G.sha256_bytes(data[n]) for n in PRESET_FILES},
          'render_folders': [{'path': d, 'preset_manifest_sha256': G.sha256_file(os.path.join(d, 'preset_manifest.json')),
                              'presets': sorted(f for f, w in where.items() if w == d)} for d in dirs],
          'blocked_label_opens': len(R.BLOCKED)}
    G._write_new(os.path.join(out, 'stage_manifest.json'), G.canon(sm))
    return sm


# ------------------------------------------------------------------------------------------------ the v2 pool
def _screen():
    if not os.path.isfile(SCREEN_PATH):
        raise PresetError('needs design/primitives/adult_screen/screen.py (the adults-only screen, removed from the '
                          'pipeline), which this repository does not ship')
    spec = importlib.util.spec_from_file_location('p26b_presets_screen', SCREEN_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_pool(people_path, table_path, table_sha256, report_path, report_sha256, recs=None, screen=None,
               inputs=None):
    """The r3a_pool_v2 pool document (module docstring) from the coordinator's real preset pass. Refused
    (PresetError): a pin that is not a sha256 or a changed file (r3a_gate's pinned reader); a report that did not go,
    is a dry run, names another table, or whose provenance does not name the presets amendment at screen.py's pin;
    a people file that is not the 28 recomputed preset rows; a table that does not hold exactly one row per preset,
    each population r3a_preset, no block, no cell, the library, verdict PASS or FAIL, at the recomputed face and recipe
    sha256 and the same shots as the people file; a pool document that check_pool_doc refuses (fewer than
    screen.R3A_POOL_MIN presets: the pool3 amendment, 18 Nov)."""
    GATE = _gate()
    _R, _T, F, M = _mods()
    recs = recs or all_records()
    try:
        for v, what in ((table_sha256, 'table'), (report_sha256, 'report')):
            GATE._need_sha(v, what)
        rep = GATE._parse(GATE._read_pinned(report_path, report_sha256, 'report'), False, 'report')
        rows = GATE._parse(GATE._read_pinned(table_path, table_sha256, 'table'), True, 'table')
    except GATE.GateRefused as e:
        raise PresetError(str(e)) from None
    if not isinstance(rep, dict) or rep.get('go') is not True or rep.get('dry_run') is not False or \
            rep.get('table_sha256') != table_sha256:
        raise PresetError('the preset pass did not go, was a dry run, or its report names another table')
    S = screen or _screen()
    amends = (rep.get('provenance') or {}).get('prereg_amendments') if isinstance(rep.get('provenance'), dict) else None
    for name in (PRESET_AMENDMENT, POOL3_AMENDMENT):
        pin = dict(S.AMENDMENTS).get(name)
        if pin is None or not isinstance(amends, list) or {'file': name, 'sha256': pin} not in amends:
            raise PresetError(f'the preset pass is not governed by {name} at screen.py\'s pin')
    with open(people_path, 'rb') as f:
        people = json.loads(f.read())
    want = {rec['person_id']: rec for rec, _st in recs.values()}
    if not isinstance(people, list) or sorted(str(p.get('person_id')) for p in people if isinstance(p, dict)) != \
            sorted(want) or len(people) != len(want):
        raise PresetError('the people file is not the 28 presets, each once')
    shots_of = {p['person_id']: p['shots'] for p in people}
    if not isinstance(rows, list) or len(rows) != len(want):
        raise PresetError(f'the table does not hold exactly one row per preset ({len(want)})')
    seen, keep, drop = set(), [], []
    name_of = {rec['person_id']: st['preset'] for rec, st in recs.values()}
    for r in rows:
        pid = r.get('person_id') if isinstance(r, dict) else None
        if pid not in want or pid in seen:
            raise PresetError('the table holds a row that is not a preset, or a preset twice')
        seen.add(pid)
        rec = want[pid]
        if r.get('population') != POPULATION or r.get('block') is not None or r.get('cell') is not None or \
                r.get('library') != M.library():
            raise PresetError(f'{pid}: its row is not a {POPULATION} row of the library (no block, no cell)')
        if (r.get('face_sha256'), r.get('recipe_sha256')) != (rec['meta']['face_state_sha256'],
                                                               rec['meta']['recipe_sha256']):
            raise PresetError(f'{pid}: its row is not at the recomputed face and recipe sha256')
        rs = r.get('shots')
        if not isinstance(rs, list) or [(s.get('shot'), s.get('image_sha256')) for s in rs if isinstance(s, dict)] != \
                [(s['shot'], s['image_sha256']) for s in shots_of[pid]]:
            raise PresetError(f'{pid}: its row\'s shots are not the people file\'s')
        if r.get('verdict') == 'PASS':
            keep.append(name_of[pid])
        elif r.get('verdict') == 'FAIL':
            drop.append(name_of[pid])
        else:
            raise PresetError(f'{pid}: its verdict is not PASS or FAIL (an incomplete preset is read again first)')
    doc = {'version': F.POOL_V2, 'library': F.LIBRARY_NAME, 'presets': sorted(keep), 'dropped': sorted(drop),
           'source': {'preset_table_sha256': table_sha256, 'preset_report_sha256': report_sha256}}
    check_pool_doc(doc, inputs or F.Inputs(), S.R3A_POOL_MIN)
    return doc


def check_pool_doc(doc, inputs, min_n):
    """r3a_faces.pool_keys' checks with min_n in place of r3a_faces.pool_min() (the pool3 amendment, 18 Nov: the
    minimum is screen.R3A_POOL_MIN, 3, and r3a_faces, a file the preset recipes pin, changes only after the pool is
    written), with its refusal texts, as PresetError: exactly the document keys, version and library, a source of two
    sha256, presets and dropped lists of names, sorted, each once, disjoint, together the 28 free presets, presets at
    least min_n long. Returns the sorted full keys of the pool."""
    _R, _T, F, _M = _mods()
    if not isinstance(doc, dict) or tuple(sorted(doc)) != F.POOL_DOC_KEYS:
        raise PresetError(f'a v2 pool document has exactly the keys {F.POOL_DOC_KEYS}')
    if doc['version'] != F.POOL_V2 or doc['library'] != F.LIBRARY_NAME:
        raise PresetError(f'not an {F.POOL_V2} pool document of {F.LIBRARY_NAME}')
    src = doc['source']
    if not isinstance(src, dict) or tuple(sorted(src)) != F.POOL_SOURCE_KEYS or \
            not all(isinstance(src[k], str) and F.SHA_HEX.fullmatch(src[k]) for k in F.POOL_SOURCE_KEYS):
        raise PresetError(f'the pool document\'s source is {{{", ".join(F.POOL_SOURCE_KEYS)}}}, each a sha256')
    keep, drop = doc['presets'], doc['dropped']
    if not (isinstance(keep, list) and isinstance(drop, list) and all(isinstance(x, str) for x in keep + drop)):
        raise PresetError('the pool document\'s presets and dropped are lists of preset names')
    if keep != sorted(set(keep)) or drop != sorted(set(drop)) or set(keep) & set(drop):
        raise PresetError('the pool document\'s presets and dropped are sorted, each name once, and disjoint')
    by_short = {F.short(p): p for p in inputs.free}
    if sorted(keep + drop) != sorted(by_short):
        raise PresetError('the pool document\'s presets and dropped are not the 28 free presets')
    if not (isinstance(min_n, int) and min_n >= 1) or len(keep) < min_n:
        raise PresetError(f'a v2 pool holds at least {min_n} presets, not {len(keep)}')
    return sorted(by_short[n] for n in keep)


def write_pool(path, doc):
    _R, T, F, _M = _mods()
    data = F.canonical_bytes(doc)
    try:
        T.write_excl(path, data)
    except FileExistsError:
        raise PresetError('the pool document exists: it is written once') from None
    return hashlib.sha256(data).hexdigest()


# ------------------------------------------------------------------------------------------------ S1: the v2 mean
def _pool_doc(path, sha256):
    """The r3a_pool_v2 pool document at sha256 (r3a_faces.read_pool_doc: O_NOFOLLOW, that sha256, canonical bytes),
    its sampler (PoolSampler over the pinned inputs with that pool: pool_keys' checks) and the pool's pooled mean,
    admitted against the pool. PresetError otherwise."""
    _R, _T, F, _M = _mods()
    try:
        doc = F.read_pool_doc(path, sha256, 'given')
        smp = F.PoolSampler(F.Inputs(), None, pool_doc=doc)
        pm = F.pool_mean_state(smp)
        F.admit_pool_mean(pm, smp.inputs, doc)
    except F.R3aFaceError as e:
        raise PresetError(f'the pool document: {e}') from None
    return doc, smp, pm


def _d_out(out, what):
    """Refuse an OUT inside the repository or not on D: (addendum 1: MetaHuman-derived files stay on D:)."""
    G = _g14()
    if G._inside(out, ROOT):
        raise PresetError(f'OUT lies inside the repository (the {what} are MetaHuman-derived: D: only)')
    why = G.d_problem(out)
    if why:
        raise PresetError(why)


def render_mean(out, template, pool_doc, pool_doc_sha256, device='GPU', tier='P2', threads=2, code=None,
                render_fn=None):
    """S1 (the coordinator's ruling of 18 Nov, the S1 enabler): the v2 pooled mean of the pool document rendered on
    its 32 screening shots (r3a_render.render_pool_mean, in a screening session whose authority holds the pool: its
    start is that pool's pooled mean, recomputed), into OUT on D:, as r3a_render's folder (renders.jsonl,
    shot_records.jsonl, screen_manifest.json, OUT/states/r3a_pool_mean.json), written once; no draw, no person.
    Refused before any session: --template not mh:<folder>, OUT inside the repository or not on D:, OUT holding any
    of those files, a pool document that is not at its sha256 or not canonical, or that pool_keys refuses.
    render_fn: tests."""
    R, _T, F, _M = _mods()
    R.check_production(False, template)
    _d_out(out, 'pooled-mean state and renders')
    R.install_hook()                                     # R-1: no label or library-state open in this process
    doc, _smp, pm = _pool_doc(pool_doc, pool_doc_sha256)
    return _render_slot(out, template, pm, device, tier, threads, code, render_fn, {'r3a_pool': doc},
                        's1', {'pool_doc_sha256': pool_doc_sha256, 'pool': F.pool_ref(doc)})


def _render_slot(out, template, pm, device, tier, threads, code, render_fn, session_kw, key, note):
    """render_mean's and render_start's folder: the start-slot state pm on its 32 screening shots
    (r3a_render.render_pool_mean with session_kw), as r3a_render's folder, its manifest recording note under key."""
    R, _T, F, _M = _mods()
    for n in ('renders.jsonl', 'screen_manifest.json', R.SHOT_RECORDS, 'states'):
        if os.path.lexists(os.path.join(out, n)):
            raise PresetError(f'{n} exists in --out: a render folder is written once')
    os.makedirs(os.path.join(out, 'states'))
    pp = os.path.join(out, 'states', f'{F.POOL_MEAN_FACE}.json')
    R.write_new(pp, F.canonical_bytes(pm))
    sha = F.state_sha256(pm)
    faces = {F.POOL_MEAN_FACE: {'path': os.path.abspath(pp), 'sha256': sha}}
    rows, tm = (render_fn or R.render_pool_mean)(sha, faces, out, device, tier, threads, False, template=template,
                                                 **session_kw)
    records = [r.pop('_record', None) for r in rows]
    shot_rows = [R.shot_record_row(r, rec) for r, rec in zip(rows, records)]
    if len({r['image_sha256'] for r in shot_rows}) != len(shot_rows):
        raise PresetError('two images of the folder have the same sha256')
    srec = b''.join(R.shot_line(r) for r in shot_rows)
    data = ''.join(json.dumps(r, sort_keys=True) + '\n' for r in rows).encode()
    R.write_new(os.path.join(out, 'renders.jsonl'), data)
    R.write_new(os.path.join(out, R.SHOT_RECORDS), srec)
    sm = {'version': R.VERSION, 'not_for_use': R.NOT_FOR_USE, 'draw_manifest_sha256': None, 'block': None,
          'tier': tier, 'device': device, 'template': R.template_label(template),
          'built': list(R.built_for(template)) + ['camera'], 'people': [], 'pool_mean_state_sha256': sha,
          key: note,
          'n_images': len(rows), 'timings': {'r3a_pool_mean': tm},
          'renders_sha256': hashlib.sha256(data).hexdigest(), 'blocked_label_opens': len(R.BLOCKED),
          'shot_records_sha256': hashlib.sha256(srec).hexdigest(), 'n_shot_records': len(shot_rows),
          'png': {'pngstrip_sha256': R.sha256_file(R.PNGSTRIP), 'zlib_runtime': R.zlib.ZLIB_RUNTIME_VERSION},
          'pool_start': {'function': 'scene_server/episode.start_calls', 'seed': R.POOL_START_SEED,
                         'episode_version': R._episode().VERSION},
          'smoke': False}
    if code is not None:
        sm['code'] = code
    R.write_new(os.path.join(out, 'screen_manifest.json'), json.dumps(sm, sort_keys=True, indent=1).encode())
    return sm, rows


def stage_mean(render_dir, pool_doc, pool_doc_sha256, out, run_id, read_id):
    """S1's read inputs, written once to OUT on D: (r3a_g14_read.MEAN_STAGE_VERSION): people_pool.json (screen.py's
    row of the v2 pooled mean, population r3a_pool_mean, from r3a_render.screen_pool), pool_record.json (its record,
    r3a_target.pool_record over the pool's sampler), stage/<sha256>.png, read_spec.json and stage_manifest.json.
    Refused (PresetError, before OUT is made): a run or read ID of another form; OUT inside the repository, not on D:
    or existing; the pool document's refusals (_pool_doc); a render folder that is not render-mean's for this pool
    (its s1 record) or that screen_pool refuses; a shot file that is not the PNG of its sha256."""
    G = _g14()
    R, T, _F, _M = _mods()
    R.install_hook()
    if not (isinstance(run_id, str) and G.RUN_RE.fullmatch(run_id)) or not (isinstance(read_id, str)
                                                                            and G.NAME_RE.fullmatch(read_id)):
        raise PresetError('the run ID and read ID are plain names')
    _d_out(out, 'shots')
    if os.path.lexists(out):
        raise PresetError('OUT exists: a read\'s inputs are written once')
    _doc, smp, _pm = _pool_doc(pool_doc, pool_doc_sha256)
    d = os.path.realpath(render_dir)
    try:
        _o, sm, _rows = R._render_folder(d)
        if (sm.get('s1') or {}).get('pool_doc_sha256') != pool_doc_sha256:
            raise PresetError('the render folder is not render-mean\'s for this pool document')
        rec, _st = T.pool_record(smp)
        row = R.screen_pool(d, rec)
    except (R.RenderError, T.TargetError) as e:
        raise PresetError(str(e)) from None
    return _stage_slot(d, rec, row, out, run_id, read_id, G.MEAN_STAGE_VERSION, {'pool_doc_sha256': pool_doc_sha256})


def _stage_slot(d, rec, row, out, run_id, read_id, version, extra):
    """stage_mean's and stage_start's writes: the start slot's row and record, its shots, the read spec and the
    stage manifest (version, with extra), once, to OUT on D:."""
    G = _g14()
    R, _T, _F, _M = _mods()
    shas = [s['image_sha256'] for s in row['shots']]
    if len(set(shas)) != len(shas):
        raise PresetError('every shot is one sha256, listed once')
    blobs = {}
    for s in row['shots']:
        data = R._read_nofollow(os.path.join(d, 'r3a_pool_mean', f'{s["shot"]}.png'))
        if G.sha256_bytes(data) != s['image_sha256'] or not data.startswith(G.PNG_MAGIC):
            raise PresetError('a shot\'s file is not the PNG of its sha256')
        blobs[s['image_sha256']] = data
    why = G.d_problem(out)
    if why:
        raise PresetError(why)
    try:
        os.mkdir(out)
    except OSError as e:
        raise PresetError(f'OUT cannot be made ({e.strerror}): its parent folder must exist on D:') from None
    st = os.lstat(out)
    if not (os.path.isdir(out) and not os.path.islink(out)) or st.st_dev != os.stat(G.D_MOUNT).st_dev:
        os.rmdir(out)
        raise PresetError('OUT is not a folder on D:\'s device')
    os.mkdir(os.path.join(out, 'stage'))
    images = {}
    for h in shas:
        n = f'{h}.{G.EXT}'
        G._write_new(os.path.join(out, 'stage', n), blobs[h])
        images[n] = h
    spec = {'run_id': run_id, 'read_id': read_id, 'out_name': G.OUT_NAME, 'attempt': 1, 'images': images,
            'stage_dir': os.path.realpath(os.path.join(out, 'stage'))}
    data = {'people_pool.json': G.canon([row]), 'pool_record.json': G.canon(rec), 'read_spec.json': G.canon(spec)}
    files = G.STAGE_FILES[version]
    for n in files:
        G._write_new(os.path.join(out, n), data[n])
    smo = {'version': version, 'n_people': 0, 'n_images': len(shas),
           'files': {n: G.sha256_bytes(data[n]) for n in files},
           'face_sha256': row['face_sha256'], 'recipe_sha256': row['recipe_sha256'],
           'render_folder': {'path': d,
                             'screen_manifest_sha256': G.sha256_file(os.path.join(d, 'screen_manifest.json'))},
           'blocked_label_opens': len(R.BLOCKED)}
    smo.update(extra)
    G._write_new(os.path.join(out, 'stage_manifest.json'), G.canon(smo))
    return smo


# ------------------------------------------------------------------------------------------------ S2: a start person
RANK_VERSION = 'r3a_s2_start_rank_v1'
S2_AMENDMENT = 'PREREG_G14_amendment_2026-11-18c_R3a_s2_start.md'
S2_MAX_TRIES = 3                                   # the coordinator's S2 plan: at most 3 candidates, then stop
START_KIND = 'r3a_trn'                             # the presets amendment: only an r3a_trn person is ever the start
METRIC = 'euclidean distance of the face coeffs (math.fsum of squared differences); ties: the lower person id'


def coeff_distance(a, b):
    """The registered S2 nearness (the presets amendment, 'The R3a start'): the Euclidean distance between two
    states' face coefficients (coeffs), summed with math.fsum (correctly rounded, so order-free)."""
    ca, cb = (a or {}).get('coeffs'), (b or {}).get('coeffs')
    if not (isinstance(ca, list) and isinstance(cb, list) and ca and len(ca) == len(cb)):
        raise PresetError('two states of one coefficient layout are compared')
    return math.sqrt(math.fsum((float(x) - float(y)) ** 2 for x, y in zip(ca, cb)))


def start_rank(draw_dir, out, gate_pins=None):
    """S2's ranking, written once to OUT on D: (RANK_VERSION): every person of an r3a_trn draw folder (r3a_target's
    release checks: check_draw_dir, each target.json and state.json at the manifest's sha256; each state admitted
    against the pinned pool) by coeff_distance to the pinned pool's v2 pooled mean (recomputed), ties to the lower
    person id. With gate_pins (table, table_sha256, report, report_sha256 of a pass that went: r3a_gate.Gate) each
    row says whether the person has its own PASS row (kind person, no image); candidates are the PASS rows in rank
    order. Reads the draw folder's states and the pinned pool document only (no label: the audit hook is on)."""
    R, T, F, _M = _mods()
    R.install_hook()
    _d_out(out, 'S2 ranking (person ids and face distances)')
    if os.path.lexists(out):
        raise PresetError('OUT exists: a ranking is written once')
    d = os.path.realpath(draw_dir)
    try:
        mfst = T.check_draw_dir(d, 'start-rank')
        if mfst.get('kind') != START_KIND:
            raise PresetError(f'the start is an {START_KIND} person: this draw is not of an {START_KIND} block')
        smp = F.PoolSampler(F.Inputs(), None)
        if smp.pool_doc is None:
            raise PresetError('no pool is pinned (r3a_markers.SAMPLER is not r3a_pool_v2)')
        pm = F.pool_mean_state(smp)
        gate = None if gate_pins is None else _gate().Gate(*gate_pins)
        SG = T.dep('split_guard')
        rows = []
        for r in mfst['people']:
            try:                                         # review S2: the ledger's block, not the manifest's claim
                blk = SG.block_of(r['person_id'])
            except SG.SplitGuardError as e:
                raise PresetError(f'the ledger: {str(e)[:160]}') from None
            if not isinstance(blk, dict) or blk.get('kind') != START_KIND or blk.get('block') != mfst['block']:
                raise PresetError(f'{str(r["person_id"])[:24]}: the ledger puts this person in '
                                  f'{(blk or {}).get("block")} ({(blk or {}).get("kind")}), not the draw\'s '
                                  f'{START_KIND} block {mfst["block"]}')
            rec, _row = T.block_record(d, r['person_id'])
            T.check_block_dir(d, r['person_id'], rec)
            st, sha = F.read_state(os.path.join(d, r['dir'], 'state.json'), r['face_state_sha256'])
            F.admit_person(st, smp.inputs)
            row = {'person_id': r['person_id'], 'seed': r['seed'], 'k': r['k'], 'face_state_sha256': sha,
                   'recipe_sha256': r['recipe_sha256'], 'distance': coeff_distance(st, pm), 'pass': None}
            if gate is not None:
                try:
                    gate.check('person', {'person_id': r['person_id'], 'block': mfst['block'], 'face_sha256': sha,
                                          'recipe_sha256': r['recipe_sha256'], 'image_sha256': []})
                    row['pass'] = True
                except _gate().GateRefused:
                    row['pass'] = False
            rows.append(row)
    except (R.RenderError, T.TargetError, F.R3aFaceError) as e:
        raise PresetError(str(e)) from None
    except _gate().GateRefused as e:
        raise PresetError(f'the gate: {e}') from None
    rows.sort(key=lambda x: (x['distance'], x['person_id']))
    doc = {'version': RANK_VERSION, 'metric': METRIC, 'block': mfst['block'], 'kind': mfst['kind'],
           'draw_manifest_sha256': T.sha256_file(os.path.join(d, 'manifest.json')),
           'pool_doc_sha256': F.POOL_V2_SHA, 'pool_mean_state_sha256': F.state_sha256(pm),
           'gate': None if gate_pins is None else {'table_sha256': gate_pins[1], 'report_sha256': gate_pins[3]},
           'people': rows, 'blocked_label_opens': len(R.BLOCKED)}
    data = (json.dumps(doc, sort_keys=True, separators=(',', ':')) + '\n').encode()
    R.write_new(out, data)
    return doc, hashlib.sha256(data).hexdigest()


def start_candidate(rank_path, rank_sha256, attempt):
    """(candidate (person_id, seed, k, sha256), rank doc) of try ATTEMPT (1 .. S2_MAX_TRIES): the ATTEMPT-th person
    with a PASS row, in rank order, of a gated ranking read at its sha256."""
    R, _T, F, _M = _mods()
    if not (isinstance(attempt, int) and not isinstance(attempt, bool) and 1 <= attempt <= S2_MAX_TRIES):
        raise PresetError(f'S2 takes at most {S2_MAX_TRIES} candidates: --try is 1 .. {S2_MAX_TRIES}')
    try:
        data = R._read_nofollow(rank_path)
    except OSError:
        raise PresetError('the ranking cannot be read') from None
    if not (isinstance(rank_sha256, str) and SHA_RE.fullmatch(rank_sha256)) or \
            hashlib.sha256(data).hexdigest() != rank_sha256:
        raise PresetError('the ranking is not at its sha256')
    doc = json.loads(data)
    if not isinstance(doc, dict) or doc.get('version') != RANK_VERSION or doc.get('kind') != START_KIND or \
            doc.get('gate') is None or doc.get('pool_doc_sha256') != F.POOL_V2_SHA:
        raise PresetError(f'the ranking is not a gated {RANK_VERSION} ranking of {START_KIND} people on the '
                          f'pinned pool')
    passed = [r for r in doc['people'] if r.get('pass') is True]
    if len(passed) < attempt:
        raise PresetError(f'the ranking has {len(passed)} PASS people: no candidate {attempt}')
    r = passed[attempt - 1]
    return F.start_person((r['person_id'], r['seed'], r['k'], r['face_state_sha256'])), doc


def verified_candidate(rank_path, rank_sha256, attempt, gate_pins):
    """start_candidate, then the candidate's own PASS row re-verified (review S2: the ranking file is not trusted
    alone): gate_pins (table, table_sha256, report, report_sha256) must be the pins the ranking recorded, and
    r3a_gate.Gate at them must hold the candidate's PASS row (kind person, its block, face and recipe sha256)."""
    cand, doc = start_candidate(rank_path, rank_sha256, attempt)
    if not (isinstance(gate_pins, (tuple, list)) and len(gate_pins) == 4):
        raise PresetError('the gate is (table, table_sha256, report, report_sha256)')
    if {'table_sha256': gate_pins[1], 'report_sha256': gate_pins[3]} != doc['gate']:
        raise PresetError('the gate pins are not the ones the ranking recorded')
    row = next(r for r in doc['people'] if r['person_id'] == cand[0] and r['face_state_sha256'] == cand[3])
    try:
        _gate().Gate(*gate_pins).check('person', {'person_id': cand[0], 'block': doc['block'], 'face_sha256': cand[3],
                                                  'recipe_sha256': row['recipe_sha256'], 'image_sha256': []})
    except _gate().GateRefused as e:
        raise PresetError(f'the candidate\'s PASS row: {str(e)[:200]}') from None
    return cand, doc


def render_start(out, template, rank_path, rank_sha256, attempt, gate_pins, device='GPU', tier='P2', threads=2,
                 code=None, render_fn=None):
    """S2's start read renders (amendment 2026-11-18c): try ATTEMPT's candidate (start_candidate) in the start slot,
    start_of the person redrawn under the pinned pool with the mesh guard at its sha256 (r3a_faces.start_state), on
    the 32 screening shots in a screening session whose start is that candidate, recomputed (r3a_start_person), into
    OUT on D: as render_mean's folder (manifest key s2: the ranking's sha256, the try, the person and both shas)."""
    R, _T, F, _M = _mods()
    R.check_production(False, template)
    _d_out(out, 'start state and renders')
    R.install_hook()
    cand, _doc = verified_candidate(rank_path, rank_sha256, attempt, gate_pins)
    try:
        inp = F.Inputs()
        st = F.start_state(F.PoolSampler(inp, F.SharedMeshGuard(inp)), cand)
        F.admit_start(st, inp, None, cand)
    except F.R3aFaceError as e:
        raise PresetError(f'the start candidate: {e}') from None
    note = {'rank_sha256': rank_sha256, 'try': attempt, 'person_id': cand[0], 'person_state_sha256': cand[3],
            'start_state_sha256': F.state_sha256(st), 'amendment': S2_AMENDMENT}
    return _render_slot(out, template, st, device, tier, threads, code, render_fn,
                        {'r3a_start_person': cand}, 's2', note)


def stage_start(render_dir, rank_path, rank_sha256, attempt, gate_pins, out, run_id, read_id):
    """S2's start read inputs (r3a_g14_read.START_STAGE_VERSION; as stage_mean): the start slot's row, population
    r3a_pool_mean, of render_start's folder for this ranking and try, and its record (r3a_target.pool_record with the
    candidate). Refused as stage_mean, and for a folder that is not render_start's for this ranking and try."""
    G = _g14()
    R, T, F, _M = _mods()
    R.install_hook()
    if not (isinstance(run_id, str) and G.RUN_RE.fullmatch(run_id)) or not (isinstance(read_id, str)
                                                                            and G.NAME_RE.fullmatch(read_id)):
        raise PresetError('the run ID and read ID are plain names')
    _d_out(out, 'shots')
    if os.path.lexists(out):
        raise PresetError('OUT exists: a read\'s inputs are written once')
    cand, _doc = verified_candidate(rank_path, rank_sha256, attempt, gate_pins)
    d = os.path.realpath(render_dir)
    try:
        _o, sm, _rows = R._render_folder(d)
        s2 = sm.get('s2') or {}
        if (s2.get('rank_sha256'), s2.get('try'), s2.get('person_id')) != (rank_sha256, attempt, cand[0]):
            raise PresetError('the render folder is not render-start\'s for this ranking and try')
        inp = F.Inputs()
        rec, _st = T.pool_record(F.PoolSampler(inp, F.SharedMeshGuard(inp)), person=cand)
        row = R.screen_pool(d, rec)
    except (R.RenderError, T.TargetError, F.R3aFaceError) as e:
        raise PresetError(str(e)) from None
    return _stage_slot(d, rec, row, out, run_id, read_id, G.START_STAGE_VERSION,
                       {'s2': {'rank_sha256': rank_sha256, 'try': attempt, 'person_id': cand[0],
                               'person_state_sha256': cand[3]}})


# ------------------------------------------------------------------------------------------------ CLI
def parser():
    ap = argparse.ArgumentParser(prog='r3a_presets.py', description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('shots')
    s.add_argument('--out', required=True)
    r = sub.add_parser('render')
    r.add_argument('--template', required=True)
    r.add_argument('--out', required=True)
    r.add_argument('--only', default=None, help='comma-separated preset face ids (r3a_preset_pNN)')
    r.add_argument('--device', default='GPU', choices=('GPU', 'CPU'))
    r.add_argument('--tier', default='P2')
    r.add_argument('--threads', type=int, default=2)
    r.add_argument('--code-note', default=None)
    g = sub.add_parser('stage')
    g.add_argument('--renders', nargs='+', required=True)
    g.add_argument('--out', required=True)
    g.add_argument('--run-id', required=True)
    g.add_argument('--read-id', required=True)
    p = sub.add_parser('pool')
    for k in ('--people', '--table', '--table-sha256', '--report', '--report-sha256', '--out'):
        p.add_argument(k, required=True)
    m = sub.add_parser('render-mean')
    for k in ('--template', '--out', '--pool-doc', '--pool-doc-sha256'):
        m.add_argument(k, required=True)
    m.add_argument('--device', default='GPU', choices=('GPU', 'CPU'))
    m.add_argument('--tier', default='P2')
    m.add_argument('--threads', type=int, default=2)
    m.add_argument('--code-note', default=None)
    k_ = sub.add_parser('start-rank')
    k_.add_argument('--draw', required=True)
    k_.add_argument('--out', required=True)
    for k in ('--table', '--table-sha256', '--report', '--report-sha256'):
        k_.add_argument(k, default=None)
    for name in ('render-start', 'stage-start'):
        x = sub.add_parser(name)
        for k in ('--out', '--rank', '--rank-sha256', '--table', '--table-sha256', '--report', '--report-sha256'):
            x.add_argument(k, required=True)
        x.add_argument('--try', dest='attempt', type=int, required=True)
        if name == 'render-start':
            x.add_argument('--template', required=True)
            x.add_argument('--device', default='GPU', choices=('GPU', 'CPU'))
            x.add_argument('--tier', default='P2')
            x.add_argument('--threads', type=int, default=2)
            x.add_argument('--code-note', default=None)
        else:
            for k in ('--renders', '--run-id', '--read-id'):
                x.add_argument(k, required=True)
    sm_ = sub.add_parser('stage-mean')
    for k in ('--renders', '--pool-doc', '--pool-doc-sha256', '--out', '--run-id', '--read-id'):
        sm_.add_argument(k, required=True)
    return ap


def main(argv=None):
    a = parser().parse_args(argv)
    R, T, _F, _M = _mods()
    try:
        if a.cmd == 'shots':
            data = (json.dumps(shot_list(), sort_keys=True, indent=1) + '\n').encode()
            T.write_excl(a.out, data)
            print(json.dumps({'n_presets': N_PRESETS, 'sha256': hashlib.sha256(data).hexdigest()}))
        elif a.cmd == 'render':
            code = R.code_note(a.code_note) if a.code_note else None
            only = a.only.split(',') if a.only else None
            sm, _rows = render(a.out, a.template, only=only, device=a.device, tier=a.tier, threads=a.threads,
                               code=code)
            print(json.dumps({k: sm[k] for k in ('n_images', 'blocked_label_opens')} | {'n_presets': len(sm['presets'])}))
        elif a.cmd == 'stage':
            sm = stage(a.renders, a.out, a.run_id, a.read_id)
            print(json.dumps({k: sm[k] for k in ('n_presets', 'n_images', 'blocked_label_opens')}))
        elif a.cmd == 'render-mean':
            code = R.code_note(a.code_note) if a.code_note else None
            sm, _rows = render_mean(a.out, a.template, a.pool_doc, a.pool_doc_sha256, device=a.device, tier=a.tier,
                                    threads=a.threads, code=code)
            print(json.dumps({k: sm[k] for k in ('n_images', 'blocked_label_opens', 'pool_mean_state_sha256')}))
        elif a.cmd == 'start-rank':
            pins = (a.table, a.table_sha256, a.report, a.report_sha256)
            if any(p is None for p in pins) and any(p is not None for p in pins):
                raise PresetError('the gate is --table, --table-sha256, --report and --report-sha256 together')
            doc, sha = start_rank(a.draw, a.out, None if pins[0] is None else pins)
            n_pass = sum(r['pass'] is True for r in doc['people'])
            print(json.dumps({'sha256': sha, 'n_people': len(doc['people']), 'gated': doc['gate'] is not None,
                              'n_pass': n_pass, 'blocked_label_opens': doc['blocked_label_opens']}))
        elif a.cmd == 'render-start':
            code = R.code_note(a.code_note) if a.code_note else None
            sm, _rows = render_start(a.out, a.template, a.rank, a.rank_sha256, a.attempt,
                                     (a.table, a.table_sha256, a.report, a.report_sha256), device=a.device,
                                     tier=a.tier, threads=a.threads, code=code)
            print(json.dumps({k: sm[k] for k in ('n_images', 'blocked_label_opens', 'pool_mean_state_sha256')}))
        elif a.cmd == 'stage-start':
            sm = stage_start(a.renders, a.rank, a.rank_sha256, a.attempt,
                             (a.table, a.table_sha256, a.report, a.report_sha256), a.out, a.run_id, a.read_id)
            print(json.dumps({k: sm[k] for k in ('n_images', 'face_sha256', 'blocked_label_opens')}))
        elif a.cmd == 'stage-mean':
            sm = stage_mean(a.renders, a.pool_doc, a.pool_doc_sha256, a.out, a.run_id, a.read_id)
            print(json.dumps({k: sm[k] for k in ('n_images', 'face_sha256', 'blocked_label_opens')}))
        else:
            doc = build_pool(a.people, a.table, a.table_sha256, a.report, a.report_sha256)
            sha = write_pool(a.out, doc)
            print(json.dumps({'sha256': sha, 'n_presets': len(doc['presets']), 'n_dropped': len(doc['dropped'])}))
    except (PresetError, R.RenderError, T.TargetError, FileExistsError) as e:
        print(f'refused: {e}', file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    with contextlib.suppress(BrokenPipeError):
        sys.exit(main())
