"""The R3a dev G14 read (P26b, 17 Nov 2026; the coordinator's 12:06 ruling: one 18 Nov AM judge rental reads the 20
r3a_dev people's production refs and the pooled mean's 32 production screening shots).

  stage   laptop only, no box: the read's inputs from r3a_render.py's production folders, written once to OUT:
            people_r3a.json    r3a_render.screen_people over every render folder: each drawn person exactly once
                               (the draw manifest's people, all of them);
            people_pool.json   [r3a_render.screen_pool(POOL_FOLDER, the pooled mean's record)]: read alone, in a
                               screen pass of its own (screen.py's rule);
            pool_record.json   r3a_target.pool_record's record (T-START's pooled mean: refused otherwise), the record
                               start_face_ref takes with the pool pass's table and report;
            stage/             every screened shot's bytes, once, named <sha256>.png: the stripped PNGs the agent
                               sees (their sha256 is what the screen matches reads by; never converted);
            read_spec.json     keep_reader.JudgeReader's spec (run_id, read_id, out_name, attempt, images, stage_dir);
            stage_manifest.json  the counts, the sha256 of each file above, each render folder's screen_manifest.json
                               sha256, the draw manifest's sha256.
          Ruled (A), 17 Nov: L1a's JudgeReader and judge bundle rule take <sha256>.png (L1a patch 4); a name never
          misstates its bytes' format.
  read    the coordinator's (box verbs; --ruling): box_round.BoxRound.open(cfg, run_id, 'judge'), then inside
          keep_reader.judge_session (rent, check, prepare_judge; any exception, interrupt or SIGTERM tears the box
          down; leaving it tears it down too) JudgeReader.launch(spec) and poll() with the round's tend() until the
          output is fetched (box sha256, vastbox get, laptop sha256, onto D:); up to POLL_ERRORS_MAX failed polls
          in a row (ReaderError: an ssh hiccup) are ridden out with a pause each and counted (poll_errors).
          --round resumes a round whose session was cut: it polls first and launches only an attempt that never
          started. The fetched output must name exactly the staged images, each name at its sha256, and pass
          screen.load_reads; prints its path, sha256, the counts and the teardown's cost, then the two screen.py
          passes (dev people; the pooled mean alone; --ledger main's block ledger by its absolute path), which the
          coordinator runs from main (a pass registers refusals in the ledger).

Never prints a run ID of an r3a block (the read's own run ID is the BoxRound's, given on the command line), an HDRI id
or an image; MetaHuman-derived files stay on D: (OUT must lie outside the repository).

    python3 -I -B runner/r3a_g14_read.py stage --draw DRAW --renders H1 [H2 ...] --pool-folder H1 --out OUT \\
        --run-id RUN --read-id READ
    python3 -I -B runner/r3a_g14_read.py stage --draw DRAW --renders H1 [H2 ...] --people-only --out OUT \\
        --run-id RUN --read-id READ                     (S2, 18 Nov: people only, every folder --skip-pool'ed)
    python3 -I -B runner/r3a_g14_read.py read OUT/read_spec.json --ruling TEXT [--round ROUND] [--attempt 2]

Replacements (the 18d fix, 18 Nov: "Swap failures, go on"): draw-replacements draws, by r3a_target.Builder's own
draw_block, a folder of exactly split_guard's replacements (at --ledger, at its sha256) of the FAIL people of the prior
stages' real passes (--prior STAGE TABLE TABLE_SHA256 REPORT REPORT_SHA256, repeatable); stage --people-only
--replacing (the same priors) --ledger L --ledger-sha256 H stages that whole draw and records the map refused ->
replacement. A final subset stage (--final --ledger L --ledger-sha256 H) may name replacement stages as priors: every
person the ledger admits now is covered once, a replaced person through its replacement's stage.

    python3 -I -B runner/r3a_g14_read.py draw-replacements --block B --runid-file F --ledger L --ledger-sha256 H \
        --prior STAGE TABLE TSHA REPORT RSHA [--prior ...] --out DRAW
"""
import argparse
import contextlib
import hashlib
import importlib
import importlib.util
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SCREEN_PATH = os.path.join(ROOT, 'design', 'primitives', 'adult_screen', 'screen.py')   # not in this repository
EXT = 'png'                                                         # ruled (A), 17 Nov
D_DATA, D_MOUNT = '/data/chargen_data', '/data'                   # addendum 1: real data stays on D:
NAME_RE = re.compile(r'[A-Za-z0-9][A-Za-z0-9._-]{0,63}')           # keep_reader.NAME_RE (read_id, out_name)
RUN_RE = re.compile(r'[A-Za-z0-9][A-Za-z0-9._-]{0,127}')            # stops.RUN_RE
SHA_RE = re.compile(r'[0-9a-f]{64}')
PNG_MAGIC = b'\x89PNG\r\n\x1a\n'
OUT_NAME = 'adult_reads.json'
REPLACEMENTS_FILE = 'replacements.json'                            # a replacement draw's map (18d fix)
FILES = ('people_r3a.json', 'people_pool.json', 'pool_record.json', 'read_spec.json')
STAGE_VERSION = 'p26b g14 read v1'
PRESET_STAGE_VERSION = 'p26b g14 preset read v1'                   # runner/r3a_presets.py stage (option P)
MEAN_STAGE_VERSION = 'p26b g14 s1 mean read v1'                   # runner/r3a_presets.py stage-mean (S1)
PEOPLE_STAGE_VERSION = 'p26b g14 people read v1'                    # stage without --pool-folder (S2)
START_STAGE_VERSION = 'p26b g14 s2 start read v1'                   # runner/r3a_presets.py stage-start (S2)
STAGE_FILES = {STAGE_VERSION: FILES, PRESET_STAGE_VERSION: ('people_preset.json', 'read_spec.json'),
               MEAN_STAGE_VERSION: ('people_pool.json', 'pool_record.json', 'read_spec.json'),
               PEOPLE_STAGE_VERSION: ('people_r3a.json', 'read_spec.json'),
               START_STAGE_VERSION: ('people_pool.json', 'pool_record.json', 'read_spec.json')}
STAGE_KINDS = {STAGE_VERSION: ('r3a', 'pool'), PRESET_STAGE_VERSION: ('preset',),
               MEAN_STAGE_VERSION: ('pool',), PEOPLE_STAGE_VERSION: ('r3a',),
               START_STAGE_VERSION: ('pool',)}                      # screen passes, in order
SAME = ('template', 'built', 'tier', 'device', 'pool_mean_state_sha256')    # equal in every render folder of a read
POLL_ERRORS_MAX = 3                       # poll ReaderErrors in a row a read rides out; the next one ends it
MAIN_LEDGER = os.path.join(os.path.expanduser('~'), 'Documents', 'AI', 'chargen', 'photoreal', 'block_ledger.json')


class G14Error(RuntimeError):
    pass


def _mods():
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    return importlib.import_module('runner.r3a_render'), importlib.import_module('runner.r3a_target')


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def l1a():
    """(box_round, keep_reader) of this tree: keep_reader's own box_round module (one BoxRound class)."""
    p = os.path.join(HERE, 'keep_reader.py')
    if not (os.path.isfile(p) and os.path.isfile(os.path.join(HERE, 'box_round.py'))):
        raise G14Error('L1a\'s runner/box_round.py and runner/keep_reader.py are not in this tree (the read needs them '
                       'committed)')
    KR = _load('g14_l1a_keep_reader', p)                  # L1a's own file, loaded by path as L1a loads its modules
    return KR.BR, KR


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_file(path):
    with open(path, 'rb') as f:
        return sha256_bytes(f.read())


def canon(obj):
    return (json.dumps(obj, sort_keys=True, indent=1) + '\n').encode()


def _inside(path, root):
    p, r = os.path.realpath(path), os.path.realpath(root)
    return p == r or p.startswith(r + os.sep)


def _write_new(path, data):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644)
    with os.fdopen(fd, 'wb') as f:
        f.write(data)


def default_pool_record():
    """r3a_target.pool_record over r3a_target's own sampler (TargetBuilder's: F.PoolSampler over F.Inputs())."""
    _R, T = _mods()
    F = T.F
    inputs = F.Inputs()
    rec, _state = T.pool_record(F.PoolSampler(inputs, F.SharedMeshGuard(inputs)))
    return rec


# ------------------------------------------------------------------------------------------------ stage
def d_problem(path):
    """None when path's real path lies strictly under D_DATA on D:'s device (D_MOUNT a mount point, and the nearest
    existing folder of the path on its st_dev), else why: shared rules addendum 1, MetaHuman-derived copies
    are written on D: only, with no fallback when D: is absent."""
    rp, d = os.path.realpath(path), os.path.realpath(D_DATA)
    if not rp.startswith(d.rstrip(os.sep) + os.sep):
        return f'OUT is strictly under {D_DATA} (real renders are copied to D: only)'
    if not os.path.ismount(D_MOUNT):
        return f'D: is not mounted at {D_MOUNT} (no fallback)'
    near = rp
    while not os.path.exists(near):
        near = os.path.dirname(near)
    if os.stat(near).st_dev != os.stat(D_MOUNT).st_dev:
        return 'OUT is not on D:\'s device'
    return None


def _manifest(d):
    try:
        with open(os.path.join(d, 'screen_manifest.json'), 'rb',
                  opener=lambda path, flags: os.open(path, flags | os.O_NOFOLLOW)) as f:
            sm = json.loads(f.read())
    except (OSError, ValueError):
        raise G14Error('a render folder has no readable screen_manifest.json') from None
    if not isinstance(sm, dict):
        raise G14Error('a render folder\'s screen_manifest.json is not an object')
    return sm


def folder_problems(dirs, pool_dir):
    """Why the render folders are not one read's: every folder's SAME fields present and equal to the pool folder's;
    the pool folder rendered the pooled mean itself (no pool_from); every other folder skipped it onto the pool
    folder (its pool_from names the pool folder's screen_manifest.json sha256 and renders_sha256)."""
    pool = os.path.realpath(pool_dir)
    psm = _manifest(pool)
    if 'pool_from' in psm:
        return ['the pool folder skipped the pooled mean itself']
    if any(psm.get(k) is None for k in SAME):
        return [f'the pool folder\'s manifest lacks one of {SAME}']
    want = {'screen_manifest_sha256': sha256_file(os.path.join(pool, 'screen_manifest.json')),
            'renders_sha256': psm.get('renders_sha256')}
    out = []
    for d in dirs:
        if d == pool:
            continue
        sm = _manifest(d)
        diff = [k for k in SAME if sm.get(k) != psm[k]]
        if diff:
            out.append(f'a render folder\'s {", ".join(diff)} differ from the pool folder\'s')
        pf = sm.get('pool_from')
        if not (isinstance(pf, dict) and {k: pf.get(k) for k in want} == want):
            out.append('a render folder\'s pool_from is not the pool folder (its screen manifest and renders)')
    return out


def people_folder_problems(dirs):
    """Why the render folders are not one people-only read's (S2, 18 Nov: no pooled mean is read with them): every
    folder skipped the pooled mean onto the same pool folder (one pool_from) and has the same SAME fields."""
    sms = [_manifest(d) for d in dirs]
    if any(sm.get(k) is None for sm in sms for k in SAME):
        return [f'a render folder\'s manifest lacks one of {SAME}']
    out = []
    if any({k: sm[k] for k in SAME} != {k: sms[0][k] for k in SAME} for sm in sms):
        out.append(f'the render folders differ in one of {SAME}')
    pfs = [sm.get('pool_from') for sm in sms]
    if not all(isinstance(pf, dict) for pf in pfs) or any(pf != pfs[0] for pf in pfs):
        out.append('a people-only read\'s folders all skipped the pooled mean onto one pool folder (pool_from)')
    return out


def _rank_ids(data):
    """The person ids of a start ranking's bytes (r3a_presets.start_rank: {draw_manifest_sha256, people: [{person_id,
    ...}]}), or None when the bytes are not one."""
    try:
        doc = json.loads(data)
    except ValueError:
        return None, None
    ppl = doc.get('people') if isinstance(doc, dict) else None
    if not isinstance(ppl, list) or not all(isinstance(r, dict) and isinstance(r.get('person_id'), str) for r in ppl):
        return None, None
    return doc, [r['person_id'] for r in ppl]


def subset_of(subset, listed, draw_mfst_sha, block=None):
    """The subset record of a people-only stage of some of a draw's listed people (S2 plan (b)): subset is
    {people, rank: (path, sha256), prior: [earlier stage folders], final[, ledger: (path, sha256)]}. Refused
    (G14Error): people that are not a non-empty list of distinct listed ids; a ranking not at its sha256, not of this
    draw (its draw_manifest_sha256) or not ranking every subset person; a prior stage that is not a people-only subset
    stage of this draw on the same ranking, nor a replacement stage of this block (replacement_of), is listed twice, or
    shares a person with another stage.

    The final stage (the 18d fix) needs the ledger at its sha256: every person the block's ledger admits now
    (split_guard.admitted, the draw's full list) is in exactly one stage, a replacement counting through its
    replacement stage; a refused person is counted only through the stage that failed it (the stage its replacement
    stage's map names), and is then not covered: its replacement is. Returns the stage manifest's subset record."""
    if not isinstance(subset, dict) or sorted(set(subset) - {'ledger'}) != ['final', 'people', 'prior', 'rank']:
        raise G14Error('a subset is {people, rank, prior, final[, ledger]}')
    ppl, rank, prior, final = subset['people'], subset['rank'], subset['prior'], subset['final']
    if not (isinstance(ppl, list) and ppl and all(isinstance(p, str) for p in ppl)) or len(set(ppl)) != len(ppl):
        raise G14Error('a subset is a non-empty list of distinct person ids')
    if not set(ppl) <= set(listed):
        raise G14Error(f'a subset holds {len(set(ppl) - set(listed))} people that are not the draw\'s listed people')
    if not (isinstance(rank, (tuple, list)) and len(rank) == 2 and isinstance(rank[1], str) and
            SHA_RE.fullmatch(rank[1])):
        raise G14Error('a subset\'s ranking is (path, sha256)')
    try:
        with open(rank[0], 'rb', opener=lambda path, flags: os.open(path, flags | os.O_NOFOLLOW)) as f:
            data = f.read()
    except (OSError, TypeError):
        raise G14Error('the subset\'s ranking cannot be read') from None
    if sha256_bytes(data) != rank[1]:
        raise G14Error('the subset\'s ranking is not at its sha256')
    doc, ranked = _rank_ids(data)
    if doc is None or doc.get('draw_manifest_sha256') != draw_mfst_sha or len(set(ranked)) != len(ranked):
        raise G14Error('the subset\'s ranking is not a ranking of this draw')
    if not set(ppl) <= set(ranked):
        raise G14Error('the subset\'s ranking does not rank every subset person')
    if not isinstance(prior, (list, tuple)) or not isinstance(final, bool):
        raise G14Error('a subset\'s prior is a list of stage folders and final is true or false')
    dirs = [os.path.realpath(d) for d in prior]
    stage_of = {}
    if len(set(dirs)) != len(dirs):
        raise G14Error('each prior subset stage once')
    if final and 'ledger' not in subset:
        raise G14Error('the final subset stage covers the block\'s admitted list: it needs the ledger at its sha256')
    seen, rec_prior, failed_in, repl_people = set(ppl), [], {}, set()
    for d in dirs:
        try:
            with open(os.path.join(d, 'stage_manifest.json'), 'rb') as f:
                sm_data = f.read()
            sm = json.loads(sm_data)
        except (OSError, ValueError):
            raise G14Error('a prior subset stage has no stage manifest') from None
        rp = sm.get('replacement') if isinstance(sm, dict) else None
        if isinstance(rp, dict):                         # a replacement stage of this block (18d fix)
            if sm.get('version') != PEOPLE_STAGE_VERSION or sm.get('block') != block or \
                    not isinstance(rp.get('people'), list) or not isinstance(rp.get('map'), dict):
                raise G14Error('a prior replacement stage is not a people-only replacement stage of this block')
            if seen & set(rp['people']) or repl_people & set(rp['people']):
                raise G14Error('a person is in two stages')
            repl_people |= set(rp['people'])
            for p in rp['people']:
                stage_of[p] = d
            for pid, m in rp['map'].items():
                failed_in[pid] = os.path.realpath(m['stage'])
            rec_prior.append({'path': d, 'stage_manifest_sha256': sha256_bytes(sm_data),
                              'n_people': len(rp['people']), 'replacement': True})
            continue
        sub = sm.get('subset') if isinstance(sm, dict) else None
        if not isinstance(sub, dict) or sm.get('version') != PEOPLE_STAGE_VERSION or \
                sm.get('draw_manifest_sha256') != draw_mfst_sha or sub.get('rank_sha256') != rank[1] or \
                sub.get('final') is not False or not isinstance(sub.get('people'), list):
            raise G14Error('a prior stage is not a people-only subset stage of this draw on the same ranking '
                           '(and not a final one)')
        if seen & set(sub['people']) or len(set(sub['people'])) != len(sub['people']) or \
                repl_people & set(sub['people']):
            raise G14Error('a person is in two subset stages')
        seen |= set(sub['people'])
        for p in sub['people']:
            stage_of[p] = d
        rec_prior.append({'path': d, 'stage_manifest_sha256': sha256_bytes(sm_data), 'n_people': len(sub['people'])})
    out = {'people': list(ppl), 'rank_sha256': rank[1], 'rank_version': doc.get('version'), 'prior': rec_prior,
           'final': final, 'n_covered': len(seen), 'n_listed': len(listed)}
    if final:
        admitted = _admitted(block, subset['ledger'])
        if len(admitted) != len(listed):
            raise G14Error(f'the draw lists {len(listed)} people and the ledger admits {len(admitted)}: a final cover '
                           f'is over a draw of the block\'s full list')
        for p in seen | repl_people:
            if p in failed_in and failed_in[p] != stage_of.get(p):
                raise G14Error(f'{p} is counted only through the stage that failed it')
        covered = (seen | repl_people) - set(failed_in)
        if covered != set(admitted) or any(p not in seen | repl_people for p in failed_in):
            raise G14Error(f'the stages cover {len(covered & set(admitted))} of the {len(admitted)} people the ledger '
                           f'admits now: the final stage covers each admitted person exactly once (a replaced person '
                           f'through its replacement\'s stage)')
        out.update(n_covered=len(covered), n_admitted=len(admitted), n_replaced=len(set(failed_in) & seen),
                   ledger_sha256=subset['ledger'][1])
    return out


# ------------------------------------------------------------------------------------------------ replacements
def _pinned(path, sha256, what):
    """The bytes of path at sha256 (O_NOFOLLOW), or G14Error naming what."""
    if not (isinstance(sha256, str) and SHA_RE.fullmatch(sha256)):
        raise G14Error(f'{what}: its sha256 is 64 hex digits')
    try:
        with open(path, 'rb', opener=lambda p, flags: os.open(p, flags | os.O_NOFOLLOW)) as f:
            data = f.read()
    except (OSError, TypeError):
        raise G14Error(f'{what} cannot be read') from None
    if sha256_bytes(data) != sha256:
        raise G14Error(f'{what} is not at its sha256')
    return data


def _guard(ledger):
    """(split_guard, the ledger's path) with the ledger at its pinned sha256 (ledger: (path, sha256))."""
    if not (isinstance(ledger, (tuple, list)) and len(ledger) == 2):
        raise G14Error('the ledger is (path, sha256)')
    _pinned(ledger[0], ledger[1], 'the ledger')
    _R, T = _mods()
    return T.dep('split_guard'), os.path.realpath(ledger[0])


def _admitted(block, ledger):
    SG, path = _guard(ledger)
    try:
        return SG.admitted(block, ledger_path=path)
    except (SG.SplitGuardError, SG.BlockStop) as e:
        raise G14Error(f'the ledger: {str(e)[:200]}') from None


def _stage_people(d):
    """(stage manifest bytes, manifest, its people) of a people-only stage folder."""
    try:
        with open(os.path.join(d, 'stage_manifest.json'), 'rb',
                  opener=lambda p, flags: os.open(p, flags | os.O_NOFOLLOW)) as f:
            data = f.read()
        sm = json.loads(data)
    except (OSError, ValueError):
        raise G14Error('a prior stage has no stage manifest') from None
    if not isinstance(sm, dict) or sm.get('version') != PEOPLE_STAGE_VERSION or \
            not isinstance(sm.get('render_folders'), list):
        raise G14Error('a prior stage is not a people-only stage')
    ppl = [p for rf in sm['render_folders'] for p in rf.get('people') or []]
    return data, sm, ppl


def replacements_of(priors, ledger, block):
    """The replacement record (18d fix): for each prior people-only stage of block, given with its real
    pass's table and report at their sha256 (priors: [{stage, table: (path, sha256), report: (path, sha256)}]),
    every FAIL person of that stage's table and, at the ledger (path, sha256), who holds its place now
    (split_guard.replacement). Refused (G14Error): a prior twice; a stage of another block; a report that is a dry run
    or not of its table; a stage person without exactly one row in its table; a FAIL person nobody holds the place of
    (not refused, the block stopped, or None); a replacement twice, not admitted now, or itself read in a prior stage.
    Returns {block, map: {refused: {replacement, stage, stage_manifest_sha256}}, people (the replacements, in the
    ledger's list order), priors, ledger_sha256}; no person's read numbers."""
    SG, lpath = _guard(ledger)
    if not (isinstance(priors, (list, tuple)) and priors):
        raise G14Error('a replacement stage names the prior stage(s) where the refused people were read')
    try:
        led_obj = SG._load(lpath)
    except SG.SplitGuardError as e:
        raise G14Error(f'the ledger: {str(e)[:200]}') from None
    blk_entry = next((x for x in led_obj['blocks'] if x['block'] == block), None)
    allow_unreplaced = blk_entry is not None and blk_entry.get('list_rule') == 'spares_then_pass_only'
    mp, unreplaced, recs, read_before, dirs = {}, [], [], set(), set()
    for pr in priors:
        if not (isinstance(pr, dict) and sorted(pr) == ['report', 'stage', 'table']):
            raise G14Error('a prior is {stage, table: (path, sha256), report: (path, sha256)}')
        d = os.path.realpath(pr['stage'])
        if d in dirs:
            raise G14Error('each prior stage once')
        dirs.add(d)
        sm_data, sm, ppl = _stage_people(d)
        if sm.get('block') != block:
            raise G14Error(f'a prior stage is of block {sm.get("block")}, not {block}')
        tb = _pinned(pr['table'][0], pr['table'][1], 'a prior\'s G14 table')
        rpt = json.loads(_pinned(pr['report'][0], pr['report'][1], 'a prior\'s G14 report'))
        if not isinstance(rpt, dict) or rpt.get('dry_run') is not False or rpt.get('table_sha256') != pr['table'][1]:
            raise G14Error('a prior\'s report is not a real pass of its table')
        rows = [json.loads(x) for x in tb.decode().splitlines() if x.strip()]
        by = {}
        for r in rows:
            by.setdefault(r.get('person_id'), []).append(r)
        if any(len(by.get(p, [])) != 1 for p in ppl):
            raise G14Error('a prior stage person has no single row in its table')
        read_before |= set(ppl)
        for p in ppl:
            if by[p][0].get('verdict') != 'FAIL':
                continue
            try:
                h = SG.replacement(p, ledger_path=lpath)
            except (SG.SplitGuardError, SG.BlockStop) as e:
                raise G14Error(f'{p}: the ledger names no replacement ({str(e)[:160]})') from None
            if h is None:
                if allow_unreplaced:
                    unreplaced.append(p)
                    continue
                raise G14Error(f'{p}: nobody holds its place')
            mp[p] = {'replacement': h, 'stage': d, 'stage_manifest_sha256': sha256_bytes(sm_data)}
        recs.append({'stage': d, 'stage_manifest_sha256': sha256_bytes(sm_data), 'table_sha256': pr['table'][1],
                     'report_sha256': pr['report'][1], 'n_people': len(ppl)})
    holders = [m['replacement'] for m in mp.values()]
    if len(set(holders)) != len(holders):
        raise G14Error('two refused people name one replacement (read a chain from its last stage only)')
    admitted = _admitted(block, ledger)
    if not set(holders) <= set(admitted) or set(holders) & read_before:
        raise G14Error('a replacement is not admitted now, or was read in a prior stage')
    if not holders:
        raise G14Error('the prior stages hold no FAIL person: nothing to replace')
    order = {p: i for i, p in enumerate(admitted)}
    out = {'block': block, 'map': {p: mp[p] for p in sorted(mp)}, 'people': sorted(holders, key=order.get),
           'priors': recs, 'ledger_sha256': ledger[1]}
    if unreplaced:
        out['unreplaced'] = sorted(unreplaced)
    return out


def draw_replacements(priors, ledger, block, runid_file, out, reach=None, sampler=None):
    """A draw folder of exactly the replacements (replacements_of), drawn by r3a_target.Builder's own draw_block
    (check_seed and the claim's check_use per person, admit_draw, the reachability count, write-once manifest and stop
    marker) over those ids only; then REPLACEMENTS_FILE, written once, records the map. Returns (manifest, record)."""
    _R, T = _mods()
    rec = replacements_of(priors, ledger, block)
    if _inside(out, ROOT):
        raise G14Error('OUT lies outside the repository (per-person records stay on D:)')
    why = d_problem(out)
    if why:
        raise G14Error(why)
    if os.path.lexists(out):
        raise G14Error('OUT exists: a replacement draw is written once')
    ids = list(rec['people'])

    class ReplacementBuilder(T.Builder):
        def people(self, first=None):
            return list(ids)

    b = ReplacementBuilder(block, runid_file, _guard(ledger)[1], out, reach=reach, sampler=sampler)
    try:
        mfst, _recs = b.draw_block()
    except T.TargetError as e:
        raise G14Error(str(e)[:300]) from None
    _write_new(os.path.join(out, REPLACEMENTS_FILE), canon(rec))
    return mfst, rec


def replacement_of(replacing, draw_dir, mfst, block):
    """A replacement stage's record: replacing is {priors, ledger}; the draw folder must hold exactly the
    replacements now (replacements_of, recomputed) in their order, and its REPLACEMENTS_FILE must be that record."""
    if not (isinstance(replacing, dict) and sorted(replacing) == ['ledger', 'priors']):
        raise G14Error('a replacement stage is {priors, ledger}')
    rec = replacements_of(replacing['priors'], replacing['ledger'], block)
    if [r['person_id'] for r in mfst['people']] != rec['people']:
        raise G14Error('the draw folder does not hold exactly the replacements (split_guard\'s, at this ledger)')
    try:
        with open(os.path.join(draw_dir, REPLACEMENTS_FILE), 'rb',
                  opener=lambda p, flags: os.open(p, flags | os.O_NOFOLLOW)) as f:
            data = f.read()
    except OSError:
        raise G14Error('the draw folder has no replacement record') from None
    if data != canon(rec):
        raise G14Error('the draw folder\'s replacement record is not the one at these priors and this ledger')
    return dict(rec, draw_record_sha256=sha256_bytes(data))


def stage(draw_dir, render_dirs, pool_dir, out, run_id, read_id, pool_rec=None, screen_people=None,
          screen_pool=None, subset=None, replacing=None):
    """Write the read's inputs to OUT (module docstring); returns the stage manifest. screen_people, screen_pool and
    pool_rec are r3a_render's and r3a_target's unless given (tests). Refused (G14Error, before OUT is made): OUT inside
    the repository, not on D: (d_problem) or existing; a run ID or read ID of another form; a render folder twice or
    the pool folder not one of them; folders of another template, build, tier, device or pooled mean, or a folder
    whose pool_from is not the pool folder (folder_problems); a person in two folders, or the folders not covering the
    draw's people exactly; a pooled mean that is not T-START's; a shot whose file is not its sha256 or not a PNG; a
    sha256 listed twice. OUT is made by os.mkdir (its parent exists; never a link), after d_problem runs again, and
    must then be a folder on D:'s device.

    pool_dir None (S2, PEOPLE_STAGE_VERSION): the people only, with no pooled mean, no pool record and no
    T-START check; every folder must have skipped the pooled mean onto one pool folder (people_folder_problems).

    subset (people-only only; S2 plan (b)): the folders hold exactly the subset's people instead of the
    draw's, and the stage manifest records the subset (subset_of: its ranking's sha256, the prior subset stages, and
    whether this is the final stage, which must complete an exact cover of the draw's listed people)."""
    R, T = _mods()
    R.install_hook()                                     # R-1: no label or library-state open in this process
    screen_people = screen_people or R.screen_people
    screen_pool = screen_pool or R.screen_pool
    if not (isinstance(run_id, str) and RUN_RE.fullmatch(run_id)) or not (isinstance(read_id, str)
                                                                          and NAME_RE.fullmatch(read_id)):
        raise G14Error('the run ID and read ID are plain names')
    if _inside(out, ROOT):
        raise G14Error('OUT lies outside the repository (the shots are MetaHuman-derived: D: only)')
    why = d_problem(out)
    if why:
        raise G14Error(why)
    if os.path.lexists(out):
        raise G14Error('OUT exists: a read\'s inputs are written once')
    dirs = [os.path.realpath(d) for d in render_dirs]
    if not dirs or len(set(dirs)) != len(dirs):
        raise G14Error('each render folder once')
    people_only = pool_dir is None
    if not people_only and os.path.realpath(pool_dir) not in dirs:
        raise G14Error('the pool folder is one of the render folders')
    if subset is not None and not people_only:
        raise G14Error('a subset stage is a people-only stage (no --pool-folder)')
    if replacing is not None and (not people_only or subset is not None):
        raise G14Error('a replacement stage is a people-only stage of its whole replacement draw (no subset)')
    probs = people_folder_problems(dirs) if people_only else folder_problems(dirs, pool_dir)
    if probs:
        raise G14Error('; '.join(probs[:3]))
    draw_mfst = os.path.join(draw_dir, 'manifest.json')
    with open(draw_mfst, 'rb') as f:
        mfst = json.loads(f.read())
    want = [r['person_id'] for r in mfst['people']]
    sub = None if subset is None else subset_of(subset, want, sha256_file(draw_mfst), mfst.get('block'))
    rpl = None if replacing is None else replacement_of(replacing, draw_dir, mfst, mfst.get('block'))
    if sub is not None:
        keep = set(sub['people'])
        want = [p for p in want if p in keep]
    rows, where = [], {}
    try:
        for d in dirs:
            for row in screen_people(d, draw_dir):
                if row['person_id'] in where:
                    raise G14Error('a person is in two render folders')
                where[row['person_id']] = d
                rows.append(row)
        if sorted(where) != sorted(want):
            raise G14Error(f'the render folders hold {len(where)} of the {"subset" if sub else "draw"}\'s '
                           f'{len(want)} people, or others')
        if not people_only:
            rec = pool_rec if pool_rec is not None else default_pool_record()
            if (rec.get('meta') or {}).get('face_state_sha256') != T.T_START_POOL_SHA:
                raise G14Error('the pool record is not T-START\'s pooled mean')
            prow = screen_pool(os.path.realpath(pool_dir), rec)
    except (R.RenderError, T.TargetError) as e:
        raise G14Error(str(e)) from None
    order = {p: i for i, p in enumerate(want)}
    rows.sort(key=lambda r: order[r['person_id']])
    shots = []                                           # (sha256, file)
    for row in rows:
        for s in row['shots']:
            shots.append((s['image_sha256'], os.path.join(where[row['person_id']], row['person_id'],
                                                          f'{s["shot"]}.png')))
    for s in ([] if people_only else prow['shots']):
        shots.append((s['image_sha256'], os.path.join(os.path.realpath(pool_dir), 'r3a_pool_mean',
                                                      f'{s["shot"]}.png')))
    shas = [h for h, _p in shots]
    if len(set(shas)) != len(shas) or not all(isinstance(h, str) and SHA_RE.fullmatch(h) for h in shas):
        raise G14Error('every shot is one sha256, listed once')
    blobs = {}
    for h, p in shots:
        with open(p, 'rb', opener=lambda path, flags: os.open(path, flags | os.O_NOFOLLOW)) as f:
            data = f.read()
        if sha256_bytes(data) != h or not data.startswith(PNG_MAGIC):
            raise G14Error('a shot\'s file is not the PNG of its sha256')
        blobs[h] = data
    why = d_problem(out)                                 # again, just before the first write
    if why:
        raise G14Error(why)
    try:
        os.mkdir(out)                                    # the parent exists; an existing name or link refuses
    except OSError as e:
        raise G14Error(f'OUT cannot be made ({e.strerror}): its parent folder must exist on D:') from None
    st = os.lstat(out)
    if not (os.path.isdir(out) and not os.path.islink(out)) or st.st_dev != os.stat(D_MOUNT).st_dev:
        os.rmdir(out)
        raise G14Error('OUT is not a folder on D:\'s device')
    os.mkdir(os.path.join(out, 'stage'))
    images = {}
    for h in shas:
        n = f'{h}.{EXT}'
        _write_new(os.path.join(out, 'stage', n), blobs[h])
        images[n] = h
    spec = {'run_id': run_id, 'read_id': read_id, 'out_name': OUT_NAME, 'attempt': 1, 'images': images,
            'stage_dir': os.path.realpath(os.path.join(out, 'stage'))}
    data = {'people_r3a.json': canon(rows), 'read_spec.json': canon(spec)}
    if not people_only:
        data.update({'people_pool.json': canon([prow]), 'pool_record.json': canon(rec)})
    version = PEOPLE_STAGE_VERSION if people_only else STAGE_VERSION
    files = STAGE_FILES[version]
    for n in files:
        _write_new(os.path.join(out, n), data[n])
    n_pool = 0 if people_only else len(prow['shots'])
    sm = {'version': version, 'n_people': len(rows), 'n_people_shots': len(shas) - n_pool,
          'n_pool_shots': n_pool, 'n_images': len(shas),
          'files': {n: sha256_bytes(data[n]) for n in files},
          'draw_manifest_sha256': sha256_file(draw_mfst), 'block': mfst.get('block'),
          'render_folders': [{'path': d, 'screen_manifest_sha256': sha256_file(os.path.join(d, 'screen_manifest.json')),
                              'people': sorted(p for p, w in where.items() if w == d),
                              'pool': not people_only and d == os.path.realpath(pool_dir)} for d in dirs],
          'pool_face_sha256': None if people_only else rec['meta']['face_state_sha256'],
          'blocked_label_opens': len(R.BLOCKED)}
    if sub is not None:
        sm['subset'] = sub
    if rpl is not None:
        sm['replacement'] = rpl
    _write_new(os.path.join(out, 'stage_manifest.json'), canon(sm))
    return sm


# ------------------------------------------------------------------------------------------------ read
def load_spec(path):
    with open(path, 'rb') as f:
        spec = json.loads(f.read())
    sd = spec.get('stage_dir') if isinstance(spec, dict) else None
    if not (isinstance(sd, str) and os.path.realpath(sd) == os.path.join(os.path.realpath(os.path.dirname(path)),
                                                                           'stage')):
        raise G14Error('the spec\'s stage folder is OUT/stage next to it')
    sm_path = os.path.join(os.path.dirname(path), 'stage_manifest.json')
    with open(sm_path, 'rb') as f:
        sm = json.loads(f.read())
    files = STAGE_FILES.get(sm.get('version')) if isinstance(sm, dict) else None
    if files is None or not isinstance(sm.get('files'), dict) or sorted(sm['files']) != sorted(files):
        raise G14Error('the stage manifest is not a people read\'s or a preset read\'s (its version and files)')
    for n in files:
        if sha256_file(os.path.join(os.path.dirname(path), n)) != sm['files'][n]:
            raise G14Error(f'{n} is not the stage manifest\'s')
    if len(spec.get('images') or {}) != sm['n_images']:
        raise G14Error('the spec does not hold the stage manifest\'s images')
    return spec, sm


def output_problems(path, spec, screen=None):
    """Why the fetched judge output is not this read's: it must name exactly the staged images, each at its sha256,
    and pass screen.load_reads (judge_output_problems, every row at its image's sha256)."""
    try:
        with open(path, 'rb') as f:
            J = json.loads(f.read())
    except (OSError, ValueError):
        return ['the output does not read as JSON']
    imgs = J.get('images') if isinstance(J, dict) else None
    if not isinstance(imgs, dict) or imgs != spec['images']:
        return ['the output does not name exactly the staged images (name: sha256)']
    if screen is None and not os.path.isfile(SCREEN_PATH):
        raise G14Error('needs design/primitives/adult_screen/screen.py (the adults-only screen, removed from the '
                       'pipeline), which this repository does not ship')
    S = screen or _load('p26b_g14_screen', SCREEN_PATH)
    _by, refused, _files = S.load_reads([path])
    return [f'screen.load_reads refused it: {"; ".join(str(x) for x in refused[0][1])[:300]}'] if refused else []


def read(spec_path, ruling, round_id=None, attempt=1, rent=None, poll_s=60, max_wait_s=3600, mods=None, cfg=None,
         screen=None):
    """The judge read (module docstring); returns {round_id, out, sha256, n_images, cost}. mods: (box_round,
    keep_reader) (tests; default l1a())."""
    spec, sm = load_spec(spec_path)
    if attempt not in (1, 2):
        raise G14Error('--attempt is 1 or 2')
    spec = dict(spec, attempt=attempt)
    BR, KR = mods or l1a()
    KR.JudgeReader.check_spec(spec)
    cfg = cfg or BR.Config()
    if round_id is None:
        rnd = BR.BoxRound.open(cfg, spec['run_id'], 'judge', ruling)
    else:
        rnd = BR.BoxRound.load(cfg, round_id)
        if rnd.run_id != spec['run_id'] or rnd.role != 'judge':
            raise G14Error('the round is not this read\'s judge round')
    print(f'round {rnd.round_id}', flush=True)
    local = None
    errs = {'run': 0, 'total': 0}
    with KR.judge_session(rnd, ruling, rent=rent) as reader:

        def poll():                                      # rides out POLL_ERRORS_MAX ReaderErrors in a row (ssh hiccups)
            while True:
                try:
                    got = reader.poll(spec)
                except KR.ReaderError as e:
                    errs['run'] += 1
                    errs['total'] += 1
                    if errs['run'] > POLL_ERRORS_MAX:
                        raise G14Error(f'{errs["run"]} polls in a row failed (last: {str(e)[:160]})') from None
                    cfg.sleep(poll_s)
                    continue
                errs['run'] = 0
                return got
        st, local = poll()
        if st == 'lost':
            try:
                reader.launch(spec)
            except KR.ReaderError as e:
                raise G14Error(f'attempt {attempt} cannot start ({str(e)[:200]}): if it was launched and lost, run '
                               f'again with --attempt {attempt + 1} (attempt 2 is the last)') from None
            st = 'running'
        t0 = cfg.clock()
        while st != 'done':
            if st == 'lost':
                raise G14Error(f'attempt {attempt} was lost (its process ended without an output, or its box is gone)')
            if cfg.clock() - t0 > max_wait_s:
                raise G14Error(f'the read did not end in {max_wait_s} s')
            d = rnd.tend(ruling)
            if d[0] == 'stop':
                raise G14Error(f'the read was stopped: {str(d[1])[:200]}')
            cfg.sleep(poll_s)
            st, local = poll()
    last = rnd.last('deleted') or {}
    res = {'round_id': rnd.round_id, 'out': local, 'sha256': sha256_file(local), 'n_images': sm['n_images'],
           'poll_errors': errs['total'],
           'cost': {k: last.get(k) for k in ('dph', 'billed_min', 'billed_usd', 'confirmed')}}
    bad = output_problems(local, spec, screen)
    if bad:
        raise G14Error('the fetched output is not this read\'s: ' + '; '.join(bad))
    return res


def screen_commands(out_dir, reads_path, ledger, generator_pin, source, py=None, kinds=STAGE_KINDS[STAGE_VERSION]):
    """The screen.py passes over one judge output (the coordinator's: a pass registers refusals): for a people read
    the dev people, then the pooled mean alone; for a preset read (kinds ('preset',)) the 28 presets together.
    Outputs go to OUT/screen_<kind>/ (made by the caller)."""
    py = py or sys.executable
    cmds = []
    for kind in kinds:
        d = os.path.join(out_dir, f'screen_{kind}')
        cmds.append([py, '-I', '-B', SCREEN_PATH, '--people', os.path.join(out_dir, f'people_{kind}.json'),
                     '--reads', reads_path, '--ledger', ledger, '--source', f'{source}:{kind}',
                     '--generator-pin', generator_pin, '--table', os.path.join(d, 'g14_table.jsonl'),
                     '--report', os.path.join(d, 'g14_report.json')])
    return cmds


# ------------------------------------------------------------------------------------------------ CLI
def parser():
    ap = argparse.ArgumentParser(prog='r3a_g14_read.py', description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('stage')
    s.add_argument('--draw', required=True)
    s.add_argument('--renders', nargs='+', required=True)
    g = s.add_mutually_exclusive_group(required=True)
    g.add_argument('--pool-folder')
    g.add_argument('--people-only', action='store_true',
                   help='no pooled mean in this read (S2; stage\'s pool_dir None)')
    s.add_argument('--out', required=True)
    s.add_argument('--run-id', required=True)
    s.add_argument('--read-id', required=True)
    s.add_argument('--subset', default=None, metavar='IDS_FILE',
                   help='people-only: stage these listed people only (one person id per line)')
    s.add_argument('--subset-rank', default=None, metavar='RANK.json', help='with --subset: the start ranking')
    s.add_argument('--subset-rank-sha256', default=None)
    s.add_argument('--prior-stage', nargs='*', default=[], help='with --subset: the earlier subset stages')
    s.add_argument('--final', action='store_true',
                   help='with --subset: the last subset stage (every person the ledger admits now in one stage)')
    s.add_argument('--ledger', default=None, help='with --final or --replacing: the block ledger (at --ledger-sha256)')
    s.add_argument('--ledger-sha256', default=None)
    s.add_argument('--replacing', nargs=5, action='append', default=None,
                   metavar=('STAGE', 'TABLE', 'TABLE_SHA256', 'REPORT', 'REPORT_SHA256'),
                   help='people-only: a replacement stage of a replacement draw (draw-replacements); each prior stage '
                        'where refused people were read, with its real pass\'s table and report')
    dr = sub.add_parser('draw-replacements')
    dr.add_argument('--block', required=True)
    dr.add_argument('--runid-file', required=True)
    dr.add_argument('--ledger', required=True)
    dr.add_argument('--ledger-sha256', required=True)
    dr.add_argument('--prior', nargs=5, action='append', required=True,
                    metavar=('STAGE', 'TABLE', 'TABLE_SHA256', 'REPORT', 'REPORT_SHA256'))
    dr.add_argument('--out', required=True)
    r = sub.add_parser('read')
    r.add_argument('spec')
    r.add_argument('--ruling', required=True)
    r.add_argument('--round', default=None)
    r.add_argument('--attempt', type=int, default=1)
    r.add_argument('--max-wait-s', type=float, default=3600)
    r.add_argument('--ledger', default=MAIN_LEDGER,
                   help='the block ledger the screen passes read (ruled 17 Nov: main\'s photoreal/block_ledger.json)')
    r.add_argument('--generator-pin', default='<GENERATOR_PIN>',
                   help='the screen passes\' generator pin (printed commands only; the coordinator\'s)')
    return ap


def main(argv=None):
    a = parser().parse_args(argv)

    def priors(xs):
        return [{'stage': x[0], 'table': (x[1], x[2]), 'report': (x[3], x[4])} for x in xs]

    led = None if a.cmd == 'read' or a.ledger is None else (a.ledger, a.ledger_sha256)
    try:
        if a.cmd == 'draw-replacements':
            mfst, rec = draw_replacements(priors(a.prior), led, a.block, a.runid_file, a.out)
            print(json.dumps({'people': rec['people'], 'n_refused': len(rec['map']),
                              'manifest_sha256': sha256_file(os.path.join(a.out, 'manifest.json')),
                              'record_sha256': sha256_file(os.path.join(a.out, REPLACEMENTS_FILE)),
                              'n_flagged': (mfst.get('reach') or {}).get('n_flagged')}))
            return 0
        if a.cmd == 'stage':
            if (a.ledger is None) != (a.ledger_sha256 is None):
                raise G14Error('--ledger and --ledger-sha256 go together')
            subset = None
            if a.subset is not None:
                if not (a.people_only and a.subset_rank and a.subset_rank_sha256):
                    raise G14Error('--subset needs --people-only, --subset-rank and --subset-rank-sha256')
                with open(a.subset, encoding='utf-8') as f:
                    ids = [x.strip() for x in f.read().splitlines() if x.strip()]
                subset = {'people': ids, 'rank': (a.subset_rank, a.subset_rank_sha256), 'prior': a.prior_stage,
                          'final': a.final}
                if a.final and led is not None:
                    subset['ledger'] = led
            elif a.subset_rank or a.subset_rank_sha256 or a.prior_stage or a.final:
                raise G14Error('--subset-rank, --prior-stage and --final go with --subset')
            replacing = None
            if a.replacing:
                if led is None:
                    raise G14Error('--replacing needs --ledger and --ledger-sha256')
                replacing = {'priors': priors(a.replacing), 'ledger': led}
            elif led is not None and not (a.subset and a.final):
                raise G14Error('--ledger goes with --final or --replacing')
            sm = stage(a.draw, a.renders, a.pool_folder, a.out, a.run_id, a.read_id, subset=subset, replacing=replacing)
            out = {k: sm[k] for k in ('n_people', 'n_people_shots', 'n_pool_shots', 'n_images', 'blocked_label_opens')}
            if 'subset' in sm:
                out.update({k: sm['subset'][k] for k in ('n_covered', 'n_listed', 'final')})
            if 'replacement' in sm:
                out.update(replaced=sorted(sm['replacement']['map']), people=sm['replacement']['people'])
            print(json.dumps(out))
            return 0
        res = read(a.spec, a.ruling, round_id=a.round, attempt=a.attempt, max_wait_s=a.max_wait_s)
    except G14Error as e:
        print(f'refused: {e}', file=sys.stderr)
        return 2
    except OSError as e:
        if a.cmd != 'stage':
            raise
        print(f'refused: {type(e).__name__}: {e}', file=sys.stderr)
        return 2
    print(json.dumps(res, sort_keys=True, default=str))
    out_dir = os.path.dirname(os.path.abspath(a.spec))
    with open(a.spec, 'rb') as f:
        spec = json.loads(f.read())
    with open(os.path.join(out_dir, 'stage_manifest.json'), 'rb') as f:
        kinds = STAGE_KINDS[json.loads(f.read())['version']]
    for c in screen_commands(out_dir, res['out'], a.ledger, a.generator_pin, f'g14:{spec["run_id"]}', kinds=kinds):
        print('screen pass (coordinator):', ' '.join(c))
    return 0


if __name__ == '__main__':
    with contextlib.suppress(BrokenPipeError):
        sys.exit(main())
