"""R3a dataset mode's preparation on the laptop: the stage tree, R2g-a's two task lists and the
plan inputs: the steps before `runner/r3a_dataset.py plan`. Nothing here chooses. Every person, ref and row comes from
the draw folder, the screened render folders, the G14 gates, split_guard and R2g-a's generators; every file is copied
byte for byte and pinned by its sha256; every output is written once.

  stage   python3 -I -B runner/r3a_dataset_prep.py stage --draw DRAW --renders R [R ...]
              --people-gate TABLE REPORT --pool-gate TABLE REPORT --pool-state FILE --eval-shot FILE
              --template mh:DIR --runid-file FILE --ledger FILE --out STAGE
  lists   python3 -I -B runner/r3a_dataset_prep.py lists --stage STAGE --split dev|train [--avoid TEST_ROWS.jsonl]
              [--pool-record FILE --pool-record-sha256 SHA] --runid-file FILE --ledger FILE --out LISTS
  inputs  python3 -I -B runner/r3a_dataset_prep.py inputs --stage STAGE --lists LISTS --base BASE.json --out FILE

The stage tree (strictly under /data/chargen_data; built in <STAGE>.part and renamed when complete; stage.json lists
every file with its sha256, and load_stage refuses a file it does not list, a changed file or a link):
  blocks/<block>/                the draw folder's regular files byte for byte (manifest.json, <pid>/target.json,
                                 <pid>/state.json, ...) and target_table.json (r3a_target.target_table on this copy)
  refs/<pid>/<ref>.png           each released person's screened images (r3a_render.screen_people's rows)
  gates/{people,pool}_{table,report}<ext>     the G14 screen's outputs (r3a_gate.Gate opens them)
  pool/pool_mean_state.json      T-START's pooled-mean state (the file's sha256 is r3a_target.T_START_POOL_SHA)
  eval/<name>                    P25's eval shot
  template/<folder>/             the MetaHuman template character's files (run_config's template: mh:<that folder>)
  shots/shot_records.jsonl       the released refs' shot records (P24c's RunConfig.shot_records):
                                 one row per staged ref, in release order, copied from its render folder's
                                 shot_records.jsonl (r3a_render.shot_records: that file at its manifest pin) as
                                 r3a_render.shot_line writes it; the row's person and shot must be the ref's. The
                                 records name HDRIs: the file stays on D: and is never printed.

Released people (the coordinator's ruling): every person of the render folders' screen rows, in the draw
manifest's order, whose r3a_target.admit_release passes now with its refs: {image_id = ref, view = the record shot's,
size = the PNG's (equal to the render row's), file = the staged image, shot = ref, image_sha256}, one per record shot
in record order. A person split_guard refuses (LedgerRefused) or the gate refuses (GateRefused) is skipped and counted
by cause; anything else stops the step, as r3a_target.people does. The ledger is read through r3a_target.Ledger only
(claim, close and refuse are never called); the run ID file is read there, privately, and never printed or recorded.

lists runs R2g-a's families_r3a.generate (small rows) and generate_full (full slots) on P26aSource over the staged
tree (its release_bundle seam left None: r3a_light.release_bundle) and writes small.jsonl, full.jsonl (families_r3a.
jsonl) and lists.json (their sha256s, the reports, the pooled-mean record's sha256s). The start's record is
r3a_target.pool_record on this tree unless --pool-record names the start read's own staged record (amendment 18f,
18 Nov: the S2 start's PASS row was read on 720c959's code): given_pool_record pins it by sha256, requires
T_START_POOL_SHA, and requires that pool_record rebuilt now with the record's own code dict is the file byte for byte
(so the state, shots, env and recipe are this tree's and only the code shas are the record's); lists.json then
records the file and the CODE files whose sha256 differs from this tree's (pool_record_file). inputs writes
plan_inputs.json: the operator's BASE (arm, dataset_run_id, dry_run, expected_s, extra_pins, keep, provisional, root,
run_config extras, seed, source, split) plus everything pinned here (class_weights, eval_shot, people_g14, pool_g14,
stage, target_table, task_lists; run_config's template, groom_builder and start_face). Printed: counts only.
"""
import argparse
import copy
import json
import os
import shutil
import stat
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if __package__:
    from . import r3a_dataset as R
else:                                                    # the CLI by path
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    import runner.r3a_dataset as R
J = R.J

VERSION = 'r3a_dataset_prep v1'
STAGE_FILE, LISTS_FILE = 'stage.json', 'lists.json'
SMALL_FILE, FULL_FILE = 'small.jsonl', 'full.jsonl'
POOL_REL = 'pool/pool_mean_state.json'
PNG_MAGIC = b'\x89PNG\r\n\x1a\n'
TABLE_NAME = 'target_table.json'                         # r3a_target_table.FILE
BASE_KEYS = ('arm', 'dataset_run_id', 'dry_run', 'expected_s', 'extra_pins', 'keep', 'provisional', 'root',
             'run_config', 'seed', 'source', 'split')
PREP_RC_KEYS = ('groom_builder', 'shot_records', 'start_face', 'template')
SHOT_REL = 'shots/shot_records.jsonl'                    # the run's shot records (P24c's RunConfig.shot_records)
GATE_PARTS = (('people', 'table'), ('people', 'report'), ('pool', 'table'), ('pool', 'report'))


class PrepError(RuntimeError):
    """Refused: nothing is left behind (a stage's .part folder is removed)."""


def mods():
    """(r3a_render, r3a_target, r3a_gate, families_r3a) of this tree."""
    return J.runner_mod('r3a_render'), J.runner_mod('r3a_target'), J.runner_mod('r3a_gate'), R.families()


def read_regular(path):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise PrepError(f'{path}: not a regular file')
        with os.fdopen(fd, 'rb') as f:
            fd = None
            return f.read()
    finally:
        if fd is not None:
            os.close(fd)


def write_new(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644)
    with os.fdopen(fd, 'wb') as f:
        f.write(data)
    return J.sha256_bytes(data)


def tree_files(top):
    """{relative path: absolute path} of every regular file under top; a link or any other kind refuses."""
    out = {}
    for d, dirs, files in os.walk(top, followlinks=False):
        for n in dirs + files:
            p = os.path.join(d, n)
            st = os.lstat(p)
            if stat.S_ISLNK(st.st_mode):
                raise PrepError(f'{os.path.relpath(p, top)}: a link (never followed)')
            if n in files and not stat.S_ISREG(st.st_mode):
                raise PrepError(f'{os.path.relpath(p, top)}: not a regular file')
            if n in files:
                out[os.path.relpath(p, top)] = p
    return out


def shot_lines(released, by_sha, line_of):
    """The run's shot_records.jsonl lines (P24c's form; line_of: r3a_render.shot_line, allow_nan=False): one per
    released ref, in release order, the row of its image_sha256 (by_sha), whose person and shot must be the ref's.
    An image_sha256 written twice refuses (coordinator, 17 Nov: a write-time seen-set; f1's reader keys by it)."""
    lines, seen = [], set()
    for pid, refs in released.items():
        for r in refs:
            row = by_sha.get(r['image_sha256'])
            if row is None or row['person_id'] != pid or row['shot'] != r['shot']:
                raise PrepError(f'{pid} {r["shot"]}: its render folder holds no shot record of this image')
            if row['image_sha256'] in seen:
                raise PrepError(f'{pid} {r["shot"]}: an image sha256 would be written twice in the shot records')
            seen.add(row['image_sha256'])
            lines.append(line_of(row))
    return lines


def png_size(data):
    """[width, height] from a PNG's IHDR."""
    if not (data.startswith(PNG_MAGIC) and data[12:16] == b'IHDR'):
        raise PrepError('a ref image is not a PNG')
    return [int.from_bytes(data[16:20], 'big'), int.from_bytes(data[20:24], 'big')]


def template_dir(template):
    if not (isinstance(template, str) and template.startswith('mh:') and os.path.isabs(template[3:])):
        raise PrepError('the template is mh:<an absolute character folder>')
    d = template[3:].rstrip('/')
    if not os.path.isdir(d) or os.path.islink(d):
        raise PrepError('the template folder is not a folder')
    return d


# ------------------------------------------------------------------------------------------------ stage
def stage(out, draw_dir, render_dirs, people_gate, pool_gate, pool_state, eval_shot, template, runid_file,
          ledger_path, m=None, extra_draws=None):
    """Build the stage tree (module docstring) at out. people_gate / pool_gate: (table path, report path). extra_draws:
    optional sequence of (draw_dir, render_dirs) pairs from replacement draws of the same block (each draw's renders
    screened against its own draw manifest before the block folder is merged). Returns stage.json's object."""
    Rr, T, G, _F = m or mods()
    Rr.install_hook()                                    # R-1: no label open (r3a_render's audit hook)
    R.install_hook()
    out = os.path.abspath(out)
    why = R.data_root_problem(os.path.join(out, 'x'))
    if why:
        raise PrepError(f'the stage root: {why}')
    part = out + '.part'
    if os.path.lexists(out) or os.path.lexists(part):
        raise PrepError('the stage root (or its .part folder) exists: a stage is written once')
    tdir = template_dir(template)
    extra = [(os.path.abspath(ed), list(erds)) for ed, erds in (extra_draws or ())]
    if any(not erds for _ed, erds in extra):
        raise PrepError('each extra draw needs one or more render folders')
    all_renders = list(render_dirs) + [rd for _ed, erds in extra for rd in erds]
    if len(set(map(os.path.realpath, all_renders))) != len(all_renders) or not render_dirs:
        raise PrepError('one or more render folders, each once')
    draw = os.path.abspath(draw_dir)
    all_draws = [draw] + [ed for ed, _erds in extra]
    if len(set(map(os.path.realpath, all_draws))) != len(all_draws):
        raise PrepError('each draw folder may appear only once')
    for sd in all_draws:
        if os.path.lexists(os.path.join(sd, TABLE_NAME)):
            raise PrepError('the draw folder holds a target table already (the stage writes its own copy\'s)')
    pool_data = read_regular(pool_state)
    if J.sha256_bytes(pool_data) != T.T_START_POOL_SHA:
        raise PrepError('the pooled-mean state is not T-START\'s (its sha256 is not T_START_POOL_SHA)')
    os.makedirs(part)
    try:
        st = _build(part, draw, render_dirs, people_gate, pool_gate, pool_data, eval_shot, tdir, runid_file,
                    ledger_path, Rr, T, G, extra_draws=extra)
        os.rename(part, out)
    except BaseException:
        shutil.rmtree(part, ignore_errors=True)
        raise
    return st


def _build(part, draw, render_dirs, people_gate, pool_gate, pool_data, eval_shot, tdir, runid_file, ledger_path,
           Rr, T, G, extra_draws=()):
    files = {}

    def put(rel, data):
        files[rel] = write_new(os.path.join(part, rel), data)
        return os.path.join(part, rel)
    mfst = json.loads(read_regular(os.path.join(draw, 'manifest.json')))
    block = mfst.get('block')
    if not (isinstance(block, str) and J.rel_ok(block) and '/' not in block):
        raise PrepError('the draw manifest names no plain block id')
    blk_rel = f'blocks/{block}'
    source_draws = None
    if not extra_draws:
        for rel, p in sorted(tree_files(draw).items()):
            put(f'{blk_rel}/{rel}', read_regular(p))
        sources = [(os.path.join(part, blk_rel), list(render_dirs))]
    else:
        sources = [(draw, list(render_dirs))] + list(extra_draws)
        smans, seen_pids, source_draws = [], set(), []
        for sd, _srds in sources:
            raw_m = read_regular(os.path.join(sd, 'manifest.json'))
            sman = T.check_draw_dir(sd, 'stage') if hasattr(T, 'check_draw_dir') else json.loads(raw_m)
            if sman.get('block') != block:
                raise PrepError('every extra draw must belong to the same block')
            if sman.get('stopped') or (isinstance(sman.get('reach'), dict) and sman['reach'].get('n_flagged') != 0):
                raise PrepError('a draw folder is stopped or has flagged reachability')
            sd_files = tree_files(sd)
            for row in sman.get('people') or ():
                pid, pdir = row.get('person_id'), row.get('dir')
                if not isinstance(pid, str) or pid in seen_pids:
                    raise PrepError('a person appears in two draw folders')
                if not (isinstance(pdir, str) and J.rel_ok(pdir) and '/' not in pdir):
                    raise PrepError(f'{pid}: draw manifest dir is not a plain folder name')
                seen_pids.add(pid)
                prefix = pdir + '/'
                pfiles = [(rel, p) for rel, p in sorted(sd_files.items()) if rel.startswith(prefix)]
                if not pfiles:
                    raise PrepError(f'{pid}: no files under {pdir}/ in draw folder')
                for rel, p in pfiles:
                    put(f'{blk_rel}/{rel}', read_regular(p))
            smans.append(sman)
            source_draws.append({'draw_manifest_sha256': J.sha256_bytes(raw_m),
                                 'n_people': len(sman.get('people') or [])})
        merged = copy.deepcopy(smans[0])
        merged['people'] = [row for sm in smans for row in sm.get('people') or ()]
        if isinstance(merged.get('reach'), dict):
            if any(not isinstance(sm.get('reach'), dict) or sm['reach'].get('n_flagged') != 0 for sm in smans):
                raise PrepError('every merged draw must carry clean reachability')
            merged['reach'] = dict(merged['reach'],
                                   n_targets=sum(sm['reach']['n_targets'] for sm in smans),
                                   n_flagged=0, flagged_people=[], flagged_pairs=[])
        merged['merged_draws'] = source_draws
        put(f'{blk_rel}/manifest.json', json.dumps(merged, indent=1, sort_keys=True).encode())
        mfst = merged
    blk = os.path.join(part, blk_rel)
    gates, grel = {}, {}
    for g, k in GATE_PARTS:
        src = (people_gate if g == 'people' else pool_gate)[0 if k == 'table' else 1]
        rel = f'gates/{g}_{k}{os.path.splitext(src)[1]}'
        put(rel, read_regular(src))
        grel.setdefault(g, {})[k] = rel
    for g in ('people', 'pool'):
        t, r = grel[g]['table'], grel[g]['report']
        gates[g] = G.Gate(os.path.join(part, t), files[t], os.path.join(part, r), files[r])
    put(POOL_REL, pool_data)
    ev_rel = f'eval/{os.path.basename(eval_shot)}'
    put(ev_rel, read_regular(eval_shot))
    tpl_rel = f'template/{os.path.basename(tdir)}'
    for rel, p in sorted(tree_files(tdir).items()):
        put(f'{tpl_rel}/{rel}', read_regular(p))
    ledger = T.Ledger(block, runid_file, ledger_path)
    screened, folders = {}, []
    all_render_dirs = []
    for sdraw, srds in sources:
        for rd in srds:
            all_render_dirs.append(rd)
            rows = Rr.screen_people(rd, sdraw)
            for row in rows:
                if row['person_id'] in screened:
                    raise PrepError('a person is in two render folders')
                screened[row['person_id']] = (rd, row)
            folders.append({'path': os.path.abspath(rd),
                            'screen_manifest_sha256': J.sha256_file(os.path.join(rd, 'screen_manifest.json')),
                            'people': [r['person_id'] for r in rows]})
    released, rel_refs, skipped = {}, {}, {'split_guard': 0, 'gate': 0}
    for pid in [p['person_id'] for p in mfst['people'] if p['person_id'] in screened]:
        rd, row = screened[pid]
        rec, _mrow = T.block_record(blk, pid)
        shas = {s['shot']: s['image_sha256'] for s in row['shots']}
        refs, imgs = [], []
        for s in rec['shots']:
            h = shas.get(s['ref'])
            data = read_regular(os.path.join(rd, pid, f'{s["ref"]}.png')) if h else None
            if data is None or J.sha256_bytes(data) != h:
                raise PrepError(f'{pid}: its screened image of {s["ref"]} is missing or changed')
            rel = f'refs/{pid}/{s["ref"]}.png'
            refs.append({'image_id': s['ref'], 'view': s['view'], 'size': png_size(data),
                         'file': os.path.join(part, rel), 'shot': s['ref'], 'image_sha256': h})
            imgs.append((rel, data))
        try:
            T.admit_release(rec, refs, gates['people'], ledger, blk)
        except T.LedgerRefused:
            skipped['split_guard'] += 1
            continue
        except G.GateRefused:
            skipped['gate'] += 1
            continue
        for rel, data in imgs:
            put(rel, data)
        released[pid] = refs
        rel_refs[pid] = [dict(r, file=os.path.relpath(r['file'], part)) for r in refs]
    if not released:
        raise PrepError('no screened person is released (every one refused, or none screened)')
    by_sha = {}
    for rd in all_render_dirs:                                # each folder's records at its manifest pin
        for row in Rr.shot_records(rd):
            if row['image_sha256'] in by_sha:
                raise PrepError('an image sha256 has shot records in two render folders')
            by_sha[row['image_sha256']] = row
    lines = shot_lines(released, by_sha, Rr.shot_line)
    put(SHOT_REL, b''.join(lines))
    tpath, tsha = T.target_table(blk, gates['people'], ledger, released)
    files[os.path.relpath(tpath, part)] = tsha
    st = {'version': VERSION, 'block': block, 'block_rel': blk_rel, 'gates': grel, 'pool_mean': POOL_REL,
          'eval_shot': ev_rel, 'template': tpl_rel, 'target_table': {'rel': os.path.relpath(tpath, part),
                                                                     'sha256': tsha},
          'draw_manifest_sha256': files[f'{blk_rel}/manifest.json'], 'render_folders': folders,
          'released': rel_refs, 'skipped': skipped, 'n_screened': len(screened),
          'shot_records': {'rel': SHOT_REL, 'n': len(lines)},
          'ledger': {'path': os.path.abspath(ledger_path), 'sha256': J.sha256_file(ledger_path)},
          'files': dict(sorted(files.items())), 'blocked_label_opens': len(R.BLOCKED)}
    if source_draws is not None:
        st['source_draws'] = source_draws
    if R.label_key_hits(st):
        raise PrepError('stage.json would carry a label key (R-1)')
    write_new(os.path.join(part, STAGE_FILE), json.dumps(st, indent=1, sort_keys=True).encode())
    return st


def load_stage(stage_root):
    """stage.json, with every listed file at its sha256 and no other file in the tree (no link)."""
    root = os.path.abspath(stage_root)
    st = json.loads(read_regular(os.path.join(root, STAGE_FILE)))
    if not (isinstance(st, dict) and st.get('version') == VERSION and isinstance(st.get('files'), dict)):
        raise PrepError(f'{STAGE_FILE} is not {VERSION}\'s')
    have = tree_files(root)
    have.pop(STAGE_FILE)
    if set(have) != set(st['files']):
        raise PrepError(f'the stage tree holds {len(set(have) - set(st["files"]))} unlisted and lacks '
                        f'{len(set(st["files"]) - set(have))} listed files')
    for rel, h in st['files'].items():
        if J.sha256_bytes(read_regular(have[rel])) != h:
            raise PrepError(f'{rel}: changed since the stage was built')
    return st


def pin(stage_root, st, rel):
    return {'path': os.path.join(os.path.abspath(stage_root), rel), 'sha256': st['files'][rel]}


def gate_objs(stage_root, st, G):
    out = {}
    for g in ('people', 'pool'):
        t, r = pin(stage_root, st, st['gates'][g]['table']), pin(stage_root, st, st['gates'][g]['report'])
        out[g] = G.Gate(t['path'], t['sha256'], r['path'], r['sha256'])
    return out


# ------------------------------------------------------------------------------------------------ lists
def given_pool_record(path, sha256, m=None):
    """(record, pin) of --pool-record (18f): the start read's own staged record (r3a_g14_read's pool_record.json),
    refused (PrepError) unless its bytes are sha256, it is the pinned start's (T_START_POOL_SHA), its code dict names
    exactly r3a_target.CODE, and r3a_target.pool_record rebuilt now with that code dict is the file byte for byte. pin:
    {path, sha256, code_differs: the CODE files whose sha256 is not this tree's}."""
    _Rr, T, _G, _F = m or mods()
    F = T.F
    if not (isinstance(sha256, str) and len(sha256) == 64 and all(c in '0123456789abcdef' for c in sha256)):
        raise PrepError('--pool-record-sha256 is 64 hex')
    raw = read_regular(path)
    if J.sha256_bytes(raw) != sha256:
        raise PrepError('the pool record file is not its pinned sha256')
    try:
        rec = json.loads(raw)
    except ValueError:
        raise PrepError('the pool record file is not JSON') from None
    if not isinstance(rec, dict) or (rec.get('meta') or {}).get('face_state_sha256') != T.T_START_POOL_SHA:
        raise PrepError('the pool record is not the pinned start\'s (T_START_POOL_SHA)')
    code = rec.get('code')
    if not isinstance(code, dict) or sorted(code) != sorted(T.CODE) or not all(
            isinstance(h, str) and len(h) == 64 for h in code.values()):
        raise PrepError('the pool record\'s code is not one sha256 per r3a_target.CODE file')
    inputs = F.Inputs()
    rebuilt, _state = T.pool_record(F.PoolSampler(inputs, F.SharedMeshGuard(inputs)), code=dict(code))
    if J.runner_mod('r3a_g14_read').canon(rebuilt) != raw:
        raise PrepError('the pool record is not r3a_target.pool_record rebuilt with its own code, byte for byte')
    now = T.code_shas()
    return rec, {'path': os.path.abspath(path), 'sha256': sha256,
                 'code_differs': sorted(p for p in T.CODE if code[p] != now[p])}


def lists(stage_root, out, split, runid_file, ledger_path, avoid_path=None, m=None, pool_rec=None,
          pool_record=None):
    """R2g-a's small rows and full slots on the staged tree (module docstring). Returns lists.json's object."""
    Rr, T, G, F = m or mods()
    Rr.install_hook()
    R.install_hook()
    root = os.path.abspath(stage_root)
    out = os.path.abspath(out)
    why = R.data_root_problem(os.path.join(out, 'x'))     # addendum 1: the rows carry per-person data
    if why:
        raise PrepError(f'the lists folder: {why}')
    if os.path.lexists(out):
        raise PrepError('the lists folder exists: lists are written once')
    if split == 'train' and avoid_path is None:
        raise PrepError('train lists avoid the test split\'s small rows: --avoid is required (S5)')
    st = load_stage(root)
    led = {'path': os.path.abspath(ledger_path), 'sha256': J.sha256_file(ledger_path)}    # read now (split_guard)
    pool_pin = None
    if pool_record is not None:                      # 18f: (path, sha256) of the start read's own record
        if pool_rec is not None:
            raise PrepError('pool_rec and pool_record are exclusive')
        pool_rec, pool_pin = given_pool_record(pool_record[0], pool_record[1], m)
    if pool_rec is None:
        pool_rec = J.runner_mod('r3a_g14_read').default_pool_record()
    if (pool_rec.get('meta') or {}).get('face_state_sha256') != T.T_START_POOL_SHA:
        raise PrepError('the pooled-mean record is not T-START\'s')
    gates = gate_objs(root, st, G)
    block, blk = st['block'], os.path.join(root, st['block_rel'])
    released = {pid: [dict(r, file=os.path.join(root, r['file'])) for r in refs]
                for pid, refs in st['released'].items()}
    tt = pin(root, st, st['target_table']['rel'])
    src = F.P26aSource(gate=gates['people'], ledger=T.Ledger(block, runid_file, ledger_path),
                       gates={G.PERSON: gates['people'], G.POOL_MEAN: gates['pool']}, block_dirs={block: blk},
                       full_block=block, pool_rec=pool_rec, released=released,
                       tables={block: (tt['path'], tt['sha256'])})
    avoid, avoid_pin = None, None
    if avoid_path is not None:
        avoid_sha = J.sha256_file(avoid_path)
        avoid_keys = [F.prompt_key(json.loads(x)) for x in R.read_lines(avoid_path)]
        avoid = {'sha256': avoid_sha, 'keys': avoid_keys}
        avoid_pin = {'path': os.path.abspath(avoid_path), 'sha256': avoid_sha, 'n': len(set(avoid_keys))}
    small, srep = F.generate(split, src, F.GROOM_BUILDER, avoid=avoid)
    full, frep = F.generate_full(split, src, F.GROOM_BUILDER)
    os.makedirs(out)
    res = {'version': VERSION, 'split': split, 'stage_sha256': J.sha256_file(os.path.join(root, STAGE_FILE)),
           'ledger': led,
           'pool_record': {'face_state_sha256': pool_rec['meta']['face_state_sha256'],
                           'recipe_sha256': pool_rec['meta']['recipe_sha256']},
           'avoid': avoid_pin,
           'reports': {'small': srep, 'full': frep}}
    if pool_pin is not None:
        res['pool_record_file'] = pool_pin
    for name, rows in (('small', small), ('full', full)):
        fn = SMALL_FILE if name == 'small' else FULL_FILE
        res[name] = {'path': os.path.join(out, fn), 'n': len(rows),
                     'sha256': write_new(os.path.join(out, fn), F.jsonl(rows).encode('utf-8'))}
    if R.label_key_hits(res):
        raise PrepError('lists.json would carry a label key (R-1)')
    write_new(os.path.join(out, LISTS_FILE), json.dumps(res, indent=1, sort_keys=True).encode())
    return res


# ------------------------------------------------------------------------------------------------ inputs
def inputs(stage_root, lists_dir, base, out, groom_builder):
    """plan_inputs.json from the operator's base and the stage's and lists' pins (module docstring)."""
    root = os.path.abspath(stage_root)
    if os.path.lexists(out):
        raise PrepError('the plan inputs file exists: written once')
    if not (isinstance(base, dict) and tuple(sorted(base)) == BASE_KEYS):
        raise PrepError(f'the base is exactly {BASE_KEYS}')
    rc = copy.deepcopy(base['run_config'])
    if not isinstance(rc, dict) or set(PREP_RC_KEYS) & set(rc):
        raise PrepError(f'the base run_config is a dict without {PREP_RC_KEYS} (the stage pins them)')
    st = load_stage(root)
    ls = json.loads(read_regular(os.path.join(lists_dir, LISTS_FILE)))
    if ls.get('version') != VERSION or ls.get('stage_sha256') != J.sha256_file(os.path.join(root, STAGE_FILE)):
        raise PrepError('the lists are not this stage\'s')
    if ls.get('split') != base['split']:
        raise PrepError('the lists are of another split than the base\'s')
    tl = {}
    for k in ('small', 'full'):
        p = ls[k]['path']
        if J.sha256_file(p) != ls[k]['sha256']:
            raise PrepError(f'the {k} task list changed since lists wrote it')
        tl[k] = {'path': p, 'sha256': ls[k]['sha256']}
    if ls['pool_record']['face_state_sha256'] != st['files'][st['pool_mean']]:
        raise PrepError('the lists\' pooled mean is not the staged one')
    rc.update(template='mh:' + os.path.join(root, st['template']), groom_builder=groom_builder,
              shot_records=pin(root, st, st['shot_records']['rel']),
              start_face={'sha256': st['files'][st['pool_mean']],
                          'recipe_sha256': ls['pool_record']['recipe_sha256']})
    inp = dict(copy.deepcopy(base), run_config=rc, task_lists=tl, avoid=copy.deepcopy(ls['avoid']),
               class_weights={'path': R.CLASS_WEIGHTS_FILE, 'sha256': J.sha256_file(R.CLASS_WEIGHTS_FILE)},
               eval_shot=pin(root, st, st['eval_shot']),
               people_g14={k: pin(root, st, st['gates']['people'][k]) for k in ('table', 'report')},
               pool_g14={k: pin(root, st, st['gates']['pool'][k]) for k in ('table', 'report')},
               stage={'root': root, 'blocks': {st['block']: st['block_rel']}, 'pool_mean': st['pool_mean']},
               target_table=pin(root, st, st['target_table']['rel']))
    if tuple(sorted(inp)) != tuple(sorted(R.INPUT_KEYS)):
        raise PrepError('the plan inputs are not exactly r3a_dataset.INPUT_KEYS')
    write_new(os.path.abspath(out), json.dumps(inp, indent=1, sort_keys=True).encode())
    return inp


def main(argv=None):
    ap = argparse.ArgumentParser(prog='r3a_dataset_prep.py', description='R3a dataset mode: stage, lists, inputs')
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('stage')
    s.add_argument('--draw', required=True)
    s.add_argument('--renders', nargs='+', required=True)
    s.add_argument('--extra-draw', nargs='+', action='append', default=[], metavar=('DRAW', 'RENDERS'),
                   help='additional replacement draw folder followed by one or more of its render folders')
    s.add_argument('--people-gate', nargs=2, required=True, metavar=('TABLE', 'REPORT'))
    s.add_argument('--pool-gate', nargs=2, required=True, metavar=('TABLE', 'REPORT'))
    s.add_argument('--pool-state', required=True)
    s.add_argument('--eval-shot', required=True)
    s.add_argument('--template', required=True)
    for q in (s, sub.add_parser('lists')):
        q.add_argument('--runid-file', required=True)
        q.add_argument('--ledger', required=True)
        q.add_argument('--out', required=True)
    lp = sub.choices['lists']
    lp.add_argument('--stage', required=True)
    lp.add_argument('--split', required=True, choices=('dev', 'train'))
    lp.add_argument('--avoid', default=None, help='the test split\'s small rows (jsonl): required for train')
    lp.add_argument('--pool-record', default=None, help='the start read\'s own pool_record.json (18f)')
    lp.add_argument('--pool-record-sha256', default=None)
    ip = sub.add_parser('inputs')
    ip.add_argument('--stage', required=True)
    ip.add_argument('--lists', required=True)
    ip.add_argument('--base', required=True)
    ip.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    if a.cmd == 'stage':
        extra = []
        for entry in a.extra_draw:
            if len(entry) < 2:
                raise SystemExit('--extra-draw takes DRAW followed by one or more render folders')
            extra.append((entry[0], entry[1:]))
        st = stage(a.out, a.draw, a.renders, a.people_gate, a.pool_gate, a.pool_state, a.eval_shot, a.template,
                   a.runid_file, a.ledger, extra_draws=extra or None)
        print(json.dumps({'stage': os.path.abspath(a.out), 'files': len(st['files']), 'released': len(st['released']),
                          'refs': sum(len(v) for v in st['released'].values()), 'skipped': st['skipped'],
                          'screened': st['n_screened'], 'blocked_label_opens': st['blocked_label_opens']}))
    elif a.cmd == 'lists':
        if (a.pool_record is None) != (a.pool_record_sha256 is None):
            raise SystemExit('--pool-record and --pool-record-sha256 go together')
        res = lists(a.stage, a.out, a.split, a.runid_file, a.ledger, avoid_path=a.avoid,
                    pool_record=None if a.pool_record is None else (a.pool_record, a.pool_record_sha256))
        print(json.dumps({'small': res['small']['n'], 'full': res['full']['n'], 'lists': os.path.abspath(a.out)}))
    else:
        with open(a.base, 'rb') as f:
            base = json.loads(f.read())
        inp = inputs(a.stage, a.lists, base, a.out, R.families().GROOM_BUILDER)
        print(json.dumps({'plan_inputs': os.path.abspath(a.out), 'keys': len(inp)}))
    return 0


if __name__ == '__main__':
    sys.exit(main())
