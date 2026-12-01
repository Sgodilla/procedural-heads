"""R3a dataset batches on rented boxes, the simple way (package BOX-simple). Laptop side.

One plain script, one box per NAME, one verb per step. Each verb can be run again after a fix; nothing here tears a box
down by itself except `down` (and `all`, at its end or on a failure). It writes no rule of its own for MetaHuman data:
the MetaHuman bundle goes up only through scene_server/tests/m1_box_v2.py (push and verify, that file unchanged), and
every other upload goes through bench/vastbox.py put, whose licence guard runs first.

    P=<the pinned venv python>
    $P -I -B runner/r3a_box_simple.py pack-code COMMIT [--r2-inputs DIR]     # laptop only: extra code, model files,
                                                                             # the frozen r2 inputs snapshot
    $P -I -B runner/r3a_box_simple.py pack-batch --batch DIR --k K --root R --state-root S --commit COMMIT
    $P -I -B runner/r3a_box_simple.py offers [--gpu "RTX 4090"]              # read-only listing (cpu names, prices)
    $P -I -B runner/r3a_box_simple.py rent NAME [--gpu ..] [--max-dph 1.2]   # FOREGROUND, never inside `timeout`
    $P -I -B runner/r3a_box_simple.py check NAME                             # Landlock, timer, cgroup, GPU: no upload yet
    $P -I -B runner/r3a_box_simple.py setup NAME --code TAR                  # venv, Blender, regime, gemm, net lock
    $P -I -B runner/r3a_box_simple.py push NAME [--limit-kbps 0]             # m1_box_v2 push + verify, then the job tree
    $P -I -B runner/r3a_box_simple.py prep NAME                              # env link, sandbox self-test, HDRIs, converter
    $P -I -B runner/r3a_box_simple.py run NAME --pack TAR [--budget-s S]     # one batch, detached, under the net lock
    $P -I -B runner/r3a_box_simple.py poll NAME | wait NAME                  # state; wait ends with the RESULT counts
    $P -I -B runner/r3a_box_simple.py fetch NAME                             # the job's --out folder back to D:
    $P -I -B runner/r3a_box_simple.py extend NAME MINUTES | status [NAME]
    $P -I -B runner/r3a_box_simple.py down NAME                              # delete, confirm, cost
    $P -I -B runner/r3a_box_simple.py all NAME --code TAR --pack TAR         # every step in order; always ends in down
More boxes, and batches of a later commit on boxes whose m1 bundle is an older one:
    $P -I -B runner/r3a_box_simple.py stage-check                            # m1's 18-minute stage re-check, once, shared
    $P -I -B runner/r3a_box_simple.py rent NAME; ... up NAME --code TAR [--tree OVERLAY_TAR]   # check..prep in one go
    $P -I -B runner/r3a_box_simple.py pack-code NEW --base M1COMMIT --r2-inputs DIR            # an overlay pack
    $P -I -B runner/r3a_box_simple.py run NAME --pack TAR --code OVERLAY_TAR                   # its tree, made on first use

What a box gets, and from where:
  /root/m1v2        m1_box_v2's bundle (server code at the commit, the MetaHuman pin-sets), pushed and verified by it
  /root/mhc         Blender 5.2.3 fetched by the box from the official mirrors (mh_character/vast/vast_blender.sh,
                    sha256 checked; missing X libraries by vast_xlibs.sh, signature checked, no apt)
  BS/extra          pack-code's tar: the runner-side code the m1 bundle leaves out (EXTRA, from git at the commit) and
                    the two LFM3 text files r2_inputs pins by md5 (tokenizer.json, chat_template.jinja); with
                    --r2-inputs also r2_inputs/: the coordinator's frozen inputs snapshot, its bytes unchanged
                    (MANIFEST.json at the commit's R2_MANIFEST_MD5), which every job then gets as $R2_INPUTS
  BS/code           the job tree: a copy of /root/m1v2/code with BS/extra/code on top (runner/, r1_codeact/ and r2/ in
                    one tree, as on the laptop)
  BS/py             a venv of the image's python with the laptop's numpy, tokenizers, jinja2 and pillow versions
  BS/hdri           the drawable HDRIs, fetched by the box itself (scene_server/box/hdri_fetch.py), never from the laptop
  BS/b/<run>        pack-batch's tar: batch/ (batch.json, items.jsonl) and stage/<rel> for exactly the files
                    `r3a_dataset.py stage-list --k K` names, each at its sha256
BS is /opt/chargen-bs (outside /root: the sandbox child runs as uid 65534). One episode at a time per box.
Never shipped (refused by name here, beside the guards): presets_meta.json, anything DiffLocks or MPI, HDRI images,
*.runid files, the block ledger. The laptop's state is one folder per NAME (its own vastbox state, log and journal),
so several boxes run side by side and no watchdog reads another box's files.
"""
import argparse
import fnmatch
import hashlib
import importlib.util
import io
import json
import os
import re
import shlex
import subprocess
import sys
import tarfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PY = sys.executable
VASTBOX = os.path.join(ROOT, 'bench', 'vastbox.py')
M1_BOX = os.path.join(ROOT, 'scene_server', 'tests', 'm1_box_v2.py')
STATE = os.path.join(os.path.expanduser('~'), '.local', 'state', 'chargen', 'box_simple')
OLD_EXCLUDE = os.path.join(os.path.expanduser('~'), '.local', 'state', 'chargen', 'box_round', 'host_exclude_r3a.json')
SSH_KEY = os.environ.get('CHARGEN_SSH_KEY') or os.path.join(os.path.expanduser('~'), '.ssh', 'id_ed25519')      # used by vastbox only
ROUNDS = os.path.join(os.path.expanduser('~'), '.local', 'state', 'chargen', 'box_round')   # the dashboard's /gen page
D_DATA = '/data/chargen_data/agent_tmp/box_simple'
LABEL = 'chargen-r3a-ds-'
DEADLINE_MIN = 170                 # the on-box timer fires at deadline + 5 min: under 3 hours
MIN_OFFER_H = 8                    # an offer must stay rentable this long: b1 was stopped by its host's
                                   # offer end 88 minutes after the rent, between two jobs
BS = '/opt/chargen-bs'
SESS = '/var/tmp/chargen-bs-sess'  # the episodes' session base, mode 0711 (the E7 lesson of 13 Nov)
M1_W = '/root/m1v2'
IMG_PY = '/venv/main/bin/python'
BS_PY = f'{BS}/py/bin/python'
BLENDER = '/root/mhc/blender/blender-5.2.3-linux-x64/blender'
BLENDER_SHA256 = '78486c018b4443efe5e75ab54c290ed8c15abafd249b862c2c9ce2530a918eec'   # the official 5.2.3 linux-x64 tar.xz
PIP = ('numpy==2.5.4', 'tokenizers==0.23.3', 'jinja2==3.1.6', 'markupsafe==3.0.4', 'pillow==13.0.0')   # the laptop's
# The measure service's own interpreter (full tasks): the laptop's venv_tools versions exactly, without
# onnxruntime (the measure code forbids it). --no-deps: this list is the whole venv.
MPIP = ('absl-py==2.5.1', 'certifi==2026.10.23', 'cffi==2.1.1', 'contourpy==1.4.0', 'cycler==0.12.1',
        'flatbuffers==25.12.19', 'fonttools==4.68.0', 'kiwisolver==1.5.1', 'matplotlib==3.11.2', 'mediapipe==1.2.2',
        'numpy==2.5.4', 'opencv-python-headless==5.0.0.93', 'opencv-contrib-python==5.0.0.93', 'packaging==26.3',
        'pillow==13.0.0', 'protobuf==7.36.2', 'pycparser==3.12', 'pyparsing==3.3.3', 'python-dateutil==4.0.0',
        'scipy==1.18.1', 'sounddevice==0.5.6', 'tzdata==2026.6')
MPY = f'{BS}/mpy/bin/python'
MEASURE_SUB = {'face_landmarker': ('models', 'mediapipe'), 'segmenter': ('models', 'mediapipe'), 'look_v1': ('calib',)}
# The two MediaPipe models are Google's public files. vastbox's licence guard refuses them inside a pack (their zip
# directory at the end of the file: "not checked ... fail closed", 21 Nov), so, as ruled, the box fetches them itself
# from Google and each must hash to pins.py's sha256; nothing is renamed or wrapped to pass the guard.
MP = 'https://storage.googleapis.com/mediapipe-models/'
MEASURE_URL = {'face_landmarker': MP + 'face_landmarker/face_landmarker/float16/1/face_landmarker.task',
               'segmenter': MP + 'image_segmenter/selfie_multiclass_256x256/float32/1/selfie_multiclass_256x256.tflite'}
# The runner-side code the m1 bundle does not carry (measured 21 Nov: the job's imports against m1_box_v2.code_files).
EXTRA = ('r1_codeact/*.py', 'design/primitives/r2/*', 'design/primitives/r2/data/*', 'design/primitives/dataengine/*.py',
         'design/primitives/proto/chargen/*', 'design/primitives/proto/chargen/skills/*',
         'design/primitives/make_example.py', 'design/primitives/cheatsheet.txt', 'design/primitives/cheatsheet_xml.txt',
         'design/primitives/skills.md', 'scene_server/box/hdri_fetch.py', 'photoreal/split_guard.py',
         'runner/data/r3a_pool_v2.json', 'mh_character/vast/vast_blender.sh', 'mh_character/vast/vast_xlibs.sh')
EXTRA_EXTS = ('.py', '.json', '.txt', '.md', '.sh')
# An overlay pack (pack-code NEW --base M1COMMIT) is refused when the two commits differ in any of these: the scene
# server, the MetaHuman folders and settings, the frozen files (coordinator's ruling).
OVERLAY_REFUSE = re.compile(
    r'scene_server/|mh_[^/]*/|photoreal/(block_ledger\.json|split_guard\.py)$|harness/envrender\.py$|'
    r'runner/r3a_(target|faces|gate|markers|reach|start)\.py$|design/primitives/(api\.json|cheatsheet\.txt|dsl\.py)$|'
    r'design/primitives/(serverlib|frozen|e2_face|v2_checks)/')
MODEL_FILES = ('tokenizer.json', 'chat_template.jinja')
NEVER = ('presets_meta', 'difflocks', 'smpl', 'famos', 'flame', 'scalp.ply', 'block_ledger', '.runid', '.hdr', '.exr',
         'nersemble')
# CPUs whose AVX-512 set matches the laptop's Blender numpy (SKX + CLX + CNL, no FP16): Zen 4/5, Ice Lake-SP, Rocket
# Lake. Only a pre-screen of offers (saves failed rents); the regime probe on the box decides.
CPU_OK = re.compile(r'Ryzen (Threadripper (PRO )?)?[3579]? ?(PRO )?[79]\d{3}|EPYC [49]\d{2}[45]|'
                    r'Xeon.* (Platinum|Gold|Silver) [5-8]3\d{2}|Xeon.* W-[123]3\d{2}|i[579]-11\d{3}', re.I)


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_BR = {}


def BR():
    """runner/box_round.py as a library: its probe parsers, the role's environment, the env link text. No round."""
    if 'm' not in _BR:
        _BR['m'] = _load('box_simple_box_round', os.path.join(HERE, 'box_round.py'))
    return _BR['m']


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def never(name):
    low = name.casefold()
    return next((n for n in NEVER if n in low and not (n in ('difflocks', 'smpl', 'flame', 'famos')
                                                        and low.endswith(('.py', '.sh')))), None)


def die(msg):
    raise SystemExit(f'box_simple: {msg}')


def need_vastbox(path):
    """path, when the box-rental tool is there; else a clear stop: every box call goes through bench/vastbox.py,
    which this repository does not ship."""
    if not os.path.isfile(path):
        die('needs bench/vastbox.py (the box-rental tool), which this repository does not ship')
    return path


# ------------------------------------------------------------------------------------------------ a box's laptop files
def box_dir(name):
    if not re.fullmatch(r'[a-z0-9][a-z0-9-]{0,30}', name or ''):
        die(f'a box name is lower-case letters, digits and dashes, not {name!r}')
    d = os.path.join(STATE, name)
    os.makedirs(d, mode=0o700, exist_ok=True)
    return d


def vb_env(name):
    d = box_dir(name)
    return dict(os.environ, VASTBOX_STATE=os.path.join(d, 'vb_state.json'), VASTBOX_LOG=os.path.join(d, 'vb.log'),
                VASTBOX_JOURNAL=os.path.join(d, 'vb_boxes.jsonl'), VASTBOX_SSH_KEY=SSH_KEY)


def vb_state(name):
    try:
        with open(vb_env(name)['VASTBOX_STATE']) as f:
            st = json.load(f)
    except (OSError, ValueError):
        return {}
    return st if isinstance(st, dict) else {}


def facts(name, **new):
    """box.json: what the steps learned about this box (cpus, the batch that runs). new: values to store."""
    p = os.path.join(box_dir(name), 'box.json')
    try:
        with open(p) as f:
            d = json.load(f)
    except (OSError, ValueError):
        d = {}
    if new:
        d.update(new)
        with open(p + '.tmp', 'w') as f:
            json.dump(d, f, indent=1, sort_keys=True)
        os.replace(p + '.tmp', p)
    return d


def note(name, step, t0, **kw):
    with open(os.path.join(box_dir(name), 'steps.jsonl'), 'a') as f:
        f.write(json.dumps(dict(kw, step=step, seconds=round(time.time() - t0, 1),
                                at=time.strftime('%F %T %Z')), sort_keys=True) + '\n')
    print(f'== {step}: {time.time() - t0:.0f} s {json.dumps(kw, sort_keys=True)[:600]}', flush=True)


def jr(name, ev, **kw):
    """One row in this rent's round journal, ROUNDS/<round>/round.jsonl, with box_round's event names and fields (the
    dashboard's /gen page reads it). Never a reason to stop a step."""
    try:
        rid = facts(name).get('round')
        if rid:
            os.makedirs(os.path.join(ROUNDS, rid), mode=0o700, exist_ok=True)
            t = time.time()
            BR().append_jsonl(os.path.join(ROUNDS, rid, 'round.jsonl'),
                              dict(kw, ev=ev, at=round(t, 3), laptop_utc=BR().utc(t)))
    except Exception as e:                         # noqa: BLE001
        print(f'(round journal: {type(e).__name__})', flush=True)


def vb(name, *args, capture=True, limit_s=None, tool=None):
    """tool: another worktree's bench/vastbox.py (the same tool; its own tree's licence list judges the upload)."""
    r = subprocess.run([PY, '-I', need_vastbox(tool or VASTBOX), *args], env=vb_env(name), text=True,
                       capture_output=capture, stdin=subprocess.DEVNULL, timeout=limit_s)
    return r.returncode, ((r.stdout or '') + (r.stderr or '')) if capture else ''


def vb_foreground(name, *args):
    """create and delete: a child in its own session, waited for through Ctrl-C (a cut create leaves a box billing).
    If the caller itself is killed, the child still runs to its end and vastbox records the box: read `status`."""
    p = subprocess.Popen([PY, '-I', need_vastbox(VASTBOX), *args], env=vb_env(name), stdin=subprocess.DEVNULL,
                         start_new_session=True)
    while True:
        try:
            return p.wait()
        except KeyboardInterrupt:
            print('waiting for vastbox to finish (it must not be cut)', flush=True)


def ssh(name, cmd, timeout=600, check=True):
    rc, out = vb(name, 'ssh', cmd, '--timeout', str(int(timeout)), limit_s=timeout + 90)
    if check and rc != 0:
        print(out[-3000:])
        die(f'box command failed (rc {rc})')
    return rc, out


def put(name, local, remote, limit_kbps=0, tool=None):
    rc, out = vb(name, 'put', local, remote, '--limit-kbps', str(int(limit_kbps)), limit_s=4 * 3600, tool=tool)
    if rc != 0:
        print(out[-2000:])
        die(f'vastbox put refused or failed (rc {rc}; 5 = the licence guard): nothing more is sent')


def live(name):
    st = vb_state(name)
    if not st.get('id') or st.get('deleted'):
        die(f'box {name}: no live box recorded')
    return st


def blas_unset():
    """The BLAS and numpy variables every job and regime probe runs without: box_round's native regime, plus the three
    thread counts, which the laptop's launcher unsets too (the one tested mode)."""
    return tuple(BR().NATIVE_UNSET) + ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')


def probe(name, mode, *args, python=IMG_PY, native=False, timeout=180):
    B = BR()
    with open(os.path.join(HERE, 'box_probe.py'), encoding='utf-8') as f:
        src = f.read()
    pre = B.env_prefix(blas_unset(), ()) if native else ''
    cmd = ' '.join(x for x in (pre, shlex.quote(python), '-I', '-B', '-c', shlex.quote(src), mode,
                               *[shlex.quote(str(a)) for a in args]) if x)
    _, out = ssh(name, cmd, timeout, check=False)
    return B.parse_probe(out, mode)


def refuse_host(name, category, problems):
    """A host the checks refuse: onto this package's exclude list; the caller deletes the box (`down`)."""
    st = vb_state(name)
    p = os.path.join(STATE, 'host_exclude.json')
    try:
        with open(p) as f:
            d = json.load(f)
    except (OSError, ValueError):
        d = {'machines': {}}
    mid = st.get('machine_id')
    if mid is not None:
        d['machines'].setdefault(str(mid), {'category': category, 'why': list(problems)[:5], 'box': st.get('id'),
                                            'added': time.strftime('%F %T %Z')})
        with open(p + '.tmp', 'w') as f:
            json.dump(d, f, indent=1)
        os.replace(p + '.tmp', p)
    jr(name, 'step_failed', step='host check', category=category, why=list(problems)[:5])
    die(f'HOST REFUSED ({category}): {"; ".join(problems)[:600]}\n  -> run `down {name}`, then rent again')


# ------------------------------------------------------------------------------------------------ packs (laptop only)
def git(*args, binary=False):
    r = subprocess.run(['git', '-C', ROOT, *args], capture_output=True, env=dict(os.environ, GIT_OPTIONAL_LOCKS='0'))
    if r.returncode != 0:
        die(f'git {args[0]}: {r.stderr.decode("utf-8", "replace").strip()[:300]}')
    return r.stdout if binary else r.stdout.decode('utf-8')


LEDGER_REL = 'photoreal/block_ledger.json'


def _add(tar, name, data, rows, mode=0o644, ruled=False):
    why = never(name)
    if why and not (ruled and name == f'code/{LEDGER_REL}'):
        die(f'{name}: a name that never ships ({why}); nothing packed')
    ti = tarfile.TarInfo(name)
    ti.size, ti.mode, ti.mtime = len(data), mode, 0
    tar.addfile(ti, io.BytesIO(data))
    rows.append(f'{hashlib.sha256(data).hexdigest()}  {name}')


def _finish(tar, rows, out, tmp, **more):
    _add(tar, 'SHA256SUMS', ('\n'.join(sorted(rows)) + '\n').encode(), [])
    tar.close()
    os.replace(tmp, out)
    rec = dict({'tar': out, 'sha256': sha256_file(out), 'bytes': os.path.getsize(out), 'files': len(rows)}, **more)
    with open(out + '.json', 'w') as f:
        json.dump(rec, f, indent=1)
    print(json.dumps(rec))
    return rec


def r2_snapshot(snap, pin):
    """[(rel, bytes)] of the frozen r2 inputs snapshot SNAP, unchanged: MANIFEST.json (md5 = PIN when the commit pins
    one) and exactly the files it lists, each at its md5; no link, nothing else."""
    snap = os.path.abspath(snap)
    with open(os.path.join(snap, 'MANIFEST.json'), 'rb') as f:
        raw = f.read()
    got = hashlib.md5(raw).hexdigest()
    if pin and got != pin:
        die(f'{snap}/MANIFEST.json md5 {got} is not the commit\'s R2_MANIFEST_MD5 {pin}')
    if not pin:
        print(f'NOTE: the commit pins no R2_MANIFEST_MD5: snapshot {got} packed for a rehearsal only')
    want = {f'chargen/{rel}': m for rel, m in json.loads(raw)['files'].items()}
    have = set()
    for d, dirs, files in os.walk(snap):
        for n in dirs + files:
            if os.path.islink(os.path.join(d, n)):
                die(f'{snap}: holds a link ({n})')
        have |= {os.path.relpath(os.path.join(d, n), snap).replace(os.sep, '/') for n in files}
    if have != set(want) | {'MANIFEST.json'}:
        die(f'{snap}: its files are not its manifest\'s: {sorted(have ^ (set(want) | {"MANIFEST.json"}))[:6]}')
    out = [('MANIFEST.json', raw)]
    for rel, m in sorted(want.items()):
        with open(os.path.join(snap, rel), 'rb') as f:
            data = f.read()
        if hashlib.md5(data).hexdigest() != m:
            die(f'{snap}/{rel} is not at its manifest md5')
        out.append((rel, data))
    return out


def m1_tool():
    """scene_server/tests/m1_box_v2.py, loaded by path (never edited: it pins itself to the staged commit)."""
    ss = os.path.join(ROOT, 'scene_server')
    if ss not in sys.path:
        sys.path.insert(0, ss)
    return _load('box_simple_m1_box_v2', M1_BOX)


def overlay_names(cid, base):
    """The files of m1's code.tar that differ between BASE (the commit of the m1 bundle on the boxes) and CID: they go
    into the pack too, from git at CID, so a job tree built on the BASE bundle is CID's tree for every file a job
    reads. Refused: a difference in OVERLAY_REFUSE or the MetaHuman settings, or a file the bundle has and CID lacks."""
    M = m1_tool()
    rows = [x for x in git('diff', '--no-renames', '--name-status', '-z', base, cid).split('\0') if x]
    diff = dict(zip(rows[1::2], rows[0::2]))
    bad = sorted(q for q in diff if OVERLAY_REFUSE.match(q) or q in M.MH_SETTINGS or never(q))
    if bad:
        die(f'no overlay: {base[:12]}..{cid[:12]} differ in files an overlay never carries (a new m1 stage and push '
            f'are needed): {bad[:8]}')
    old, new = M.code_files(base, False, 'r3a'), M.code_files(cid, False, 'r3a')
    gone = sorted(q for q in old if q not in new)
    if gone:
        die(f'no overlay: the bundle holds files {cid[:12]} lacks: {gone[:8]}')
    return sorted(q for q in new if q in diff), sorted(diff)


def pack_code(commit, snap=None, base=None, with_ledger=False, with_measure=None, with_fit=None):
    """D:/packs/code_<commit>.tar: code/<EXTRA files, git's bytes at the commit>, model/<the two LFM3 text files> and,
    with SNAP, r2_inputs/<the frozen inputs snapshot>. A commit that pins R2_MANIFEST_MD5 needs SNAP. With BASE (the
    m1 bundle's commit, another one): code_<commit>_on_<base>.tar, which also holds overlay_names()' files."""
    cid = git('rev-parse', '--verify', f'{commit}^{{commit}}').strip()
    bid = git('rev-parse', '--verify', f'{base}^{{commit}}').strip() if base else cid
    over, diff = overlay_names(cid, bid) if bid != cid else ([], [])
    roots = sorted({g.split('*')[0].rstrip('/') for g in EXTRA})
    names = [p for p in git('ls-tree', '-r', '--name-only', cid, '--', *roots).splitlines()
             if any(fnmatch.fnmatchcase(p, g) and '/' not in p[len(g.split('*')[0]):] for g in EXTRA)
             and p.endswith(EXTRA_EXTS)]
    if not any(p.startswith('design/primitives/r2/') for p in names):
        die('the commit holds no design/primitives/r2/ code')
    pin = re.search(r"^R2_MANIFEST_MD5 = '([0-9a-f]{32})'", git('cat-file', 'blob',
                    f'{cid}:design/primitives/r2/r2_inputs.py'), re.M)
    pin = pin.group(1) if pin else None
    if pin and not snap:
        die('the commit pins R2_MANIFEST_MD5 (frozen inputs): give --r2-inputs DIR, the frozen snapshot folder')
    os.makedirs(os.path.join(D_DATA, 'packs'), exist_ok=True)
    out = os.path.join(D_DATA, 'packs', f'code_{cid[:12]}{"_on_" + bid[:12] if bid != cid else ""}.tar')
    tar, rows = tarfile.open(out + '.part', 'w'), []
    over = [p for p in over if p not in names]
    if bid != cid:
        left = [q for q in diff if q not in names and q not in over]
        print(f'overlay on {bid[:12]}: {len(diff)} files differ; {len([q for q in diff if q in names])} are in the '
              f'pack anyway, {len(over)} bundle files overlaid {over[:12]}, {len(left)} in no job tree {left[:12]}')
    for p in names + over:
        _add(tar, f'code/{p}', git('cat-file', 'blob', f'{cid}:{p}', binary=True), rows,
             0o755 if p.endswith('.sh') else 0o644)
    r2i = _load('box_simple_r2_inputs', os.path.join(ROOT, 'design', 'primitives', 'r2', 'r2_inputs.py'))
    for n in MODEL_FILES:
        with open(os.path.join(r2i.LAPTOP_MODEL, n), 'rb') as f:
            data = f.read()
        if hashlib.md5(data).hexdigest() != r2i.MODEL_MD5[n]:
            die(f'{n} is not at r2_inputs.MODEL_MD5')
        _add(tar, f'model/{n}', data, rows)
    for rel, data in (r2_snapshot(snap, pin) if snap else ()):
        _add(tar, f'r2_inputs/{rel}', data, rows)
    led = None
    if with_ledger:        # the coordinator's ruling of 21 Nov: the frozen face check (r3a_faces.start_person) reads
        with open(with_ledger) as f:                    # the ledger; git's bytes at the commit, at the plan's pin,
            pins = {v['sha256'] for v in json.load(f)['ledger'].values()}      # read-only, never fetched back
        data = git('cat-file', 'blob', f'{cid}:{LEDGER_REL}', binary=True)
        led = hashlib.sha256(data).hexdigest()
        if pins != {led}:
            die(f'{LEDGER_REL} at {cid[:12]} is not at the plan\'s ledger pin: not packed')
        _add(tar, f'code/{LEDGER_REL}', data, rows, mode=0o444, ruled=True)
        print(f'ruled in: {LEDGER_REL} from git at {cid[:12]}, sha256 {led[:12]} = the plan\'s pin')
    meas = None
    if with_measure:       # ruled 21 Nov: the measure service's three data files (two public MediaPipe models and the
        import ast         # project's look calibration statistics), each at pins.py's sha256 at the commit
        src = git('cat-file', 'blob', f'{cid}:scene_server/measure/pins.py')
        fm = ast.literal_eval(re.search(r'^FROZEN_MODELS = (\{.*?^\})', src, re.M | re.S).group(1))
        if set(fm) != set(MEASURE_SUB):
            die('pins.FROZEN_MODELS does not name exactly the three measure files')
        meas = {}
        for key, (base_name, want) in sorted(fm.items()):
            rel = '/'.join(('measure_assets',) + MEASURE_SUB[key] + (base_name,))
            with open(os.path.join(with_measure, *MEASURE_SUB[key], base_name), 'rb') as f:
                data = f.read()
            if hashlib.sha256(data).hexdigest() != want:
                die(f'{base_name} is not at pins.py\'s sha256: not packed')
            if key in MEASURE_URL:                     # fetched by the box; the laptop's copy only proves the pin
                meas[rel] = {'sha256': want, 'url': MEASURE_URL[key]}
            else:
                _add(tar, rel, data, rows, mode=0o444)
                meas[rel] = {'sha256': want, 'url': None}
        print(f'ruled in: the measure service\'s files {sorted(meas)}: packed '
              f'{sorted(k for k, v in meas.items() if not v["url"])}, the others fetched by the box, all at pins.py')
    calib, side = None, None
    if with_fit:           # full tasks: compare_shape builds fit_measured.FaceFit, which reads four files no box has
        e9, e2_dir, lib_dir = with_fit     # (found 21 Nov by the D:-hidden laptop rehearsal). E9's calibration summary
        cal = json.loads(git('cat-file', 'blob', f'{cid}:scene_server/measure/data/shape_calibration_v1.json'))
        with open(e9, 'rb') as f:          # (project statistics) goes in the pack, at the sha256 the frozen shape
            data = f.read()                # calibration names as its source. The three MetaHuman-derived files are
        if hashlib.sha256(data).hexdigest() != cal['sources']['e9_summary']['sha256']:   # NOT packed: `tree` sends
            die('e9_summary.json is not the file shape_calibration_v1.json names: not packed')   # each by itself,
        _add(tar, 'calib/e9_summary.json', data, rows, mode=0o444)     # under its own name, through vastbox put, so
        calib = {'e9_summary.json': hashlib.sha256(data).hexdigest()}  # the licence guard judges it.
        side = []
        for src, rel in ((os.path.join(e2_dir, 'representation.json'), 'e2_face/representation.json'),
                         (os.path.join(e2_dir, 'pool_cache.npz'), 'e2_face/pool_cache.npz'),
                         (os.path.join(lib_dir, 'identities', 'identity_index.json'),
                          'lib/identities/identity_index.json')):
            side.append({'src': os.path.abspath(src), 'rel': rel, 'sha256': sha256_file(src),
                         'bytes': os.path.getsize(src)})
        if side[1]['sha256'] not in git('cat-file', 'blob', f'{cid}:design/primitives/e2_face/e2lib.py'):
            die('pool_cache.npz is not at the sha256 e2lib.py pins: nothing packed')
        print('ruled in: calib/e9_summary.json at the calibration\'s source pin; side files (own uploads, licence '
              'guard): ' + ', '.join(f'{x["rel"]} {x["sha256"][:12]}' for x in side))
    return _finish(tar, rows, out, out + '.part', r2_inputs=bool(snap), r2_pin=pin, commit=cid, base=bid, overlay=over,
                   ledger_sha256=led, measure=meas, calib=calib, mh_side=side)


STAGE_LIST_SRC = r"""
import json, os, sys, types
root, bdir, tree = sys.argv[1:4]
sys.dont_write_bytecode = True
sys.path.insert(0, tree)
import runner.r3a_dataset as D
with open(os.path.join(root, 'plan.json')) as f:
    plan = json.load(f)
with open(os.path.join(bdir, 'batch.json')) as f:
    batch = json.load(f)
if batch['plan_sha256'] != D.sha256_file(os.path.join(root, 'plan.json')):
    raise SystemExit('the batch is not of this root\'s plan')
items = {}
with open(os.path.join(root, 'items.jsonl'), 'rb') as f:
    for ln in f:
        it = json.loads(ln)
        items[it['task_id']] = it
ds = types.SimpleNamespace(plan=plan, items=items,
                           batches={batch['k']: {'tasks': [[t['task_id'], t['attempt']] for t in batch['tasks']]}})
print(json.dumps({'stage_root': plan['stage']['root'], 'k': batch['k'],
                  'ledger': sorted({v['sha256'] for v in (plan.get('ledger') or {}).values()}),
                  'files': [{'laptop': p, 'rel': r, 'sha256': h} for p, r, h in D.Dataset.stage_list(ds, batch['k'])]}))
"""


def stage_files(k, root, batch_dir):
    """r3a_dataset.py's own Dataset.stage_list for batch K, run on plan.json, items.jsonl and the batch folder's
    batch.json only: the dataset is never opened here (opening it replays its journal and can write to it; that is the
    coordinator's alone). (the plan's stage root, [{laptop, rel, sha256}])."""
    r = subprocess.run([PY, '-I', '-B', '-c', STAGE_LIST_SRC, os.path.abspath(root), os.path.abspath(batch_dir), ROOT],
                       capture_output=True, text=True)
    if r.returncode != 0:
        die(f'the stage list failed: {(r.stdout + r.stderr).strip()[-400:]}')
    sl = json.loads(r.stdout.strip().splitlines()[-1])
    if sl['k'] != k:
        die(f'the batch folder holds batch {sl["k"]}, not --k {k}')
    return sl['stage_root'], sl['files'], (sl['ledger'][0] if len(sl['ledger']) == 1 else None)


def table_closure(batch, sroot):
    """The files runner/r3a_target_table.py opens beside the target table and stage-list does not name (found by the
    laptop rehearsal of 21 Nov): the block's draw manifest (manifest.json, at the table's draw_manifest_sha256) and
    every table row's state file (at the row's sha256). [{laptop, rel, sha256}]."""
    fp = batch.get('final_plan') or {}
    if not fp.get('targets'):
        return []
    path = fp['targets'][0]
    with open(path, 'rb') as f:
        table = json.loads(f.read())
    d = os.path.dirname(path)
    out = [(os.path.join(d, 'manifest.json'), table['draw_manifest_sha256'])]
    out += [(os.path.join(d, r['state_file']['path']), r['state_file']['sha256']) for r in table['rows']]
    return [{'laptop': p, 'rel': os.path.relpath(p, sroot), 'sha256': h} for p, h in out]


def small_closure(batch_dir, sroot):
    """The file a small task's start check opens beside its state.json and stage-list does not name (found on the
    first real batch, 21 Nov): <block folder>/<person dir>/target.json (runner/episode.person_start_rows; the block's
    manifest.json comes with table_closure or from here). [{laptop, rel, sha256}], laptop bytes at their own sha256."""
    out = {}
    with open(os.path.join(batch_dir, 'items.jsonl'), 'rb') as f:
        for ln in f:
            it = json.loads(ln)
            if it.get('kind') != 'small':
                continue
            reg = it['start']['registry_entry'][it['spec']['meta']['person_id']]
            pdir = os.path.dirname(reg['path'])
            for q in (os.path.join(pdir, 'target.json'), os.path.join(os.path.dirname(pdir), 'manifest.json')):
                out[q] = sha256_file(q)
            if os.path.lexists(os.path.join(os.path.dirname(pdir), 'STOPPED.json')):
                die('a small task\'s block folder holds the stop marker: nothing packed')
    return [{'laptop': q, 'rel': os.path.relpath(q, sroot), 'sha256': h} for q, h in sorted(out.items())]


def pack_batch(batch_dir, k, commit, sroot, files, ledger=None):
    """D:/packs/<run>.tar: batch/ (the batch folder's two files) and stage/<rel> for the files stage-list names plus
    the target table's own (table_closure), each at its sha256. Checked here, before any box time: the batch's code
    pins and oracle are the commit's."""
    batch_dir = os.path.abspath(batch_dir)
    with open(os.path.join(batch_dir, 'batch.json'), 'rb') as f:
        raw = f.read()
    batch = json.loads(raw)
    if batch.get('k') != k:
        die(f'{batch_dir} is batch {batch.get("k")}, not {k}')
    if commit is not None:
        cid = git('rev-parse', '--verify', f'{commit}^{{commit}}').strip()
        for rel, want in sorted(batch['code'].items()):
            if hashlib.sha256(git('cat-file', 'blob', f'{cid}:{rel}', binary=True)).hexdigest() != want:
                die(f'the batch was planned on another tree: {rel} at {cid[:12]} is not at the batch\'s sha256')
        osha = hashlib.sha256(git('cat-file', 'blob', f'{cid}:design/primitives/r2/oracle_r2.py',
                                  binary=True)).hexdigest()
        if osha != batch['oracle']['sha256']:
            die(f'oracle_r2.py at {cid[:12]} is not the batch\'s oracle')
    if batch.get('pins_file') is not None:
        print('NOTE: this batch names a laptop pins file (a dry batch): its job stops in set-up on a box')
    if sroot != batch['stage']['root']:
        die('stage-list\'s stage root is not the batch\'s')
    seen = {}
    every = list(files) + table_closure(batch, sroot) + small_closure(batch_dir, sroot)
    for x in every:
        if seen.setdefault(x['rel'], x['sha256']) != x['sha256']:
            die(f'two sha256s for one staged file (stage/{x["rel"]})')
        seen[x['rel']] = x['sha256']
    by_rel = {x['rel']: x for x in every}
    os.makedirs(os.path.join(D_DATA, 'packs'), exist_ok=True)
    out = os.path.join(D_DATA, 'packs', f'{os.path.basename(batch_dir)}.tar')
    tar, rows = tarfile.open(out + '.part', 'w'), []
    _add(tar, 'batch/batch.json', raw, rows)
    with open(os.path.join(batch_dir, 'items.jsonl'), 'rb') as f:
        _add(tar, 'batch/items.jsonl', f.read(), rows)
    for rel, x in sorted(by_rel.items()):
        real = os.path.realpath(x['laptop'])
        if os.path.isabs(rel) or rel.startswith('..') or '..' in rel.split('/') or os.path.islink(x['laptop']) or \
                not real.startswith(os.path.realpath(sroot) + os.sep) or rel.split('/')[0] == 'template':
            die('a staged file that is not a plain file under the stage root (or the template, which m1_box_v2 ships)')
        with open(x['laptop'], 'rb') as f:
            data = f.read()
        if hashlib.sha256(data).hexdigest() != x['sha256']:
            die(f'a staged file is not at its sha256 (stage/{rel})')
        _add(tar, f'stage/{rel}', data, rows)
    rec = _finish(tar, rows, out, out + '.part', ledger_sha256=ledger, kinds=sorted({'full' if '_full_' in t['task_id'] else 'small' for t in batch['tasks']}),
                  commit=None if commit is None else git('rev-parse', '--verify', f'{commit}^{{commit}}').strip())
    print(f'tasks {len(batch["tasks"])}, run_config threads {batch["run_config"].get("threads")}, '
          f'device {batch["run_config"].get("device")}, nice {batch["run_config"].get("nice")}, '
          f'dry_run {batch["dry_run"]}')
    return rec


# ------------------------------------------------------------------------------------------------ rent and checks
def vast_api():
    """bench/vastbox.py's api(), loaded by path (its own key handling: the key is never read or printed here)."""
    os.environ.setdefault('VASTBOX_STATE', os.path.join(STATE, '_api_state.json'))
    os.makedirs(STATE, mode=0o700, exist_ok=True)
    return _load('box_simple_vastbox', need_vastbox(VASTBOX))


def credit():
    try:
        c = vast_api().api('GET', '/users/current/').get('credit')
        return None if c is None else round(float(c), 2)
    except Exception:                              # noqa: BLE001 - no detail: the reply may hold account fields
        return None


def offers(gpu, max_dph, disk, min_cpu, min_down):
    import urllib.parse
    q = {'gpu_name': {'eq': gpu}, 'num_gpus': {'eq': 1}, 'rentable': {'eq': True}, 'verified': {'eq': True},
         'reliability2': {'gte': 0.97}, 'cuda_max_good': {'gte': 13.2}, 'disk_space': {'gte': disk},
         'inet_down': {'gte': min_down}, 'cpu_cores_effective': {'gte': min_cpu}, 'cpu_ram': {'gte': 48000},
         'dph_total': {'lte': max_dph}, 'order': [['dph_total', 'asc']], 'type': 'on-demand', 'limit': 64}
    got, seen = [], set()          # Vast answers each call with a different subset of the offers (seen 21 Nov: two
    for _ in range(8):             # calls in a row shared 1 machine of 7): the union of several calls is the list
        for o in vast_api().api('GET', '/bundles/?q=' + urllib.parse.quote(json.dumps(q))).get('offers', []):
            if o.get('machine_id') not in seen:
                seen.add(o.get('machine_id'))
                got.append(o)
    got.sort(key=lambda o: float(o.get('dph_total') or 0))
    return [{'offer': o.get('id'), 'machine': o.get('machine_id'), 'dph': round(float(o.get('dph_total') or 0), 3),
             'cpu': str(o.get('cpu_name')), 'vcpu': o.get('cpu_cores_effective'), 'ghz': o.get('cpu_ghz'),
             'down': o.get('inet_down'), 'up': o.get('inet_up'), 'where': o.get('geolocation'),
             'hours': None if o.get('duration') is None else round(float(o['duration']) / 3600, 1),
             'ram_gb': round(float(o.get('cpu_ram') or 0) / 1000), 'host': o.get('host_id'),
             'time_ok': o.get('duration') is not None and float(o['duration']) >= MIN_OFFER_H * 3600,
             'cpu_ok': bool(CPU_OK.search(str(o.get('cpu_name'))))} for o in got]


def offer_end_min(name):
    """Minutes until the host's offer ends (Vast stops the box then, whatever its deadline); None when not given."""
    try:
        end = vast_api().inst(vb_state(name)['id']).get('end_date')
    except Exception:                              # noqa: BLE001 - the listing failed: unknown
        return None
    return None if end is None else (float(end) - time.time()) / 60


def rent(name, a):
    if not name or name.startswith('otherproj'):
        die('a box name of this package, please')
    if a.label and not re.fullmatch(r'chargen-[a-z0-9-]{1,30}-', a.label):
        die('--label is a prefix like chargen-r3b-')
    B = BR()
    if B.pending_adopt():
        die('a `vastbox.py adopt` is running: it would delete the next box; nothing rented')
    st = vb_state(name)
    if st.get('id') and not st.get('deleted'):
        die(f'box {name} already holds a live box: `down {name}` first')
    excl = {}
    for p in (OLD_EXCLUDE, os.path.join(STATE, 'host_exclude.json')):
        try:
            with open(p) as f:
                excl.update({str(k): v for k, v in (json.load(f).get('machines') or {}).items()})
        except (OSError, ValueError, AttributeError):
            pass
    dl, min_h = float(a.deadline_min), max(float(a.min_offer_h), float(a.deadline_min) / 60 + 0.5)
    offs = offers(a.gpu, a.max_dph, a.disk, a.min_cpu, a.min_down)
    for o in offs:                         # this rent's own offer length and RAM floor
        o['time_ok'] = o['hours'] is not None and o['hours'] >= min_h and (o.get('ram_gb') or 0) >= a.min_ram_gb
    wide, short = [], set()        # vastbox picks the cheapest machine its own list shows that is not excluded, and
    try:                           # Vast's lists differ from call to call (one host's fleet of short offers
        import urllib.parse        # rotated through them): several samples, then each short host's own list, thrice
        def ask(**kw):
            q = dict({'gpu_name': {'eq': a.gpu}, 'rentable': {'eq': True}, 'type': 'on-demand', 'limit': 400}, **kw)
            return vast_api().api('GET', '/bundles/?q=' + urllib.parse.quote(json.dumps(q))).get('offers', [])
        wide = ask() + ask(dph_total={'lte': a.max_dph}, order=[['dph_total', 'asc']])
        short = {o.get('host_id') for o in wide if o.get('duration') is not None
                 and float(o['duration']) < min_h * 3600}
        for h in sorted(x for x in short if x is not None)[:12]:
            for _ in range(3):
                wide += ask(host_id={'eq': h})
    except Exception:                       # noqa: BLE001 - the narrow list still screens
        pass
    for o in wide:
        if (o.get('machine_id') is not None and o.get('duration') is not None
                and float(o['duration']) < max(dl + 30, min_h * 60 if a.min_offer_h > MIN_OFFER_H else 0) * 60):
            excl.setdefault(str(o['machine_id']), {'category': 'OFFER_ENDS_SOON', 'why': [f'host {o.get("host_id")}']})
        elif o.get('machine_id') is not None and float(o.get('cpu_ram') or 0) < a.min_ram_gb * 1000:
            excl.setdefault(str(o['machine_id']), {'category': 'RAM', 'why': [f'{float(o.get("cpu_ram") or 0) / 1000:.0f} GB']})
        elif a.only_machine and o.get('machine_id') is not None and str(o['machine_id']) not in a.only_machine:
            excl.setdefault(str(o['machine_id']), {'category': 'NOT_CHOSEN', 'why': ['--only-machine']})
        elif o.get('machine_id') is not None and not CPU_OK.search(str(o.get('cpu_name'))):
            excl.setdefault(str(o['machine_id']), {'category': 'CPU_NAME_SCREEN', 'why': [str(o.get('cpu_name'))]})
    for o in offs:
        if not o['cpu_ok'] and o['machine'] is not None:
            excl.setdefault(str(o['machine']), {'category': 'CPU_NAME_SCREEN', 'why': [o['cpu']]})
        if not o['time_ok'] and o['machine'] is not None:      # for this rent only: never onto the standing list
            excl.setdefault(str(o['machine']), {'category': 'OFFER_ENDS_SOON', 'why': [f'{o["hours"]} h left']})
    for o in offs:
        if a.only_machine and o['machine'] is not None and str(o['machine']) not in a.only_machine:
            excl.setdefault(str(o['machine']), {'category': 'NOT_CHOSEN', 'why': ['--only-machine']})
    good = [o for o in offs if o['cpu_ok'] and o['time_ok'] and str(o['machine']) not in excl]
    for m in a.only_machine or ():
        print(f'chosen machine {m}: listed {[o for o in offs if str(o["machine"]) == str(m)]}; excluded as '
              f'{excl.get(str(m))}', flush=True)
    print(f'{len(offs)} offers for {a.gpu} under USD {a.max_dph}/h with >= {a.min_cpu} vCPU; {len(good)} pass the CPU '
          f'name screen, stay rentable {min_h:g} h and hold {a.min_ram_gb} GB RAM; cheapest: {json.dumps(good[:3])}', flush=True)
    if not good:
        die('no offer passes the CPU name and offer-end screens: nothing rented (try another --gpu or --max-dph)')
    ex = os.path.join(box_dir(name), 'exclude_this_rent.json')
    with open(ex, 'w') as f:
        json.dump({'machines': excl}, f)
    t0, before = time.time(), credit()
    rid = f'r3a-ds-{name}-{time.strftime("%Y%m%dT%H%M%S")}'
    old = os.path.join(box_dir(name), 'box.json')            # a new box under an old name: the old box's facts
    if os.path.exists(old):                                  # (its trees, its job) are not this box's
        os.replace(old, os.path.join(box_dir(name), f'box_before_{rid}.json'))
    facts(name, credit_before=before, rented_at=time.strftime('%F %T %Z'), round=rid, fetched=None, job=None,
          deadline_min=dl)
    jr(name, 'open', round_id=rid, run_id=f'box_simple-{name}', role='server', version='box_simple', spec_over={})
    jr(name, 'renting', credit_before=before, args=[a.gpu, a.max_dph, a.disk])
    rc = vb_foreground(name, 'create', '--gpu', a.gpu, '--max-dph', str(a.max_dph), '--disk', str(a.disk),
                       '--deadline-min', f'{dl:g}', '--label', (a.label or LABEL) + name, '--tries', '1',
                       '--min-cpu', str(a.min_cpu), '--min-down', str(a.min_down), '--exclude-machines', ex)
    st = vb_state(name)
    if rc != 0 or not st.get('id') or st.get('deleted'):
        jr(name, 'rent_failed', rc=rc, box=st.get('id'))
        if not st.get('id') or st.get('deleted'):
            jr(name, 'closed', reason='rent failed', box=None)
        die(f'create failed (rc {rc}): see `status {name}`; nothing is running unless status says so')
    jr(name, 'rented', how='create', **{k: st.get(k) for k in ('id', 'dph', 'dph_kind', 'offer', 'machine_id',
                                                               'host_id', 'created_at', 'deadline', 'label')})
    note(name, 'rent', t0, box=st.get('id'), dph=st.get('dph'), credit_before=before)


def check(name):
    """Before any upload: Landlock and seccomp, the on-box self-delete timer, the cgroup's CPU count, the GPU."""
    B, st, t0 = BR(), live(name), time.time()
    end = offer_end_min(name)
    left = (float(st['deadline']) - time.time()) / 60
    if end is not None and end < left + 15:                    # not a host fault: no standing exclusion
        jr(name, 'step_failed', step='host check', category='OFFER_ENDS_SOON', why=[f'{end:.0f} min left'])
        die(f'box {name}: the host\'s offer ends in {end:.0f} min, before the box\'s deadline: `down {name}`')
    if end is not None and end < MIN_OFFER_H * 60:
        print(f'NOTE box {name}: the host\'s offer ends in {end:.0f} min: this box cannot be extended past that')
    facts(name, offer_end=None if end is None else time.time() + end * 60)
    host = probe(name, 'host')
    hp = B.host_problems(host)
    if hp or 'hiveos' in str(host.get('kernel')).lower():
        refuse_host(name, 'HOST_NO_LANDLOCK', hp or [f'kernel {host.get("kernel")}'])
    tim = probe(name, 'timer', '/root')
    tp = B.timer_problems(tim, float(st['deadline']))
    if tp:
        refuse_host(name, 'TIMER_NOT_ARMED', tp)
    cg = probe(name, 'cgroup', '/sys/fs/cgroup')
    cpus, _ = B.workers_of(cg)
    if cpus is None:
        refuse_host(name, 'NO_CPU_QUOTA', ['cpu.max has no quota'])
    _, out = ssh(name, 'nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; grep -m1 "model name" '
                       '/proc/cpuinfo; stat -c "%a %n" /root; df -BG --output=avail / | tail -1', 120)
    threads = max(1, min(6, cpus))
    facts(name, cpus=cpus, threads=threads, kernel=host.get('kernel'), landlock_abi=host.get('landlock_abi'),
          pids_max=cg.get('pids_max'))
    jr(name, 'checked', cpus=cpus, workers=1, gpu={'name': out.strip().splitlines()[0].split(',')[0].strip()[:60]})
    note(name, 'check', t0, cpus=cpus, kernel=host.get('kernel'), landlock_abi=host.get('landlock_abi'),
         box=out.strip().replace('\n', ' | ')[:300])


def unpack_cmd(tar, sha, dest):
    """Box command: TAR (in BS/upload) must be at SHA; unpacked into DEST (made new), every member checked."""
    return (f'set -e; cd {BS}/upload; h=$(sha256sum {tar} | cut -c1-64); [ "$h" = {sha} ] || {{ rm -f {tar}; '
            f'echo UPLOAD_BAD; exit 1; }}; rm -rf {dest}.new; mkdir -p {dest}.new; tar xf {tar} -C {dest}.new '
            f'--no-same-owner --no-same-permissions; cd {dest}.new; sha256sum -c --quiet SHA256SUMS; '
            f'[ "$(find . -type f | wc -l)" = "$(( $(wc -l < SHA256SUMS) + 1 ))" ]; [ -z "$(find . -type l)" ]; '
            f'rm -rf {dest}; mv {dest}.new {dest}; rm -f {BS}/upload/{tar}; echo UNPACK_OK')


def setup(name, code_tar):
    """The interpreter and Blender (fetched by the box), then the regime checks, all before the big upload."""
    B, t0 = BR(), time.time()
    live(name)
    with open(code_tar + '.json') as f:
        rec = json.load(f)
    ssh(name, f'mkdir -p {BS}/upload {BS}/jobs {BS}/b {BS}/out && install -d -m 0711 {SESS} && '
              f'[ "$(stat -c %a {SESS})" = 711 ]', 60)
    put(name, code_tar, f'{BS}/upload/code.tar')
    ssh(name, unpack_cmd('code.tar', rec['sha256'], f'{BS}/extra'), 300)
    facts(name, r2_inputs=bool(rec.get('r2_inputs')), measure=bool(rec.get('measure')))
    note(name, 'setup.code', t0, bytes=rec['bytes'], r2_inputs=bool(rec.get('r2_inputs')))
    t1 = time.time()
    ssh(name, f'set -e; [ -x {BS_PY} ] || {IMG_PY} -m venv {BS}/py; {BS_PY} -m pip install -q --only-binary=:all: '
              + ' '.join(shlex.quote(p) for p in PIP) + f'; {BS_PY} -I -c "import numpy, tokenizers, jinja2, PIL; '
              f'print(numpy.__version__)"', 900)
    note(name, 'setup.venv', t1)
    t1 = time.time()
    sh = f'{BS}/extra/code/mh_character/vast'
    rc, out = ssh(name, f'bash {sh}/vast_blender.sh {BLENDER_SHA256} 2>&1 | tail -15', 1500, check=False)
    if '@@BLENDER_LIBS_MISSING@@' in out:           # no apt: signature-checked .debs unpacked into /root/mhc/xlibs
        ssh(name, f'bash {sh}/vast_xlibs.sh 2>&1 | tail -15; echo /root/mhc/xlibs > /etc/ld.so.conf.d/chargen-xlibs.conf'
                  f' && ldconfig', 900)
        rc, out = ssh(name, f'bash {sh}/vast_blender.sh {BLENDER_SHA256} 2>&1 | tail -15', 600, check=False)
    if '@@BLENDER_OK@@' not in out:
        print(out[-1500:])
        die('Blender did not install')
    note(name, 'setup.blender', t1)
    t1 = time.time()
    reg = probe(name, 'regime', python=BS_PY, native=True, timeout=600)
    rp = B.regime_problems(reg)
    if rp:
        refuse_host(name, 'REGIME_MISMATCH', rp)
    _, out = ssh(name, f'ls {os.path.dirname(BLENDER)}/5.2/python/bin/python3.* | head -1', 60)
    bpy = out.strip().splitlines()[-1]
    bp = B.blender_problems(probe(name, 'regime', python=bpy, native=True, timeout=600))
    if bp:
        refuse_host(name, 'REGIME_MISMATCH', bp)
    gp = B.gemm_problems(probe(name, 'gemm', python=BS_PY, native=True, timeout=3600))
    if gp:
        refuse_host(name, 'GEMM_CRASH', gp)
    with open(os.path.join(HERE, 'box_netlock.py'), encoding='utf-8') as f:
        src = f.read()
    pre = B.env_prefix(blas_unset(), ())
    rc, out = ssh(name, f'{pre} {BS_PY} -I -B -c {shlex.quote(src)} --self-test', 180, check=False)
    marks = [x for x in out.splitlines() if x.startswith('@@NETLOCK@@ ')]
    if rc != 0 or not marks or not marks[-1].startswith('@@NETLOCK@@ locked '):
        refuse_host(name, 'NETLOCK_REFUSED', [out.strip()[-300:]])
    facts(name, cpu=reg.get('cpu_model'), core=(reg.get('blas') or {}).get('core'), blender_python=bpy)
    note(name, 'setup.regime', t1, core=(reg.get('blas') or {}).get('core'), cpu=str(reg.get('cpu_model'))[:60])


STAGE_OK = os.path.join(STATE, 'stage_ok.json')
STAGE_OK_HOURS = 12


def stage_check(force=False):
    """m1_box_v2's own re-check of the staged files (load_stage: about 18 minutes of reading on D:), once for every
    box: its pass is recorded with the sha256s of stage.json and SHA256SUMS, and a push within STAGE_OK_HOURS whose
    stage.json and SHA256SUMS still hash the same uses stage.json's upload list without running it again. Every push
    still hashes each file against that list before it is sent (m1's put), and vastbox's licence guard still reads
    each one. Returns (stage folder, stage record)."""
    M = m1_tool()
    M.registered()
    sd = M.STAGE
    now = {n: sha256_file(os.path.join(sd, n)) for n in ('stage.json', 'SHA256SUMS')}
    try:
        with open(STAGE_OK) as f:
            ok = json.load(f)
    except (OSError, ValueError):
        ok = {}
    if not force and ok.get('files') == now and 0 <= time.time() - float(ok.get('at') or 0) < STAGE_OK_HOURS * 3600:
        return sd, M._json_of(os.path.join(sd, 'stage.json'))
    t0 = time.time()
    sd, rec = M.load_stage()
    if {n: sha256_file(os.path.join(sd, n)) for n in ('stage.json', 'SHA256SUMS')} != now:
        die('the stage changed while it was checked')
    os.makedirs(STATE, mode=0o700, exist_ok=True)
    with open(STAGE_OK + '.tmp', 'w') as f:
        json.dump({'files': now, 'at': time.time(), 'commit': rec.get('commit'), 'seconds': round(time.time() - t0)}, f)
    os.replace(STAGE_OK + '.tmp', STAGE_OK)
    print(f'== stage-check: {time.time() - t0:.0f} s, commit {str(rec.get("commit"))[:12]}', flush=True)
    return sd, rec


def push(name, limit_kbps, verify_only=False):
    """m1_box_v2's own push and verify (its checks, its licence guard, that file unchanged) against this box's
    vastbox files; only the upload cap is set here (LIM; 0 = no cap). Then the job tree.
    The upload markers (m1's upload_cmd writes /root/m1v2/ready/<name>.tar, one line of text each) are moved out of
    the bundle folder to BS/m1_ready before verify: the box-side licence guard reads the whole folder and fails closed
    on a .tar it cannot open (found on the first real push). verify_only: no upload and no laptop
    re-check; every upload of stage.json must be marked done on the box at its sha256 (a push that sent everything
    and then stopped), then verify and the job tree."""
    t0, e = time.time(), vb_env(name)
    live(name)
    os.environ.update(M1V2_VASTBOX_STATE=e['VASTBOX_STATE'], M1V2_VASTBOX_LOG=e['VASTBOX_LOG'],
                      M1V2_VASTBOX_JOURNAL=e['VASTBOX_JOURNAL'], VASTBOX_SSH_KEY=SSH_KEY)
    M = m1_tool()
    if M.W != M1_W:
        die('m1_box_v2.W moved')
    M.LIM = str(int(limit_kbps))
    M.registered()
    if verify_only:
        sd, rec = M.STAGE, M._json_of(os.path.join(M.STAGE, 'stage.json'))
    else:
        sd, rec = stage_check()                      # m1_box_v2's own checks of the staged files, as its push makes
        note(name, 'push.load_stage', t0, uploads=len(rec['uploads']))
    ssh(name, f'mkdir -p {M1_W}/upload {M1_W}/ready {BS}/m1_ready', 60)
    _, out = ssh(name, f'for d in {BS}/m1_ready {M1_W}/ready; do cd $d && grep -H . * 2>/dev/null; done; '
                       f'echo @@READY_END@@', 60, check=False)
    ready = dict(x.split(':', 1) for x in out.split('@@READY_END@@')[0].splitlines() if ':' in x)
    if verify_only and any(ready.get(u, '').strip() != h for u, h in rec['uploads'].items()):
        die('verify-only: not every upload of the stage is marked done on the box: run `push` without it')
    for u, h in rec['uploads'].items():              # push()'s loop; an upload the box already checked is not resent
        if ready.get(u, '').strip() == h:
            print(f'   {u}: on the box already', flush=True)
            continue
        t1 = time.time()
        M.put(os.path.join(sd, u), u, h)             # hashed again, then vastbox put (the licence guard again)
        print(M.ssh(M.upload_cmd(u, h), timeout=1800).strip()[-200:], flush=True)
        note(name, 'push.upload', t1, file=u, bytes=os.path.getsize(os.path.join(sd, u)), limit_kbps=limit_kbps)
    t1 = time.time()
    ssh(name, f'set -e; for f in {M1_W}/ready/*; do [ -e "$f" ] && mv "$f" {BS}/m1_ready/; done; rmdir {M1_W}/ready; '
              f'rmdir {M1_W}/upload; ls {BS}/m1_ready | wc -l', 60)
    M.verify()
    note(name, 'push.verify', t1)
    facts(name, m1_commit=rec.get('commit'))
    ssh(name, f'set -e; rm -rf {BS}/code.new; cp -a {M1_W}/code {BS}/code.new; cp -a {BS}/extra/code/. {BS}/code.new/; '
              f'rm -rf {BS}/code; mv {BS}/code.new {BS}/code; ls {BS}/code/r1_codeact/chat.py '
              f'{BS}/code/design/primitives/r2/oracle_r2.py {BS}/code/runner/r3a_dataset_job.py > /dev/null; '
              f'echo TREE_OK $(find {BS}/code -type f | wc -l)', 300)


def tree_key(rec):
    """The name of a code pack's job tree on a box (from pack-code's record)."""
    c, b = rec.get('commit'), rec.get('base')
    return None if not c else c[:12] + (f'_on_{b[:12]}' if b and b != c else '')


def base_tree(name):
    """The job tree set-up and push made (BS/code, BS/extra): the m1 bundle's own commit."""
    return {'code': f'{BS}/code', 'extra': f'{BS}/extra', 'r2_inputs': bool(facts(name).get('r2_inputs')),
            'measure': bool(facts(name).get('measure'))}


def add_tree(name, code_tar, rebuild=False):
    """A second job tree on a live box for another commit's batches, with no new m1 upload: BS/x/<key> (the overlay
    pack) and BS/t/<key> = the verified bundle's code (/root/m1v2/code, untouched) with the pack's code on top. The
    sandbox self-test must pass in the new tree. Returns the tree."""
    t0 = time.time()
    live(name)
    with open(code_tar + '.json') as f:
        rec = json.load(f)
    f, key = facts(name), tree_key(rec)
    if not key:
        die('this code pack has no commit record: make it again with pack-code')
    if key in (f.get('trees') or {}) and not rebuild:
        return f['trees'][key]
    if not f.get('m1_commit') or rec.get('base') != f['m1_commit']:
        die(f'this pack is for a bundle at {str(rec.get("base"))[:12]}; the box holds {str(f.get("m1_commit"))[:12]}')
    x, t = f'{BS}/x/{key}', f'{BS}/t/{key}'
    tree = {'code': t, 'extra': x, 'r2_inputs': bool(rec.get('r2_inputs')), 'measure': bool(rec.get('measure')),
            'e9': f'{x}/calib/e9_summary.json' if rec.get('calib') else None,
            'e2_out': f'{BS}/mhx/{key}/e2_face' if rec.get('mh_side') else None,
            'mh_lib': f'{BS}/mhx/{key}/lib' if rec.get('mh_side') else None}
    ssh(name, f'mkdir -p {BS}/x {BS}/t {BS}/upload', 60)
    put(name, code_tar, f'{BS}/upload/code_{key}.tar')
    ssh(name, unpack_cmd(f'code_{key}.tar', rec['sha256'], x), 300)
    _, out = ssh(name, f'set -e; rm -rf {t}.new; cp -a {M1_W}/code {t}.new; cp -a {x}/code/. {t}.new/; rm -rf {t}; '
                       f'mv {t}.new {t}; cd {t}; ' + ' '.join(f'cmp {shlex.quote(q)} {x}/code/{shlex.quote(q)};'
                                                              for q in rec.get('overlay') or [])
                       + f' echo TREE_OK $(find {t} -type f | wc -l)', 300)
    for rel, m in sorted((rec.get('measure') or {}).items()):
        if m.get('url'):                           # Google's public model, fetched by the box, at pins.py's sha256
            ssh(name, f'set -e; mkdir -p {x}/{os.path.dirname(rel)}; curl -fsSL --retry 3 -o {x}/{rel}.part '
                      f'{shlex.quote(m["url"])}; [ "$(sha256sum {x}/{rel}.part | cut -c1-64)" = {m["sha256"]} ]; '
                      f'mv {x}/{rel}.part {x}/{rel}; chmod 444 {x}/{rel}; echo FETCH_OK', 300)
        else:
            ssh(name, f'[ "$(sha256sum {x}/{rel} | cut -c1-64)" = {m["sha256"]} ] && echo PIN_OK', 60)
    if rec.get('mh_side'):         # full tasks (needs the coordinator's go): a job-side e2_face folder (byte
        mhx = f'{BS}/mhx/{key}'    # copies of the bundle's two files) and a job-side library folder (a hard-link copy
        if {q['rel'] for q in rec['mh_side']} != {'e2_face/representation.json', 'e2_face/pool_cache.npz',
                                                  'lib/identities/identity_index.json'}:   # of the bundle's: no
            die('unknown side files: nothing sent')                # byte copied or changed, m1's folders untouched)
        ssh(name, f'set -e; rm -rf {mhx}; mkdir -p {mhx}/e2_face {BS}/upload; cp {M1_W}/mh/authority/e2_face/* '
                  f'{mhx}/e2_face/; cp -al {M1_W}/mh/lib {mhx}/lib; for q in {M1_W}/mh/authority/e2_face/*; do '
                  f'cmp $q {mhx}/e2_face/$(basename $q); done; echo MHX_OK', 600)
        for sf in rec['mh_side']:  # each goes up by itself, under its own name, through vastbox put: the licence
            if sha256_file(sf['src']) != sf['sha256']:             # guard judges it; a refusal stands (rc 5 stops)
                die(f'{sf["src"]} changed since the pack was made: nothing sent')
            base_name = os.path.basename(sf['rel'])
            put(name, sf['src'], f'{BS}/upload/{base_name}')
            ssh(name, f'set -e; cd {BS}/upload; [ "$(sha256sum {base_name} | cut -c1-64)" = {sf["sha256"]} ]; '
                      f'[ ! -e {mhx}/{sf["rel"]} ]; mv {base_name} {mhx}/{sf["rel"]}; chmod 444 {mhx}/{sf["rel"]}; '
                      f'echo SIDE_OK', 120)        # chmod on the new file only: the library's files are hard links
    rc, o2 = ssh(name, f'cd {t} && {job_env(name, tree)} {BS_PY} -I -B design/primitives/proto/sandbox.py '
                       f'--self-test --box', 600, check=False)
    if rc != 0:
        print(o2[-3000:])
        die('the episode sandbox self-test FAILED in the new tree: no episode runs from it')
    trees = dict(f.get('trees') or {}, **{key: tree})
    facts(name, trees=trees)
    note(name, 'tree', t0, key=key, overlay=rec.get('overlay'), box=out.strip().splitlines()[-1][:80])
    return tree


def mvenv(name):
    """The measure service's venv on the box (BS/mpy): MPIP exactly, wheels only, no dependencies resolved. The image
    has no apt: when the contrib OpenCV build cannot load (a system GL or X library is missing), the headless wheel of
    the same version is put on top (same code, no window system)."""
    t0 = time.time()
    live(name)
    pk = ' '.join(shlex.quote(q) for q in MPIP)
    test = (f'{MPY} -I -c "import numpy, scipy, PIL, cv2, mediapipe; '
            f'print(\'MVENV\', numpy.__version__, cv2.__version__, mediapipe.__version__)"')
    rc, out = ssh(name, f'set -e; [ -x {MPY} ] || {IMG_PY} -m venv {BS}/mpy; {MPY} -m pip install -q --no-deps '
                        f'--only-binary=:all: {pk}; {test}', 1200, check=False)
    how = 'contrib'
    if 'MVENV ' not in out:
        print('the contrib OpenCV build did not load:', out.strip()[-400:])
        rc, out = ssh(name, f'{MPY} -m pip install -q --no-deps --only-binary=:all: --force-reinstall '
                            f'opencv-python-headless==5.0.0.93 2>&1 | tail -3; {test}', 900, check=False)
        how = 'headless on top'
    if 'MVENV ' not in out:
        print(out[-1500:])
        die('the measure venv does not import numpy, scipy, PIL, cv2 and mediapipe: no full task on this box')
    rc, o2 = ssh(name, f'{MPY} -I -c "import onnxruntime" 2>&1 | tail -1', 60, check=False)
    if 'ModuleNotFoundError' not in o2:
        die('onnxruntime is importable in the measure venv')
    facts(name, mvenv=how)
    note(name, 'mvenv', t0, opencv=how, box=out.strip().splitlines()[-1][:80])


def measure_check(name, tree):
    """Before a job that may measure: the service's own start checks (pins.asset_problems on the three files, the
    frozen code pins) and the two MediaPipe models loaded once, in the service's interpreter and environment."""
    src = ('import sys; sys.path.insert(0, sys.argv[1]); from measure import service as S; '
           'd = S.prepare(assets=sys.argv[2]); d.mediapipe(); print("MEASURE_OK")')
    rc, out = ssh(name, f'cd {SESS} && env -i PATH="$PATH" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 '
                        f'NUMPY_MADVISE_HUGEPAGE=0 {MPY} -I -B -c {shlex.quote(src)} {tree["code"]}/scene_server '
                        f'{tree["extra"]}/measure_assets 2>&1 | grep -a "MEASURE_OK\\|efused\\|Error" | head -8', 300, check=False)
    # (MediaPipe prints "TypeError: 'NoneType' object is not callable" from its __del__ at interpreter exit: noise)
    if 'MEASURE_OK' not in out:
        print(out[-2000:])
        die('the measure service does not start on this box: no full task here')


def measure_assets(name, assets_dir):
    """The measure service's three files into the base tree's BS/extra/measure_assets (no overlay pack needed): the
    two MediaPipe models fetched by the box from Google and checked against the laptop copies' sha256 (the laptop
    copies are checked by the service's own pins at start), look_v1.json through the guarded put. Then the start
    check, and the box's `measure` fact so job_env sets the two variables."""
    live(name)
    dst, names = f'{BS}/extra/measure_assets', {'face_landmarker': 'face_landmarker.task',
                                                'segmenter': 'selfie_multiclass_256x256.tflite'}
    for key, base in names.items():
        want, sub = sha256_file(os.path.join(assets_dir, *MEASURE_SUB[key], base)), '/'.join(MEASURE_SUB[key])
        ssh(name, f'set -e; mkdir -p {dst}/{sub}; cd {dst}/{sub}; [ "$(sha256sum {base} 2>/dev/null | cut -c1-64)" = '
                  f'{want} ] || {{ curl -fsSL --retry 3 -o {base}.part {shlex.quote(MEASURE_URL[key])}; '
                  f'[ "$(sha256sum {base}.part | cut -c1-64)" = {want} ]; mv {base}.part {base}; }}', 600)
    puts(name, [os.path.join(assets_dir, 'calib', 'look_v1.json')], f'{dst}/calib')
    tree = dict(base_tree(name), measure=True)
    measure_check(name, tree)
    facts(name, measure=True)
    note(name, 'measure_assets', time.time(), to=dst)


# ------------------------------------------------------------------------------- plain verbs (R3b photos)
XJ = f'{BS}/xjobs'


def tree_tool(tree_dir):
    """bench/vastbox.py of another worktree (R3b's: its licence list allows the stored hair styles, lane a)."""
    t = os.path.join(os.path.abspath(tree_dir), 'bench', 'vastbox.py')
    if not os.path.isfile(t):
        die(f'no bench/vastbox.py under {tree_dir}')
    return t


def puts(name, files, remote_dir, from_tree=None, limit_kbps=0):
    """Plain files to one box folder, each by itself through vastbox put (the licence guard judges each; a refusal
    stops the run and stands). sha256 taken on the laptop, checked on the box, recorded in the box's puts.jsonl. A
    file already on the box at its sha256 is skipped, so the same call resumes."""
    live(name)
    tool = tree_tool(from_tree) if from_tree else None
    ssh(name, f'mkdir -p {shlex.quote(remote_dir)}', 60)
    _, out = ssh(name, f'cd {shlex.quote(remote_dir)} && sha256sum -- * 2>/dev/null || true', 1800)
    have = {ln.split(None, 1)[1].strip(): ln.split()[0] for ln in out.splitlines() if len(ln.split(None, 1)) == 2}
    log_p, sent = os.path.join(box_dir(name), 'puts.jsonl'), 0
    for f in files:
        t0, base = time.time(), os.path.basename(f)
        sha = sha256_file(f)
        if have.get(base) == sha:
            print(f'on the box already: {base}', flush=True)
            continue
        put(name, f, f'{remote_dir}/{base}', limit_kbps, tool=tool)
        _, o = ssh(name, f'sha256sum {shlex.quote(remote_dir + "/" + base)} | cut -c1-64', 600)
        if o.strip().splitlines()[-1].strip() != sha:
            die(f'{base}: the box copy is not at the laptop\'s sha256')
        sent += os.path.getsize(f)
        with open(log_p, 'a') as g:
            g.write(json.dumps({'file': f, 'remote': f'{remote_dir}/{base}', 'sha256': sha,
                                'bytes': os.path.getsize(f), 's': round(time.time() - t0, 1),
                                'tool': tool or VASTBOX}, sort_keys=True) + '\n')
        print(f'sent {base} {os.path.getsize(f)} bytes in {time.time() - t0:.0f} s', flush=True)
    note(name, 'puts', time.time(), files=len(files), bytes_sent=sent, to=remote_dir)


def xrun(name, tag, cmd, env=(), cwd=None):
    """Any command on the box, detached: job_env plus ENV, in CWD (default the job tree). Log XJ/<tag>.log, pid
    XJ/<tag>.pid, and XJ/<tag>.done (the exit code) when it ends. A tag whose command still runs is refused; a
    finished tag may run again (its old log is kept as .log.<n>): rerun = resume."""
    live(name)
    if not re.fullmatch(r'[a-z0-9][a-z0-9_.-]{0,40}', tag):
        die('a tag like trn_a')
    pre = job_env(name, extra=[tuple(e.split('=', 1)) for e in env])
    inner = f'{pre} bash -c {shlex.quote(cmd)}; echo $? > {XJ}/{tag}.done'
    sh = (f'mkdir -p {XJ}; cd {shlex.quote(cwd or base_tree(name)["code"])} || exit 1; p=$(cat {XJ}/{tag}.pid 2>/dev/null); '
          f'if [ -n "$p" ] && kill -0 "$p" 2>/dev/null; then echo STILL_RUNNING; exit 1; fi; '
          f'[ -e {XJ}/{tag}.log ] && mv {XJ}/{tag}.log {XJ}/{tag}.log.$(ls {XJ}/{tag}.log.* 2>/dev/null | wc -l); '
          f'rm -f {XJ}/{tag}.done; setsid nohup bash -c {shlex.quote(inner)} > {XJ}/{tag}.log 2>&1 < /dev/null & '
          f'echo $! > {XJ}/{tag}.pid; echo LAUNCHED $(cat {XJ}/{tag}.pid)')
    rc, out = ssh(name, sh, 120, check=False)
    if 'LAUNCHED' not in out:
        die(f'{tag} did not start: {out.strip()[-300:]}')
    facts(name, **{f'x_{tag}': {'cmd': cmd, 'at': time.time()}})
    print(out.strip().splitlines()[-1])


def xstat(name, tail=3):
    """Every exec tag: running or its exit code, and its log's last lines; then the GPU and memory."""
    sh = (f'cd {XJ} 2>/dev/null || exit 0; for f in *.pid; do t=${{f%.pid}}; if [ -e $t.done ]; then s="done rc $(cat '
          f'$t.done)"; elif kill -0 $(cat $f) 2>/dev/null; then s=running; else s=DEAD; fi; echo "@@ $t: $s"; '
          f'tail -n {int(tail)} $t.log | cut -c1-300; done; echo @@GPU; nvidia-smi --query-gpu=utilization.gpu,'
          f'memory.used,memory.total --format=csv,noheader; nvidia-smi --query-compute-apps=pid,used_memory '
          f'--format=csv,noheader; free -g | sed -n 2p; uptime; df -BG --output=avail / | tail -1')
    _, out = ssh(name, sh, 120, check=False)
    st = vb_state(name)
    print(out.strip())
    print(f'deadline in {(st["deadline"] - time.time()) / 60:.0f} min')


def pull(name, remote, to, marker=None):
    """Sub-folders of REMOTE back to TO (D: only). With MARKER, only folders that hold that file (finished ones), and
    never one TO already holds with the marker: call it again as more finish. One tar per call, sha256 compared."""
    live(name)
    if not os.path.realpath(to).startswith('/data/') or not os.path.ismount('/data'):
        die('results land on D: only')
    os.makedirs(to, exist_ok=True)
    find = (f'find . -name {shlex.quote(marker)} -type f -printf "%h\\n"' if marker
            else 'find . -mindepth 1 -maxdepth 1 -printf "%p\\n"')
    _, out = ssh(name, f'cd {shlex.quote(remote)} && {find} | sort', 300)
    dirs = [d.strip()[2:] for d in out.splitlines() if d.strip().startswith('./')]
    new = [d for d in dirs if not (os.path.exists(os.path.join(to, d, marker)) if marker
                                   else os.path.exists(os.path.join(to, d)))]
    if not new:
        return print(f'nothing new to pull ({len(dirs)} on the box, all on D:)')
    t0, tar = time.time(), f'{BS}/pull_{int(time.time())}.tar'
    _, out = ssh(name, f'cd {shlex.quote(remote)} && tar cf {tar} -- ' + ' '.join(shlex.quote(d) for d in new)
                       + f' && sha256sum {tar} | cut -c1-64', 1800)
    want, part = out.strip().splitlines()[-1].strip(), os.path.join(to, '.pull.tar.part')
    rc, o = vb(name, 'get', tar, part, '--limit-kbps', '0', limit_s=4 * 3600)
    if rc != 0 or sha256_file(part) != want:
        die(f'the pull failed or is not at the box\'s sha256 (rc {rc}): {o.strip()[-200:]}')
    with tarfile.open(part) as tf:
        tf.extractall(to, filter='data')
    n = os.path.getsize(part)
    os.remove(part)
    ssh(name, f'rm -f {tar}', 60, check=False)
    note(name, 'pull', t0, folders=len(new), bytes=n, to=to)
    print('pulled: ' + ' '.join(new))


def pulltars(name, remote, to):
    """Finished packs REMOTE/<x>.tar (each with <x>.tar.sha256 beside it, written after the tar) back to TO/<x>/ on
    D:, one at a time, sha256 compared; a pack TO already holds unpacked is skipped: call it again as more finish."""
    live(name)
    if not os.path.realpath(to).startswith('/data/') or not os.path.ismount('/data'):
        die('results land on D: only')
    os.makedirs(to, exist_ok=True)
    _, out = ssh(name, f'cd {shlex.quote(remote)} 2>/dev/null && cat *.tar.sha256 2>/dev/null || true', 300)
    rows = [ln.split() for ln in out.splitlines() if len(ln.split()) == 2 and ln.split()[1].endswith('.tar')
            and '.partial.' not in ln.split()[1] and '/' not in ln.split()[1]]     # never a stopped job's pack
    got = []
    for sha, tar in rows:
        x = tar[:-4]
        if os.path.exists(os.path.join(to, x, '.pulled')):
            continue
        t0, part = time.time(), os.path.join(to, f'.{x}.tar.part')
        rc, o = vb(name, 'get', f'{remote}/{tar}', part, '--limit-kbps', '0', limit_s=4 * 3600)
        if rc != 0 or sha256_file(part) != sha:
            die(f'{tar}: the pull failed or is not at the box\'s sha256 (rc {rc}): {o.strip()[-200:]}')
        with tarfile.open(part) as tf:
            tf.extractall(to, filter='data')
        with open(os.path.join(to, x, '.pulled'), 'w') as f:
            f.write(sha + '\n')
        n = os.path.getsize(part)
        os.remove(part)
        got.append(x)
        note(name, 'pulltar', t0, pack=tar, bytes=n, sha256=sha[:16], to=to)
    print('pulled: ' + (' '.join(got) or f'nothing new ({len(rows)} packs on the box, all on D:)'))


def recode(name, code_tar):
    """A new code pack of the bundle's own commit onto a live, pushed box (a pack made again, e.g. with a ruled-in
    file): BS/extra from the pack, then BS/code = the verified bundle's code with the pack's on top, as push built it."""
    t0 = time.time()
    live(name)
    with open(code_tar + '.json') as f:
        rec = json.load(f)
    f = facts(name)
    if not f.get('m1_commit') or rec.get('commit') != f['m1_commit'] or rec.get('base') not in (None, rec.get('commit')):
        die('recode takes a pack of the box\'s own bundle commit (another commit: `tree`)')
    job = f.get('job')
    if job and job_state(name, job)['state'] in ('running', 'unknown'):
        die('a batch is running from this tree')
    put(name, code_tar, f'{BS}/upload/code.tar')
    ssh(name, unpack_cmd('code.tar', rec['sha256'], f'{BS}/extra'), 300)
    _, out = ssh(name, f'set -e; rm -rf {BS}/code.new; cp -a {M1_W}/code {BS}/code.new; cp -a {BS}/extra/code/. '
                       f'{BS}/code.new/; rm -rf {BS}/code; mv {BS}/code.new {BS}/code; '
                       f'echo TREE_OK $(find {BS}/code -type f | wc -l)', 300)
    facts(name, r2_inputs=bool(rec.get('r2_inputs')))
    note(name, 'recode', t0, ledger=bool(rec.get('ledger_sha256')), box=out.strip().splitlines()[-1][:60])


def job_env(name, tree=None, extra=()):
    """The environment of every job on the box: box_round's native regime (BLAS variables unset, as the laptop's
    launcher runs the job), box_round's part folders, Blender's profile and template, the HDRI folder."""
    B, f, tree = BR(), facts(name), tree or base_tree(name)
    unset = blas_unset() + ('CHARGEN_LAPTOP', 'PYTHONPATH', 'PYTHONHOME', 'R2_INPUTS', 'R2_INPUTS_PIN', 'R2_INPUTS_MODE')
    sets = [('CHARGEN_BOX_CPUS', f.get('cpus') or ''), ('BLENDER_THREADS', f.get('threads') or 6),
            ('BLENDER_USER_RESOURCES', f'{M1_W}/profile'), ('CHARGEN_BOX_TEMPLATE', f'mh:{M1_W}/{B.M1_TEMPLATE_REL}'),
            ('MH_ENV_HDRI_DIRS', f'{BS}/hdri'), ('CHARGEN_BLENDER', BLENDER),
            ('CHARGEN_LFM3_MODEL', f'{tree["extra"]}/model'),
            ('CHARGEN_BOX', '1'), ('CHARGEN_BOX_LOCK', f'{BS}/episode.lock'), ('CHARGEN_SESSION_BASE', SESS),
            ('PYTHONDONTWRITEBYTECODE', '1')]
    if tree['r2_inputs']:              # frozen mode: only $R2_INPUTS is set (the pin is r2_inputs.R2_MANIFEST_MD5)
        sets.append(('R2_INPUTS', f'{tree["extra"]}/r2_inputs'))
    if tree.get('measure') and f.get('mvenv'):     # the measure service (full tasks): its venv and its three files
        sets += [('CHARGEN_MEASURE_PYTHON', MPY), ('CHARGEN_MEASURE_ASSETS', f'{tree["extra"]}/measure_assets')]
    sets += [(k, f'{M1_W}/{rel}') for k, rel in B.M1_PART_ENV]
    if tree.get('e2_out'):             # full tasks: the bundle's e2_face and library files plus the side files
        sets += [('CHARGEN_E2_OUT', tree['e2_out']), ('CHARGEN_MH_LIB', tree['mh_lib'])]
    if tree.get('e9'):
        sets.append(('CHARGEN_E9_SUMMARY', tree['e9']))
    sets += list(extra)
    return B.env_prefix(unset, sets)


def start_job(name, job, root, entry, args, net, status_return=False, tree=None):
    st, boxjob = f'{BS}/jobs/{job}', f'{(tree or base_tree(name))["code"]}/runner/box_job.py'
    cmd = (f'[ -e {st} ] && {{ echo JOB_EXISTS; exit 1; }}; mkdir -p {st}; cd {root}; setsid nohup '
           f'{job_env(name, tree)} {BS_PY} -I -B {boxjob} --status {st} --net {net} --root {root}'
           f'{" --status-return" if status_return else ""} --entry {shlex.quote(entry)} -- '
           + ' '.join(shlex.quote(str(x)) for x in args)
           + f' > {st}.log 2>&1 < /dev/null & echo $! > {st}/pid; echo LAUNCHED $(cat {st}/pid)')
    _, out = ssh(name, cmd, 120)
    if 'LAUNCHED' not in out:
        die(f'job {job} did not start: {out.strip()[-300:]}')


def job_state(name, job):
    """{'state': running | done | planned | crash | dead | unknown, ...} of one job, from one box call."""
    st = f'{BS}/jobs/{job}'
    rc, out = ssh(name, f'p=$(cat {st}/pid 2>/dev/null); if [ -n "$p" ] && kill -0 "$p" 2>/dev/null; then echo '
                        f'@@ALIVE@@; fi; echo @@R@@; cat {st}/result.json 2>/dev/null; echo; echo @@S@@; cat '
                        f'{st}/stop.json 2>/dev/null; echo; echo @@H@@; cat {st}/heartbeat 2>/dev/null; echo @@T@@; '
                        f'tail -c 1500 {st}.log 2>/dev/null; echo; echo @@O@@; grep -c . {BS}/out/{job}/job/outcomes.jsonl '
                        f'2>/dev/null; echo @@E@@', 120, check=False)
    if '@@E@@' not in out:
        return {'state': 'unknown', 'tail': out.strip()[-200:]}

    def part(a, b):
        return out.split(a, 1)[1].split(b, 1)[0].strip()
    res, stop = part('@@R@@', '@@S@@'), part('@@S@@', '@@H@@')
    rec = {'heartbeat': part('@@H@@', '@@T@@'), 'tail': part('@@T@@', '@@O@@')}
    if part('@@O@@', '@@E@@').isdigit():
        rec['outcomes'] = int(part('@@O@@', '@@E@@'))
    if res:
        return dict(rec, state='done', result=json.loads(res))
    if stop:
        s = json.loads(stop)
        return dict(rec, state='planned' if s.get('kind') == 'planned' else 'crash', stop=s)
    return dict(rec, state='running' if '@@ALIVE@@' in out else 'dead')


def wait_job(name, job, max_s, poll_s=30, quiet=False):
    t0, unknown = time.time(), 0
    while True:
        s = job_state(name, job)
        unknown = unknown + 1 if s['state'] == 'unknown' else 0
        if job.startswith('batch-'):
            jr(name, 'observe', job=job, state=s['state'], heartbeat=s.get('heartbeat'), t=time.time(),
               counters={'outcomes': s['outcomes']} if 'outcomes' in s else {})
        if s['state'] in ('done', 'planned', 'crash', 'dead') or unknown >= 5:
            if job.startswith('batch-'):
                jr(name, 'job_end', job=job, state=s['state'], stop=s.get('stop'))
            return s
        if time.time() - t0 > max_s:
            return dict(s, state='timeout')
        if not quiet:
            print(f'   {job}: {s["state"]} {s.get("heartbeat", "")} outcomes {s.get("outcomes")} '
                  f'({time.time() - t0:.0f} s)', flush=True)
        time.sleep(poll_s)


def prep(name):
    """After push: the env link, the sandbox self-test (must pass), the HDRI fetch (the one open-network job, before
    any locked one), the converter and template check under the net lock."""
    B, t0 = BR(), time.time()
    live(name)
    want = [(f'/data/{B.HDRI_LINK_REL}', f'{M1_W}/{B.M1_ENV_REL}', 'dir'),
            (f'/data/{B.REDNESS_LINK_REL}', f'{M1_W}/{B.REDNESS_REL}', 'file')]
    _, out = ssh(name, ' '.join([IMG_PY, '-I', '-B', '-c', shlex.quote(B.ENV_LINK_SRC), '/data']
                                + [shlex.quote(x) for t in want for x in t]), 120)
    if '"ok": true' not in out:
        die(f'the env link step refused: {out.strip()[-300:]}')
    rc, out = ssh(name, f'cd {BS}/code && {job_env(name)} {BS_PY} -I -B design/primitives/proto/sandbox.py '
                        f'--self-test --box', 600, check=False)
    if rc != 0:
        print(out[-3000:])
        die('the episode sandbox self-test FAILED on this box: no episode runs here (down, exclude, rent again)')
    note(name, 'prep.sandbox', t0)
    t1 = time.time()
    if job_state(name, 'hdri')['state'] != 'done':
        ss = os.path.join(ROOT, 'scene_server')
        pe = _load('box_simple_prim_env', os.path.join(ss, 'prim', 'env.py'))
        ssh(name, f'rm -rf {BS}/jobs/hdri {BS}/jobs/hdri.log', 60)
        start_job(name, 'hdri', f'{BS}/code', f'{BS}/code/scene_server/box/hdri_fetch.py:main',
                  ['--manifest', f'{M1_W}/{B.M1_ENV_REL}/{pe.HDRI_MANIFEST_NAME}', '--sha256', pe.HDRI_MANIFEST_SHA256,
                   '--out', f'{BS}/hdri', '--report', f'{BS}/jobs/hdri_report.json'], 'open', status_return=True)
        s = wait_job(name, 'hdri', 3600)
        if s['state'] != 'done':
            die(f'the HDRI fetch ended {s["state"]}: {s.get("tail", "")[-300:]}')
    _, out = ssh(name, f'du -sh {BS}/hdri | cut -f1; ls {BS}/hdri | wc -l', 120)
    note(name, 'prep.hdri', t1, size_and_files=out.split())
    t1 = time.time()
    if job_state(name, 'converter')['state'] != 'done':
        ssh(name, f'rm -rf {BS}/jobs/converter {BS}/jobs/converter.log', 60)
        start_job(name, 'converter', f'{M1_W}/code', f'{M1_W}/code/scene_server/tests/m1_box_v2_side.py:converter_job',
                  [M1_W, BLENDER], 'unix')
        s = wait_job(name, 'converter', 3600)
        if s['state'] != 'done':
            die(f'the converter and template check ended {s["state"]}: {json.dumps(s)[-600:]}')
    note(name, 'prep.converter', t1)


# ------------------------------------------------------------------------------------------------ one batch
def run(name, pack, budget_s=None, code=None, again=None):
    """One batch. CODE (a pack-code tar; its frozen snapshot is inside it): the job tree of that pack, made on the
    box on first use (add_tree); without it, the tree set-up and push made."""
    t0 = time.time()
    live(name)
    with open(pack + '.json') as f:
        rec = json.load(f)
    tree, crec = base_tree(name), {'commit': facts(name).get('m1_commit')}
    if code:
        with open(code + '.json') as f:
            crec = json.load(f)
        if crec.get('commit') != facts(name).get('m1_commit') or crec.get('base') not in (None, crec.get('commit')):
            tree = add_tree(name, code)
    if rec.get('commit') and crec.get('commit') and rec['commit'] != crec['commit']:
        die(f'the batch pack was checked against {rec["commit"][:12]}, the job tree is {crec["commit"][:12]}')
    if rec.get('ledger_sha256'):                   # the plan's ledger pin, checked on the box before the job
        led = f'{tree["code"]}/{LEDGER_REL}'
        rc, out = ssh(name, f'h=$(sha256sum {led} | cut -c1-64); [ "$h" = {rec["ledger_sha256"]} ] && [ ! -L {led} ] '
                            f'&& [ "$(stat -c %a {led})" = 444 ] && echo LEDGER_OK', 60, check=False)
        if 'LEDGER_OK' not in out:
            die('the job tree\'s block ledger is missing, not read-only or not at the plan\'s pin: no job')
    run_id = os.path.basename(pack)[:-len('.tar')]
    job = 'batch-' + hashlib.sha256(run_id.encode()).hexdigest()[:10]      # the run ID never goes on a command line
    if again:                                  # a second run of one batch (the coordinator's call): its own folders
        job += '-' + re.sub(r'[^a-z0-9]', '', str(again).lower())[:8]
    prev = facts(name).get('job')
    if prev and prev != job and job_state(name, prev)['state'] in ('running', 'unknown'):
        die('a batch is still running on this box (one episode at a time per box): wait for it, fetch it, then run')
    if job_state(name, job)['state'] not in ('dead', 'unknown') or facts(name).get('job') == job:
        die('this batch was started on this box already (a batch runs once)')
    if 'full' in (rec.get('kinds') or ['full']):       # a full task measures: the service must start on this box
        if not (tree.get('measure') and facts(name).get('mvenv')):
            die('this batch holds full tasks and the box has no measure service (mvenv, a pack made --with-measure)')
        if not (tree.get('e2_out') and tree.get('e9')):
            die('this batch holds full tasks and the tree has no fitter files (a pack made --with-fit): the episodes '
                'would be refused at compare_shape')
        measure_check(name, tree)
    put(name, pack, f'{BS}/upload/{job}.tar')
    ssh(name, unpack_cmd(f'{job}.tar', rec['sha256'], f'{BS}/b/{job}'), 600)
    args = ['--batch', f'{BS}/b/{job}/batch', '--out', f'{BS}/out/{job}', '--stage-root', f'{BS}/b/{job}/stage',
            '--tokenizer', f'{tree["extra"]}/model/tokenizer.json']
    if budget_s:
        args += ['--budget-s', str(int(budget_s))]
    start_job(name, job, tree['code'], f'{tree["code"]}/runner/r3a_dataset_job.py:box_entry', args, 'unix', tree=tree)
    facts(name, job=job, pack=pack, job_started=time.time(), job_tree=tree['code'])
    jr(name, 'run', job=job, entry='runner/r3a_dataset_job.py:box_entry')
    note(name, 'run', t0, job=job, pack_bytes=rec['bytes'], tree=tree['code'])


def counts_line(rep):
    """One line from a job_report: exit, attempted / written / refused by reason, the rest."""
    c = rep.get('counts') or {}
    ref = c.get('refused') or {}
    return (f'RESULT exit {rep.get("exit")}: attempted {c.get("attempted")}, written {c.get("written")}, refused '
            f'{sum(ref.values())} {json.dumps(ref, sort_keys=True)}, void {c.get("void")} (start_void '
            f'{c.get("start_void")}), harness {c.get("harness")}'
            + (f' [{str((rep.get("harness") or {}).get("kind"))[:60]}]' if rep.get('harness') else '')
            + f', unstarted {c.get("unstarted")}')


def report(name):
    """Print the batch's job_report counts from the box (nothing when the job wrote none: a crash)."""
    job = facts(name).get('job') or die('no batch was started on this box')
    rc, out = ssh(name, f'cat {BS}/out/{job}/job/job_report.json', 120, check=False)
    try:
        print(counts_line(json.loads(out[out.index('{'):])), flush=True)
    except ValueError:
        print('RESULT: no job_report.json on the box (the job crashed or still runs): see `poll`', flush=True)


def poll(name):
    job = facts(name).get('job') or die('no batch was started on this box')
    s = job_state(name, job)
    _, out = ssh(name, f'echo outcomes $(grep -c . {BS}/out/{job}/job/outcomes.jsonl 2>/dev/null); nvidia-smi '
                       f'--query-gpu=utilization.gpu,memory.used --format=csv,noheader; uptime', 120, check=False)
    st = vb_state(name)
    s.update(box=out.strip().replace('\n', ' | ')[:300], deadline_in_min=round((st['deadline'] - time.time()) / 60, 1),
             usd_so_far=round((time.time() - st.get('created_at', time.time())) / 3600 * float(st.get('dph') or 0), 2))
    return s


def fetch(name):
    """The job's --out folder as one tgz: sha256 taken on the box, compared on the laptop, unpacked on D: only."""
    t0, job = time.time(), facts(name).get('job') or die('no batch was started on this box')
    if not os.path.ismount('/data'):
        die('D: is not mounted: nothing fetched (the outputs stay on the box until its deadline)')
    dest = os.path.join(D_DATA, 'fetched', name, job)
    if os.path.exists(os.path.join(dest, 'out')):
        die(f'{dest} already holds a fetch: nothing is overwritten')
    os.makedirs(dest, exist_ok=True)
    _, out = ssh(name, f'set -e; cd {BS}/out/{job}; [ -z "$(find . -type l)" ]; tar czf {BS}/out/{job}.tgz .; '
                       f'cp {BS}/jobs/{job}.log {BS}/out/{job}.joblog; sha256sum {BS}/out/{job}.tgz | cut -c1-64', 900)
    want = out.strip().splitlines()[-1].strip()
    part = os.path.join(dest, 'out.tgz.part')
    for remote, local in ((f'{BS}/out/{job}.tgz', part), (f'{BS}/out/{job}.joblog', os.path.join(dest, 'job.log'))):
        rc, o = vb(name, 'get', remote, local, '--limit-kbps', '0', limit_s=3600)
        if rc != 0:
            die(f'vastbox get failed: {o.strip()[-300:]}')
    if sha256_file(part) != want:
        os.remove(part)
        die('the fetched copy is not at the box\'s sha256: nothing kept')
    os.replace(part, os.path.join(dest, 'out.tgz'))
    with tarfile.open(os.path.join(dest, 'out.tgz')) as tf:
        tf.extractall(os.path.join(dest, 'out'), filter='data')
    facts(name, fetched=os.path.join(dest, 'out'))
    jr(name, 'fetched', what='out.tgz', bytes=os.path.getsize(os.path.join(dest, 'out.tgz')), sha256=want)
    try:
        with open(os.path.join(dest, 'out', 'job', 'job_report.json')) as f:
            print(counts_line(json.load(f)))
    except (OSError, ValueError):
        print('RESULT: the fetched folder holds no job_report.json (a crash: see job.log beside it)')
    note(name, 'fetch', t0, to=os.path.join(dest, 'out'), sha256=want[:16])
    print(f'ingest with: r3a_dataset.py ingest --k K --fetched {os.path.join(dest, "out")}')


def extend(name, minutes):
    st = live(name)
    left = (st['deadline'] - time.time()) / 60
    top = float(facts(name).get('deadline_min') or DEADLINE_MIN)
    if not 0 < minutes <= top or minutes <= left:
        die(f'extend sets the deadline to now + N: N must be above the {left:.0f} min left and at most {top:g}')
    end = offer_end_min(name)
    if end is not None and end < minutes:
        print(f'WARNING: the host\'s offer ends in {end:.0f} min, before the new deadline: plan no job past it')
    rc, out = vb(name, 'extend', f'{minutes:g}', limit_s=300)
    print(out.strip()[-300:], f'| deadline now {(vb_state(name)["deadline"] - time.time()) / 60:.0f} min away')


def down(name):
    t0 = time.time()
    st = vb_state(name)
    if not st.get('id'):
        return print(f'box {name}: nothing recorded')
    rc = vb_foreground(name, 'delete')
    _, status = vb(name, 'status', limit_s=300)
    st, after = vb_state(name), credit()
    f = facts(name, credit_after=after)
    print(f'COST box {name} ({st.get("id")}): USD {float(st.get("dph") or 0):.3f}/h, billed {st.get("billed_min")} min '
          f'-> USD {st.get("billed_usd")}; credit {f.get("credit_before")} -> {after}; status {status.strip()[-160:]}')
    ok = rc == 0 and st.get('deleted') is True and not st.get('delete_unconfirmed') and '"status": "GONE"' in status
    cb = f.get('credit_before')
    jr(name, 'deleted' if ok else 'delete_unconfirmed', box=st.get('id'), dph=st.get('dph'), dph_kind=st.get('dph_kind'),
       billed_min=st.get('billed_min'), billed_usd=st.get('billed_usd'), credit_before=cb, credit_after=after,
       credit_change=round(after - cb, 2) if after is not None and cb is not None else None, confirmed=ok)
    if not ok:
        die(f'!!! box {name}: DELETE NOT CONFIRMED (rc {rc}): it may be billing; run `down {name}` again !!!')
    jr(name, 'closed', reason='session done' if f.get('fetched') else 'deleted without a fetched batch', box=st.get('id'))
    note(name, 'down', t0, billed_min=st.get('billed_min'), billed_usd=st.get('billed_usd'), confirmed=True)


def status(name=None):
    names = [name] if name else sorted(d for d in (os.listdir(STATE) if os.path.isdir(STATE) else [])
                                       if os.path.isfile(os.path.join(STATE, d, 'vb_state.json')))
    for n in names:
        st = vb_state(n)
        alive = bool(st.get('id')) and not st.get('deleted')
        print(json.dumps({'box': n, 'id': st.get('id'), 'live': alive, 'dph': st.get('dph'),
                          'deadline_in_min': round((st['deadline'] - time.time()) / 60, 1) if alive else None,
                          'job': facts(n).get('job'), 'vast': vb(n, 'status', limit_s=120)[1].strip()[-200:]}))
    if not names:
        print('no box recorded')


def up(name, a):
    """A rented box to ready-for-batches: check, set-up, push (the shared stage check), prep and, with --tree, the
    job tree of an overlay pack. A step that fails leaves the box up (its deadline and on-box timer bound the cost):
    fix and go on with the step verbs, or `down`."""
    try:
        check(name)
        setup(name, a.code)
        mvenv(name)
        push(name, a.limit_kbps)
        prep(name)
        if a.tree:
            add_tree(name, a.tree)
    except BaseException as e:
        st = vb_state(name)
        if st.get('id') and not st.get('deleted'):
            print(f'!!! box {name} is LEFT UP after a failed step ({type(e).__name__}: {str(e)[:300]}); deadline in '
                  f'{(st["deadline"] - time.time()) / 60:.0f} min: fix and continue, or `down {name}` !!!', flush=True)
        raise
    print(f'UP_OK {name}', flush=True)


def run_all(name, a):
    """Every step in order on a new box; the box is deleted at the end and on any failure."""
    try:
        rent(name, a)
        check(name)
        setup(name, a.code)
        mvenv(name)
        push(name, a.limit_kbps)
        prep(name)
        run(name, a.pack, a.budget_s)
        s = wait_job(name, facts(name)['job'], a.max_wait_s, poll_s=60)
        print(json.dumps({k: v for k, v in s.items() if k != 'tail'})[:800])
        report(name)
        fetch(name)
    finally:
        if vb_state(name).get('id') and not vb_state(name).get('deleted'):
            down(name)


def main(argv=None):
    ap = argparse.ArgumentParser(prog='r3a_box_simple.py')
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('pack-code')
    p.add_argument('commit')
    p.add_argument('--r2-inputs', default=None, help='the frozen r2 inputs snapshot folder (needed once the commit '
                                                     'pins R2_MANIFEST_MD5)')
    p.add_argument('--with-fit', nargs=3, default=None, metavar=('E9_SUMMARY', 'E2_FACE_DIR', 'MH_LIB_DIR'),
                   help='full tasks (needs the coordinator\'s go): pack E9\'s calibration summary; record the three '
                        'MetaHuman-derived fitter files as side files that `tree` uploads one by one')
    p.add_argument('--with-measure', default=None, metavar='ASSETS_DIR',
                   help='ruled 21 Nov: pack the measure service\'s three files, each at pins.py\'s sha256')
    p.add_argument('--with-ledger', default=None, metavar='PLAN_JSON',
                   help='also pack photoreal/block_ledger.json (git\'s bytes at the commit; they must be at this '
                        'plan\'s ledger pin). Ruled by the coordinator, 21 Nov 2026')
    p.add_argument('--base', default=None, help='the commit of the m1 bundle on the boxes, when it is another one: '
                                                'the pack then also overlays the bundle files that differ')
    p = sub.add_parser('pack-batch')
    for k in ('--batch', '--root', '--commit'):
        p.add_argument(k, required=True)
    p.add_argument('--state-root', default=None, help='not used: the dataset is never opened here')
    p.add_argument('--k', type=int, required=True)
    sub.add_parser('stage-check').add_argument('--force', action='store_true')
    p = sub.add_parser('tree')
    p.add_argument('name')
    p.add_argument('--code', required=True, help='an overlay pack (pack-code NEW --base M1COMMIT)')
    p.add_argument('--rebuild', action='store_true')
    p = sub.add_parser('measure')
    p.add_argument('name')
    p.add_argument('assets', help='the laptop assets folder (models/mediapipe, calib)')
    p = sub.add_parser('puts')
    p.add_argument('name')
    p.add_argument('--remote', required=True, help='box folder')
    p.add_argument('--from-tree', default=None, help='the worktree whose bench/vastbox.py (and licence list) sends')
    p.add_argument('files', nargs='+')
    p = sub.add_parser('exec')
    p.add_argument('name')
    p.add_argument('--tag', required=True)
    p.add_argument('--env', action='append', default=[], metavar='K=V')
    p.add_argument('--cwd', default=None)
    p.add_argument('line', help='one shell command line')
    p = sub.add_parser('xstat')
    p.add_argument('name')
    p.add_argument('--tail', type=int, default=3)
    p = sub.add_parser('pull')
    p.add_argument('name')
    p.add_argument('--remote', required=True)
    p.add_argument('--to', required=True)
    p.add_argument('--marker', default=None, help='pull only sub-folders that hold this file')
    p = sub.add_parser('pulltars')
    p.add_argument('name')
    p.add_argument('--remote', required=True)
    p.add_argument('--to', required=True)
    p = sub.add_parser('recode')
    p.add_argument('name')
    p.add_argument('--code', required=True, help='a pack of the bundle\'s own commit, made again')
    for v in ('offers', 'rent', 'check', 'setup', 'push', 'prep', 'run', 'poll', 'wait', 'fetch', 'extend', 'down',
              'status', 'all', 'up', 'mvenv'):
        p = sub.add_parser(v)
        if v not in ('offers', 'status'):
            p.add_argument('name')
        if v == 'status':
            p.add_argument('name', nargs='?')
        if v in ('offers', 'rent', 'all'):
            p.add_argument('--gpu', default='RTX 4090')
            p.add_argument('--max-dph', type=float, default=1.2)
            p.add_argument('--disk', type=int, default=60)
            p.add_argument('--min-cpu', type=int, default=16)
            p.add_argument('--min-down', type=float, default=500)
            p.add_argument('--deadline-min', type=float, default=DEADLINE_MIN, help='the coordinator sets it per job')
            p.add_argument('--min-offer-h', type=float, default=MIN_OFFER_H)
            p.add_argument('--min-ram-gb', type=float, default=48)
            p.add_argument('--label', default=None, help='label prefix (chargen-...); default ' + LABEL)
            p.add_argument('--only-machine', nargs='*', default=None, help='rent only one of these machine ids')
        if v in ('setup', 'all', 'up'):
            p.add_argument('--code', required=True, help='pack-code\'s tar')
        if v in ('push', 'all', 'up'):
            p.add_argument('--limit-kbps', type=int, default=0, help='upload cap for the m1 push; 0 = none')
        if v == 'push':
            p.add_argument('--verify-only', action='store_true', help='after a push that sent everything: no laptop '
                                                                      're-check, no upload; verify and the job tree')
        if v in ('run', 'all'):
            p.add_argument('--pack', required=True, help='pack-batch\'s tar')
            p.add_argument('--budget-s', type=float, default=None)
        if v == 'run':
            p.add_argument('--again', default=None, help='a short tag: run this batch once more, in fresh folders')
            p.add_argument('--code', default=None, help='pack-code\'s tar of the batch\'s commit, when it is not the '
                                                        'commit of the box\'s m1 bundle (an overlay pack)')
        if v in ('wait', 'all'):
            p.add_argument('--max-wait-s', type=float, default=9000)
        if v == 'up':
            p.add_argument('--tree', default=None, help='an overlay pack whose job tree is built at the end')
        if v == 'extend':
            p.add_argument('minutes', type=float)
    a = ap.parse_args(argv)
    c = a.cmd
    if c == 'pack-code':
        pack_code(a.commit, a.r2_inputs, a.base, a.with_ledger, a.with_measure, a.with_fit)
    elif c == 'pack-batch':
        pack_batch(a.batch, a.k, a.commit, *stage_files(a.k, a.root, a.batch))
    elif c == 'stage-check':
        stage_check(a.force)
    elif c == 'tree':
        add_tree(a.name, a.code, a.rebuild)
    elif c == 'recode':
        recode(a.name, a.code)
    elif c == 'up':
        up(a.name, a)
    elif c == 'offers':
        for o in offers(a.gpu, a.max_dph, a.disk, a.min_cpu, a.min_down):
            print(json.dumps(o))
    elif c == 'rent':
        rent(a.name, a)
    elif c == 'check':
        check(a.name)
    elif c == 'setup':
        setup(a.name, a.code)
    elif c == 'push':
        push(a.name, a.limit_kbps, a.verify_only)
    elif c == 'prep':
        prep(a.name)
    elif c == 'mvenv':
        mvenv(a.name)
    elif c == 'measure':
        measure_assets(a.name, a.assets)
    elif c == 'puts':
        puts(a.name, a.files, a.remote, a.from_tree)
    elif c == 'exec':
        xrun(a.name, a.tag, a.line, a.env, a.cwd)
    elif c == 'xstat':
        xstat(a.name, a.tail)
    elif c == 'pulltars':
        pulltars(a.name, a.remote, a.to)
    elif c == 'pull':
        pull(a.name, a.remote, a.to, a.marker)
    elif c == 'run':
        run(a.name, a.pack, a.budget_s, a.code, a.again)
    elif c == 'poll':
        print(json.dumps(poll(a.name), indent=1)[:4000])
    elif c == 'wait':
        s = wait_job(a.name, facts(a.name).get('job') or die('no batch was started'), a.max_wait_s, poll_s=60)
        print(json.dumps(s, indent=1)[:4000])
        if s['state'] != 'timeout':
            report(a.name)
    elif c == 'fetch':
        fetch(a.name)
    elif c == 'extend':
        extend(a.name, a.minutes)
    elif c == 'down':
        down(a.name)
    elif c == 'status':
        status(a.name)
    elif c == 'all':
        run_all(a.name, a)
    return 0


if __name__ == '__main__':
    sys.exit(main())
