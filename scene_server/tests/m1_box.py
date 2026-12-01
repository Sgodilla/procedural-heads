"""Laptop side of WP1's M1 entry-gate session: ONE Vast RTX 4090 container. Rules and numbers:
scene_server/tests/PREREG_m1_entry.md. WP1, 12 Nov 2026.

AMENDMENT A1 (the coordinator's ruling; PREREG_m1_entry_amendment_2026-11-13.md): this version runs ONLY
A1's re-run of gate (b). The registered version is kept at
/data/chargen_data/agent_tmp/wp1/a1_2026-11-13/orig/m1_box.py.registered_b7955dc9.
  - stage takes the pins from four files at the commit: the PREREG, amendments A1 and A2, and the A1 record
    (PREREG_m1_entry_amendment_2026-11-13_record.md, written after the double laptop build). A1's and the record's
    CODE rows replace registered rows by path; a row the PREREG does not pin is refused. A generator file may be M
    only if it is a MODIFIED row of A1 and hashes as pinned; any other change must be A. The laptop reference is
    <m1_entry>/a1/w_laptop.npz, checked against the record's INPUTS row. The record replaces exactly two rows,
    CODE scene_server/tests/m1_box.py and INPUTS w_laptop.npz, and holds no other block; a repeated block name in any
    of the files is refused. The PREREG, A1 and A2 must hash as registered (PREREG_SHA256, A1_SHA256, A2_SHA256);
    amendment A2 (..._A2.md) replaces only A1's m1_wcross.py row, merged after A1 and before the record. stage prints
    the record's sha256 and refuses to run from an m1_box.py that is not the merged pin. All before any write.
  - wcompare checks the reference again against the staged record and writes the reference's, the box dump's and the
    record's sha256 to <m1_entry>/a1/box/wcross/wcompare_inputs.json before the compare.
  - stage, fetch and wcompare read and write only under <m1_entry>/a1/ (upload/, box/, w_laptop.npz): nothing
    overwrites the 12 Nov gate's files or the registered upload/. fetch and wcompare refuse to overwrite.
  - the (a) steps are refused: run/start take only pins, prep, wdump, status, stop and clean; ecompare is refused.

  P=~/venvs/chargen-model/bin/python
  nice -n 19 $P -I scene_server/tests/m1_box.py stage COMMIT   # from the PREREG's commit; every pin checked; nothing sent
  python3 -I scene_server/tests/m1_box.py credit                 # before create and after delete
  python3 -I scene_server/tests/m1_box.py create                 # FOREGROUND, never inside `timeout`; deadline 90 min
  python3 -I scene_server/tests/m1_box.py status | price | extend N | smi
  python3 -I scene_server/tests/m1_box.py boot                   # box scripts, converter, code, gate inputs, pinned numpy
  python3 -I scene_server/tests/m1_box.py data [PART ..]         # lib_core, skins, patterns, styles, ref_head (sha-checked)
  python3 -I scene_server/tests/m1_box.py run STEP | start STEP | log STEP     # m1_box_side.py on the box
  python3 -I scene_server/tests/m1_box.py fetch                  # results -> /data/chargen_data/agent_tmp/wp1/m1_entry/a1/box/
  nice -n 19 $P -I scene_server/tests/m1_box.py wcompare         # gate (b) on the laptop: the pinned reference vs the box
  nice -n 19 $P -I scene_server/tests/m1_box.py ecompare         # gate (a) recomputed on the laptop -> box/entry_laptop/
  python3 -I scene_server/tests/m1_box.py finish                 # clean YES on the box, delete, confirm

Every box call goes through bench/vastbox.py with THIS session's own state and log (forced here):
VASTBOX_STATE=~/.local/state/chargen-vastbox/vastbox_state_wp1_m1.json, VASTBOX_LOG=~/.local/state/chargen-vastbox/
vastbox_wp1_m1.log. Uploads are capped at 30 Mbit/s. MetaHuman-derived files go to the box and D: only. The API key is
never printed (credit prints the credit alone).
"""
if __name__ == '__main__':
    raise SystemExit('m1_box.py is retired and never runs again: R2 ruling (h) of 15 Nov 2026 (15:24). New M1 box work '
                     'uses scene_server/tests/m1_box_v2.py under its own PREREG. Importing this file stays allowed.')
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SS = os.path.dirname(HERE)
ROOT = os.path.dirname(SS)
VB = os.path.join(ROOT, 'bench', 'vastbox.py')
STATE_DIR = os.path.expanduser('~/.local/state/chargen-vastbox')
ENV_VB = {'VASTBOX_STATE': os.path.join(STATE_DIR, 'vastbox_state_wp1_m1.json'),
          'VASTBOX_LOG': os.path.join(STATE_DIR, 'vastbox_wp1_m1.log')}
WP1 = '/data/chargen_data/agent_tmp/wp1'
M1D = f'{WP1}/m1_entry'
A1D = f'{M1D}/a1'                # amendment A1: every file this version stages, fetches or compares lives here
UP = f'{A1D}/upload'
BOXD = f'{A1D}/box'
REF = f'{A1D}/w_laptop.npz'
PV2 = '/data/chargen_data/metahuman/pilot_v2_2026-11-11'
PV2UP = f'{PV2}/upload'
STORE = '/data/chargen_data/metahuman/hair2_work/store'
MHLIB = '/data/chargen_data/metahuman/lib_2026-11-10/mh_lib'
E2OUT = '/data/chargen_data/primitives_2026-11-11/e2_face'
E9 = '/data/chargen_data/primitives_2026-11-11/e9_observe/e9_summary.json'
START_V21 = '/data/chargen_data/primitives_2026-11-13/start_v21'     # part B item 3: facelib's pinned start table
VENV_SP = os.path.expanduser('~/venvs/chargen-model/lib/python3.12/site-packages')
W = '/root/mhc'
LIM = '30000'
BLENDER_SHA = '78486c018b4443efe5e75ab54c290ed8c15abafd249b862c2c9ce2530a918eec'
FACES = [('p001', 'L2_0887', 105), ('p021', 'L2_0528', 73), ('p052', 'L2_1048', 97), ('p108', 'L2_0835', 54),
         ('p112', 'L2_0078', 42), ('p163', 'L2_0306', 99)]
GATE_FACES = ('p001', 'p021', 'p108', 'p112', 'p163')
STYLES = ('mid_wavy', 'short_wavy_b', 'twists')
CODE_PATHS = ('mh_character mh_hair mh_hair2 mh_beard mh_makeup mh_look mh_garment mh_trial/blender mh_trial/ue '
              'mh_trial/trial_spec.py mh_trial/trial_spec.json mh_trial/scale mh_trial/e2e mh_trial/pilot '
              'harness/envrender.py harness/sceneinfo.py harness/hairtools.py harness/difflocks_import.py '
              'photoreal/photostyle.py h1/groom.py h1/hairfit.py h1/look_h1.json h1c/coilgen.py h1c/groom_coil.py '
              'h1c/measure_coil.py hair/p1_hair.py mh_env').split()
PRIM_PATHS = ['design/primitives/' + p for p in ('api.json', 'dsl.py', 'proto', 'serverlib', 'e2_face', 'frozen',
                                                 'v2_checks/front_measures.json')]
PREREG_REL = 'scene_server/tests/PREREG_m1_entry.md'
BASE = 'b532623'        # M0's commit: the generator paths' pinned ids (unchanged since 3ddf0ee); later commits may only add
A1_REL = 'scene_server/tests/PREREG_m1_entry_amendment_2026-11-13.md'
A2_REL = 'scene_server/tests/PREREG_m1_entry_amendment_2026-11-13_A2.md'      # the dump-side shim (coordinator)
A1_RECORD_REL = 'scene_server/tests/PREREG_m1_entry_amendment_2026-11-13_record.md'
A1_BOX_STEPS = ('pins', 'prep', 'wdump', 'status', 'stop', 'clean')      # A1 re-runs (b) only: no rest/rig/asm/entry
HEX64 = re.compile(r'^[0-9a-f]{64}$')
# The registered texts (S2): stage refuses a PREREG or an amendment at any other hash. The A1 record
# pins this file, and this file pins the amendment, so the amendment is final before this file is hashed.
PREREG_SHA256 = 'ae62a505513e79ba0469d7deb630f29df9cd2fbae17749bd82f6d710b614f836'
A1_SHA256 = '11ab0a83624bd307b836435ffd81db12492f5844e7a17c4403ac5ef71dfad2a2'
A2_SHA256 = 'a611bccc2684a7814ea9364bdf95e72dfae6e86ed3deef0051391fb1d108f941'
A2_CODE = ('scene_server/tests/m1_wcross.py',)         # the only row A2 may replace (A2 section 2)
A1_RECORD_CODE = ('scene_server/tests/m1_box.py',)     # the only rows the A1 record may replace (amendment section 8)
A1_RECORD_INPUTS = ('w_laptop.npz',)
SELF_REL = 'scene_server/tests/m1_box.py'
# PREREG section 2: an on-box self-delete timer of 90 min or less. vastbox sets it at the deadline + 5 min, so the
# deadline is 85 (results file of 13 Nov: the 12 and 13 Nov sessions ran with 90, a 95-min timer; a recorded deviation).
DEADLINE_MIN = 85


def need_vastbox():
    """VB, when the box-rental tool is there; else a clear stop (bench/vastbox.py is not in this repository)."""
    if not os.path.isfile(VB):
        raise SystemExit('needs bench/vastbox.py (the box-rental tool), which this repository does not ship')
    return VB


def vb(*args, timeout=None, check=True, capture=False):
    e = dict(os.environ, **ENV_VB)
    r = subprocess.run([sys.executable, '-I', need_vastbox(), *args], env=e, timeout=timeout, text=True,
                       capture_output=capture, stdin=subprocess.DEVNULL)
    if check and r.returncode != 0:
        raise SystemExit(f'vastbox {args[0]} failed ({r.returncode})' + (f': {(r.stdout + r.stderr)[-600:]}'
                                                                          if capture else ''))
    return r


def ssh(cmd, timeout=900, check=True):
    r = vb('ssh', cmd, '--timeout', str(timeout), check=False, capture=True)
    out = r.stdout + r.stderr
    if check and r.returncode != 0:
        print(out[-3000:])
        raise SystemExit(f'box command failed ({r.returncode})')
    return out


def put(local, remote):
    vb('put', local, remote, '--limit-kbps', LIM)


def sha_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def git(*args):
    r = subprocess.run(['git', '-C', ROOT, *args], capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f'git {" ".join(args)}: {r.stderr.strip()[:300]}')
    return r.stdout


def prereg_blocks(text):
    """{name: [lines]} of the PREREG's fenced blocks that follow a 'pins: NAME' line (sha256sum format, or git tree
    hashes for TREES). A block name that appears twice is refused (M1)."""
    out = {}
    for m in re.finditer(r'^pins: (\w+)\s*\n```\n(.*?)\n```', text, re.M | re.S):
        if m.group(1) in out:
            raise SystemExit(f'"pins: {m.group(1)}" appears twice')
        out[m.group(1)] = [ln for ln in m.group(2).splitlines() if ln.strip()]
    return out


def sha_text(text):
    return hashlib.sha256(text.encode()).hexdigest()


def check_registered(prereg_text, a1_text, a2_text):
    """S2: the PREREG and amendments A1 and A2 must be the registered texts."""
    if sha_text(prereg_text) != PREREG_SHA256:
        raise SystemExit(f'{PREREG_REL}: sha256 {sha_text(prereg_text)[:16]} is not the registered {PREREG_SHA256[:16]}')
    if a1_text is None or sha_text(a1_text) != A1_SHA256:
        got = sha_text(a1_text)[:16] if a1_text is not None else 'missing'
        raise SystemExit(f'{A1_REL}: sha256 {got} is not the registered {A1_SHA256[:16]}')
    if a2_text is None or sha_text(a2_text) != A2_SHA256:
        got = sha_text(a2_text)[:16] if a2_text is not None else 'missing'
        raise SystemExit(f'{A2_REL}: sha256 {got} is not the registered {A2_SHA256[:16]}')


def check_self(code_pins, path=None):
    """S3: the m1_box.py that runs stage must be the one the merged pins name."""
    got = sha_file(path or os.path.abspath(__file__))
    if got != code_pins.get(SELF_REL):
        raise SystemExit(f'this m1_box.py hashes {got[:16]}, not the merged pin {str(code_pins.get(SELF_REL))[:16]}: '
                         f'run stage from the commit\'s m1_box.py')


def parse_rows(lines, what):
    """{path: sha256} of 'sha256  path' rows; a malformed or repeated row is refused."""
    out = {}
    for ln in lines:
        sp = ln.split(None, 1)
        if len(sp) != 2 or not HEX64.match(sp[0]):
            raise SystemExit(f'{what}: not a "sha256  path" row: {ln!r}')
        p = sp[1].strip()
        if p in out:
            raise SystemExit(f'{what}: {p} is pinned twice')
        out[p] = sp[0]
    return out


def merge_rows(registered, *later):
    """The registered rows ({path: sha256}, order kept) with each later (name, rows) replacing rows BY PATH, in order.
    A later row whose path the registered block does not pin is refused: an amendment replaces rows, it never adds
    one (so a row missing from both the PREREG and the amendment cannot enter through the record either)."""
    out = dict(registered)
    for name, rows in later:
        for p, h in rows.items():
            if p not in registered:
                raise SystemExit(f'{name}: {p} is not a row of the registered block (an amendment replaces rows by '
                                 f'path; it never adds one)')
            out[p] = h
    return out


def a1_pins(prereg_text, a1_text, a2_text, record_text):
    """The re-run's pins, merged in the order PREREG, A1, A2, A1 record: (registered blocks, CODE {path: sha256},
    MODIFIED {path: sha256}, INPUTS {path: sha256}). Refused (SystemExit): a missing file or block, a malformed or
    repeated row, a row that replaces nothing, a MODIFIED row outside the TREES paths, an A2 that pins anything but
    m1_wcross.py, a record that pins anything but m1_box.py and w_laptop.npz."""
    reg = prereg_blocks(prereg_text)
    for need in ('CODE', 'TREES', 'INPUTS', 'NUMPY'):
        if need not in reg:
            raise SystemExit(f'the PREREG has no "pins: {need}" block')
    if a1_text is None:
        raise SystemExit(f'no amendment A1 at {A1_REL}')
    a1 = prereg_blocks(a1_text)
    if sorted(a1) != ['CODE', 'MODIFIED']:
        raise SystemExit(f'amendment A1 must hold exactly the CODE and MODIFIED blocks, not {sorted(a1)}')
    if a2_text is None:
        raise SystemExit(f'no amendment A2 at {A2_REL}')
    a2 = prereg_blocks(a2_text)
    if sorted(a2) != ['CODE']:
        raise SystemExit(f'amendment A2 must hold exactly the CODE block, not {sorted(a2)}')
    a2code = parse_rows(a2['CODE'], 'amendment A2 CODE')
    if sorted(a2code) != sorted(A2_CODE):
        raise SystemExit(f'amendment A2 CODE must pin exactly {list(A2_CODE)}, not {sorted(a2code)}')
    if record_text is None:
        raise SystemExit(f'no A1 record at {A1_RECORD_REL} (it is written after the double laptop build, before any '
                         f'box)')
    rec = prereg_blocks(record_text)
    if sorted(rec) != ['CODE', 'INPUTS']:
        raise SystemExit(f'the A1 record must hold exactly the CODE and INPUTS blocks, not {sorted(rec)}')
    rin = parse_rows(rec['INPUTS'], 'A1 record INPUTS')
    rcode = parse_rows(rec['CODE'], 'A1 record CODE')
    if sorted(rin) != sorted(A1_RECORD_INPUTS):          # M1: the record replaces exactly these rows, nothing else
        raise SystemExit(f'the A1 record INPUTS must pin exactly {list(A1_RECORD_INPUTS)}, not {sorted(rin)}')
    if sorted(rcode) != sorted(A1_RECORD_CODE):
        raise SystemExit(f'the A1 record CODE must pin exactly {list(A1_RECORD_CODE)}, not {sorted(rcode)}')
    code = merge_rows(parse_rows(reg['CODE'], 'PREREG CODE'),
                      ('amendment A1 CODE', parse_rows(a1['CODE'], 'amendment A1 CODE')),
                      ('amendment A2 CODE', a2code),
                      ('A1 record CODE', rcode))
    inputs = merge_rows(parse_rows(reg['INPUTS'], 'PREREG INPUTS'), ('A1 record INPUTS', rin))
    modified = parse_rows(a1['MODIFIED'], 'amendment A1 MODIFIED')
    trees = [ln.split(None, 1)[1].strip() for ln in reg['TREES']]
    for p in modified:
        if not any(p.startswith(t + '/') for t in trees):
            raise SystemExit(f'amendment A1 MODIFIED: {p} is not a file in a TREES path')
    return reg, code, modified, inputs


def generator_problems(changed, modified, tree):
    """`git diff --name-status BASE ..` lines over the generator paths -> (problems, added files). A is allowed; M only
    for a MODIFIED row of A1 whose file in the staged tree hashes as pinned; anything else (an unlisted M, D, R, T) is
    a problem."""
    bad, added = [], []
    for ln in changed:
        st, _, path = ln.partition('\t')
        if st == 'A':
            added.append(path)
        elif st == 'M' and path in modified:
            f = os.path.join(tree, path)
            got = sha_file(f) if os.path.isfile(f) else 'MISSING'
            if got != modified[path]:
                bad.append(f'generator file {ln}: sha256 {got[:16]} is not its MODIFIED pin {modified[path][:16]}')
        else:
            bad.append(f'generator file {ln}' + (' (M, but not a MODIFIED row of amendment A1)' if st == 'M' else ''))
    return bad, added


# ============================================================================================ stage (laptop only)
def read_texts(commit):
    """(commit id, PREREG, A1 record) at COMMIT; DRYRUN reads the working tree. A missing
    file is None."""
    if commit == 'DRYRUN':
        cid = git('rev-parse', 'HEAD').strip()

        def read(rel):
            p = os.path.join(ROOT, rel)
            if not os.path.isfile(p):
                return None
            with open(p) as f:
                return f.read()
    else:
        cid = git('rev-parse', '--verify', f'{commit}^{{commit}}').strip()

        def read(rel):
            r = subprocess.run(['git', '-C', ROOT, 'show', f'{cid}:{rel}'], capture_output=True, text=True)
            return r.stdout if r.returncode == 0 else None
    return cid, read(PREREG_REL), read(A1_REL), read(A2_REL), read(A1_RECORD_REL)


def gate_rest(fa, wx, face):
    """The authority's evaluation of a gate face for gate_in/rest: FACES names it by plain id (the registered form), so
    it goes through amendment A2's shim, wx.legacy_load of the archive's m1_wcross (the same closed map and state.json
    hash check as the dump; no second map). A face that is not one of A2's six plain ids is refused."""
    load, conv = wx.legacy_load(face, fa.libs.library(wx.LEGACY_LIBRARY).state_path)
    if conv is None:
        raise SystemExit(f'gate face {str(face)[:40]!r} is not a plain id of amendment A2')
    return fa.evaluate({'load': load, 'start': None, 'fit': None, 'mix': {}, 'sum': {}})


def stage(commit):
    """Everything the box needs, from the PREREG's commit, with every pin checked (a mismatch stops here):
    m1_code.tgz (git archive COMMIT of the generator paths, scene_server and the design/primitives parts), gate_in.tar
    (traces, the laptop authority's rests, the derived traces, states.json, PINS.sha256, SHA256SUMS), pyauth.tgz (the
    pinned numpy of the authority's venv), authority.tar (the face authority's data: E2, E9, two library files, the
    v2.1 start table at facelib's pin).
    COMMIT = DRYRUN checks the same pins on the working tree (generator paths: HEAD, no tracked change) and writes to
    <upload>_dryrun: a test of this step before the PREREG is committed; boot never sends it.
    A1/A2: the pins are a1_pins(PREREG, A1, A2, A1 record), all read at the commit (DRYRUN: the working tree), and
    checked before anything is written; everything goes under <m1_entry>/a1/."""
    dry = commit == 'DRYRUN'
    up = UP + '_dryrun' if dry else UP
    commit, text, a1_text, a2_text, rec_text = read_texts(commit)
    if text is None:
        raise SystemExit(f'no {PREREG_REL} at {commit[:7]}')
    blocks, code_pins, modified, inputs = a1_pins(text, a1_text, a2_text, rec_text)
    check_registered(text, a1_text, a2_text)              # S2
    check_self(code_pins)                                 # S3
    print('A1 record sha256 (compare with the registered value):', sha_text(rec_text), flush=True)
    os.makedirs(up, exist_ok=True)
    tree = f'{up}/code_tree'
    shutil.rmtree(tree, ignore_errors=True)
    os.makedirs(tree)
    p = subprocess.Popen(['git', '-C', ROOT, 'archive', commit, *CODE_PATHS, *([] if dry else ['scene_server', *PRIM_PATHS])],
                         stdout=subprocess.PIPE)
    subprocess.run(['tar', 'x', '-C', tree], stdin=p.stdout, check=True)
    if p.wait() != 0:
        raise SystemExit('git archive failed')
    if dry:
        ign = shutil.ignore_patterns('__pycache__', '*.pyc')
        for rel in ['scene_server'] + PRIM_PATHS:
            src, dst = os.path.join(ROOT, rel), os.path.join(tree, rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            if os.path.isdir(src):
                shutil.copytree(src, dst, ignore=ign)
            else:
                shutil.copy2(src, dst)
    bad = []
    for rel, want in code_pins.items():                 # A1: the registered rows with A1's and the record's replacements
        f = os.path.join(tree, rel)
        if not os.path.isfile(f) or sha_file(f) != want:
            bad.append(rel)
    for ln in blocks['TREES']:                       # the generator paths at BASE (PREREG 7) ...
        want, rel = ln.split(None, 1)
        if git('rev-parse', f'{BASE}:{rel.strip()}').strip() != want:
            bad.append('tree ' + rel.strip())
    changed = git('diff', '--name-status', BASE, *([] if dry else [commit]), '--', *CODE_PATHS).splitlines()
    gbad, added = generator_problems(changed, modified, tree)    # ... added files, or A1's MODIFIED rows at their pins
    bad += gbad
    if bad:
        raise SystemExit(f'pins differ at {commit[:7]}{" (DRYRUN)" if dry else ""}: {bad}')
    print(f'generator files added since {BASE}:', added or 'none')
    ver = {'commit': commit, 'generator': f'git archive {commit[:7]}', 'scene_server': f'git archive {commit[:7]}',
           'design_primitives': f'git archive {commit[:7]}', 'prereg_sha256': hashlib.sha256(text.encode()).hexdigest(),
           'generator_files_added_since_base': added,
           'a1_sha256': hashlib.sha256(a1_text.encode()).hexdigest(),
           'a2_sha256': hashlib.sha256(a2_text.encode()).hexdigest(),
           'a1_record_sha256': hashlib.sha256(rec_text.encode()).hexdigest(),
           'generator_files_modified_a1': sorted(modified),
           'pushed_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'wp1_m1_entry': True}
    json.dump(ver, open(f'{tree}/mhc_version.json', 'w'))
    tgz = f'{up}/m1_code.tgz'
    with tarfile.open(tgz, 'w:gz') as t:
        for name in sorted(os.listdir(tree)):
            t.add(f'{tree}/{name}', arcname=name, filter=lambda ti: (setattr(ti, 'uid', 0), setattr(ti, 'gid', 0),
                                                                    setattr(ti, 'uname', ''), setattr(ti, 'gname', ''),
                                                                    ti)[-1])
    print('code:', tgz, os.path.getsize(tgz) // 1000, 'kB', ver)
    # inputs: a1_pins' merge (the registered INPUTS with the record's w_laptop.npz row)
    # gate inputs: traces, the pinned authority's rests (the committed backend from the archive), derived traces
    gin = f'{up}/gate_in'
    shutil.rmtree(gin, ignore_errors=True)
    for d in ('traces', 'rest', 'derived'):
        os.makedirs(f'{gin}/{d}')
    for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[k] = '1'                                   # the authority's one BLAS thread: numpy is not loaded yet
    for pth in ('mh_makeup', 'mh_hair', 'mh_trial/blender', 'mh_trial/scale'):
        sys.path.insert(0, os.path.join(tree, pth))
    sys.path.insert(0, f'{tree}/scene_server/tests')
    sys.path.insert(0, f'{tree}/scene_server')
    import backend as B
    import m1_entry as EN
    import m1_wcross as WX                                # amendment A2: the same shim as the dump, from the archive
    for mod in (B, EN, WX):
        if not os.path.realpath(mod.__file__).startswith(os.path.realpath(tree) + os.sep):
            raise SystemExit(f'{mod.__name__} came from {mod.__file__}, not the archive')
    fa = B.FaceAuthority(lib=MHLIB, e2out=E2OUT)
    sums = []
    for cid, face, _ in FACES:
        tr = f'{PV2}/renders/{cid}/trace.json'
        shutil.copy2(tr, f'{gin}/traces/{cid}.json')
        ev = gate_rest(fa, WX, face)
        ev.rest.astype('<f4').tofile(f'{gin}/rest/{face}.f32')
        for rel, h in ((f'traces/{cid}.json', sha_file(f'{gin}/traces/{cid}.json')), (f'rest/{face}.f32', ev.key)):
            if inputs.get(rel) != h:
                raise SystemExit(f'input {rel}: sha256 {h[:16]} is not the pinned {str(inputs.get(rel))[:16]}')
            sums.append(f'{h}  {rel}')
        if cid in GATE_FACES:
            with open(f'{gin}/traces/{cid}.json') as f:
                trace = json.load(f)
            for cam, d in EN.derive_calls(trace, cid).items():
                os.makedirs(f'{gin}/derived/{cid}', exist_ok=True)
                doc = {'what': 'M1 entry gate (a): a derived trace (PREREG_m1_entry.md section 3)', 'face': cid,
                       'camera': cam, 'derived_from': {'file': f'{cid}.json', 'sha256': sha_file(tr)},
                       'dropped': d['dropped'], 'calls': d['calls']}
                q = f'{gin}/derived/{cid}/{cam}.json'
                with open(q, 'w') as f:
                    json.dump(doc, f, sort_keys=True, indent=1)
                sums.append(f'{sha_file(q)}  derived/{cid}/{cam}.json')
    st = f'{M1D}/states.json'
    if sha_file(st) != inputs.get('states.json'):
        raise SystemExit('states.json is not the pinned one')
    shutil.copy2(st, f'{gin}/states.json')
    sums.append(f'{inputs["states.json"]}  states.json')
    if not os.path.isfile(REF) or sha_file(REF) != inputs.get('w_laptop.npz'):
        raise SystemExit(f'the laptop reference {REF} is not the one the A1 record pins')
    open(f'{gin}/PINS.sha256', 'w').write(''.join(f'{h}  {rel}\n' for rel, h in code_pins.items()))
    open(f'{gin}/SHA256SUMS', 'w').write('\n'.join(sums) + '\n')
    with tarfile.open(f'{up}/gate_in.tar', 'w') as t:
        t.add(gin, arcname='gate_in')
    print('gate inputs:', f'{up}/gate_in.tar', len(sums), 'files')
    # the pinned numpy (the authority's own build) for a Python 3.12 on the box
    npins = {rel.strip(): want for want, rel in (ln.split(None, 1) for ln in blocks['NUMPY'])}
    for rel, want in npins.items():
        if sha_file(os.path.join(VENV_SP, rel)) != want:
            raise SystemExit(f'numpy file {rel} is not the pinned build')
    with tarfile.open(f'{up}/pyauth.tgz', 'w:gz') as t:
        for name in ('numpy', 'numpy.libs', 'numpy-2.5.4.dist-info'):
            t.add(os.path.join(VENV_SP, name), arcname=name,
                  filter=lambda ti: None if '__pycache__' in ti.name else ti)
    print('pinned numpy:', f'{up}/pyauth.tgz', os.path.getsize(f'{up}/pyauth.tgz') // 10 ** 6, 'MB')
    # the face authority's data (MetaHuman-derived: box and D: only)
    adir = f'{up}/authority_tree'
    shutil.rmtree(adir, ignore_errors=True)
    files = [(f'{E2OUT}/{f}', f'authority/e2_face/{f}') for f in ('pool_cache.npz', 'controls.npz',
                                                                  'controls_anchored.npz', 'representation.json')]
    files += [(E9, 'authority/e9_observe/e9_summary.json'),
              (f'{MHLIB}/identities/topology_lod0.npz', 'lib/identities/topology_lod0.npz'),
              (f'{MHLIB}/identities/identity_index.json', 'lib/identities/identity_index.json')]
    # the v2.1 start table when the archive's facelib pins one (part B item 3 on): checked against that
    # pin here and again by facelib on the box (CHARGEN_START_V21 = <W>/authority/start_v21)
    sst = B.FL.LIBRARIES['identity_v21'].get('start')
    if sst:
        sfn, spin = sst['table']
        if not os.path.isfile(f'{START_V21}/{sfn}') or sha_file(f'{START_V21}/{sfn}') != spin:
            raise SystemExit(f'the start table {sfn} is not facelib\'s pinned {spin[:16]}')
        files += [(f'{START_V21}/{sfn}', f'authority/start_v21/{sfn}')]
        if sst.get('code'):                                   # its pinned code sidecar (revised ruling (a))
            cfn, cpin = sst['code']
            if not os.path.isfile(f'{START_V21}/{cfn}') or sha_file(f'{START_V21}/{cfn}') != cpin:
                raise SystemExit(f'the start table\'s code sidecar {cfn} is not facelib\'s pinned {cpin[:16]}')
            files += [(f'{START_V21}/{cfn}', f'authority/start_v21/{cfn}')]
    else:
        print('start table: none pinned at this commit (not shipped)')
    # placed edits change 1: the fit prior (CHARGEN_FIT_PRIOR_V21 = <W>/authority/fit_prior_v21) and the edited-face
    # guard's inputs (the 10 WP4 eval rigs: CHARGEN_WP4_EVAL = <W>/authority/wp4_eval; preset_coeffs.json into the
    # box library, R1-LF), each checked against the archive's pins here and again on the box
    fpr = B.FL.LIBRARIES['identity_v21'].get('fit_prior')
    if fpr:
        pdir = fpr['dir']
        pfn, ppin = fpr['table']
        if not os.path.isfile(f'{pdir}/{pfn}') or sha_file(f'{pdir}/{pfn}') != ppin:
            raise SystemExit(f'the fit prior {pfn} is not facelib\'s pinned {ppin[:16]}')
        pdoc = json.load(open(f'{pdir}/{pfn}'))
        cvf = pdoc['cov']['file']
        if sha_file(f'{pdir}/{cvf}') != pdoc['cov']['sha256']:
            raise SystemExit(f'the fit prior\'s covariance {cvf} is not the one it names')
        cfn, cpin = fpr['code']
        if not os.path.isfile(f'{pdir}/{cfn}') or sha_file(f'{pdir}/{cfn}') != cpin:
            raise SystemExit(f'the fit prior\'s code sidecar {cfn} is not facelib\'s pinned {cpin[:16]}')
        files += [(f'{pdir}/{f}', f'authority/fit_prior_v21/{f}') for f in (pfn, cvf, cfn)]
    else:
        print('fit prior: none pinned at this commit (not shipped)')
    if os.path.isfile(os.path.join(os.path.dirname(os.path.abspath(B.__file__)), 'placed_guard.py')):
        import placed_guard as PG
        if not os.path.realpath(PG.__file__).startswith(os.path.realpath(tree) + os.sep):
            raise SystemExit(f'placed_guard came from {PG.__file__}, not the archive')
        for f, pin in sorted(PG.EVAL_PINS.items()):
            if sha_file(f'{PG.EVAL_DIR}/{f}') != pin:
                raise SystemExit(f'the guard\'s eval rig {f} is not the pinned {pin[:16]}')
            files += [(f'{PG.EVAL_DIR}/{f}', f'authority/wp4_eval/{f}')]
        # R1-LF: the guard's preset geometries come from preset_coeffs.json, not the PR states (which carry the
        # presets' labels): no PR state is shipped. Equivalence to the PR-state guard: scene_server/tests/
        # r1lf_equivalence.py
        pc = f'{MHLIB}/{PG.PRESETS[0]}'
        if sha_file(pc) != PG.PRESETS[1]:
            raise SystemExit(f'the guard\'s preset_coeffs.json is not the pinned {PG.PRESETS[1][:16]}')
        files += [(pc, f'lib/{PG.PRESETS[0]}')]
    else:
        print('placed-edit guard: not in this commit (its inputs not shipped)')
    asums = []
    for src, rel in files:
        os.makedirs(os.path.dirname(f'{adir}/{rel}'), exist_ok=True)
        shutil.copy2(src, f'{adir}/{rel}')
        asums.append(f'{sha_file(src)}  {rel}')
    open(f'{adir}/AUTHORITY_SHA256SUMS', 'w').write('\n'.join(asums) + '\n')
    with tarfile.open(f'{up}/authority.tar', 'w') as t:
        for name in sorted(os.listdir(adir)):
            t.add(f'{adir}/{name}', arcname=name)
    print('authority data:', f'{up}/authority.tar', '\n' + '\n'.join(asums))
    print('@@STAGE_OK@@', commit[:7])


# ============================================================================================ box
def credit():
    """The account's credit only (nothing else is printed; the key never is)."""
    sys.path.insert(0, os.path.dirname(need_vastbox()))
    os.environ.update(ENV_VB)
    import vastbox
    u = vastbox.api('GET', '/users/current/')
    c = u.get('credit')
    print(json.dumps({'credit_usd': round(float(c), 2) if c is not None else None, 'time': time.strftime('%T %Z')}))
    return c


def price():
    sys.path.insert(0, os.path.dirname(need_vastbox()))
    os.environ.update(ENV_VB)
    import vastbox
    st = json.load(open(ENV_VB['VASTBOX_STATE']))
    d = vastbox.inst(st['id']) or {}
    print(json.dumps({'id': st['id'], 'live_dph_total': d.get('dph_total'), 'state_dph': st.get('dph'),
                      'status': d.get('actual_status'), 'gpu': d.get('gpu_name'), 'disk_gb': d.get('disk_space'),
                      'cpu_ram_gb': round((d.get('cpu_ram') or 0) / 1000, 1), 'vcpu': d.get('cpu_cores_effective'),
                      'cpu': d.get('cpu_name')}))


def boot():
    ssh(f'mkdir -p {W}/upload {W}/ready {W}/m1 {W}/pids', timeout=60)
    vast = f'{UP}/code_tree/mh_character/vast'           # the committed setup scripts (stage's archive), not the working tree
    for f in ('vast_blender.sh', 'vast_xlibs.sh', 'vast_setup.sh'):
        put(f'{vast}/{f}', f'{W}/upload/')
    z = f'{ROOT}/vendor/character_dna_pro-0.14.5-linux-x64.zip'
    want = json.load(open(f'{ROOT}/vendor/polyhammer_manifest.json'))['character_dna_pro']['sha256']
    if sha_file(z) != want:
        raise SystemExit('converter zip sha256 differs from the manifest')
    put(z, f'{W}/upload/')
    put(f'{ROOT}/vendor/polyhammer_manifest.json', f'{W}/upload/')
    for f in ('m1_code.tgz', 'gate_in.tar', 'pyauth.tgz', 'authority.tar'):
        put(f'{UP}/{f}', f'{W}/upload/')
    print(ssh(f'cd {W}/upload && bash vast_blender.sh {BLENDER_SHA} 2>&1 | tail -4', timeout=1500, check=False))
    # vast_xlibs.sh always runs: Blender may lack X libraries, and the converter install (vast_setup.sh) needs libSM and
    # libICE from /root/mhc/xlibs even when Blender lacks none (M0; WP4's box run). Then Blender is re-checked.
    print(ssh(f'cd {W}/upload && bash vast_xlibs.sh 2>&1 | tail -3; bash vast_blender.sh {BLENDER_SHA} 2>&1 | tail -2',
              timeout=1500, check=False))
    print(ssh(f'cd {W}/upload && export LD_LIBRARY_PATH={W}/xlibs${{LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}} && '
              f'bash vast_setup.sh 2>&1 | tail -4', timeout=900, check=False))
    print(ssh(f'set -e; mkdir -p {W}/code {W}/pyauth && tar xzf {W}/upload/m1_code.tgz -C {W}/code && '
              f'tar xf {W}/upload/gate_in.tar -C {W}/m1 && tar xzf {W}/upload/pyauth.tgz -C {W}/pyauth && '
              f'tar xf {W}/upload/authority.tar -C {W} && cd {W}/m1/gate_in && sha256sum -c --quiet SHA256SUMS && '
              f'cd {W} && sha256sum -c --quiet AUTHORITY_SHA256SUMS && echo INPUTS_OK', timeout=600, check=False))


def data_parts():
    """[(name, kind, local path, sha256)]: the pilot v2 staged archives (their .sha256 files) and the style files."""
    parts = [('lib_core', 'tgz', f'{PV2UP}/lib_core.tar.gz')]
    parts += [(f'skin_i{idx:03d}', 'tar', f'{PV2UP}/skin_i{idx:03d}.tar') for _, _, idx in FACES]
    parts += [('patterns', 'tar', f'{PV2UP}/patterns.tar'), ('ref_head', 'file', f'{STORE}/ref_head.npz')]
    parts += [(f'style_{s}', 'style', f'{STORE}/{s}.npz') for s in STYLES]
    out = []
    for name, kind, p in parts:
        sp = p + '.sha256'
        sha = open(sp).read().strip()[:64] if os.path.exists(sp) else None
        out.append((name, kind, p, sha))
    return out


def data(only=()):
    ready = {}
    for ln in ssh(f'mkdir -p {W}/ready {W}/upload {W}/store; cd {W}/ready && for f in *; do [ -f "$f" ] && echo "$f '
                  f'$(cat "$f")"; done; true', timeout=60).splitlines():
        sp = ln.split()
        if len(sp) == 2:
            ready[sp[0]] = sp[1]
    t0 = time.time()
    for name, kind, p, sha in data_parts():
        if only and name not in only:
            continue
        if sha is None:
            sha = sha_file(p)
        if ready.get(name) == sha:
            print('skip', name, '(on the box)')
            continue
        b = os.path.basename(p)
        print(time.strftime('%T'), 'put', name, os.path.getsize(p) // 10 ** 6, 'MB', flush=True)
        dst = f'{W}/store' if kind in ('file', 'style') else f'{W}/upload'
        if kind == 'style':
            put(p[:-4] + '.json', f'{dst}/')
        put(p, f'{dst}/{b}.part')
        if kind in ('tar', 'tgz'):
            z = 'z' if kind == 'tgz' else ''
            fin = f'tar x{z}f {b}.part -C {W} --no-same-owner && rm -f {b}.part'
        else:
            fin = f'mv {b}.part {b}'
        print(ssh(f'set -e; cd {dst}; h=$(sha256sum {b}.part | cut -c1-64); if [ "$h" != {sha} ]; then rm -f {b}.part; '
                  f'echo PART_BAD {name} $h; exit 1; fi; {fin}; echo {sha} > {W}/ready/{name}; echo PART_OK {name}',
                  timeout=900).strip()[-200:], flush=True)
    print(ssh(f'ls {W}/ready | wc -l; du -sh {W}/lib {W}/store {W}/patterns 2>/dev/null; df -h /root | tail -1',
              timeout=60))
    print('@@DATA_PUSHED@@', round(time.time() - t0), 's')


def a1_step(name):
    if name not in A1_BOX_STEPS:
        raise SystemExit(f'amendment A1 re-runs gate (b) only: box step {name!r} is refused (allowed: {A1_BOX_STEPS})')


def step(name, rest_args=()):
    a1_step(name)
    out = ssh(f'python3 -I {W}/code/scene_server/tests/m1_box_side.py {name} {" ".join(rest_args)}', timeout=3000,
              check=False)
    print(out[-6000:])


def fetch():
    dst = BOXD                                            # A1: never the 12 Nov gate's <m1_entry>/box/
    if os.path.exists(f'{dst}/m1_results.tgz'):
        raise SystemExit(f'{dst} already holds a fetch: nothing is overwritten (move it aside first)')
    os.makedirs(dst, exist_ok=True)
    tgz = f'{W}/m1_results.tgz'
    print(ssh(f'cd {W}/m1 && tar czf {tgz} --exclude="gate_in" logs entry wcross rest_check.json pins_check.txt '
              f'python_path pyauth_path rest_states.txt rig_faces.txt 2>/dev/null; ls -la {tgz}', timeout=600,
              check=False))
    vb('get', tgz, f'{dst}/m1_results.tgz')
    subprocess.run(['tar', 'xzf', f'{dst}/m1_results.tgz', '-C', dst], check=True)
    print('fetched to', dst)


def wcompare():
    """Gate (b) on the laptop, with the committed analysis code (stage's archive), not the working tree. A1: the
    reference is <m1_entry>/a1/w_laptop.npz, the box dump and the result live in <m1_entry>/a1/box/wcross/.
    S4: before the compare, the reference is checked again against the staged A1 record's w_laptop.npz row, and the
    sha256 of the reference, the box dump and the record go to <a1>/box/wcross/wcompare_inputs.json."""
    out, side, box = f'{BOXD}/wcross/w_result.json', f'{BOXD}/wcross/wcompare_inputs.json', f'{BOXD}/wcross/w_box.npz'
    for f in (out, side):
        if os.path.exists(f):
            raise SystemExit(f'{f} exists: nothing is overwritten (move it aside first)')
    rp = f'{UP}/code_tree/{A1_RECORD_REL}'
    if not os.path.isfile(rp):
        raise SystemExit(f'no staged A1 record at {rp} (stage first)')
    with open(rp) as f:
        rec_text = f.read()
    pin = parse_rows(prereg_blocks(rec_text).get('INPUTS', []), 'A1 record INPUTS').get('w_laptop.npz')
    ref_sha = sha_file(REF) if os.path.isfile(REF) else 'MISSING'
    if ref_sha != pin:
        raise SystemExit(f'the reference {REF} hashes {ref_sha[:16]}, not the A1 record\'s {str(pin)[:16]}')
    if not os.path.isfile(box):
        raise SystemExit(f'no box dump at {box} (fetch first)')
    rec = {'ref': REF, 'ref_sha256': ref_sha, 'box': box, 'box_sha256': sha_file(box), 'a1_record_sha256':
           sha_text(rec_text), 'checked': time.strftime('%Y-%m-%d %H:%M:%S %Z')}
    os.makedirs(os.path.dirname(side), exist_ok=True)
    with open(side, 'w') as f:
        json.dump(rec, f, indent=1)
    print(json.dumps(rec), flush=True)
    r = subprocess.run([sys.executable, '-I', '-B', f'{UP}/code_tree/scene_server/tests/m1_wcross.py', 'compare',
                        '--ref', REF, '--box', box, '--out', out])
    return r.returncode


def ecompare():
    """Gate (a) is not re-run under amendment A1 (section 1): refused. The registered version holds it."""
    raise SystemExit('amendment A1 re-runs gate (b) only: ecompare is refused')


def finish():
    print(ssh(f'python3 -I {W}/code/scene_server/tests/m1_box_side.py clean YES 2>&1 | tail -8', timeout=600,
              check=False))
    vb('delete')
    vb('status')


def main(argv):
    what = argv[1] if len(argv) > 1 else ''
    if what == 'stage':
        stage(argv[2])
    elif what == 'create':                      # foreground; never wrapped in `timeout`
        vb('create', '--gpu', 'RTX 4090', '--max-dph', '0.6', '--disk', '60', '--deadline-min', str(DEADLINE_MIN),
           '--label', 'chargen-wp1-m1')
    elif what in ('status', 'delete', 'watchdog'):
        vb(what)
    elif what == 'extend':
        vb('extend', argv[2])
    elif what == 'credit':
        credit()
    elif what == 'price':
        price()
    elif what == 'smi':
        print(ssh('date -u +%T; nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu,power.draw '
                  '--format=csv,noheader', timeout=60))
    elif what == 'boot':
        boot()
    elif what == 'data':
        data(argv[2:])
    elif what == 'run':
        step(argv[2], argv[3:])
    elif what == 'start':
        a1_step(argv[2] if len(argv) > 2 else '')
        print(ssh(f'python3 -I {W}/code/scene_server/tests/m1_box_side.py start {" ".join(argv[2:])}', timeout=120))
    elif what == 'log':
        print(ssh(f'tail -n {argv[3] if len(argv) > 3 else 40} {W}/m1/logs/{argv[2]}.log', timeout=60, check=False))
    elif what == 'fetch':
        fetch()
    elif what == 'wcompare':
        return wcompare()
    elif what == 'ecompare':
        return ecompare()
    elif what == 'finish':
        finish()
    else:
        print(__doc__)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
