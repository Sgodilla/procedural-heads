"""R2's inputs and the no-E7 guard (package TS3, gate G28 mechanism).

Plan v2 section 6: no R2 or R3 process imports or path-loads any e7/ module (run_e7, make_tasks, sft_data, train_e7,
merge_e7, x1_cross) or E7's frozen v3.3.1 inputs. Importing make_tasks, run_e7 or sft_data runs e7_inputs.activate(),
which silently moves the whole process onto SPEC v3.3.1 (its sys.path, its api.json). r2/ holds reviewed copies of the
E7 code it needs instead (each copy's header names its e7 source file, that file's sha256 and the function), and this
module decides which design/primitives files those copies read.

Modes (one per process, chosen by activate() from the environment; summary() goes into every record r2 writes):
  frozen  $R2_INPUTS, verified against R2_MANIFEST_MD5 (ruling C18: the MANIFEST md5 and api_json_md5 over an
          audit-hook trace of the R2 entry points, plus the LFM3 tokenizer and template md5s). R2_MANIFEST_MD5 is None
          until the coordinator's freeze (before PREREG_R1), so this mode refuses until then.
  test    $R2_INPUTS and $R2_INPUTS_PIN (that snapshot's MANIFEST.json md5): a snapshot a test made with make(), or a
          temporary COPY of E7's v3.3.1 inputs under TEST_PIN_E7_V331 (the fork-equivalence test only).
  dev     neither variable set: the files of the tree r2/ sits in. Until the freeze, r2 runs here.
summary()['trainable'] is True only in frozen mode. It is a plain field: the one r2 key named not_for_training is the
exporter's stamp, which r2/drive.py puts on every dry record (the exporter counts that key as a stamp at any depth,
whatever its value, so summary() never uses that name).

E7's inputs are never r2's (TS3 fix round): make() refuses a source that is E7's (an E7 code folder,
E7's record or any copy that keeps E7's MANIFEST.json, by e7_reason() or e7_snapshot_of(); or an api.json whose md5 is
E7's, E7_API_MD5S), and activate() refuses inputs whose api.json md5 is E7's in every mode, except a temporary copy of
E7's v3.3.1 inputs under TEST_PIN_E7_V331 (the equivalence test, on which r2/drive.py builds nothing).

activate() verifies the inputs once per process (the snapshot's md5s; the LFM3 tokenizer.json and chat_template.jinja
md5s in every mode), refuses a sys.path that already holds an E7 folder, puts the inputs' proto/ and design/primitives/
first on sys.path and drops every path into another chargen tree. e7_guard() raises unless problems() is empty:
  - no loaded module's file (or package path) lies in a design/primitives/e7/ folder of any tree, under /root/e7/, or in
    an E7 inputs snapshot (wp2/e7_inputs_v3.3*, /root/e7/inputs_v3.3*, or any folder whose MANIFEST.json is E7's: its
    md5 in E7_MANIFESTS, or its 'what' starting "E7 inputs");
  - no module named e7_inputs (or any other e7 / e7_* / e7.* name) is in sys.modules;
  - no sys.path entry (the empty entry counts as the cwd) points into such a folder;
  - live_modules() is empty: no loaded module from a chargen tree other than the active inputs' tree (r2/ aside).
The one exemption: in test mode under TEST_PIN_E7_V331 the active root (a temporary copy: activate() refuses E7's own
snapshot folders in every mode) counts as the inputs, not as E7, so the equivalence test can show that r2's copies
alone rebuild E7's test prompts and plans.

    nice -n 19 ~/venvs/chargen-model/bin/python -I -B design/primitives/r2/r2_inputs.py --summary
    ... r2_inputs.py --make DIR               # snapshot the tree's wanted() files into a new DIR; prints its md5
    ... r2_inputs.py --verify DIR --pin MD5   # exit 1 unless DIR verifies against MD5

FILES: the design/primitives files the r2 entry points read (static imports plus an audit-hook trace of the TS3 dry
build, 14 Nov; r2/tests/test_no_e7.py checks that the trace stays inside wanted()). It is traced again at the freeze,
after the proto-gates changes land. mh_env/ is left out: r2 draws no environment yet (studio light only).
"""
import fnmatch
import hashlib
import importlib.util
import json
import os
import re
import shutil
import sys
import time

# r2-copy: e7/e7_inputs.py sha256 4c468728d4e494a77b1fc4e89b12f9e8cf7f7ca235a26d1cdc70a1ec3f97bf75 :: HERE (adapted: the comment only, r2/ for e7/)
HERE = os.path.dirname(os.path.abspath(__file__))              # r2/: R2's own files, read live
# r2-copy: e7/e7_inputs.py sha256 4c468728d4e494a77b1fc4e89b12f9e8cf7f7ca235a26d1cdc70a1ec3f97bf75 :: LIVE_PRIM (adapted: the comment only; r2's dev mode reads this tree, E7 never did)
LIVE_PRIM = os.path.dirname(HERE)                              # design/primitives of the tree r2/ sits in
# r2-copy: e7/e7_inputs.py sha256 4c468728d4e494a77b1fc4e89b12f9e8cf7f7ca235a26d1cdc70a1ec3f97bf75 :: LIVE_REPO (adapted: the comment only)
LIVE_REPO = os.path.dirname(os.path.dirname(LIVE_PRIM))        # that tree's root (chargen/)
R2_MANIFEST_MD5 = 'f37fa31cf90f89f2b01f60972c1368ab'   # the frozen R2 inputs' MANIFEST.json md5: the coordinator's freeze, 21 Nov 2026
R2_API_MD5 = 'e271ae55db40a550724b88833eea68ca'        # their api.json md5, pinned with R2_MANIFEST_MD5
TEST_PIN_E7_V331 = 'da20d422519959daa57097f9562bd873'          # E7's v3.3.1 MANIFEST.json: a temp copy, equivalence only
E7_MANIFESTS = {'da20d422519959daa57097f9562bd873': 'v3.3.1',  # e7/e7_inputs.py MANIFEST_MD5
                'd4cc17e5ea12944d280fb7db340de277': 'v3.3'}    # e7/e7_inputs.py BASE_MANIFEST_MD5
E7_API_MD5S = {'cc42fe2e7dfc07df339e34a09207bf21': 'v3.3 / v3.3.1'}   # e7/e7_inputs.py API_MD5 (both snapshots)
E7_SNAPSHOT_PATTERNS = ('/data/chargen_data/agent_tmp/wp2/e7_inputs_v3.3*', '/root/e7/inputs_v3.3*')
E7_BOX = '/root/e7'                                            # E7's code and inputs on a box
E7_CODE = ('design', 'primitives', 'e7')                       # E7's code folder, in any tree
# r2-copy: e7/e7_inputs.py sha256 4c468728d4e494a77b1fc4e89b12f9e8cf7f7ca235a26d1cdc70a1ec3f97bf75 :: LAPTOP_MODEL (verbatim)
LAPTOP_MODEL = os.path.expanduser('~/models/lfm3-vl-2b')
# r2-copy: e7/e7_inputs.py sha256 4c468728d4e494a77b1fc4e89b12f9e8cf7f7ca235a26d1cdc70a1ec3f97bf75 :: MODEL_FILES (verbatim)
MODEL_FILES = ('tokenizer.json', 'chat_template.jinja')       # read by make_example (tokens, template), md5-pinned
MODEL_MD5 = {'tokenizer.json': 'ddd43add647f637d4995924217534843',      # LFM3-VL-2B, the md5s E7 pinned
             'chat_template.jinja': 'c04953adf0eb362de060fa5a9a82316e'}
ENV_ROOT, ENV_PIN, ENV_MODE = 'R2_INPUTS', 'R2_INPUTS_PIN', 'R2_INPUTS_MODE'
MODES = ('frozen', 'test', 'dev')
# r2-copy: e7/e7_inputs.py sha256 4c468728d4e494a77b1fc4e89b12f9e8cf7f7ca235a26d1cdc70a1ec3f97bf75 :: FILES (adapted: serverlib/hdri_rule.py and the four mh_env/ files left out; r2 draws no environment yet, and the TS3 dry build reads none of them; proto/fit_reply.py added, which make_example.py imports since proto-gates G1; runner/r3a_pins.py and runner/r3a_markers.py added, the R-2 quarantine export_file loads by path from its own root)
FILES = [
    'design/primitives/api.json',
    'design/primitives/cheatsheet.txt',
    'design/primitives/cheatsheet_xml.txt',
    'design/primitives/skills.md',
    'design/primitives/make_example.py',
    'design/primitives/dsl.py',
    'design/primitives/dataengine/cell_formatter.py',
    'design/primitives/dataengine/exporter.py',
    'design/primitives/serverlib/reward_v2.py',
    'design/primitives/proto/server.py',
    'design/primitives/proto/scene_doc.py',
    'design/primitives/proto/catalogue.py',
    'design/primitives/proto/kernel.py',
    'design/primitives/proto/harness.py',
    'design/primitives/proto/sandbox.py',
    'design/primitives/proto/sandbox_child.py',
    'design/primitives/proto/lockdown.py',
    'design/primitives/proto/textguard.py',
    'design/primitives/proto/pngstrip.py',
    'design/primitives/proto/fit_reply.py',   # make_example.py imports it since proto-gates G1
    'runner/r3a_pins.py',      # R-2: dataengine/exporter.py's export_file loads it by path from its own root
    'runner/r3a_markers.py',   # R-2 (P26a part 1; P24c's r3a_pins loads it by path): LICENCE_TAG and RUN
]
# The server copies the whole chargen package into every session.
# r2-copy: e7/e7_inputs.py sha256 4c468728d4e494a77b1fc4e89b12f9e8cf7f7ca235a26d1cdc70a1ec3f97bf75 :: TREES (verbatim)
TREES = ['design/primitives/proto/chargen']
# r2-copy: e7/e7_inputs.py sha256 4c468728d4e494a77b1fc4e89b12f9e8cf7f7ca235a26d1cdc70a1ec3f97bf75 :: _DONE (verbatim)
_DONE = {}
_E7_DIRS = {}
_TREE = {}
if R2_MANIFEST_MD5 in E7_MANIFESTS:
    raise RuntimeError('R2_MANIFEST_MD5 is an E7 manifest: E7\'s inputs are never R2\'s')
if R2_API_MD5 in E7_API_MD5S:
    raise RuntimeError('R2_API_MD5 is E7\'s api.json: E7\'s inputs are never R2\'s')


# r2-copy: e7/e7_inputs.py sha256 4c468728d4e494a77b1fc4e89b12f9e8cf7f7ca235a26d1cdc70a1ec3f97bf75 :: md5 (verbatim)
def md5(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


# r2-copy: e7/e7_inputs.py sha256 4c468728d4e494a77b1fc4e89b12f9e8cf7f7ca235a26d1cdc70a1ec3f97bf75 :: _tree_files (verbatim)
def _tree_files(root):
    """Repository-relative paths of the files under root (__pycache__ left out)."""
    out = []
    for dp, dns, fns in os.walk(root):
        dns[:] = sorted(d for d in dns if d != '__pycache__')
        out += [os.path.relpath(os.path.join(dp, f), root) for f in sorted(fns)]
    return sorted(out)


# r2-copy: e7/e7_inputs.py sha256 4c468728d4e494a77b1fc4e89b12f9e8cf7f7ca235a26d1cdc70a1ec3f97bf75 :: wanted (verbatim)
def wanted(repo=LIVE_REPO):
    """The repository paths a snapshot holds: FILES plus every file of TREES."""
    out = list(FILES)
    for t in TREES:
        out += [os.path.join(t, p) for p in _tree_files(os.path.join(repo, t))]
    return sorted(out)


# r2-copy: e7/e7_inputs.py sha256 4c468728d4e494a77b1fc4e89b12f9e8cf7f7ca235a26d1cdc70a1ec3f97bf75 :: _under (verbatim)
def _under(p, root):
    p, root = os.path.realpath(p or '.'), os.path.realpath(root)
    return p == root or p.startswith(root + os.sep)


def _real(p):
    return os.path.realpath(os.fspath(p)) if p else ''


def in_e7_code(p):
    """p lies in a design/primitives/e7/ folder of any tree (a worktree, a copy, the main tree) or under /root/e7/."""
    parts = [x for x in _real(p).split(os.sep) if x]
    return any(tuple(parts[i:i + 3]) == E7_CODE for i in range(len(parts) - 2)) or _under(p, E7_BOX)


def _e7_manifest(d):
    """d holds an E7 inputs MANIFEST.json (its md5 in E7_MANIFESTS, or 'what' starting "E7 inputs"; an unreadable one
    counts as E7: fail closed). Cached per folder."""
    if d not in _E7_DIRS:
        m = os.path.join(d, 'MANIFEST.json')
        hit = False
        if os.path.isfile(m):
            try:
                hit = md5(m) in E7_MANIFESTS
                if not hit:
                    with open(m, encoding='utf-8') as f:
                        mfst = json.load(f)
                    hit = not isinstance(mfst, dict) or str(mfst.get('what', '')).startswith('E7 inputs')
            except (OSError, ValueError):
                hit = True
        _E7_DIRS[d] = hit
    return _E7_DIRS[d]


def e7_snapshot_of(p):
    """The E7 inputs snapshot folder p lies in (by its path, E7_SNAPSHOT_PATTERNS, or by its MANIFEST.json), else
    None."""
    rp = _real(p)
    if not rp:
        return None
    d = rp if os.path.isdir(rp) else os.path.dirname(rp)
    while True:
        if any(fnmatch.fnmatchcase(d, pat) for pat in E7_SNAPSHOT_PATTERNS) or _e7_manifest(d):
            return d
        up = os.path.dirname(d)
        if up == d:
            return None
        d = up


def tree_of(p):
    """The chargen tree p lies in (the nearest folder above it with design/primitives/api.json), else None. Cached per
    folder."""
    d = os.path.dirname(_real(p))
    seen = []
    while d not in _TREE:
        seen.append(d)
        if os.path.isfile(os.path.join(d, 'design', 'primitives', 'api.json')):
            _TREE[d] = d
            break
        up = os.path.dirname(d)
        if up == d:
            _TREE[d] = None
            break
        d = up
    for s in seen:
        _TREE[s] = _TREE[d]
    return _TREE[d]


def e7_reason(p):
    """Why path p is E7's (code folder or inputs snapshot), else None. The equivalence test's active root is exempt."""
    if in_e7_code(p):
        return 'E7 code folder'
    snap = e7_snapshot_of(p)
    st = _DONE.get('state')
    if snap and not (st and st['e7_equivalence'] and _real(snap) == _real(st['root'])):
        return f'E7 inputs snapshot {snap}'
    return None


def _e7_source(p):
    """Why p is E7's as a snapshot source (e7_reason() or e7_snapshot_of(), with no exemption: make() never copies
    E7's inputs, not even the equivalence test's temp copy), else None."""
    snap = e7_snapshot_of(p)
    return e7_reason(p) or (f'E7 inputs snapshot {snap}' if snap else None)


def _module_paths(m):
    out = []
    f = getattr(m, '__file__', None)
    if isinstance(f, str):
        out.append(f)
    origin = getattr(getattr(m, '__spec__', None), 'origin', None)
    if isinstance(origin, str) and os.sep in origin:
        out.append(origin)
    try:
        out += [p for p in (getattr(m, '__path__', None) or []) if isinstance(p, str)]
    except Exception:
        pass
    return out


def e7_problems():
    """Loaded modules and sys.path entries that are E7's, and E7 module names: [] when there is none."""
    out = []
    for name, m in list(sys.modules.items()):
        if name == 'e7' or name.startswith(('e7_', 'e7.')):
            out.append(f'module {name} is loaded')
        for p in _module_paths(m):
            why = e7_reason(p)
            if why:
                out.append(f'module {name}: {p} ({why})')
    for p in list(sys.path):
        if isinstance(p, str):
            q = p or os.getcwd()
            why = e7_reason(q)
            if why:
                out.append(f'sys.path entry {p!r} ({why})')
    return sorted(set(out))


# r2-copy: e7/e7_inputs.py sha256 4c468728d4e494a77b1fc4e89b12f9e8cf7f7ca235a26d1cdc70a1ec3f97bf75 :: live_modules (adapted: a module from any chargen tree other than the active inputs' tree counts, found by tree_of; r2/'s own files are set aside where E7 set aside e7/'s)
def live_modules():
    """Loaded modules whose file lies in a chargen tree other than the active inputs' tree (r2/'s own files aside):
    must be empty. Before activate() the active tree is the one r2/ sits in."""
    st = _DONE.get('state')
    repo = _real(st['repo'] if st else LIVE_REPO)
    out = []
    for name, m in list(sys.modules.items()):
        f = getattr(m, '__file__', None)
        if isinstance(f, str) and not _under(f, HERE):
            t = tree_of(f)
            if t is not None and t != repo:
                out.append(f'{name}: {f}')
    return sorted(out)


def problems():
    """Every way this process breaks the r2 rules: e7_problems(), then live_modules()."""
    return e7_problems() + [f'module from another chargen tree: {x}' for x in live_modules()]


def e7_guard(where=''):
    """Raise RuntimeError listing problems(); else return summary(). Each r2 entry module calls it after its imports
    and the dry build calls it again at its end."""
    probs = problems()
    if probs:
        raise RuntimeError(f'r2 e7_guard{" (" + where + ")" if where else ""}: ' + '; '.join(probs[:20]) +
                           (f'; ... {len(probs)} problems' if len(probs) > 20 else ''))
    return summary()


def chosen_mode(env=None):
    """(mode, root, pin) from the environment: $R2_INPUTS_MODE (frozen | test | dev) if set, else test when both
    $R2_INPUTS and $R2_INPUTS_PIN are set, frozen when only $R2_INPUTS is, dev when neither is."""
    env = os.environ if env is None else env
    root, pin, mode = env.get(ENV_ROOT) or None, env.get(ENV_PIN) or None, env.get(ENV_MODE) or None
    if mode is None:
        mode = 'dev' if root is None and pin is None else ('test' if pin else 'frozen')
    if mode not in MODES:
        raise RuntimeError(f'${ENV_MODE}={mode!r}: not one of {MODES}')
    if mode == 'dev' and (root or pin):
        raise RuntimeError(f'dev mode reads the tree r2/ sits in: unset ${ENV_ROOT} and ${ENV_PIN}')
    if mode == 'test' and not (root and pin):
        raise RuntimeError(f'test mode needs ${ENV_ROOT} (a snapshot) and ${ENV_PIN} (its MANIFEST.json md5)')
    if mode == 'test' and pin in E7_MANIFESTS and pin != TEST_PIN_E7_V331:
        raise RuntimeError(f'{pin} is E7\'s {E7_MANIFESTS[pin]} manifest: only TEST_PIN_E7_V331 (a temp copy) is a test pin')
    if mode == 'frozen':
        if R2_MANIFEST_MD5 is None:
            raise RuntimeError('the R2 inputs are not frozen yet (ruling C18: the coordinator pins R2_MANIFEST_MD5 '
                               'before PREREG_R1); use dev mode, or test mode with a pin')
        if not root:
            raise RuntimeError(f'frozen mode needs ${ENV_ROOT}')
        if pin and pin != R2_MANIFEST_MD5:
            raise RuntimeError(f'${ENV_PIN}={pin} is not R2_MANIFEST_MD5 {R2_MANIFEST_MD5}')
        pin = R2_MANIFEST_MD5
    return mode, (os.path.abspath(root) if root else None), pin


# r2-copy: e7/e7_inputs.py sha256 4c468728d4e494a77b1fc4e89b12f9e8cf7f7ca235a26d1cdc70a1ec3f97bf75 :: model_dir (verbatim)
def model_dir():
    """The LFM3 folder make_example reads (its MODEL): $CHARGEN_LFM3_MODEL, else the laptop's probe model."""
    return os.path.abspath(os.path.expanduser(os.environ.get('CHARGEN_LFM3_MODEL') or LAPTOP_MODEL))


# r2-copy: e7/e7_inputs.py sha256 4c468728d4e494a77b1fc4e89b12f9e8cf7f7ca235a26d1cdc70a1ec3f97bf75 :: check_model_dir (adapted: checks r2's MODEL_MD5, the md5s E7 pinned, and refuses a manifest whose own model md5s differ; E7 read the md5s from its manifest)
def check_model_dir(d, mfst=None):
    """[(path, state)] for each of MODEL_FILES in folder d whose md5 is not MODEL_MD5's (and not the manifest's
    external md5 of that file, when the manifest records one); [] when all match."""
    ext = {os.path.basename(p): v for p, v in ((mfst or {}).get('external') or {}).items()}
    out = []
    for name in MODEL_FILES:
        p = os.path.join(d, name)
        if not os.path.isfile(p):
            out.append((p, 'missing'))
        elif md5(p) != MODEL_MD5[name]:
            out.append((p, f'CHANGED {md5(p)} (pinned {MODEL_MD5[name]})'))
        elif name in ext and ext[name] != MODEL_MD5[name]:
            out.append((p, f'the manifest pins {ext[name]}, r2 pins {MODEL_MD5[name]}'))
    return out


# r2-copy: e7/e7_inputs.py sha256 4c468728d4e494a77b1fc4e89b12f9e8cf7f7ca235a26d1cdc70a1ec3f97bf75 :: verify (adapted: root and pin are required and there is no spec argument; api_json_md5 must equal the manifest's own api.json md5, not a fixed API_MD5; no v3.3.1 patch checks; the manifest's model md5s must be MODEL_MD5)
def verify(root, pin):
    """The snapshot at root against its manifest: MANIFEST.json's md5 = pin, api_json_md5 = the manifest's api.json
    md5, every listed file present with its md5, no other file under chargen/ (__pycache__ aside), the manifest's
    model md5s (if any) = MODEL_MD5. Returns the manifest; raises RuntimeError with every problem otherwise."""
    root = os.path.abspath(root)
    mpath = os.path.join(root, 'MANIFEST.json')
    if not os.path.isfile(mpath):
        raise RuntimeError(f'no inputs snapshot at {root} (no MANIFEST.json)')
    got = md5(mpath)
    if got != pin:
        raise RuntimeError(f'{mpath} md5 {got} is not the pinned {pin}')
    with open(mpath, encoding='utf-8') as f:
        mfst = json.load(f)
    bad = []
    api = mfst['files'].get('design/primitives/api.json')
    if api is None or mfst.get('api_json_md5') != api:
        bad.append('api_json_md5 is not the manifest\'s api.json md5')
    for rel, want in sorted(mfst['files'].items()):
        p = os.path.join(root, 'chargen', rel)
        if not os.path.isfile(p):
            bad.append(f'missing {rel}')
        elif md5(p) != want:
            bad.append(f'{rel}: md5 {md5(p)} != {want}')
    extra = sorted(set(_tree_files(os.path.join(root, 'chargen'))) - set(mfst['files']))
    bad += [f'not in the manifest: {rel}' for rel in extra]
    ext = {os.path.basename(p): v for p, v in (mfst.get('external') or {}).items()}
    bad += [f'the manifest pins {n} {ext[n]}, not {MODEL_MD5[n]}' for n in MODEL_FILES if n in ext and
            ext[n] != MODEL_MD5[n]]
    if bad:
        raise RuntimeError(f'inputs snapshot {root} fails: ' + '; '.join(bad[:20]))
    return mfst


def in_place_problems(mfst, repo=None):
    """Why the tree at repo (default: the tree r2/ sits in) is not the snapshot byte for byte; [] when it is: every
    manifest file is there with the manifest's md5, and wanted(repo) lists no file the manifest lacks. 21 Nov 2026
    (the R3a freeze): the runner, r1_codeact/ and r2/ sit in one tree (runner/episode.load_r2), so a frozen run cannot
    read its inputs from a second tree. When this returns [], frozen mode reads the pinned bytes in place."""
    repo = LIVE_REPO if repo is None else repo
    out = []
    for rel, want in sorted(mfst['files'].items()):
        p = os.path.join(repo, rel)
        if not os.path.isfile(p):
            out.append(f'missing {rel}')
        elif md5(p) != want:
            out.append(f'{rel}: md5 {md5(p)} != {want}')
    out += [f'not in the manifest: {rel}' for rel in sorted(set(wanted(repo)) - set(mfst['files']))]
    return out


def _spec_of(version):
    """'v3.4' from api.json's version text (its last vN.N or vN.N.N)."""
    found = re.findall(r'\bv\d+\.\d+(?:\.\d+)?\b', version or '')
    return found[-1] if found else None


# r2-copy: e7/e7_inputs.py sha256 4c468728d4e494a77b1fc4e89b12f9e8cf7f7ca235a26d1cdc70a1ec3f97bf75 :: make (adapted: copies from repo, default the tree r2/ sits in, with no API_MD5 pin (it refuses E7's api.json instead); refuses an existing .partial instead of removing it, a dest inside a chargen tree or an E7 folder, a source that is E7's and model files that are not MODEL_MD5; the manifest adds api_version and records only the model files as external)
def make(dest, repo=None):
    """Copy wanted(repo) (default: the tree r2/ sits in) into a NEW folder dest/chargen and write dest/MANIFEST.json
    {'what', 'spec', 'api_version', 'api_json_md5', 'made', 'source', 'files': {repo path: md5}, 'external': {model
    file: md5}}. Refuses an existing dest (or dest.partial), a dest inside a chargen tree or an E7 folder, a source
    that is E7's (repo or a wanted file in an E7 code folder, E7's record or any copy that keeps E7's MANIFEST.json, or
    an api.json whose md5 is E7's, E7_API_MD5S), and model files that are not MODEL_MD5's. Every refusal comes before
    anything is copied. Returns the manifest md5 (the pin of a test, or of the freeze)."""
    repo = os.path.abspath(repo or LIVE_REPO)
    dest = os.path.abspath(dest)
    tmp = dest + '.partial'
    if os.path.exists(dest) or os.path.exists(tmp):
        raise FileExistsError(f'{dest} (or {tmp}) exists: a snapshot is never overwritten')
    if tree_of(os.path.join(dest, 'x')) is not None or e7_reason(dest):
        raise RuntimeError(f'{dest}: a snapshot never goes inside a chargen tree or an E7 folder')
    why = _e7_source(repo)
    if why:
        raise RuntimeError(f'{repo} is E7\'s ({why}): E7\'s inputs are never a snapshot source')
    rels = wanted(repo)
    bad = [f'{rel} ({w})' for rel in rels for w in [_e7_source(os.path.join(repo, rel))] if w]
    if bad:
        raise RuntimeError(f'{repo}: wanted files lie in E7 folders: ' + '; '.join(bad[:5]))
    api = md5(os.path.join(repo, 'design', 'primitives', 'api.json'))
    if api in E7_API_MD5S:
        raise RuntimeError(f'{repo}: its api.json (md5 {api}) is E7\'s {E7_API_MD5S[api]}: E7\'s inputs are never a '
                           'snapshot source')
    probs = check_model_dir(model_dir())
    if probs:
        raise RuntimeError('the LFM3 tokenizer / chat template are not the pinned ones: ' +
                           '; '.join(f'{p}: {s}' for p, s in probs))
    files = {}
    for rel in rels:
        src, dst = os.path.join(repo, rel), os.path.join(tmp, 'chargen', rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copyfile(src, dst)
        files[rel] = md5(dst)
        if files[rel] != md5(src):
            raise RuntimeError(f'{rel} changed while it was copied')
    with open(os.path.join(tmp, 'chargen', 'design', 'primitives', 'api.json'), encoding='utf-8') as f:
        version = json.load(f).get('version')
    mfst = {'what': 'R2 inputs (TS3 mechanism): the repository files the r2/ entry points read; see '
                   'design/primitives/r2/r2_inputs.py',
           'spec': _spec_of(version), 'api_version': version, 'api_json_md5': files['design/primitives/api.json'],
           'made': time.strftime('%Y-%m-%d %H:%M:%S %Z'), 'source': repo, 'files': files,
           'external': {os.path.join(model_dir(), n): md5(os.path.join(model_dir(), n)) for n in MODEL_FILES}}
    with open(os.path.join(tmp, 'MANIFEST.json'), 'w') as f:
        json.dump(mfst, f, indent=1, sort_keys=True)
        f.write('\n')
    os.rename(tmp, dest)
    return md5(os.path.join(dest, 'MANIFEST.json'))


# r2-copy: e7/e7_inputs.py sha256 4c468728d4e494a77b1fc4e89b12f9e8cf7f7ca235a26d1cdc70a1ec3f97bf75 :: activate (adapted: chooses the mode and root with chosen_mode and verifies a snapshot root; refuses E7's own folders, a root inside a chargen tree, E7's api.json outside the equivalence test and a sys.path that already holds an E7 folder; drops paths into every other chargen tree; returns a state dict, not the manifest)
def activate():
    """Choose and verify the inputs once per process (chosen_mode(), verify(), check_model_dir()), refuse inputs whose
    api.json md5 is E7's (E7_API_MD5S) in every mode except a temp copy of E7's v3.3.1 inputs under TEST_PIN_E7_V331
    (the equivalence test), then: refuse a sys.path that holds an E7 folder; put the inputs' proto/ and
    design/primitives/ first on sys.path; drop every path into another chargen tree. Sets the module globals MODE,
    ROOT, REPO, PRIM, PROTO. Returns the state dict."""
    global MODE, ROOT, REPO, PRIM, PROTO
    if 'state' not in _DONE:
        mode, root, pin = chosen_mode()
        mfst = None
        if mode == 'dev':
            repo = LIVE_REPO
        else:
            if any(fnmatch.fnmatchcase(_real(root), pat) for pat in E7_SNAPSHOT_PATTERNS) or in_e7_code(root):
                raise RuntimeError(f'{root} is one of E7\'s own folders: never r2 inputs (copy it to a temp folder '
                                   'for the equivalence test)')
            if tree_of(os.path.join(root, 'x')) is not None:
                raise RuntimeError(f'{root} lies inside a chargen tree: a snapshot lives outside the repository')
            mfst = verify(root, pin)
            repo = os.path.join(root, 'chargen')
            if mode == 'frozen' and not in_place_problems(mfst):
                repo = LIVE_REPO       # frozen in place: this tree's inputs are the verified snapshot's bytes
        prim = os.path.join(repo, 'design', 'primitives')
        probs = check_model_dir(model_dir(), mfst)
        if probs:
            raise RuntimeError('r2: the LFM3 tokenizer / chat template are not the pinned ones: ' +
                               '; '.join(f'{p}: {s}' for p, s in probs))
        api_md5 = md5(os.path.join(prim, 'api.json'))
        if api_md5 in E7_API_MD5S and not (mode == 'test' and pin == TEST_PIN_E7_V331):
            raise RuntimeError(f'r2: the inputs\' api.json (md5 {api_md5}) is E7\'s {E7_API_MD5S[api_md5]}: E7\'s '
                               'inputs are never r2\'s (only a temp copy under TEST_PIN_E7_V331, for the equivalence '
                               'test)')
        if mode == 'frozen' and R2_API_MD5 is not None and api_md5 != R2_API_MD5:
            raise RuntimeError(f'the frozen inputs\' api.json is {api_md5}, not R2_API_MD5 {R2_API_MD5}')
        with open(os.path.join(prim, 'api.json'), encoding='utf-8') as f:
            version = json.load(f).get('version')
        _DONE['state'] = {
            'mode': mode, 'root': root, 'repo': repo, 'prim': prim, 'proto': os.path.join(prim, 'proto'),
            'pin': pin, 'manifest_md5': pin, 'spec': (mfst or {}).get('spec') or _spec_of(version),
            'api_json_md5': api_md5, 'files': len(mfst['files']) if mfst else None,
            'e7_equivalence': mode == 'test' and pin == TEST_PIN_E7_V331,
            'in_place': mode == 'frozen' and _real(repo) == _real(LIVE_REPO)}
    st = _DONE['state']
    MODE, ROOT, REPO, PRIM, PROTO = st['mode'], st['root'], st['repo'], st['prim'], st['proto']
    e7_paths = [p for p in sys.path if isinstance(p, str) and e7_reason(p or os.getcwd())]
    if e7_paths:
        raise RuntimeError(f'r2: sys.path holds E7 folders: {e7_paths[:5]}')
    keep = [p for p in sys.path if p not in (st['proto'], st['prim']) and not (
        isinstance(p, str) and p and tree_of(os.path.join(p, 'x')) not in (None, _real(st['repo'])))]
    sys.path[:] = [st['proto'], st['prim']] + keep
    return st


def load(name, rel):
    """The inputs' design/primitives/<rel>, loaded by path once per process and registered as sys.modules[name] (an
    r2_* name, so e7_guard sees its file)."""
    if not name.startswith('r2_'):
        raise ValueError(f'{name}: inputs modules r2 loads by path get r2_* names')
    path = os.path.join(activate()['prim'], rel)
    m = sys.modules.get(name)
    if m is not None:
        if _real(getattr(m, '__file__', '')) != _real(path):
            raise RuntimeError(f'{name} is loaded from {getattr(m, "__file__", None)}, not {path}')
        return m
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    try:
        spec.loader.exec_module(m)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return m


# r2-copy: e7/e7_inputs.py sha256 4c468728d4e494a77b1fc4e89b12f9e8cf7f7ca235a26d1cdc70a1ec3f97bf75 :: summary (adapted: no argument, it reads activate()'s state; adds mode, trainable and e7_equivalence)
def summary():
    """One dict for logs and records: the mode, the inputs, their md5s, and whether records may ever be trained on
    ('trainable': frozen mode only). A plain field: never the exporter's stamp key not_for_training, which counts as a
    stamp at any depth whatever its value."""
    st = activate()
    return {'mode': st['mode'], 'inputs': st['root'] or st['repo'], 'manifest_md5': st['manifest_md5'],
            'spec': st['spec'], 'api_json_md5': st['api_json_md5'], 'files': st['files'], 'model_dir': model_dir(),
            'trainable': st['mode'] == 'frozen', 'e7_equivalence': st['e7_equivalence']}


# r2-copy: e7/e7_inputs.py sha256 4c468728d4e494a77b1fc4e89b12f9e8cf7f7ca235a26d1cdc70a1ec3f97bf75 :: main (adapted: --summary runs e7_guard; --make snapshots the tree r2/ sits in; --verify takes a DIR and --pin; no --make-patched, --box or --model-dir)
def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--summary', action='store_true', help='activate the inputs, run e7_guard and print summary()')
    ap.add_argument('--make', metavar='DIR', help='snapshot wanted() of the tree r2/ sits in into a new DIR')
    ap.add_argument('--verify', metavar='DIR', help='verify the snapshot DIR against --pin')
    ap.add_argument('--pin', help='the MANIFEST.json md5 --verify checks')
    args = ap.parse_args(argv)
    if args.make:
        print('made', args.make, 'MANIFEST.json md5', make(args.make))
        return 0
    if args.verify:
        try:
            mfst = verify(args.verify, args.pin)
        except RuntimeError as e:
            print('SNAPSHOT FAILS:', e)
            return 1
        print('VERIFY PASS', args.verify, mfst.get('spec'), len(mfst['files']), 'files')
        return 0
    print(json.dumps(e7_guard('--summary'), indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
