"""Box side of the M1 box script v2 (chargen P8): the check that runs before every box step. It runs on the
box with the box's python3, standard library only, from <W>/code/scene_server/tests/. Claude-written tooling code.

    python3 -I -B <W>/code/scene_server/tests/m1_box_v2_side.py check <W> <sha256 of W/SHA256SUMS>

It passes (prints @@BOX_CHECK_OK@@, exit 0) only when all of these hold:
  1. W/SHA256SUMS hashes as the laptop staged it (the sha256 given);
  2. the regular files under W's bundle folders (TOPS) are exactly the files of SHA256SUMS, with the same sha256s
     (bundle_guard.check_tree): no extra, missing, changed, linked or special file;
  3. W/code/design/primitives/serverlib/data/ holds exactly SERVERLIB_DATA, each listed in SHA256SUMS (P2 Q32: the box
     checks serverlib/data/'s shas; P2 review 9(a): no list file and no h3_shadow_assignments.json);
  4. TS14's licence guard of the shipped code, with the shipped list and pin, says CLEAN over the whole work folder W.
     That also catches a file fetched on the box (BUILD_PLAN M1 exit 11).
Anything else exits 1 and no box step runs. Paths under mh/ are printed as hashes only (bundle_guard.label).

Patch 5 (L1a, an amendment to P8's PREREG, ruled by the coordinator): the converter and template step.

    python3 -I -B <W>/code/scene_server/tests/m1_box_v2_side.py converter <W> <Blender binary>
    box_job entry: code/scene_server/tests/m1_box_v2_side.py:converter_job  ARGS: <W> <Blender binary>
        (runner/box_round.py install_converter runs it on server and eval boxes, under the network lock, before any
         other job; a refusal raises ConverterRefused, phase 'check': box_job exit 11)

It passes (@@CONVERTER_OK@@) only when, in this order:
  1. the converter zip and its manifest (vendor/, the pinned 2-file part) are regular files whose sha256s are their
     W/SHA256SUMS rows, and the zip's sha256 is the manifest's character_dna_pro sha256 (the zip is local and
     pinned: nothing is fetched, no Poly Hammer token is read or passed);
  2. W/profile is new (made here, mode 0700), or holds this step's own install of this zip (W/converter.json names
     its sha256; the install is then not repeated, only checked again);
  3. Blender installs the zip offline into W/profile:
       BLENDER_USER_RESOURCES=W/profile BL -t N --offline-mode --command extension install-file -r user_default ZIP
     (mh_character/vast/vast_setup.sh's box-proven form), then the extension's blender_manifest.toml and its py313
     RigLogic/DNA bindings must be there;
  4. headless Blender (-b --factory-startup --offline-mode) enables it: mh_trial/blender/ph_addon.enable() (which
     itself refuses a Blender that may go online) prints @@CONVERTER_ENABLED@@;
  5. headless Blender loads the template as the scene worker does (worker.module_paths(); import mh_run;
     mh_run.load_head on W/mh/template/mh01) and finds worker.MESH_NAMES with worker.MESH_COUNTS vertices:
     @@TEMPLATE_OK@@. This is the final proof that both the converter and the template are on the box; there is no
     fallback.
Every Blender call gets an allowlisted environment (BLENDER_ENV, a subset of scene_server/backend.WORKER_ENV; no
token, key or secret variable reaches it), HOME=W/home (0700), BLENDER_USER_RESOURCES=W/profile, -t $BLENDER_THREADS (6).
"""
import datetime
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SS = os.path.dirname(HERE)
if SS not in sys.path:
    sys.path.insert(0, SS)
import bundle_guard as BG  # noqa: E402

TOPS = ('code', 'mh', 'data', 'vendor')
SERVERLIB_DATA = ('h3_reserve_registration.json', 'hdri_location_groups.json', 'hdri_location_groups_links.json',
                  'hdri_location_groups_report.json')
DATA_REL = 'code/design/primitives/serverlib/data'
GUARD_REL = 'code/design/primitives/serverlib/licence_guard.py'
CLEAN = 'licence guard: CLEAN, '
GUARD_TIMEOUT_S = 3600


def check(w, sums_sha, python=None):
    """0 when the work folder w passes items 1-4 of the module text; 1 otherwise (every problem is printed)."""
    probs = []
    sp = os.path.join(w, 'SHA256SUMS')
    if not BG.HEX64.fullmatch(str(sums_sha)):
        probs.append('the expected sha256 of SHA256SUMS is not 64 hex')
    elif not os.path.isfile(sp) or os.path.islink(sp) or BG.sha_file(sp) != sums_sha:
        probs.append('SHA256SUMS is missing or is not the staged one')
    if probs:
        return _fail(probs)
    try:
        with open(sp, encoding='utf-8') as f:
            sums = BG.read_sums(f.read())
    except (OSError, ValueError, BG.GuardError) as e:
        return _fail([f'SHA256SUMS cannot be read ({type(e).__name__}: {str(e)[:200]})'])
    probs += BG.check_tree(w, sums, TOPS)
    d = os.path.join(w, DATA_REL)
    try:
        names = sorted(os.listdir(d)) if os.path.isdir(d) and not os.path.islink(d) else None
    except OSError:
        names = None
    if names != sorted(SERVERLIB_DATA):
        probs.append('serverlib/data/ does not hold exactly the allowlisted files')
    for n in SERVERLIB_DATA:
        if f'{DATA_REL}/{n}' not in sums:
            probs.append(f'serverlib/data/{n} is not listed in SHA256SUMS')
    if probs:
        return _fail(probs)
    g = os.path.join(w, GUARD_REL)
    try:
        r = subprocess.run([python or sys.executable, '-I', '-B', g, 'check', '--path', w], capture_output=True,
                           text=True, errors='replace', timeout=GUARD_TIMEOUT_S, stdin=subprocess.DEVNULL)
    except (OSError, ValueError, subprocess.SubprocessError) as e:
        return _fail([f'the licence guard could not run ({type(e).__name__})'])
    clean = [x for x in r.stdout.splitlines() if x.startswith(CLEAN)]
    if r.returncode != 0 or not clean:
        print((r.stdout + r.stderr)[-4000:])
        return _fail([f'the licence guard did not say CLEAN (exit {r.returncode})'])
    print(clean[-1])
    print('@@BOX_CHECK_OK@@', len(sums), 'files')
    return 0


def _fail(probs):
    for p in probs[:60]:
        print('BOX_CHECK_REFUSED', p)
    if len(probs) > 60:
        print('BOX_CHECK_REFUSED ... and', len(probs) - 60, 'more')
    return 1


# ------------------------------------------------------------------------------------- patch 5: converter, template
CONVERTER_ZIP = 'vendor/character_dna_pro-0.14.5-linux-x64.zip'
CONVERTER_MANIFEST = 'vendor/polyhammer_manifest.json'
PROFILE_REL = 'profile'                         # BLENDER_USER_RESOURCES of every Blender job on the box
HOME_REL = 'home'
RECORD_REL = 'converter.json'                   # this step's install record (outside the bundle folders)
EXT_REL = 'extensions/user_default/character_dna_pro'
BIND_REL = f'{EXT_REL}/bindings/linux/x64/py313'
TEMPLATE_REL = 'mh/template/mh01'               # m1_box_v2.TEMPLATE
# a subset of scene_server/backend.WORKER_ENV (the scene worker's allowlist): no HOME and no BLENDER_USER_RESOURCES
# (both set here, under W), no XDG_* and no MH_ENV_* (the converter step needs neither)
BLENDER_ENV = ('PATH', 'USER', 'LOGNAME', 'LANG', 'LANGUAGE', 'LC_ALL', 'LC_CTYPE', 'LC_NUMERIC', 'TZ', 'TMPDIR',
               'XDG_RUNTIME_DIR', 'LD_LIBRARY_PATH', 'CUDA_VISIBLE_DEVICES', 'CUDA_DEVICE_ORDER', 'CUDA_CACHE_PATH',
               'CUDA_CACHE_MAXSIZE', 'NVIDIA_VISIBLE_DEVICES', 'NVIDIA_DRIVER_CAPABILITIES', 'NUMPY_MADVISE_HUGEPAGE',
               'OPENCV_FOR_THREADS_NUM', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'PYTHONHASHSEED')
INSTALL_TIMEOUT_S, ENABLE_TIMEOUT_S, TEMPLATE_TIMEOUT_S = 900, 900, 2400
ENABLE_EXPR = ('import sys\nsys.dont_write_bytecode = True\nsys.path.insert(0, {blender!r})\nimport ph_addon\n'
               'ph_addon.enable()\nprint("@@CONVERTER_ENABLED@@", ph_addon.version(), flush=True)\n')
TEMPLATE_EXPR = ('import sys, types\nsys.dont_write_bytecode = True\nsys.path.insert(0, {ss!r})\nimport worker\n'
                 'worker.module_paths()\nimport mh_run\n'
                 'mfst, head, ctx, t = mh_run.load_head(types.SimpleNamespace(char={char!r}), None)\n'
                 'got = [len(head.meshes[n].data.vertices) if n in head.meshes else None for n in worker.MESH_NAMES]\n'
                 'if got != list(worker.MESH_COUNTS):\n'
                 '    raise RuntimeError(f"not the LOD0 template: {{got}}")\n'
                 'print("@@TEMPLATE_OK@@", len(got), "meshes", flush=True)\n')


class ConverterRefused(RuntimeError):
    """The converter or template step refused: box_job records it as a crash at phase 'check' (exit 11)."""
    phase = 'check'


def blender_env(w, base=None):
    """Blender's environment: the BLENDER_ENV names of base (default os.environ) only, then HOME and
    BLENDER_USER_RESOURCES under w. A token, key or secret variable never reaches Blender."""
    base = os.environ if base is None else base
    env = {k: base[k] for k in BLENDER_ENV if k in base}
    env.update(HOME=os.path.join(w, HOME_REL), BLENDER_USER_RESOURCES=os.path.join(w, PROFILE_REL))
    return env


def _threads():
    t = os.environ.get('BLENDER_THREADS', '6')
    return t if t.isdigit() and 0 < int(t) <= 64 else '6'


def _blender(bl, args, w, timeout):
    """(rc, output) of one Blender call (no shell, stdin closed, the allowlisted environment)."""
    try:
        r = subprocess.run([bl] + list(args), env=blender_env(w), capture_output=True, text=True, errors='replace',
                           timeout=timeout, stdin=subprocess.DEVNULL, cwd=os.path.join(w, HOME_REL))
    except subprocess.TimeoutExpired:
        return None, f'timed out after {timeout} s'
    except OSError as e:
        return None, f'{type(e).__name__}'
    return r.returncode, (r.stdout or '') + (r.stderr or '')


def _regular(p):
    return os.path.isfile(p) and not os.path.islink(p)


def converter(w, bl):
    """Items 1-5 of the converter step (module text). Returns the install record; raises ConverterRefused."""
    w = os.path.abspath(w)
    zp, mp = os.path.join(w, CONVERTER_ZIP), os.path.join(w, CONVERTER_MANIFEST)
    sp = os.path.join(w, 'SHA256SUMS')
    if not (_regular(zp) and _regular(mp) and _regular(sp)):
        raise ConverterRefused('the converter zip, its manifest or SHA256SUMS is missing or not a regular file')
    try:
        with open(sp, encoding='utf-8') as f:
            sums = BG.read_sums(f.read())
        with open(mp, encoding='utf-8') as f:
            mfst = json.load(f)
        want = mfst['character_dna_pro']['sha256']
    except (OSError, ValueError, KeyError, TypeError, BG.GuardError) as e:
        raise ConverterRefused(f'SHA256SUMS or the converter manifest cannot be read ({type(e).__name__})') from None
    zsha, msha = BG.sha_file(zp), BG.sha_file(mp)
    if sums.get(CONVERTER_ZIP) != zsha or sums.get(CONVERTER_MANIFEST) != msha:
        raise ConverterRefused('the converter zip or manifest is not its SHA256SUMS row (the pinned vendor part)')
    if zsha != want:
        raise ConverterRefused(f'the converter zip sha256 {zsha[:16]} is not the manifest\'s {str(want)[:16]}')
    if not (os.path.isabs(bl) and _regular(bl) and os.access(bl, os.X_OK)):
        raise ConverterRefused('no Blender binary at the given absolute path')
    prof, home, rec_p = os.path.join(w, PROFILE_REL), os.path.join(w, HOME_REL), os.path.join(w, RECORD_REL)
    toml, bind = os.path.join(prof, EXT_REL, 'blender_manifest.toml'), os.path.join(prof, BIND_REL)
    for d in (prof, home):
        if os.path.islink(d) or (os.path.lexists(d) and not os.path.isdir(d)):
            raise ConverterRefused(f'{os.path.basename(d)} is a link or not a folder')
    rec = None
    if os.path.lexists(prof):
        try:
            with open(rec_p, encoding='utf-8') as f:
                rec = json.load(f)
        except (OSError, ValueError):
            rec = None
        if not isinstance(rec, dict) or rec.get('zip_sha256') != zsha or not _regular(toml):
            raise ConverterRefused('W/profile exists but is not this step\'s install of the pinned zip')
    else:
        os.mkdir(prof, 0o700)
    os.makedirs(home, mode=0o700, exist_ok=True)
    t = _threads()
    if rec is None:
        rc, out = _blender(bl, ['-t', t, '--offline-mode', '--command', 'extension', 'install-file', '-r',
                                'user_default', zp], w, INSTALL_TIMEOUT_S)
        print(out[-1500:], flush=True)
        if rc != 0:
            raise ConverterRefused(f'the converter install failed (rc {rc})')
        if not _regular(toml):
            raise ConverterRefused('the install left no blender_manifest.toml in W/profile')
    try:
        binds = [n for n in os.listdir(bind) if _regular(os.path.join(bind, n))]
    except OSError:
        binds = []
    if not binds:
        raise ConverterRefused('the converter\'s py313 RigLogic/DNA bindings are missing from W/profile')
    if not os.path.exists(rec_p):                   # the install is this step's only once it is complete
        rec = {'zip_sha256': zsha, 'manifest_sha256': msha, 'blender': bl,
               'installed_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')}
        with open(rec_p + '.tmp', 'w', encoding='utf-8') as f:
            json.dump(rec, f, indent=1)
        os.replace(rec_p + '.tmp', rec_p)
    base = ['-b', '--factory-startup', '--offline-mode', '-t', t, '--python-exit-code', '1', '--python-expr']
    rc, out = _blender(bl, base + [ENABLE_EXPR.format(blender=os.path.join(w, 'code', 'mh_trial', 'blender'))], w,
                       ENABLE_TIMEOUT_S)
    if rc != 0 or '@@CONVERTER_ENABLED@@' not in out:
        print(out[-3000:], flush=True)
        raise ConverterRefused(f'ph_addon.enable() failed in headless Blender (rc {rc})')
    char = os.path.join(w, TEMPLATE_REL)
    if not _regular(os.path.join(char, 'manifest.json')):
        raise ConverterRefused('no template at W/mh/template/mh01 (its manifest.json)')
    rc, out = _blender(bl, base + [TEMPLATE_EXPR.format(ss=os.path.join(w, 'code', 'scene_server'), char=char)], w,
                       TEMPLATE_TIMEOUT_S)
    if rc != 0 or '@@TEMPLATE_OK@@' not in out:
        print(out[-3000:], flush=True)
        raise ConverterRefused(f'the template load (mh_run.load_head on mh01) failed in headless Blender (rc {rc})')
    print('@@CONVERTER_OK@@', zsha[:16], flush=True)
    return rec


def converter_job(args):
    """box_job entry: ARGS = [W, Blender binary]."""
    if len(args) != 2:
        raise ConverterRefused('converter_job takes W and the Blender binary')
    return converter(args[0], args[1])


def main(argv):
    if len(argv) == 4 and argv[1] == 'check':
        return check(argv[2], argv[3])
    if len(argv) == 4 and argv[1] == 'converter':
        try:
            converter(argv[2], argv[3])
        except ConverterRefused as e:
            print('CONVERTER_REFUSED', e, flush=True)
            return 1
        return 0
    print(__doc__)
    return 2


if __name__ == '__main__':
    sys.exit(main(sys.argv))
