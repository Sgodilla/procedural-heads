"""Box side of WP1's M1 entry-gate session (one Vast RTX 4090 container, /root/mhc only). WP1, 12 Nov 2026. Standard
library. Rules and numbers: scene_server/tests/PREREG_m1_entry.md.

  python3 -I /root/mhc/code/scene_server/tests/m1_box_side.py STEP [args]
  STEP: pins | prep | wdump | rest | rig | asm | entry | status | start STEP | stop | clean YES

  pins     sha256 of every pinned code file (m1/gate_in/PINS.sha256, cut from the committed PREREG) -> m1/pins_check.txt
  prep     Blender, converter, bindings, code; a Python with numpy + Pillow (assembly, the comparison); a Python 3.12
           that loads the shipped pinned numpy (pyauth); cgroup CPU / memory / pids; GPU; disk
  wdump    gate (b): m1_wcross.py dump of the fixed states with the pinned numpy at one BLAS thread -> m1/wcross/w_box.npz
  rest     face_model.py rest of the 6 faces (Blender's numpy) -> lib/identities/rest_model/<L2>.f32; compared with the
           laptop authority's rests (report only, as M0) -> m1/rest_check.json
  rig      run_identity_rigs.sh (anchor set pr, 4 jobs) -> lib/identities/dna/<L2>__recipe_n029.dna
  asm      assemble_character.py (+ --verify), pilot v2's face/index/tone/age
  entry    gate (a): m0_gate.py path A for 5 faces x 4 cameras (derived traces), then B and C at EV_A; a run that ends
           without its result is re-run once; then the analysis md5s are logged and m1_entry.py compares
           -> m1/entry/entry_result.json
  start S  runs step S detached (its own process group; pid in /root/mhc/pids/S.pid, log m1/logs/S.log, end mark)
  stop     SIGTERM to the recorded process groups (never by name)
  clean YES  stop + rm -rf /root/mhc + a list of what could still be ours
House rules: nothing outside /root/mhc; Blender -t 6; processes stopped by recorded pid only; no apt; no reboot. Pid
files live in /root/mhc/pids, outside the log folders that are fetched and removed.
"""
import glob
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time

W = '/root/mhc'
BLROOT = f'{W}/blender/blender-5.2.3-linux-x64'
BL = f'{BLROOT}/blender'
PYB = f'{BLROOT}/5.2/python/bin/python3.13'
BIND = f'{W}/profile/extensions/user_default/character_dna_pro/bindings/linux/x64/py313'
CODE = f'{W}/code'
LIB = f'{W}/lib'
DNA = f'{LIB}/identities/dna'
REST = f'{LIB}/identities/rest_model'
STORE = f'{W}/store'
CH = f'{W}/chars'
M1 = f'{W}/m1'
GIN = f'{M1}/gate_in'
ENTRY = f'{M1}/entry'
WX = f'{M1}/wcross'
LOGS = f'{M1}/logs'
PIDS = f'{W}/pids'
PYAUTH = f'{W}/pyauth'
AUTH = f'{W}/authority'
TESTS = f'{CODE}/scene_server/tests'
# cid, L2 face, skin index, tone, age group (pilot v2 in/assemble.txt)
FACES = [('p001', 'L2_0887', 105, 's0', 'young'), ('p021', 'L2_0528', 73, 's3', 'middle'),
         ('p052', 'L2_1048', 97, 's0', 'middle'), ('p108', 'L2_0835', 54, 's1', 'old'),
         ('p112', 'L2_0078', 42, 's2', 'middle'), ('p163', 'L2_0306', 99, 's3', 'young')]
GATE_FACES = ['p001', 'p021', 'p108', 'p112', 'p163']
CAMS = ['s1', 's2', 's3', 's4']
TEMPLATE = 'p052'
THREADS = 6
NPAR = 5
KERNEL_ENV = ('OPENBLAS_CORETYPE', 'NPY_DISABLE_CPU_FEATURES', 'NPY_ENABLE_CPU_FEATURES')
for _d in (M1, LOGS, PIDS, ENTRY, WX):
    os.makedirs(_d, exist_ok=True)


def env(**extra):
    e = dict(os.environ)
    lp = []
    if os.path.isdir(f'{W}/xlibs'):
        lp.append(f'{W}/xlibs')
    if os.path.exists('/usr/lib/x86_64-linux-gnu/libcuda.so.1'):
        lp.append('/usr/lib/x86_64-linux-gnu')
    if lp:
        e['LD_LIBRARY_PATH'] = ':'.join(lp + ([e['LD_LIBRARY_PATH']] if e.get('LD_LIBRARY_PATH') else []))
    e.update(BLENDER_USER_RESOURCES=f'{W}/profile', NUMPY_MADVISE_HUGEPAGE='0', OPENCV_FOR_THREADS_NUM='2',
             OMP_NUM_THREADS=str(THREADS), OPENBLAS_NUM_THREADS=str(THREADS), MKL_NUM_THREADS=str(THREADS))
    e.update({k: str(v) for k, v in extra.items()})
    return e


def sh(cmd, log=None, check=True, **kw):
    print('$', cmd if isinstance(cmd, str) else ' '.join(cmd), flush=True)
    out = open(log, 'a') if log else None
    try:
        r = subprocess.run(cmd, shell=isinstance(cmd, str), stdout=out or None, stderr=subprocess.STDOUT if out else None,
                           env=kw.pop('env', env()), **kw)
    finally:
        if out:
            out.close()
    if check and r.returncode != 0:
        raise SystemExit(f'FAILED ({r.returncode}): {cmd if isinstance(cmd, str) else " ".join(cmd)}')
    return r.returncode


def read(p):
    try:
        return open(p).read().strip()
    except OSError:
        return None


def pya():
    return read(f'{M1}/python_path') or 'python3'


def avail_mib():
    try:
        m = open('/sys/fs/cgroup/memory.max').read().strip()
        c = int(open('/sys/fs/cgroup/memory.current').read())
        fb = next((int(ln.split()[1]) for ln in open('/sys/fs/cgroup/memory.stat') if ln.startswith('file ')), 0)
        if m.isdigit():
            return (int(m) - (c - fb)) // 2 ** 20
    except (OSError, ValueError):
        pass
    return next(int(ln.split()[1]) // 1024 for ln in open('/proc/meminfo') if ln.startswith('MemAvailable'))


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


# ============================================================================================ steps
def pins():
    """Every pinned code file against PINS.sha256 (sha256sum format, repo-relative paths, cut from the PREREG)."""
    rows, bad = [], []
    for ln in open(f'{GIN}/PINS.sha256').read().splitlines():
        if not ln.strip():
            continue
        want, rel = ln.split(None, 1)
        p = f'{CODE}/{rel.strip()}'
        got = sha256_file(p) if os.path.isfile(p) else 'MISSING'
        rows.append(f'{"OK " if got == want else "BAD"} {got[:16]} {rel.strip()}')
        if got != want:
            bad.append(rel.strip())
    open(f'{M1}/pins_check.txt', 'w').write('\n'.join(rows) + '\n')
    print('\n'.join(rows))
    print('@@PINS_OK@@' if not bad else '@@PINS_BAD@@ ' + ' '.join(bad), flush=True)
    return 0 if not bad else 1


# The older character generator's files, which this repository does not ship: rig, asm and entry need them.
UNSHIPPED = ('mh_trial/scale/assemble_character.py', 'mh_trial/scale/run_identity_rigs.sh', 'mh_character/mhc_tools.py')


def need_unshipped(*rels):
    for rel in rels:
        if not os.path.isfile(f'{CODE}/{rel}'):
            raise SystemExit(f'needs {rel} (the older character generator), which this repository does not ship')


def prep():
    bad = []
    if not os.access(BL, os.X_OK):
        bad.append(f'no Blender at {BL}')
    if not os.path.isfile(f'{W}/profile/extensions/user_default/character_dna_pro/blender_manifest.toml'):
        bad.append('no converter in the profile (vast_setup.sh)')
    if not glob.glob(f'{BIND}/*'):
        bad.append(f'no DNA bindings at {BIND}')
    for f in ('mh_trial/scale/assemble_character.py', 'mh_trial/scale/run_identity_rigs.sh', 'mh_trial/scale/face_model.py',
              'mh_character/mhc_tools.py', 'scene_server/worker.py', 'scene_server/backend.py', 'scene_server/tests/m0_gate.py',
              'scene_server/tests/m1_entry.py', 'scene_server/tests/m1_wcross.py', 'design/primitives/api.json',
              'design/primitives/v2_checks/front_measures.json', 'design/primitives/frozen/e2_zero_sum_basis_28.npy'):
        if not os.path.isfile(f'{CODE}/{f}'):
            bad.append(f'code: no {f}' + (' (this repository does not ship it)' if f in UNSHIPPED else ''))
    for cid in GATE_FACES:
        for cam in CAMS:
            if not os.path.isfile(f'{GIN}/derived/{cid}/{cam}.json'):
                bad.append(f'gate input: no derived trace {cid}/{cam}')
    for _, face, *_ in FACES:
        if not os.path.isfile(f'{GIN}/rest/{face}.f32'):
            bad.append(f'gate input: no laptop rest {face}')
    for f in ('states.json', 'PINS.sha256'):
        if not os.path.isfile(f'{GIN}/{f}'):
            bad.append(f'gate input: no {f}')
    for f in (f'{AUTH}/e2_face/pool_cache.npz', f'{AUTH}/e2_face/controls.npz', f'{AUTH}/e2_face/controls_anchored.npz',
              f'{AUTH}/e2_face/representation.json', f'{AUTH}/e9_observe/e9_summary.json',
              f'{LIB}/identities/topology_lod0.npz', f'{LIB}/identities/identity_index.json',
              f'{LIB}/face_model_presets.npz'):
        if not os.path.isfile(f):
            bad.append(f'authority data: no {f}')
    py = ''
    for c in ('python3', '/venv/main/bin/python3', '/usr/bin/python3', '/opt/conda/bin/python3', PYB):
        p = shutil.which(c) or (c if os.access(c, os.X_OK) else None)
        if p and subprocess.run([p, '-I', '-c', 'import numpy, PIL'], capture_output=True).returncode == 0:
            py = p
            break
    if py:
        open(f'{M1}/python_path', 'w').write(py)
        print('python for assembly and the comparison:', py, flush=True)
    else:
        bad.append('no Python with numpy + Pillow')
    chk = (f'import sys; sys.path.insert(0, {PYAUTH!r}); import numpy; '
           f'assert numpy.__version__ == "2.5.4" and numpy.__file__.startswith({PYAUTH!r} + "/"); print(sys.version)')
    pa = ''
    for c in ('/venv/main/bin/python3', 'python3.12', '/usr/bin/python3.12', '/usr/local/bin/python3.12', 'python3'):
        p = shutil.which(c) or (c if os.access(c, os.X_OK) else None)
        if p and subprocess.run([p, '-I', '-c', chk], capture_output=True, env=env(OPENBLAS_NUM_THREADS=1,
                                OMP_NUM_THREADS=1, MKL_NUM_THREADS=1)).returncode == 0:
            pa = p
            break
    if pa:
        open(f'{M1}/pyauth_path', 'w').write(pa)
        print('python for the authority (pinned numpy from pyauth):', pa, flush=True)
    else:
        bad.append('no Python 3.12 that loads the shipped numpy 2.5.4')
    print('kernel variables set in the box environment:', {k: os.environ.get(k) for k in KERNEL_ENV if os.environ.get(k)})
    print(json.dumps({'cpu_max': read('/sys/fs/cgroup/cpu.max'), 'memory_max': read('/sys/fs/cgroup/memory.max'),
                      'pids_max': read('/sys/fs/cgroup/pids.max'), 'available_mib': avail_mib(), 'nproc': os.cpu_count()}))
    subprocess.run('nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader; df -h /root | tail -1; '
                   'grep -m1 "model name" /proc/cpuinfo', shell=True)
    print('@@PREP_OK@@' if not bad else '@@PREP_FAIL@@ ' + ' | '.join(bad), flush=True)
    return 0 if not bad else 1


def wdump():
    if pins() != 0:
        return 1
    pa = read(f'{M1}/pyauth_path')
    if not pa:
        print('@@WDUMP_FAIL@@ no pyauth python (prep)', flush=True)
        return 1
    e = env(CHARGEN_MH_LIB=LIB, CHARGEN_E2_OUT=f'{AUTH}/e2_face', CHARGEN_E9_SUMMARY=f'{AUTH}/e9_observe/e9_summary.json',
            CHARGEN_START_V21=f'{AUTH}/start_v21', CHARGEN_FIT_PRIOR_V21=f'{AUTH}/fit_prior_v21',
            CHARGEN_WP4_EVAL=f'{AUTH}/wp4_eval', OPENBLAS_NUM_THREADS=1, OMP_NUM_THREADS=1, MKL_NUM_THREADS=1)
    for k in KERNEL_ENV:
        e.pop(k, None)                    # the machine's own kernel choice (PREREG 4); prep printed any that were set
    rc = sh([pa, '-I', '-B', f'{TESTS}/m1_wcross.py', 'dump', '--states', f'{GIN}/states.json', '--out',
             f'{WX}/w_box.npz', '--numpy-dir', PYAUTH], log=f'{LOGS}/wdump_run.log', env=e, check=False)
    print(open(f'{LOGS}/wdump_run.log').read()[-1500:], flush=True)
    print('@@WDUMP_OK@@' if rc == 0 and os.path.isfile(f'{WX}/w_box.npz') else f'@@WDUMP_FAIL@@ rc {rc}', flush=True)
    return rc


def rest():
    os.makedirs(REST, exist_ok=True)
    lst = f'{M1}/rest_states.txt'
    with open(lst, 'w') as f:
        for _, face, *_ in FACES:
            f.write(f'{face} {LIB}/identities/L2/{face}/state.json\n')
    sh([PYB, '-I', f'{CODE}/mh_trial/scale/face_model.py', 'rest', '--model', f'{LIB}/face_model_presets.npz',
        '--states', lst, '--out', REST], log=f'{LOGS}/rest.log')
    code = r'''
import json, sys, hashlib, numpy as np
rest, gin, faces, out = sys.argv[1], sys.argv[2], sys.argv[3].split(','), sys.argv[4]
res = {}
for f in faces:
    a = np.fromfile(f'{rest}/{f}.f32', '<f4'); b = np.fromfile(f'{gin}/rest/{f}.f32', '<f4')
    ia = a.view(np.int32).astype(np.int64); ib = b.view(np.int32).astype(np.int64)
    ia = np.where(ia < 0, -(ia & 0x7FFFFFFF), ia); ib = np.where(ib < 0, -(ib & 0x7FFFFFFF), ib)
    res[f] = {'box_sha256': hashlib.sha256(a.tobytes()).hexdigest(), 'laptop_sha256': hashlib.sha256(b.tobytes()).hexdigest(),
              'equal_bytes': a.tobytes() == b.tobytes(), 'max_ulp': int(np.abs(ia - ib).max()),
              'max_abs_cm': float(np.abs(a.astype(np.float64) - b.astype(np.float64)).max()), 'numpy_box': np.__version__}
json.dump(res, open(out, 'w'), indent=1)
print(json.dumps({f: (v['equal_bytes'], v['max_ulp']) for f, v in res.items()}))
print('@@REST_DONE@@')
'''
    return sh([PYB, '-I', '-c', code, REST, GIN, ','.join(f for _, f, *_ in FACES), f'{M1}/rest_check.json'], check=False)


def rig():
    need_unshipped('mh_trial/scale/run_identity_rigs.sh')
    os.makedirs(DNA, exist_ok=True)
    lst = f'{M1}/rig_faces.txt'
    with open(lst, 'w') as f:
        for _, face, *_ in FACES:
            f.write(f'{face} {LIB}/identities/L2/{face}/state.json {REST}/{face}.f32\n')
    t = time.time()
    rc = sh(['nice', '-n', '5', 'bash', f'{CODE}/mh_trial/scale/run_identity_rigs.sh', LIB, lst, DNA, 'pr', '4'],
            log=f'{LOGS}/rig.log', check=False, env=env(MH_BLROOT=BLROOT, MH_BIND=BIND, MH_PACKS=f'{W}/packs'))
    built = [face for _, face, *_ in FACES if os.path.isfile(f'{DNA}/{face}__recipe_n029.dna')]
    print(f'rig rc {rc}: {len(built)} of {len(FACES)} DNAs in {time.time() - t:.0f} s', flush=True)
    print('@@RIG_OK@@' if len(built) == len(FACES) else '@@RIG_FAIL@@', flush=True)
    return 0 if len(built) == len(FACES) else 1


def asm():
    need_unshipped('mh_trial/scale/assemble_character.py')
    ok = 0
    for cid, face, idx, tone, age in FACES:
        lg = f'{LOGS}/asm_{cid}.log'
        rc = sh([pya(), '-I', f'{CODE}/mh_trial/scale/assemble_character.py', '--lib', LIB, '--face', face, '--index',
                 str(idx), '--tone', tone, '--age', age, '--cid', cid, '--out', CH, '--derived',
                 f'{W}/derived', '--force'], log=lg, check=False)
        if rc == 0:
            rc = sh([pya(), '-I', f'{CODE}/mh_trial/scale/assemble_character.py', '--verify', f'{CH}/{cid}'], log=lg,
                    check=False)
        print(cid, 'assembled' if rc == 0 else f'FAILED (see {lg})', flush=True)
        ok += rc == 0
    print('@@ASM_OK@@' if ok == len(FACES) else '@@ASM_FAIL@@', flush=True)
    return 0 if ok == len(FACES) else 1


def gate_cmd(path, cid, cam, ev=None):
    face = next(f for c, f, *_ in FACES if c == cid)
    out = f'{ENTRY}/{cid}/{cam}'
    os.makedirs(out, exist_ok=True)
    cmd = [BL, '-b', '--factory-startup', '--offline-mode', '-t', str(THREADS), '--python-exit-code', '1', '-P',
           f'{TESTS}/m0_gate.py', '--', '--path', path, '--face', cid, '--template', TEMPLATE, '--chars', CH,
           '--store-dir', STORE, '--patterns-dir', f'{W}/patterns', '--cache-dir', f'{W}/cache', '--trace',
           f'{GIN}/derived/{cid}/{cam}.json', '--rest', f'{GIN}/rest/{face}.f32', '--out', out]
    if ev is not None:
        cmd += ['--ev', ev]
    return cmd, f'{out}/{path}.log'


def run_batch(jobs, npar):
    """jobs: [(cmd, log)], at most npar at once (each its own process group, pid listed in PIDS/gate_pids.txt)."""
    os.makedirs(f'{W}/cache', exist_ok=True)
    e = env(MH_CHAR_GPU_SLOTS=3, MH_CHAR_GPU_LOCKDIR=f'{W}/locks/m1')
    os.makedirs(f'{W}/locks/m1', exist_ok=True)
    pend, run, done = list(jobs), [], {}
    while pend or run:
        while pend and len(run) < npar:
            cmd, log = pend.pop(0)
            p = subprocess.Popen(cmd, stdout=open(log, 'w'), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=e,
                                 cwd=W, start_new_session=True)
            with open(f'{PIDS}/gate_pids.txt', 'a') as f:
                f.write(f'{p.pid}\n')
            run.append((p, log))
            print(time.strftime('%T'), 'start', os.path.relpath(log, ENTRY), flush=True)
        for p, log in list(run):
            if p.poll() is not None:
                run.remove((p, log))
                done[log] = p.returncode
                print(time.strftime('%T'), 'end', os.path.relpath(log, ENTRY), 'rc', p.returncode, flush=True)
        time.sleep(1)
    return done


def run_with_one_retry(jobs, result_of, tag, reruns):
    """PREREG 3.6: a run that ends without its result file is re-run ONCE in a fresh process; the first attempt's log
    is kept as <log>.try1. Every re-run is listed in reruns."""
    run_batch(jobs, NPAR)
    again = [(cmd, log) for cmd, log in jobs if not os.path.isfile(result_of(log))]
    for cmd, log in again:
        if os.path.exists(log):
            os.replace(log, log + '.try1')
        reruns.append({'step': tag, 'run': os.path.relpath(log, ENTRY), 'time': time.strftime('%T')})
    if again:
        print(f'{tag}: re-running {len(again)} run(s) without a result', flush=True)
        run_batch(again, NPAR)


def entry():
    need_unshipped('mh_character/mhc_tools.py')
    if pins() != 0:
        return 1
    t = time.time()
    reruns = []

    def result_of(log):
        return log[:-4] + '.json'                    # <out>/<path>.log -> <out>/<path>.json (m0_gate.run_path)
    run_with_one_retry([gate_cmd('A', c, cam) for c in GATE_FACES for cam in CAMS], result_of, 'A', reruns)
    jobs = []
    for c in GATE_FACES:
        for cam in CAMS:
            try:
                ev = json.load(open(f'{ENTRY}/{c}/{cam}/A.json'))['ev_metered']
            except (OSError, ValueError, KeyError):
                print(c, cam, 'path A has no result after its re-run: no B or C for it', flush=True)
                continue
            jobs += [gate_cmd('B', c, cam, ev), gate_cmd('C', c, cam, ev)]
    run_with_one_retry(jobs, result_of, 'BC', reruns)
    json.dump(reruns, open(f'{ENTRY}/reruns.json', 'w'), indent=1)
    print(f'entry runs: {time.time() - t:.0f} s; re-runs {len(reruns)}', flush=True)
    rc = sh([pya(), '-I', '-B', f'{TESTS}/m1_entry.py', 'compare', '--root', ENTRY, '--faces', ','.join(GATE_FACES)],
            log=f'{LOGS}/entry_compare.log', check=False)
    print(open(f'{LOGS}/entry_compare.log').read()[-4000:], flush=True)
    return rc


def status():
    for f in sorted(glob.glob(f'{PIDS}/*.pid')):
        pid = int(open(f).read().strip() or 0)
        print(os.path.basename(f), pid, 'running' if os.path.exists(f'/proc/{pid}') else 'ended')
    for f in sorted(glob.glob(f'{LOGS}/*.log')):
        try:
            tail = open(f, errors='replace').read()[-300:].strip().splitlines()[-1:]
        except OSError:
            tail = []
        print('--', os.path.basename(f), tail)
    n = {p: len(glob.glob(f'{ENTRY}/*/*/{p}.json')) for p in 'ABC'}
    print('entry results so far:', n)
    subprocess.run('nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader; df -h /root | tail -1',
                   shell=True)
    print('available MiB', avail_mib())


def start(step):
    lg, pf = f'{LOGS}/{step}.log', f'{PIDS}/{step}.pid'
    if os.path.exists(pf) and os.path.exists(f'/proc/{int(open(pf).read().strip() or 0)}'):
        raise SystemExit(f'{step} is running')
    cmd = f"python3 -I {os.path.abspath(__file__)} {step} {' '.join(sys.argv[3:])}; echo @@{step.upper()}_END@@ rc=$?"
    p = subprocess.Popen(['bash', '-c', cmd], stdout=open(lg, 'w'), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                         start_new_session=True, cwd=W)
    open(pf, 'w').write(str(p.pid))
    print(f'@@STARTED@@ {step} pid {p.pid} log {lg}')


def stop():
    pids = []
    for f in glob.glob(f'{PIDS}/*.pid'):
        try:
            pids.append(int(open(f).read().strip()))
        except ValueError:
            pass
    try:
        pids += [int(x) for x in open(f'{PIDS}/gate_pids.txt').read().split()]
    except OSError:
        pass
    for p in pids:
        if os.path.exists(f'/proc/{p}'):
            try:
                os.killpg(p, signal.SIGTERM)                          # our own process groups (start_new_session)
            except OSError:
                try:
                    os.kill(p, signal.SIGTERM)
                except OSError:
                    pass
            print('stopped', p)
    time.sleep(3)
    return [p for p in pids if os.path.exists(f'/proc/{p}')]


def clean():
    if sys.argv[2:3] != ['YES']:
        raise SystemExit('clean removes /root/mhc: clean YES')
    left = stop()
    if left:
        raise SystemExit(f'CLEAN_FAIL: still running {left}; nothing removed')
    shutil.rmtree(W, ignore_errors=True)
    print('CLEAN_OK: /root/mhc removed' if not os.path.exists(W) else 'CLEAN_FAIL: /root/mhc still there')
    r = subprocess.run("find / -xdev \\( -name '*.npz' -o -name '*.dna' -o -name 'Head_Basecolor*' -o -name '*.f32' "
                       "-o -name 'trace.json' -o -name 'character_dna_pro*' -o -name 'm1_*' -o -name 'cgw-*' \\) "
                       "2>/dev/null | grep -v -E '^/(usr|venv|opt|proc|sys)/' | head -10", shell=True,
                       capture_output=True, text=True)
    print('files of ours left:', r.stdout.strip() or 'none')
    print('blender dirs:', ' '.join(glob.glob('/root/.config/blender') + glob.glob('/root/.cache/blender') +
                                    glob.glob('/tmp/blender*') + glob.glob('/tmp/cgw-*')) or 'none')
    subprocess.run('df -h / | tail -1', shell=True)


STEPS = {'pins': pins, 'prep': prep, 'wdump': wdump, 'rest': rest, 'rig': rig, 'asm': asm, 'entry': entry,
         'status': status}

if __name__ == '__main__':
    what = sys.argv[1] if len(sys.argv) > 1 else ''
    if what == 'start':
        start(sys.argv[2])
    elif what == 'stop':
        print('left:', stop())
    elif what == 'clean':
        clean()
    elif what in STEPS:
        sys.exit(STEPS[what]() or 0)
    else:
        print(__doc__)
        sys.exit(1)
