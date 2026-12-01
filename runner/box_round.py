"""The box-round layer (L1a, 16-17 Nov 2026; the R3 launcher musts 2, 4, 6 and 7; the coordinator's rulings on the
L1a design note, 16 Nov about 22:00). Laptop side. Every rented box goes through one round:

    open -> rent -> check -> stage -> run -> fetch (sha checked) -> teardown (delete, confirmed, cost)

  open      laptop only. Refuses when the run ID has a stop record (must 6), any `vastbox.py adopt` runs, or any
            round holds a box that may bill unwatched, read from its vastbox state AND its vastbox journal (fix round
            1, MUST 1: vastbox's write-ahead uncertain_create marker): an uncertain create call, a box the journal holds
            open that the state does not record live, a delete never confirmed, a live box with a dead watchdog. Each
            names `box_round.py sweep ROUND` (vastbox sweep, coordinator-run). rent and resume refuse the same way.
            Every box verb needs --ruling (journalled): agents run no box command unless the coordinator ruled it.
  session   ruling 1 (fix round 1, MUST 2): the CLI drives a box only through `session ROUND PLAN.json`, which runs
            rent (or resume) -> check -> stage -> run -> wait -> fetch inside BoxRound.session(): an exception at any
            step, an interrupt or a SIGTERM tears the box down at once (teardown first; a box that did not answer,
            BoxFault, also goes on the exclude list as BOX_FAULT); the end tears it down too. Judge rounds run
            through keep_reader.judge_session (prepare_judge refuses outside a session).
  rent      `vastbox create --tries 1` in the FOREGROUND: a child in its own session, never under `timeout`, waited
            for through SIGINT and SIGTERM (a create cut short leaves a box billing). Each round has its own
            VASTBOX_STATE, LOG and JOURNAL, and VASTBOX_SSH_KEY=$CHARGEN_SSH_KEY (nothing is added to the account).
            The live price comes from the state after the create (offer prices exclude disk). If the harness cuts
            the call (F7), `resume` finishes it with `vastbox adopt` in the foreground, refused while another adopt runs.
  check     right after ssh, before any data upload, in this order; the first failure refuses the host:
              1 host: kernel >= 5.13, Landlock ABI >= 1, Seccomp, NoNewPrivs. A failure refuses server, eval and cpu
                boxes (the sandbox runs there) and is recorded for judge and train boxes. Recorded only, never a
                refusal (patch 4): CapEff and whether a child may run `unshare --user --map-root-user
                --net` (and the bare unshare syscall);
              2 the on-box self-delete timer runs and holds this box's deadline + 300 s (F5: vastbox never checks it);
              3 cgroup: cpus = floor(cpu.max quota / period), never nproc; Blender workers = cpus // 6 (-t 6);
              4 the GPU (a judge box needs >= 78,000 MiB);
              5 the role's runtime bundle, if any (code only: the pinned interpreter), through both guards;
              5b a server box only (patch 4 v2, review S1): box_netlock.py --self-test, sent inline as the probes
                are, under the jobs' interpreter and the role's environment: a container that refuses no_new_privs,
                seccomp(2) or TSYNC is refused here (NETLOCK_REFUSED), not at the run's first locked job;
              6 the regime under the role's declared environment: server, eval and cpu are native (no
                OPENBLAS_CORETYPE): the laptop's corename (SkylakeX) and numpy dispatch, refused on a mismatch; a server
                or eval box's Blender numpy needs AVX512_SKX, CLX and CNL and no AVX512_FP16; judge and train boxes are
                recorded only;
              7 the reviewed AW2 gemm probe (28 shapes, each in a child) under the same interpreter and environment:
                a crash refuses any role.
            A refused host is torn down FIRST, then goes onto the exclude list (HOST_NO_LANDLOCK, TIMER_NOT_ARMED,
            NO_CPU_QUOTA (server, eval, cpu), GPU_TOO_SMALL, REGIME_MISMATCH, NETLOCK_REFUSED, GEMM_CRASH, BOX_FAULT).
            Any other exception in check tears the box down too (ruling 1). The run goes on: rent another box.
  stage     a bundle (bundle()) passes scene_server/bundle_guard.check_plan for the role and TS14's licence guard on
            the laptop, R3a's own name refusal (presets_meta.json, DiffLocks, MPI), and an empty difflocks_derived list
            unless each item names a ruling; the l1a_tools bundle must hold exactly code/runner/<TOOLS>, each file
            HEAD's blob (patch 4 v2, review M1 (a): a stale box_job is never sent); then `vastbox put` (TS14 again).
            put exit 5 = a licence stop: the run's stop record (kind 'licence'), no retry, teardown (must 4). The box
            checks the tar's sha256 before it unpacks and every file's sha256 after. Server (and eval) bundles go
            through scene_server/tests/m1_box_v2.py (push, verify) with this round's vastbox files (stage_m1).
  converter patch 5 (an amendment to P8's m1_box_v2 PREREG): on a server or eval box with the m1 stage, the
            converter step (install_converter; the session runs it after the open HDRI job, before every other job)
            runs m1_box_v2_side.converter_job under the lock: the pinned converter zip (sha256 = SHA256SUMS = its
            manifest) installed offline into /root/m1v2/profile, ph_addon.enable() and the mh01 template load
            (mh_run.load_head) in headless Blender. A refusal is phase 'check' (box_job exit 11) and tears the box
            down: no fallback. No other job starts there before it has ended done. The m1 stage is the bundle
            'm1_box_v2' (its code root is /root/m1v2/code); every job on such a box gets
            BLENDER_USER_RESOURCES=/root/m1v2/profile and CHARGEN_BOX_TEMPLATE=mh:/root/m1v2/mh/template/mh01 (the
            box run's template: RunConfig.template, r3a_render --template) and, once this box's HDRI fetch has ended
            done, MH_ENV_HDRI_DIRS=<its --out folder> (env_prims' HDRI folders; on the scene worker's WORKER_ENV);
            the part folders of PS1's layout (M1_PART_ENV: CHARGEN_MH_LIB=/root/m1v2/mh/lib, CHARGEN_MH_LIB_V2,
            _MH_LIB_V21 (.../s075), _E2_OUT, _START_V21, _FIT_PRIOR_V21, _WP4_EVAL under /root/m1v2/mh/authority,
            CHARGEN_REDNESS_TABLE=/root/m1v2/mh/redness/redness_regions_v1.json, CHARGEN_R3A_E_MASK);
            run(env) never sets any of them, in any role, and a box of another role (judge, train, cpu) gets none.
            No job there but the converter step and the fetch starts before that fetch has ended done, and a planned
            fetch has exactly one full --out X or --out=X (no abbreviation, no repeat: plan_problems).
  env link  on a server or eval box, before the converter step (link_env; also, ruled the same evening, the redness
            side table: chargen_data/metahuman/p6_regions/redness_regions_v1.json -> /root/m1v2/mh/redness/
            redness_regions_v1.json, skinlib's default path, as the scene worker never gets CHARGEN_REDNESS_TABLE):
            P3's manifest folder is read at the
            pinned path PE.HDRI_MANIFEST_DIR (/data/chargen_data/server_env/hdri_manifest_63f0221a; backend.py is
            frozen), so the box makes /data/chargen_data/server_env (mkdir -p) and the link hdri_manifest_63f0221a ->
            /root/m1v2/data/env (the m1 stage's env part, exactly), and nothing else under /data. It refuses when
            /data is a mount point (os.path.ismount: the laptop's D:), so it can never run on the laptop; an existing
            link is kept only when it already points at that folder.
  run       box_job.py starts the job detached (pid file) under the role's declared environment; run(env) never sets a
            declared, job-sizing, BLAS, OpenMP, numpy or LD_* key. The job's working folder is its bundle's code root,
            <W>/b/<bundle>/code (patch 4: the tree with runner/ and r1_codeact/; box_job --root), and
            $CHARGEN_BOX_BUNDLE is <W>/b/<bundle>; run() splits each argument and each env value on = : , @ and
            refuses a piece that is data or data/... once normalised (./data, .//data/x) or has a .. component (patch 4
            v2, NIT 1): a bundle's data goes as <W>/b/<bundle>/data/... (absolute), or the entry builds it from
            $CHARGEN_BOX_BUNDLE. plan_problems makes run()'s own checks of every planned job before any rent (NIT 4).
            The network (patch 4, rulings (b) and (A)): a
            server box runs every job's whole process tree under box_netlock's lock (box_job --net unix: no socket
            but AF_UNIX, fail-closed self-test, exit 11 phase 'check'); the one exception is run(net='open') for an
            entry in NET_OPEN_ALLOW (the HDRI fetch), journalled, and only before any locked job has started on the
            box; no locked job starts while it has not ended. net='open' is refused for any other entry in every role
            (S2); a session runs the NET_OPEN_ALLOW entries of its plan first, as helpers. poll() checks each job's
            started.json (net, root, status_return as launched) and, for a locked job whose entry ran, a netlock.json
            with ok true: a mismatch raises BoxError (M1 (b): a stale box_job). A lock refused at a job's start (phase
            'check', netlock.json ok false) is the host's: BoxFault, no run stop record (S1). Judge, train, eval and
            cpu boxes run jobs open (vLLM's gloo groups need inet sockets); the agent kernel keeps lockdown.py's own
            filter (no socket) in every role. The lock is the role's: spec_over cannot change it. poll() reads done /
            planned / crash / dead. A planned stop (must 2) or a crash writes the run's stop record. tend(): the
            ceilings (hours since creation, USD at the live price), the stall rule, and near the deadline an extension
            only after progress (forked from
            e7_box.extension_decision, G28: never imported); poll's observations are journalled and replayed on load,
            so the stall rule holds across processes; extend_to() only moves the deadline later, reads it back, and
            checks the on-box timer again.
  fetch     the box takes the sha256, `vastbox get` (3 tries), the laptop checks it; outputs go to D: only (never ext4,
            never the repository); D: absent refuses the fetch (extend within the ceilings, or lose the outputs).
  teardown  `vastbox delete` as a child in its own session, waited for through signals (2 listings in a row without
            the box), then `status` says GONE and `boxes` exits 0; the
            cost: live price, billed window, credit before and after (vastbox's api() loaded by path; the key is never
            read here). Unconfirmed: DeleteUnconfirmed, and every later open refuses until it is resolved.
No box command here uses pkill, killall, apt, dpkg, reboot or the like (command_problem refuses it); processes are
stopped by pid only. No scp, rsync or git: uploads go only through vastbox put. Otherproj boxes are never touched (vastbox
refuses otherproj-* labels; L1a's labels are chargen-r3a-<role>).

    python3 -I -B runner/box_round.py open RUN ROLE --ruling TEXT          # laptop only: prints the round id
                                                     # ROLE: server | eval | judge | train | cpu
    python3 -I -B runner/box_round.py bundle ROLE NAME ITEMS.json OUT.json  # laptop only: build and check a bundle
    python3 -I -B runner/box_round.py status [ROUND]                        # laptop only: the journal, no box call
    python3 -I runner/box_round.py session ROUND PLAN.json --ruling TEXT   # FOREGROUND, never in timeout
    python3 -I runner/box_round.py poll ROUND JOB | teardown ROUND | watchdog ROUND | sweep ROUND  --ruling TEXT
A session interrupted (Ctrl-C) or sent SIGTERM tears its box down (a create or a delete in flight is waited for
first): open a new round. A session killed outright (SIGKILL, F7's cut call) is run again with the same PLAN: it resumes
a cut create (vastbox adopt) and goes on from the steps the round has not done.
"""
import argparse
import contextlib
import datetime
import hashlib
import importlib.util
import io
import json
import math
import os
import posixpath
import re
import shlex
import signal
import subprocess
import sys
import tarfile
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ST = _load('l1a_stops', os.path.join(HERE, 'stops.py'))

VERSION = 'box_round_v2'
DEFAULT_HOME = os.path.join(os.path.expanduser('~'), '.local', 'state', 'chargen', 'box_round')
DEFAULT_DATA = '/data/chargen_data/box_round'
D_ROOT = '/data/chargen_data'
SSH_KEY = os.environ.get('CHARGEN_SSH_KEY') or os.path.join(os.path.expanduser('~'), '.ssh', 'id_ed25519')
VASTBOX = os.path.join(REPO, 'bench', 'vastbox.py')
M1_BOX = os.path.join(REPO, 'scene_server', 'tests', 'm1_box_v2.py')
PROBE = os.path.join(HERE, 'box_probe.py')
NETLOCK = os.path.join(HERE, 'box_netlock.py')    # patch 4 v2, S1: its --self-test is sent the way the probes are
BOX_W = '/root/l1a'                        # this layer's work folder on a box
BOX_PY = '/venv/main/bin/python'           # the image's interpreter (probes before any upload; judge and train jobs)
TIMER_ROOT = '/root'                       # vastbox's deadline_epoch and selfdelete.pid
CGROUP_ROOT = '/sys/fs/cgroup'
LABEL_PREFIX = 'chargen-r3a-'
ROLES = ('server', 'eval', 'judge', 'train', 'cpu')
# bundle_guard knows the box roles server, render and judge. A train or cpu box is checked as a judge box: it gets no
# MetaHuman file (P6 Q37 names server and render only); a later ruling may give it a role of its own. An eval box runs
# the scene server (and vLLM) on its 5090, so it gets the server's bundles (patch 4, ruling (A)).
GUARD_ROLE = {'server': 'server', 'eval': 'server', 'judge': 'judge', 'train': 'judge', 'cpu': 'judge'}
TOOLS = ('box_job.py', 'box_probe.py', 'judge_setup.py', 'box_netlock.py')    # L1a's box-side files (runner/)
TOOLS_BUNDLE = 'l1a_tools'                 # run() starts every job through <W>/b/l1a_tools/code/runner/box_job.py
# patch 4, ruling (A): the only entries (inside a bundle) a locked role may run with net='open', and how box_job reads
# their outcome: True = the entry returns an exit status (box_job --status-return). The HDRI fetch reaches Poly Haven
# (HDRIs never ship); it runs before any Blender or episode process starts on the box.
NET_OPEN_ALLOW = {'code/scene_server/box/hdri_fetch.py:main': True}
M1_STAGE = '/data/chargen_data/agent_tmp/m1_box_v2/stage'        # m1_box_v2.STAGE (a test checks they agree)
# Patch 5: the m1 stage (m1_box_v2.W) is a bundle of its own: run(job, M1_BUNDLE, ...) starts in its code
# root, M1_W/code. On a Blender role (server, eval) the converter step (m1_box_v2_side.converter_job: the pinned zip
# installed offline into M1_W/profile, ph_addon.enable() and the mh01 template load in headless Blender) runs first,
# under the network lock, and no other job but the allowlisted open one starts before it has ended done. Every job on
# those boxes gets BLENDER_USER_RESOURCES=M1_W/profile and CHARGEN_BOX_TEMPLATE=mh:M1_W/mh/template/mh01, and (the
# coordinator, 17 Nov evening) after the box's HDRI fetch ended done, MH_ENV_HDRI_DIRS=<the fetch's --out folder>.
# Before the converter step, link_env links PE.HDRI_MANIFEST_DIR (MNT_D/HDRI_LINK_REL, pinned by frozen code) to the
# stage's env part, M1_W/data/env; it refuses where MNT_D is a mount point (the laptop).
M1_W = '/root/m1v2'                         # m1_box_v2.W (a test checks they agree)
M1_BUNDLE = 'm1_box_v2'
M1_TEMPLATE_REL = 'mh/template/mh01'        # m1_box_v2.TEMPLATE
CONVERTER_JOB = 'converter'
CONVERTER_ENTRY = 'code/scene_server/tests/m1_box_v2_side.py:converter_job'
M1_ENV_REL = 'data/env'                     # m1_box_v2's 'env' part on the box (P3's drawable HDRI manifest)
HDRI_FETCH_ENTRY = 'code/scene_server/box/hdri_fetch.py:main'      # its --out folder is the box's HDRI folder
MNT_D = '/data'                            # the laptop's D: (a mount point there); absent or a plain folder on a box
HDRI_LINK_REL = 'chargen_data/server_env/hdri_manifest_63f0221a'   # PE.HDRI_MANIFEST_DIR under MNT_D (a test checks)
# The coordinator's ruling (17 Nov evening): the scene worker reads the redness side table at skinlib.SIDE_TABLE's D:
# default (CHARGEN_REDNESS_TABLE does not reach it), so link_env links that path to the redness part's file too.
REDNESS_REL = 'mh/redness/redness_regions_v1.json'                # m1_box_v2's redness part on the box
REDNESS_LINK_REL = 'chargen_data/metahuman/p6_regions/redness_regions_v1.json'   # skinlib's default under MNT_D
# PS1's part folders on the box (ps1_final_2102.md, sections 2 and 6; m1_box_v2's authority, lib_core and redness
# parts under M1_W): every job on a Blender box with the m1 stage gets KEY=<M1_W>/<path> (the coordinator, 17 Nov
# evening). Of these only the worker's skinlib.redness_table() reads one in the scene worker (CHARGEN_REDNESS_TABLE),
# and backend.WORKER_ENV does not pass it: the worker reads skinlib's D: default, which link_env links.
M1_PART_ENV = (('CHARGEN_MH_LIB', 'mh/lib'),
               ('CHARGEN_MH_LIB_V2', 'mh/authority/lib_2026-11-12_v2'),
               ('CHARGEN_MH_LIB_V21', 'mh/authority/lib_2026-11-12_v21/s075'),
               ('CHARGEN_E2_OUT', 'mh/authority/e2_face'),
               ('CHARGEN_START_V21', 'mh/authority/start_v21'),
               ('CHARGEN_FIT_PRIOR_V21', 'mh/authority/fit_prior_v21'),
               ('CHARGEN_WP4_EVAL', 'mh/authority/wp4_eval'),
               ('CHARGEN_REDNESS_TABLE', REDNESS_REL),
               ('CHARGEN_R3A_E_MASK', 'mh/authority/r3a_e_mask/r3a_e_face_mask.json'))
ROUND_KEYS = ('BLENDER_USER_RESOURCES', 'CHARGEN_BOX_TEMPLATE',    # set by run() on Blender roles: never run(env)
              'MH_ENV_HDRI_DIRS') + tuple(k for k, _ in M1_PART_ENV)
# The env link step, run on the box with its python (sent inline, as the probes are): argv MNT, then LINK TARGET KIND
# triples (KIND 'dir' or 'file'). Every triple is checked before anything is made: it refuses when MNT is a mount
# point, a LINK is not under MNT, a TARGET is a link or not a real folder (dir) or regular file (file), an existing
# ancestor of a LINK is a link or not a folder, or a LINK exists as anything but a link to its TARGET. Then it makes
# only the LINKs' missing parent folders and the LINKs (an existing right link is kept).
ENV_LINK_SRC = r'''
import json, os, sys
mnt, rest = sys.argv[1], sys.argv[2:]
def done(ok, **k):
    print('@@ENVLINK@@ ' + json.dumps(dict(k, ok=ok), sort_keys=True), flush=True)
    sys.exit(0 if ok else 3)
if os.path.ismount(mnt):
    done(False, why=f'{mnt} is a mount point: not a rented box')
if not rest or len(rest) % 3:
    done(False, why='the arguments are MNT, then LINK TARGET KIND triples')
plan = []
for link, target, kind in (rest[i:i + 3] for i in range(0, len(rest), 3)):
    if kind not in ('dir', 'file'):
        done(False, why=f'kind {kind!r} is dir or file')
    if not all(os.path.isabs(x) and os.path.normpath(x) == x for x in (mnt, link, target)) \
            or not link.startswith(mnt.rstrip('/') + '/'):
        done(False, why='the paths are not absolute and normal, or a link is not under the mount root')
    real = os.path.isdir(target) if kind == 'dir' else os.path.isfile(target)
    if os.path.islink(target) or not real or os.path.realpath(target) != target:
        done(False, why=f'{target} is not a real {"folder" if kind == "dir" else "regular file"}')
    p, missing = os.path.dirname(link), []
    while not os.path.lexists(p):
        missing.append(p)
        p = os.path.dirname(p)
    if os.path.realpath(p) != p or not os.path.isdir(p):
        done(False, why=f'{p} (an existing ancestor of the link) is a link or not a folder')
    keep = os.path.lexists(link)
    if keep and not (os.path.islink(link) and os.readlink(link) == target):
        done(False, why=f'{link} exists and is not a link to {target}')
    plan.append((link, target, missing, keep))
made, links = [], []
for link, target, missing, keep in plan:
    for d in reversed(missing):
        if not os.path.lexists(d):
            os.mkdir(d, 0o755)
            made.append(d)
    if not keep:
        os.symlink(target, link)
    links.append({'link': link, 'target': os.readlink(link), 'kept': keep})
done(all(x['target'] == t for x, (_, t, _, _) in zip(links, plan)), made=made, links=links)
'''
DEADLINE_MIN = 85                          # vastbox create --deadline-min: on-box timer at deadline + 5 min <= 90 min
TIMER_SLACK_S = 300
TIMER_TOL_S = 60
EXT_MAX_MIN = 85
LEAD_MIN = 25
STALL_MIN = 120
BLENDER_THREADS = 6                        # Blender -t 6 (pids.max); processes from cpu.max, never nproc
THREADS_PER_WORKER = 64                    # pids budget per Blender worker (its threads plus helpers)
FETCH_TRIES, FETCH_GAP_S = 3, 60
VB_DELETE_LIMIT_S = 3600                   # vastbox delete's worst case is about 40 min (e7_box's bound)
JUDGE_MIN_MIB = 78000
JUDGE_GPU = 'RTX PRO 6000 WS'      # patch 7: Vast's gpu_name of the G14 judge box; rent(gpu=) overrides
DELETE_UNCONFIRMED_RC, LICENCE_REFUSED_RC = 3, 5
HOST_MIN_KERNEL = (5, 13)
CREDIT_LIMIT_S = 120
# Per role: the offer query (vastbox create flags), the ceilings of one round, and the probes' policy. quota: a box
# whose cgroup has no cpu.max quota is refused (server, eval, cpu: the job's process count comes from it; review
# SHOULD 5) or recorded (judge, train). net (patch 4): 'unix' = every job's whole tree under box_netlock's lock
# (server); 'open' = no lock (eval and judge run vLLM, whose gloo groups bind inet sockets; train; cpu). eval (ruling
# (A), 17 Nov): the evaluation box, the scene server plus vLLM on one 5090; its ceilings are the server's until ruled.
ROLE_SPEC = {
    'server': dict(gpu='RTX 5090', max_dph=1.0, disk=150, min_cpu=16, min_down=500, max_hours=10.0, max_usd=10.0,
                   landlock='refuse', regime='native', blender=True, gpu_min_mib=0, quota='refuse', net='unix'),
    'eval': dict(gpu='RTX 5090', max_dph=1.0, disk=150, min_cpu=16, min_down=500, max_hours=10.0, max_usd=10.0,
                 landlock='refuse', regime='native', blender=True, gpu_min_mib=0, quota='refuse', net='open'),
    'judge': dict(gpu=JUDGE_GPU, max_dph=2.5, disk=150, min_cpu=16, min_down=2000, max_hours=1.5, max_usd=4.0,
                  landlock='record', regime='record', blender=False, gpu_min_mib=JUDGE_MIN_MIB, quota='record',
                  net='open'),
    'train': dict(gpu='RTX 5090', max_dph=1.0, disk=150, min_cpu=16, min_down=500, max_hours=8.0, max_usd=8.0,
                  landlock='record', regime='record', blender=False, gpu_min_mib=0, quota='record', net='open'),
    'cpu': dict(gpu=None, max_dph=0.8, disk=60, min_cpu=32, min_down=500, max_hours=8.0, max_usd=5.0,
                landlock='refuse', regime='native', blender=False, gpu_min_mib=0, quota='refuse', net='open'),
}
LOCKED_SPEC_KEYS = ('net',)                # set by the role only: open(spec_over=...) refuses them
# The native regime (the laptop's pins were made with its native kernels, "m1 runs use native kernels").
NATIVE_UNSET = ('OPENBLAS_CORETYPE', 'NPY_DISABLE_CPU_FEATURES', 'NPY_ENABLE_CPU_FEATURES')
NATIVE_SET = (('OPENBLAS_NUM_THREADS', '1'), ('OMP_NUM_THREADS', '1'), ('MKL_NUM_THREADS', '1'))
# The judge's declared environment (review SHOULD 4: lj_adult runs under it, and so do its regime and gemm probes).
JUDGE_SET = (('OPENBLAS_NUM_THREADS', '8'), ('OMP_NUM_THREADS', '8'), ('HF_HUB_DISABLE_TELEMETRY', '1'),
             ('HF_HUB_OFFLINE', '1'), ('TOKENIZERS_PARALLELISM', 'false'))
# run(env=...) never sets these (review SHOULD 4): a BLAS, OpenMP or numpy key would leave the regime the checks
# probed; the job's own sizing keys come from the checked cgroup.
BLAS_KEY = re.compile(r'(OPENBLAS|GOTO|OMP|KMP|MKL|BLIS|VECLIB|ACCELERATE|NUMEXPR|NPY|NUMPY)_')
JOB_KEYS = ('CHARGEN_BOX_CPUS', 'CHARGEN_BOX_WORKERS', 'BLENDER_THREADS')
# box_job sets these itself (the job's status folder; patch 4, 17 Nov: the job's bundle, <W>/b/<bundle>): never run(env).
BOX_JOB_KEYS = ('CHARGEN_BOX_STATUS', 'CHARGEN_BOX_BUNDLE')
# patch 4: a job's working folder is its bundle's code root, so run() (and plan_problems) refuse an argument
# or an env value that names a path relative to the bundle or climbs out: a bundle's data is passed absolute,
# <W>/b/<bundle>/data/..., or built by the entry from $CHARGEN_BOX_BUNDLE. Patch 4 v2, review NIT 1: the text is split
# on = : , @ (KEY=x, a:b path lists, --opt=x, @argfile) and every piece is checked: its normpath is data or starts
# with data/ (./data, .//data/x, ././data/x, bare data), or one of its / components is '..'.
RELATIVE_SPLIT = re.compile(r'[=:,@]')
# patch 4, v2 review NIT 3: run(env) never sets a dynamic loader key (LD_PRELOAD, LD_LIBRARY_PATH, LD_AUDIT ...) in any
# role. No role needs one there: the judge launch sets its own LD_LIBRARY_PATH for the box's libcuda (keep_reader.launch,
# not run(env)), and the laptop's /usr/lib/wsl/lib is set by the laptop's own episode callers, never on a box.
LOADER_KEY = re.compile(r'LD_')
# patch 4, v2 review SHOULD: one ssh blip never ends a round. A poll whose pid probe or status read has no
# answer is 'unknown'; poll() tries again after UNKNOWN_PAUSE_S and raises BoxFault only at the UNKNOWN_LIMIT-th unknown
# in a row. Every unknown is journalled ('poll_unknown', with its count), and so is the answer that ends a run of them.
UNKNOWN_LIMIT = 5
UNKNOWN_PAUSE_S = 30
# patch 4 v2, review NIT 2: a probe (and poll's pid probe, and keep_reader's) waits PROBE_TIMEOUT_S for its answer, as
# the status read does: a box that keeps ssh up but hangs commands reaches UNKNOWN_LIMIT unknowns in minutes, not an
# hour (the gemm probe alone keeps its own 3600 s).
PROBE_TIMEOUT_S = 120
REGIME_TIMEOUT_S = 600                     # a cold first numpy import (check only; no job is waiting on it)
# Measured on the laptop 16 Nov 2026 about 22:05 EST (lfm3-probe venv, numpy 2.5.4, its bundled scipy-openblas,
# native env): corename SkylakeX; numpy baseline X86_V2, dispatch on AVX512_ICL, X86_V3, X86_V4 (AVX512_SPR off).
LAPTOP_NATIVE = {'core': 'SkylakeX', 'numpy': '2.5.4', 'baseline': ['X86_V2'],
                 'dispatch_on': ['AVX512_ICL', 'X86_V3', 'X86_V4']}
BLENDER_NEED = ('AVX512_SKX', 'AVX512_CLX', 'AVX512_CNL')     # the coordinator's ruling 6
BLENDER_REFUSE = ('AVX512_FP16',)
# R3a's own name refusal for every upload (belt and braces beside bundle_guard.DENY and TS14): tonight's ruling
# (presets_meta.json never ships in an R3a bundle), C19 (b1) (DiffLocks is local only) and F14 (MPI stays home).
R3A_DENY = (('name:presets_meta.json', 'presets_meta.json never ships in an R3a bundle (16 Nov ruling)'),
            ('name:*difflocks*', 'DiffLocks is local only (C19 (b1))'),
            ('part:difflocks*', 'a DiffLocks folder (C19 (b1))'),
            ('name:*smpl*', 'MPI data stays on the laptop (C19 (b1))'),
            ('name:*famos*', 'MPI data stays on the laptop (F14)'),
            ('name:*flame*', 'MPI data stays on the laptop (F14)'),
            ('name:scalp.ply', 'raw MPI data (C19 (b1))'),
            ('part:mpi', 'an MPI folder (F14)'),
            ('part:nersemble_data', 'a private folder'))
FORBIDDEN = re.compile(r'(?<![\w.-])(pkill|killall|apt|apt-get|aptitude|dpkg|reboot|shutdown|poweroff|halt|'
                       r'systemctl|telinit|scp|rsync|git)(?![\w-])')
SAFE = re.compile(r'[A-Za-z0-9][A-Za-z0-9._-]{0,63}')
SHA_RE = re.compile(r'[0-9a-f]{64}')
VB_VERBS = ('ssh', 'put', 'get', 'status', 'extend', 'boxes', 'watchdog')   # in this process's group, with a limit
VB_CHILD_VERBS = ('create', 'adopt', 'delete', 'sweep')       # own session, waited for through SIGINT and SIGTERM
EXCLUDE_FAULT = 'BOX_FAULT'                # the exclude category of a box that did not answer (ruling 1)


class BoxError(RuntimeError):
    pass


def need_vastbox(path):
    """path, when the box-rental tool is there; else a BoxError. Renting, extending and deleting a box go through
    bench/vastbox.py, which this repository does not ship (a test passes its own stand-in)."""
    if not os.path.isfile(path):
        raise BoxError('needs bench/vastbox.py (the box-rental tool), which this repository does not ship')
    return path


class BoxFault(BoxError):
    """The box did not answer as a healthy box does: a probe with no result (ssh exit 255, a timeout, a parse
    error), a box-side refusal of an upload. Ruling 1: the box is torn down and its host excluded."""


class HostRefused(BoxError):
    pass


class LicenceStop(BoxError):
    pass


class DeleteUnconfirmed(BoxError):
    pass


class WatchdogDead(BoxError):
    pass


class CeilingStop(BoxError):
    pass


class DDown(BoxError):
    pass


def utc(t=None):
    t = time.time() if t is None else t
    return datetime.datetime.fromtimestamp(t, datetime.timezone.utc).isoformat(timespec='seconds')


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def inside(path, d):
    p, r = os.path.realpath(path), os.path.realpath(d)
    return p == r or p.startswith(r.rstrip('/') + '/')


def relative_arg_problem(text):
    """Why one argument or env value names a path relative to the job's bundle (or climbs out), or None."""
    for piece in RELATIVE_SPLIT.split(str(text)):
        if not piece:
            continue
        if '..' in piece.split('/'):
            return f'{text!r} has a .. component ({piece!r})'
        n = posixpath.normpath(piece)
        if n == 'data' or n.startswith('data/'):
            return f'{text!r} names the bundle-relative path {n!r}'
    return None


def entry_problem(entry):
    """Why ENTRY is not FILE.py:FUNCTION under a bundle's code/ tree (the job's working folder), or None."""
    path, sep, func = str(entry).rpartition(':')
    if not sep or not path.endswith('.py') or not func.isidentifier() or path.startswith('/') or '..' in path:
        return f'entry {entry!r} is FILE.py:FUNCTION inside the bundle'
    if not path.startswith('code/'):                     # patch 4: the job runs in the bundle's code root
        return f'entry {entry!r} is not under the bundle\'s code/ tree (the job\'s working folder)'
    return None


OUT_FORMS = ('--o', '--ou', '--out')        # what argparse takes for hdri_fetch's --out (abbreviations included)


def out_problem(args):
    """Why ARGS (an HDRI fetch job's) do not hold exactly one full --out X or --out=X with X an absolute folder, or
    None. An abbreviation argparse would take (--o, --ou, with or without =X) or a repeat is refused (the coordinator,
    17 Nov evening): the box's MH_ENV_HDRI_DIRS is read from this argument."""
    args = [str(a) for a in args]
    hits = [i for i, a in enumerate(args) if a.split('=', 1)[0] in OUT_FORMS]
    if len(hits) != 1:
        return f'an HDRI fetch takes exactly one --out argument, not {len(hits)}'
    a = args[hits[0]]
    if a == '--out':
        v = args[hits[0] + 1] if hits[0] + 1 < len(args) else ''
    elif a.startswith('--out='):
        v = a[len('--out='):]
    else:
        return f'{a.split("=", 1)[0]!r} is an abbreviation: an HDRI fetch spells --out in full'
    if not posixpath.isabs(v):
        return f'an HDRI fetch\'s --out is an absolute folder, not {v!r}'
    v = posixpath.normpath(v)
    for root in (MNT_D, f'{M1_W}/{M1_ENV_REL}'):       # patch 6: nothing else goes under /data, and
        if v == root or v.startswith(root + '/'):        # the env part is the m1 stage's own
            return f'an HDRI fetch\'s --out is not under {root}, not {v!r}'
    return None


def out_arg(args):
    """The HDRI fetch's folder: the --out value in ARGS, normalised, or None when out_problem refuses ARGS."""
    if out_problem(args):
        return None
    args = [str(a) for a in args]
    for i, a in enumerate(args):
        if a == '--out':
            return posixpath.normpath(args[i + 1])
        if a.startswith('--out='):
            return posixpath.normpath(a[len('--out='):])
    return None


def net_problem(entry, net):
    """patch 4 v2, review S2: why run(net=NET) is refused for ENTRY in every role, or None. net is None (the role's),
    'open' only for an entry in NET_OPEN_ALLOW, or (patch 5) 'unix' only for the converter step, which runs locked on
    every role (eval too)."""
    if net not in (None, 'open', 'unix'):
        return f'net is None (the role\'s), \'open\' or \'unix\', not {net!r}'
    if net == 'open' and entry not in NET_OPEN_ALLOW:
        return (f'net=\'open\' is only for {sorted(NET_OPEN_ALLOW)} (in every role); {entry!r} runs with the '
                'role\'s network setting')
    if net == 'unix' and entry != CONVERTER_ENTRY:
        return (f'net=\'unix\' is only for the converter step ({CONVERTER_ENTRY}); {entry!r} runs with the role\'s '
                'network setting')
    return None


def command_problem(cmd):
    """Why a box command may not be sent, or None: pkill, killall, apt, dpkg, reboot and the like, and scp, rsync or
    git (uploads go only through vastbox put)."""
    if not isinstance(cmd, str) or not cmd.strip():
        return 'an empty box command'
    m = FORBIDDEN.search(cmd)
    return f'the box command names {m.group(1)!r} (never on a box: pids only, no package manager, no scp/rsync/git)' \
        if m else None


def r3a_name_problems(path):
    """R3A_DENY's reasons for one path (a box path, a laptop path or a tar member name)."""
    import fnmatch
    import unicodedata
    out = []
    parts = [unicodedata.normalize('NFKC', p).casefold() for p in re.split(r'[\\/]', str(path)) if p]
    if not parts:
        return out
    for spec, why in R3A_DENY:
        kind, _, pat = spec.partition(':')
        if (kind == 'name' and fnmatch.fnmatchcase(parts[-1], pat)) or \
                (kind == 'part' and any(fnmatch.fnmatchcase(p, pat) for p in parts)):
            out.append(why)
    return out


def tar_member_problems(tar_path):
    """R3A_DENY over every member name of a tar (streamed, never unpacked)."""
    out = []
    with tarfile.open(tar_path, 'r:*') as tf:
        for m in tf:
            for why in r3a_name_problems(m.name):
                out.append(f'member #{len(out)}: {why}')
    return out


# ------------------------------------------------------------------------------------------------ e7's ceilings
def extension_decision(now, created_at, deadline, dph, progressed, last_growth=None, *, max_hours, max_usd,
                       ext_max=EXT_MAX_MIN, lead=LEAD_MIN, stall_min=STALL_MIN):
    """('wait', minutes left) | ('extend', minutes) | ('stop', reason): ceilings first (hours since creation, USD at
    the live price), then the stall rule, then near the deadline an extension only after progress, never letting the
    on-box timer (deadline + 5 min) pass a ceiling. Forked from e7_box.extension_decision (G28)."""
    hours = (now - created_at) / 3600.0
    usd = dph * hours
    if hours >= max_hours:
        return 'stop', f'ceiling: {hours:.2f} h since creation (max {max_hours:g} h)'
    if usd >= max_usd:
        return 'stop', f'ceiling: USD {usd:.2f} at USD {dph:.3f}/h (max USD {max_usd:g})'
    if stall_min and last_growth is not None and now - last_growth >= stall_min * 60:
        return 'stop', f'stall: no counter grew for {(now - last_growth) / 60:.0f} min (limit {stall_min} min)'
    left = (deadline - now) / 60.0
    if left > lead:
        return 'wait', round(left, 1)
    if not progressed:
        return 'stop', 'no progress since the last extension (heartbeat, counters and steps unchanged)'
    room = min(float(ext_max), (max_hours - hours) * 60.0 - TIMER_SLACK_S / 60,
               (max_usd - usd) / dph * 60.0 - TIMER_SLACK_S / 60 if dph > 0 else float(ext_max))
    if room < 10:
        return 'stop', f'a ceiling is {room:.0f} min away'
    return 'extend', int(room)


# ------------------------------------------------------------------------------------------------ probe parsing
def parse_probe(out, mode):
    """The JSON of the last '@@BOXPROBE@@ <mode> {...}' line, or BoxFault (the box gave no result)."""
    rec = None
    for line in (out or '').splitlines():
        if line.startswith(f'@@BOXPROBE@@ {mode} '):
            try:
                rec = json.loads(line.split(' ', 2)[2])
            except ValueError:
                rec = None
    if not isinstance(rec, dict):
        raise BoxFault(f'the {mode} probe gave no result: {(out or "").strip()[-300:]}')
    return rec


def host_problems(rec):
    out = []
    try:
        k = tuple(int(x) for x in re.match(r'(\d+)\.(\d+)', str(rec.get('kernel'))).groups())
    except (AttributeError, ValueError, TypeError):
        k = (0, 0)
    if k < HOST_MIN_KERNEL:
        out.append(f'kernel {rec.get("kernel")} is older than {HOST_MIN_KERNEL[0]}.{HOST_MIN_KERNEL[1]}')
    if not isinstance(rec.get('landlock_abi'), int) or rec['landlock_abi'] < 1:
        out.append(f'Landlock ABI {rec.get("landlock_abi")} (errno {rec.get("landlock_errno")}): the sandbox refuses')
    if rec.get('seccomp') is None:
        out.append('no Seccomp line in /proc/self/status')
    if rec.get('no_new_privs') is None:
        out.append('no NoNewPrivs line in /proc/self/status')
    return out


def timer_problems(rec, deadline):
    out = []
    want = int(deadline + TIMER_SLACK_S)
    e = rec.get('deadline_epoch')
    if not isinstance(e, int):
        out.append('no deadline_epoch on the box')
    elif abs(e - want) > TIMER_TOL_S:
        out.append(f'the on-box deadline_epoch {e} is not this box\'s deadline + 300 s ({want})')
    if not rec.get('alive'):
        out.append(f'the self-delete loop (pid {rec.get("pid")}) is not running')
    elif not rec.get('loop'):
        out.append(f'pid {rec.get("pid")} is not the self-delete loop')
    return out


def workers_of(rec):
    """(cpus, Blender workers) from the cgroup record: cpu.max, never nproc; pids.max caps the workers."""
    cpus = rec.get('cpus')
    if not isinstance(cpus, int) or cpus < 1:
        return None, None
    w = max(1, cpus // BLENDER_THREADS)
    pm = rec.get('pids_max')
    if isinstance(pm, int):
        w = max(1, min(w, pm // (2 * THREADS_PER_WORKER)))
    return cpus, w


def regime_problems(rec, ref=None):
    """Why a box's interpreter is not the laptop's native regime (the corename and numpy's dispatch)."""
    ref = ref or LAPTOP_NATIVE
    out = []
    blas = rec.get('blas') or {}
    if rec.get('numpy') != ref['numpy']:
        out.append(f'numpy {rec.get("numpy")}, the laptop runs {ref["numpy"]}')
    if blas.get('core') != ref['core']:
        out.append(f'OpenBLAS corename {blas.get("core")!r}, the laptop\'s is {ref["core"]!r}')
    if rec.get('dispatch_on') != ref['dispatch_on']:
        out.append(f'numpy dispatch {rec.get("dispatch_on")}, the laptop\'s is {ref["dispatch_on"]}')
    if rec.get('baseline') != ref['baseline']:
        out.append(f'numpy baseline {rec.get("baseline")}, the laptop\'s is {ref["baseline"]}')
    env = rec.get('env') or {}
    for k in NATIVE_UNSET:
        if env.get(k) not in (None, ''):
            out.append(f'{k} is set ({env.get(k)!r}) in the native regime')
    return out


def blender_problems(rec):
    f = rec.get('features') or {}
    out = [f'Blender\'s numpy lacks {k}' for k in BLENDER_NEED if f.get(k) is not True]
    out += [f'Blender\'s numpy has {k}' for k in BLENDER_REFUSE if f.get(k) is True]
    return out


def gemm_problems(rec):
    if not isinstance(rec.get('shapes'), int) or rec['shapes'] != 28:
        return [f'the gemm probe ran {rec.get("shapes")} shapes, not 28']
    if rec.get('crashes') != 0:
        return [f'{rec.get("crashes")} of 28 gemm shapes crashed: {str(rec.get("bad"))[:300]}']
    return []


def declared_env(role):
    """(unset, set) of a role's declared environment: native for server, eval and cpu; the judge's JUDGE_SET (lj_adult's
    threads and offline Hugging Face); train keeps the image's. The regime and gemm probes and every job run under
    it."""
    if ROLE_SPEC[role]['regime'] == 'native':
        return NATIVE_UNSET, NATIVE_SET
    if role == 'judge':
        return (), JUDGE_SET
    return (), ()


def env_problems(role, env):
    """Why run(env=...) may not set these keys (review SHOULD 4): a key of the role's declared environment, a job
    sizing key, any BLAS, OpenMP or numpy key (the checks probed the declared regime only), or any dynamic loader key
    LD_* (patch 4, NIT 3)."""
    unset, sets = declared_env(role)
    declared = set(unset) | {k for k, _ in sets}
    out = []
    for k in sorted(env or {}):
        k = str(k)
        if k in declared or k in JOB_KEYS:
            out.append(f'{k} is set by the {role} role\'s declared environment')
        elif k in BOX_JOB_KEYS:
            out.append(f'{k} is set by box_job.py for every job')
        elif k in ROUND_KEYS:
            out.append(f'{k} is set by run() for every job on a Blender box (patch 5)')
        elif BLAS_KEY.match(k):
            out.append(f'{k} is a BLAS, OpenMP or numpy key: the regime the checks probed would not hold')
        elif LOADER_KEY.match(k):
            out.append(f'{k} is a dynamic loader key: run(env) never sets one in any role (no role needs it on a box)')
    return out


def env_prefix(unset=(), sets=()):
    parts = ['env'] + [f'-u {k}' for k in unset] + [f'{k}={shlex.quote(str(v))}' for k, v in sets]
    return ' '.join(parts) if len(parts) > 1 else ''


# ------------------------------------------------------------------------------------------------ the bundle rules
def l1a_rules(role):
    """The allowlist of L1a's own bundles to a box of this role (bundle_guard Rules, checked as GUARD_ROLE[role]):
      every role   L1a's box tools (code/runner/box_job.py, box_probe.py, judge_setup.py, box_netlock.py), committed;
      judge        the adult judge's code (code/mh_trial/judge/*.py, committed) and a keep read's images
                   (data/keep/<run>/<read>/<sha>.jpg or .png, pinned by the read's own pin-set 'keep'; .png: the
                   G14 shots are stripped PNGs whose sha256 is pinned, patch 4);
      other roles  any committed code file, and a runtime part (vendor/runtime/**) pinned by the pin-set 'runtime'.
    No rule names MetaHuman data: MetaHuman bundles go only through m1_box_v2 (stage_m1)."""
    BG = bundle_guard()
    if role not in ROLES:
        raise BoxError(f'role {role!r} is not one of {ROLES}')
    g = frozenset({GUARD_ROLE[role]})
    tools = tuple(f'code/runner/{n}' for n in TOOLS)
    out = [BG.Rule(f'l1a_tool_{i}', 'code', p, 'git', g) for i, p in enumerate(tools)]
    if role == 'judge':
        out += [BG.Rule('judge_code', 'code', 'code/mh_trial/judge/*.py', 'git', g),
                BG.Rule('keep_images', 'data', 'data/keep/*/*/*.jpg', 'pinset:keep', g),
                BG.Rule('keep_images_png', 'data', 'data/keep/*/*/*.png', 'pinset:keep', g)]
    else:
        out += [BG.Rule('repo_code', 'code', 'code/**', 'git', g, unless=tools),
                BG.Rule('runtime', 'vendor', 'vendor/runtime/**', 'pinset:runtime', g)]
    return out


_BG = {}


def bundle_guard():
    if 'm' not in _BG:
        _BG['m'] = _load('l1a_bundle_guard', os.path.join(REPO, 'scene_server', 'bundle_guard.py'))
    return _BG['m']


def git_blob_sha256(rel, repo=REPO):
    """sha256 of the committed blob of rel at HEAD of repo (GIT_OPTIONAL_LOCKS=0), or None."""
    env = dict(os.environ, GIT_OPTIONAL_LOCKS='0')
    p = subprocess.run(['git', '-C', repo, 'show', f'HEAD:{rel}'], capture_output=True, env=env,
                       stdin=subprocess.DEVNULL)
    return sha256_bytes(p.stdout) if p.returncode == 0 else None


def _ti(name, size):
    ti = tarfile.TarInfo(name)
    ti.size, ti.mode, ti.mtime, ti.uid, ti.gid, ti.uname, ti.gname = size, 0o644, 0, 0, 0, 'root', 'root'
    return ti


def build_bundle(role, name, items, out_dir, *, kind='code', pinsets=None, difflocks_derived=(), rulings=None,
                 repo=REPO, git_sha=None, lg=None, rules=None):
    """A checked bundle: items are (laptop file, box path) pairs. A code/ file's pin is its committed blob at HEAD
    (a file that differs from HEAD is refused); pinset:<x> pins come from pinsets[x] ({box path: sha256}). Both guards
    run here, plus R3A_DENY; difflocks_derived must be empty unless every item has a ruling id (rulings {item: id}).
    Writes OUT_DIR/<name>.tar (sorted, mtime 0, root-owned, 0644) and OUT_DIR/<name>.sha256 (sha256sum text);
    returns the descriptor, also written as OUT_DIR/<name>.json."""
    BG = bundle_guard()
    if role not in ROLES or not SAFE.fullmatch(str(name)):
        raise BoxError(f'bundle: role {role!r} or name {name!r} is not valid')
    dl = list(difflocks_derived or ())
    missing = [x for x in dl if not (rulings or {}).get(x)]
    if missing:
        raise BoxError(f'bundle {name}: numbers derived from DiffLocks {missing} have no ruling: list them to the '
                       'coordinator before any upload')
    if not items:
        raise BoxError(f'bundle {name}: no file')
    git_sha = git_sha or git_blob_sha256
    plan, srcs, pins = [], {}, {'git': {}}
    for k, v in (pinsets or {}).items():
        pins[f'pinset:{k}'] = dict(v)
    probs = []
    for src, box in items:
        src = os.path.abspath(src)
        if not os.path.isfile(src) or os.path.islink(src):
            probs.append(f'{box}: the source is not a regular file')
            continue
        for why in r3a_name_problems(box) + r3a_name_problems(src):
            probs.append(f'{BG.label(box)}: {why}')
        sha = sha256_file(src)
        if box.startswith('code/'):
            rel = box[len('code/'):]
            if os.path.realpath(src) != os.path.realpath(os.path.join(repo, rel)):
                probs.append(f'{box}: a code file ships from its own repository path')
            pins['git'][box] = git_sha(rel)
        plan.append({'box': box, 'sha256': sha, 'src': src})
        srcs[box] = src
    if probs:
        raise BoxError(f'bundle {name} refused:\n  ' + '\n  '.join(probs))
    v = BG.check_plan(plan, rules or l1a_rules(role), GUARD_ROLE[role], pins, lg=lg)
    if not v['ok']:
        raise BoxError(BG.verdict_text(v))
    ok, text = BG.licence_verdict([(e['src'], e['box']) for e in plan], lg=lg)
    if not ok:
        raise LicenceStop(f'bundle {name}: {text}')
    os.makedirs(out_dir, exist_ok=True)
    tar_path = os.path.join(out_dir, f'{name}.tar')
    sums_path = os.path.join(out_dir, f'{name}.sha256')
    for p in (tar_path, sums_path):
        if os.path.lexists(p):
            raise BoxError(f'{p} exists: a bundle is built once (a new name for a new bundle)')
    with tarfile.open(tar_path + '.tmp', 'w', format=tarfile.PAX_FORMAT) as tf:
        for e in sorted(plan, key=lambda x: x['box']):
            with open(e['src'], 'rb') as f:
                data = f.read()
            if sha256_bytes(data) != e['sha256']:
                raise BoxError(f'{BG.label(e["box"])} changed while the bundle was built')
            tf.addfile(_ti(e['box'], len(data)), io.BytesIO(data))
    os.replace(tar_path + '.tmp', tar_path)
    with open(sums_path, 'w') as f:
        f.write(BG.sums_text({e['box']: e['sha256'] for e in plan}))
    ok, text = BG.licence_verdict([(tar_path, f'{name}.tar'), (sums_path, f'{name}.sha256')], lg=lg)
    if not ok:
        raise LicenceStop(f'bundle {name} (the tar): {text}')
    bad = tar_member_problems(tar_path)
    if bad:
        raise BoxError(f'bundle {name}: {bad[:5]}')
    desc = {'format': 'l1a_bundle_v1', 'name': name, 'role': role, 'kind': kind, 'tar': tar_path,
            'tar_sha256': sha256_file(tar_path), 'sums': sums_path, 'sums_sha256': sha256_file(sums_path),
            'files': len(plan), 'tops': sorted({e['box'].split('/', 1)[0] for e in plan}),
            'difflocks_derived': dl, 'rulings': dict(rulings or {}), 'built_utc': utc()}
    with open(os.path.join(out_dir, f'{name}.json'), 'w') as f:
        json.dump(desc, f, indent=1, sort_keys=True)
    return desc


def tools_items(repo=REPO):
    """L1a's own box tools as bundle items."""
    return [(os.path.join(repo, 'runner', n), f'code/runner/{n}') for n in TOOLS]


# ------------------------------------------------------------------------------------------------ config
class Config:
    """Where a round keeps its files and how it reaches Vast. The CLI uses the defaults only; tests build their own."""

    def __init__(self, home=None, data_root=None, d_root=None, vastbox=None, python=None, ssh_key=None, box_w=None,
                 box_python=None, timer_root=None, cgroup_root=None, stops=None, credit=None, adopt_running=None,
                 clock=None, sleep=None, poll_s=60, git_sha=None, lg=None, m1_box=None, m1_stage=None, ssh_argv=None,
                 repo=None, probe=None, netlock=None, m1_w=None, env_mnt=None):
        self.home = os.path.abspath(home or DEFAULT_HOME)
        self.data_root = os.path.abspath(data_root or DEFAULT_DATA)
        self.d_root = d_root or D_ROOT
        self.vastbox = vastbox or VASTBOX
        self.python = python or sys.executable
        self.ssh_key = ssh_key or SSH_KEY
        self.box_w = box_w or BOX_W
        self.box_python = box_python or BOX_PY
        self.timer_root = timer_root or TIMER_ROOT
        self.cgroup_root = cgroup_root or CGROUP_ROOT
        self.stops = stops or ST.StopStore()
        self.credit = credit or self.vast_credit
        self.adopt_running = adopt_running or pending_adopt
        self.clock = clock or time.time
        self.sleep = sleep or time.sleep
        self.poll_s = poll_s
        self.git_sha = git_sha
        self.lg = lg
        self.m1_box = m1_box or M1_BOX
        self.m1_stage = m1_stage or M1_STAGE
        self.m1_w = m1_w or M1_W
        self.probe = probe or PROBE                 # the probe text sent inline (tests: a copy with planted answers)
        self.netlock = netlock or NETLOCK           # patch 4 v2, S1: box_netlock.py, its self-test sent inline in check
        self.env_mnt = env_mnt or MNT_D             # patch 5: link_env's mount root (a fake root in tests)
        self.ssh_argv = ssh_argv
        self.repo = repo or REPO
        for p in (self.home, self.data_root):
            if inside(p, REPO):
                raise BoxError(f'{p} is inside the repository')
        if inside(self.data_root, self.home) or inside(self.home, self.data_root):
            raise BoxError('the round journals (ext4) and the box data (D:) live apart')

    def vast_credit(self, env=None):
        """The Vast credit in USD through bench/vastbox.py's api() loaded by path (its key handling; the key is never
        read or printed here). Only 'credit' is read; None when it cannot be read."""
        saved = {k: os.environ.get(k) for k in ('VASTBOX_STATE', 'VASTBOX_LOG', 'VASTBOX_JOURNAL')}
        try:
            os.environ.update(env or {})
            vb = _load('l1a_vastbox_credit', self.vastbox)
            r = vb.api('GET', '/users/current/')
            c = r.get('credit') if isinstance(r, dict) else None
            return None if c is None else round(float(c), 2)
        except Exception:                                    # noqa: BLE001 - no detail: it may hold an account field
            return None
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    def d_up(self):
        return os.path.isdir(self.d_root)


def pending_adopt():
    """Any running `vastbox.py adopt` (a leftover one deletes the next box). Reads /proc; never matches itself."""
    me, out = os.getpid(), []
    for d in os.listdir('/proc'):
        if not d.isdigit() or int(d) == me:
            continue
        try:
            with open(f'/proc/{d}/cmdline', 'rb') as f:
                args = [a.decode('utf-8', 'replace') for a in f.read().split(b'\0') if a]
        except OSError:
            continue
        if any(a.endswith('vastbox.py') for a in args) and 'adopt' in args:
            out.append(f'{d}: {" ".join(args)[:200]}')
    return '; '.join(out)


def watchdog_of(pid, iid, vast_label=None):
    """vastbox.watchdog_of: pid runs bench/vast_watchdog.py for instance iid (and its Vast label, when given)."""
    try:
        with open(f'/proc/{int(pid)}/cmdline', 'rb') as f:
            args = f.read().split(b'\0')
    except (OSError, ValueError, TypeError, OverflowError):
        return False
    for k, x in enumerate(args):
        if x.endswith(b'vast_watchdog.py'):
            rest = args[k + 1:]
            return rest[:1] == [str(int(iid)).encode()] and (not vast_label or rest[3:4] == [str(vast_label).encode()])
    return False


def read_json(path, default=None):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


TORN = 'torn_line'                         # the record that closes a torn line (append_jsonl)


def read_jsonl(path):
    """(records, notes) of a JSON-lines journal. A line that does not parse as a JSON object is dropped and reported
    (notes) when it is the file's last line with no newline (a write cut short by a crash), or when the next line is
    the 'torn_line' record that closed it (append_jsonl); any other bad line raises BoxError (not a crash: damage)."""
    with open(path, 'rb') as f:
        data = f.read()
    lines = data.split(b'\n')
    out, notes, bad = [], [], {}
    for i, raw in enumerate(lines):
        if not raw.strip():
            continue
        try:
            rec = json.loads(raw)
        except ValueError:
            rec = None
        if not isinstance(rec, dict):
            if i == len(lines) - 1:                        # no newline after it: the last write was cut
                notes.append(f'{os.path.basename(path)}: a torn last line ({len(raw)} bytes) was dropped')
            else:
                bad[i] = len(raw)
            continue
        if rec.get('ev') == TORN and rec.get('line') in bad:
            notes.append(f'{os.path.basename(path)}: a torn line #{rec["line"]} ({bad.pop(rec["line"])} bytes) was '
                         'dropped')
        if bad:
            raise BoxError(f'{path}: line #{min(bad)} is not a JSON object (and no crash left it): the journal is '
                           'damaged')
        out.append(rec)
    if bad:
        raise BoxError(f'{path}: line #{min(bad)} is not a JSON object (and no crash left it): the journal is damaged')
    return out, notes


def append_jsonl(path, rec):
    """Append one record as a line (O_APPEND, fsynced) and return the bytes written. A file whose last line was torn
    by a crash (no newline at its end) first gets a newline and a 'torn_line' record naming that line, so the next
    read drops it and keeps every later record."""
    line = (json.dumps(rec, sort_keys=True, default=str) + '\n').encode()
    fd = os.open(path, os.O_RDWR | os.O_APPEND | os.O_CREAT, 0o600)
    try:
        size = os.fstat(fd).st_size
        if size and os.pread(fd, 1, size - 1) != b'\n':
            whole = os.pread(fd, size, 0)
            torn = {'ev': TORN, 'line': whole.count(b'\n'), 'bytes': size - (whole.rfind(b'\n') + 1)}
            line = b'\n' + (json.dumps(torn, sort_keys=True) + '\n').encode() + line
        os.write(fd, line)
        os.fsync(fd)
    finally:
        os.close(fd)
    return line


def vb_journal(path):
    """bench/vastbox.py's read_journal and open_markers of one vastbox journal, forked (never imported: G28; a test
    checks they agree with vastbox's own): ({box id: {'id', 'status'}}, {create_call: open uncertain_create marker}).
    status: open (no end yet), deleted (confirmed) or UNCONFIRMED. Raises OSError or UnicodeDecodeError when the file
    exists but cannot be read (the caller reports it)."""
    boxes, marks = {}, {}
    try:
        with open(path) as f:
            lines = f.read().splitlines()
    except FileNotFoundError:
        return boxes, marks
    for line in lines:
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if not isinstance(r, dict):
            continue
        ev = r.get('event')
        if ev == 'uncertain_create':
            marks[r.get('create_call')] = r
        elif ev == 'uncertain_cleared':
            marks.pop(r.get('create_call'), None)
        try:
            iid = int(r['id'])
        except (ValueError, KeyError, TypeError):
            continue
        b = boxes.setdefault(iid, {'id': iid, 'status': 'open'})
        if ev in ('deleted', 'delete_unconfirmed'):
            b['status'] = 'deleted' if ev == 'deleted' else 'UNCONFIRMED'
    return boxes, marks


_SESSIONS = {'n': 0, 'old': None}          # the SIGTERM handler is installed while any session() is open


# ------------------------------------------------------------------------------------------------ the round
class BoxRound:
    """One box from rent to teardown. Use BoxRound.open (new) or BoxRound.load (an existing round)."""

    def __init__(self, cfg, round_id):
        self.cfg, self.round_id = cfg, round_id
        self.dir = os.path.join(cfg.home, round_id)
        self.journal_path = os.path.join(self.dir, 'round.jsonl')
        self.data_dir = os.path.join(cfg.data_root, round_id)
        self.events = []
        self.run_id = self.role = None
        self.spec = {}
        self.progress = {'seen': {}, 'progressed': True, 'last_growth': None}
        self.notes = []
        self._sessions = 0
        if os.path.isfile(self.journal_path):
            self.events, self.notes = read_jsonl(self.journal_path)
            for n in self.notes:                              # a torn last line: dropped, reported, teardown works
                print(f'!!! round {round_id}: {n}', file=sys.stderr, flush=True)
        first = self.events[0] if self.events else {}
        if first.get('ev') == 'open':
            self.run_id, self.role = first['run_id'], first['role']
            self.spec = dict(ROLE_SPEC[self.role], **(first.get('spec_over') or {}))
        for e in self.events:                                 # review SHOULD 3: the stall rule across processes
            if e.get('ev') == 'observe':
                self._apply_observe(e.get('job'), e.get('heartbeat'), e.get('counters') or {}, e.get('state'),
                                    e.get('t'))
            elif e.get('ev') == 'tend' and (e.get('decision') or [None])[0] == 'extend':
                self.progress['progressed'] = False

    # ------------------------------------------------------------------ journal
    def log(self, ev, **kw):
        rec = dict(kw, ev=ev, laptop_utc=utc(self.cfg.clock()), at=round(self.cfg.clock(), 3))
        line = append_jsonl(self.journal_path, rec)
        for x in line.split(b'\n'):
            if x.strip():
                self.events.append(json.loads(x))
        if self.cfg.d_up():                                   # the D: mirror; never a reason to stop
            try:
                os.makedirs(self.data_dir, exist_ok=True)
                with open(os.path.join(self.data_dir, 'round.jsonl'), 'ab') as f:
                    f.write(line)
            except OSError:
                pass
        return rec

    def _safe_log(self, ev, **kw):
        """log() that never stops a teardown: a journal that cannot be written is reported on stderr."""
        try:
            return self.log(ev, **kw)
        except OSError as e:
            print(f'!!! round {self.round_id}: the journal line {ev!r} was not written ({type(e).__name__}: {e})',
                  file=sys.stderr, flush=True)
            return None

    def has(self, ev, **match):
        return any(e.get('ev') == ev and all(e.get(k) == v for k, v in match.items()) for e in self.events)

    def last(self, ev):
        for e in reversed(self.events):
            if e.get('ev') == ev:
                return e
        return None

    # ------------------------------------------------------------------ open / load
    @classmethod
    def open(cls, cfg, run_id, role, ruling, spec_over=None):
        if role not in ROLES:
            raise BoxError(f'role {role!r} is not one of {ROLES}')
        _need_ruling(ruling)
        cfg.stops.refuse_if_stopped(run_id)
        probs = global_problems(cfg)
        if probs:
            raise BoxError('a box may be billing unwatched; nothing opened:\n  ' + '\n  '.join(probs))
        over = dict(spec_over or {})
        bad = set(over) - set(ROLE_SPEC[role])
        if bad:
            raise BoxError(f'unknown role settings {sorted(bad)}')
        fixed = sorted(set(over) & set(LOCKED_SPEC_KEYS))
        if fixed:
            raise BoxError(f'{fixed} are the role\'s own (the network lock, patch 4): spec_over cannot set them')
        rid = f'{role}-{datetime.datetime.fromtimestamp(cfg.clock()).strftime("%Y%m%dT%H%M%S")}-{os.urandom(3).hex()}'
        os.makedirs(cfg.home, mode=0o700, exist_ok=True)
        os.makedirs(os.path.join(cfg.home, rid), mode=0o700)
        r = cls(cfg, rid)
        r.run_id, r.role, r.spec = run_id, role, dict(ROLE_SPEC[role], **over)
        r.log('open', round_id=rid, run_id=run_id, role=role, ruling=ruling, spec_over=over, version=VERSION,
              probe_sha256=sha256_file(cfg.probe))
        return r

    @classmethod
    def load(cls, cfg, round_id):
        if not SAFE.fullmatch(str(round_id)) or not os.path.isfile(os.path.join(cfg.home, round_id, 'round.jsonl')):
            raise BoxError(f'no round {round_id!r} in {cfg.home}')
        r = cls(cfg, round_id)
        if r.role is None:
            raise BoxError(f'round {round_id}: its journal does not start with open')
        return r

    # ------------------------------------------------------------------ vastbox
    def vb_env(self):
        return {'VASTBOX_STATE': os.path.join(self.dir, 'vastbox_state.json'),
                'VASTBOX_LOG': os.path.join(self.dir, 'vastbox.log'),
                'VASTBOX_JOURNAL': os.path.join(self.dir, 'vastbox_boxes.jsonl'),
                'VASTBOX_SSH_KEY': self.cfg.ssh_key}

    def state(self):
        return read_json(self.vb_env()['VASTBOX_STATE'], {}) or {}

    def live(self, st=None):
        st = self.state() if st is None else st
        return bool(st.get('id')) and not st.get('deleted')

    def _vb(self, args, limit_s=None):
        if args[0] not in VB_VERBS:
            raise BoxError(f'vastbox {args[0]} runs only as a child in its own session (_vb_child)')
        env = dict(os.environ, **self.vb_env())
        need_vastbox(self.cfg.vastbox)
        try:
            p = subprocess.run([self.cfg.python, '-I', self.cfg.vastbox, *args], env=env, capture_output=True,
                               text=True, stdin=subprocess.DEVNULL, timeout=limit_s)
            return p.returncode, (p.stdout or '') + (p.stderr or '')
        except subprocess.TimeoutExpired:
            return 124, f'vastbox {args[0]}: no answer in {limit_s} s'

    def _vb_child(self, args, capture=False, limit_s=None):
        """vastbox create, adopt, delete or sweep as a child in its own session (a Ctrl-C or a SIGTERM of this process
        never reaches it), waited for through SIGINT and SIGTERM: (rc, output, the interrupt that came meanwhile or
        None). No time limit for create, adopt and sweep (never inside `timeout`); limit_s (delete) is a hang guard
        above vastbox's own worst case. capture: its output is returned (else it goes to this process's stdout).
        Forked from e7_box.vb_create; review SHOULD 2 for the delete."""
        if args[0] not in VB_CHILD_VERBS:
            raise BoxError(f'vastbox {args[0]} is not run as a child in its own session')
        need_vastbox(self.cfg.vastbox)
        env = dict(os.environ, **self.vb_env())
        sink = tempfile.TemporaryFile() if capture else None
        stopped = None
        try:
            p = subprocess.Popen([self.cfg.python, '-I', self.cfg.vastbox, *args], env=env, stdin=subprocess.DEVNULL,
                                 stdout=sink, stderr=subprocess.STDOUT if capture else None, start_new_session=True)
            main = threading.current_thread() is threading.main_thread()
            old = signal.signal(signal.SIGTERM, _sigterm_to_interrupt) if main else None
            t_end = None if limit_s is None else time.monotonic() + limit_s
            killed = False
            try:
                while True:
                    try:
                        rc = p.wait(None if t_end is None else max(0.0, t_end - time.monotonic()))
                        break
                    except subprocess.TimeoutExpired:
                        os.killpg(p.pid, signal.SIGKILL)           # its own session: only its own processes
                        killed, t_end = True, None
                    except KeyboardInterrupt as e:
                        stopped = e
                        print(f'interrupted while vastbox {args[0]} (pid {p.pid}) runs: waiting for it to end (a '
                              f'{args[0]} cut short leaves a box billing)', file=sys.stderr, flush=True)
            finally:
                if main:
                    signal.signal(signal.SIGTERM, old)
            if killed:
                rc = 124
            out = ''
            if sink is not None:
                sink.seek(0)
                out = sink.read().decode('utf-8', 'replace')
        finally:
            if sink is not None:
                sink.close()
        return rc, out, stopped

    def _vb_foreground(self, args):
        """vastbox create or adopt in the foreground of this process with no time limit of any kind (_vb_child); an
        interrupt that came meanwhile is raised again once it has ended."""
        if args[0] not in ('create', 'adopt'):
            raise BoxError('only create and adopt run in the foreground path')
        rc, _, stopped = self._vb_child(args)
        if stopped is not None:
            raise stopped
        return rc

    def watchdog_alive(self, st=None):
        st = self.state() if st is None else st
        pid = st.get('watchdog_pid')
        return bool(pid) and watchdog_of(pid, st.get('id'), st.get('vast_label'))

    def _need_live(self):
        st = self.state()
        if not self.live(st):
            raise BoxError(f'round {self.round_id}: no live box recorded')
        if st.get('delete_unconfirmed'):
            raise DeleteUnconfirmed(f'box {st["id"]}: a delete was never confirmed: run teardown again and CHECK THE '
                                    'VAST CONSOLE')
        if not self.watchdog_alive(st):
            raise WatchdogDead(f'box {st["id"]} has no live local watchdog: run `box_round.py watchdog '
                               f'{self.round_id}` from a FOREGROUND call (or teardown); nothing else runs')
        return st

    def _need_open(self):
        self.cfg.stops.refuse_if_stopped(self.run_id)
        if self.has('closed'):
            raise BoxError(f'round {self.round_id} is closed')

    def _need_session(self, step):
        """patch 4, v2 review NIT 2: rent, stage, stage_m1, run and fetch run only inside the round's session()
        (ruling 1: an exception there tears the box down at once)."""
        if not self.in_session():
            raise BoxError(f'round {self.round_id}: {step} runs only inside the round\'s session() (ruling 1); use '
                           '`box_round.py session`, judge_session() or `with rnd.session(ruling):`')

    # ------------------------------------------------------------------ rent
    def rent(self, ruling, gpu=None, max_dph=None, disk=None, min_cpu=None, min_down=None):
        _need_ruling(ruling)
        self._need_open()
        self._need_session('rent')
        if self.has('renting'):
            raise BoxError(f'round {self.round_id} was rented before (resume it, or open a new round)')
        adopt = self.cfg.adopt_running()
        if adopt:
            raise BoxError(f'a vastbox adopt is running ({adopt[:200]}): it would delete the next box; nothing rented')
        probs = global_problems(self.cfg)
        if probs:
            raise BoxError('a box may be billing unwatched; nothing rented:\n  ' + '\n  '.join(probs))
        s = self.spec
        gpu = gpu or s['gpu']
        if not gpu:
            raise BoxError(f'a {self.role} box needs --gpu (no default for this role)')
        if not os.path.isfile(self.cfg.ssh_key):
            raise BoxError(f'the account ssh key {self.cfg.ssh_key} is not a file')
        need_vastbox(self.cfg.vastbox)                   # before anything is logged as renting
        excl = exclude_path(self.cfg)
        credit = self.cfg.credit(self.vb_env())
        args = ['create', '--gpu', gpu, '--max-dph', str(max_dph or s['max_dph']), '--disk', str(disk or s['disk']),
                '--deadline-min', str(DEADLINE_MIN), '--label', LABEL_PREFIX + self.role, '--tries', '1',
                '--min-cpu', str(min_cpu or s['min_cpu']), '--min-down', str(min_down or s['min_down']),
                '--exclude-machines', excl]
        self.log('renting', ruling=ruling, args=args[1:], credit_before=credit)
        rc = self._vb_foreground(args)
        return self._after_create(rc, 'create')

    def resume(self, ruling, max_wait=540):
        """F7: the create was cut (the harness's 10-minute limit): finish it. A recorded box with ssh is checked as
        rented; one without ssh gets `vastbox adopt` in the foreground (refused while another adopt runs)."""
        _need_ruling(ruling)
        self._need_open()
        self._need_session('resume')                     # patch 4 v2, review NIT 3: as rent()
        if not self.has('renting'):
            raise BoxError(f'round {self.round_id} was never rented')
        if self.has('rented'):
            raise BoxError(f'round {self.round_id} is rented already')
        st = self.state()
        if st.get('uncertain_create'):
            raise BoxError(f'the create call was uncertain: run `box_round.py sweep {self.round_id} --ruling TEXT` '
                           '(vastbox sweep with this round\'s VASTBOX_STATE and JOURNAL) and CHECK THE VAST CONSOLE; '
                           'nothing done')
        probs = global_problems(self.cfg, own=self.round_id)   # MUST 1: every round's journal, this one's too
        if probs:
            raise BoxError('a box may be billing unwatched; nothing done:\n  ' + '\n  '.join(probs))
        if not self.live(st):
            self.log('rent_failed', rc=None, why='resume: no live box recorded')
            raise BoxError('no live box is recorded for this round: open a new round')
        if st.get('host'):
            return self._after_create(0, 'resume')
        adopt = self.cfg.adopt_running()
        if adopt:
            raise BoxError(f'another vastbox adopt is running ({adopt[:200]}); nothing done')
        need_vastbox(self.cfg.vastbox)
        self.log('adopting', ruling=ruling, max_wait=max_wait)
        rc = self._vb_foreground(['adopt', '--max-wait', str(int(max_wait))])
        return self._after_create(rc, 'adopt')

    def _after_create(self, rc, how):
        st = self.state()
        if rc != 0:
            self.log('rent_failed', rc=rc, how=how, box=st.get('id'))
            if self.live(st) and not st.get('delete_unconfirmed'):
                self.teardown(f'rent failed ({how} rc {rc})', ruling='the rent failed: delete what it recorded')
            raise BoxError(f'vastbox {how} exited {rc}' + (': a box may be billing (uncertain or unconfirmed): '
                                                           'CHECK THE VAST CONSOLE, then vastbox sweep/boxes'
                                                           if rc == DELETE_UNCONFIRMED_RC else ''))
        if not self.live(st) or not st.get('host'):
            self.log('rent_failed', rc=rc, how=how, box=st.get('id'), why='no live box with ssh recorded')
            raise BoxError(f'vastbox {how} ended without a live box with ssh')
        probs = []
        if not st.get('account_key') or os.path.realpath(st.get('ssh_key') or '') != os.path.realpath(self.cfg.ssh_key):
            probs.append(f'the box was not created with the account key {self.cfg.ssh_key}')
        if not str(st.get('label') or '').startswith(LABEL_PREFIX):
            probs.append(f'label {st.get("label")!r} is not {LABEL_PREFIX}<role>')
        if probs:
            self.log('rent_refused', why=probs)
            self.teardown('rent refused: ' + '; '.join(probs), ruling='the rent was refused')
            raise BoxError('; '.join(probs))
        rec = {k: st.get(k) for k in ('id', 'dph', 'dph_kind', 'offer', 'machine_id', 'host_id', 'created_at',
                                      'deadline', 'vast_label', 'label')}
        self.log('rented', how=how, watchdog=self.watchdog_alive(st), **rec)
        if not self.watchdog_alive(st):
            raise WatchdogDead(f'box {st["id"]} is up but its local watchdog is not running: run `box_round.py '
                               f'watchdog {self.round_id}` from a FOREGROUND call')
        print(f'RENTED box {st["id"]}: live USD {float(st.get("dph") or 0):.3f}/h ({st.get("dph_kind")}); deadline in '
              f'{(float(st["deadline"]) - self.cfg.clock()) / 60:.0f} min', flush=True)
        return rec

    # ------------------------------------------------------------------ box commands
    def ssh(self, cmd, timeout=600):
        why = command_problem(cmd)
        if why:
            raise BoxError(why)
        self._need_live()
        return self._vb(['ssh', cmd, '--timeout', str(int(timeout))], int(timeout) + 60)

    def probe(self, mode, *args, python=None, unset=(), sets=(), timeout=PROBE_TIMEOUT_S):
        with open(self.cfg.probe, encoding='utf-8') as f:
            src = f.read()
        pre = env_prefix(unset, sets)
        cmd = ' '.join(x for x in (pre, shlex.quote(python or self.cfg.box_python), '-I', '-B', '-c',
                                   shlex.quote(src), shlex.quote(mode), *[shlex.quote(str(a)) for a in args]) if x)
        rc, out = self.ssh(cmd, timeout)
        rec = parse_probe(out, mode)
        return rc, rec

    # ------------------------------------------------------------------ check
    def check(self, ruling, regime_python=None, blender_python=None, runtime=None):
        _need_ruling(ruling)
        self._need_open()
        if not self.has('rented'):
            raise BoxError('rent first')
        if self.has('checked'):
            raise BoxError('this box is checked already')
        st = self._need_live()
        s = self.spec
        if s['regime'] == 'native' and not regime_python:
            raise BoxError(f'a {self.role} box is checked under its pinned interpreter: --regime-python')
        if s['blender'] and not blender_python:
            raise BoxError('a server box needs --blender-python (Blender\'s numpy regime)')
        self.log('checking', ruling=ruling)
        try:
            return self._check(st, regime_python, blender_python, runtime)
        except (HostRefused, DeleteUnconfirmed):
            raise                                            # torn down (or tried to the end) already
        except BoxFault as e:                                # ruling 1: the box did not answer: the host's fault
            self.host_refused('BOX_FAULT', [f'check: {e}'[:400]], cause=e)
        except BaseException as e:                           # ruling 1: any other exception tears down too
            self.fail_down('check', e, ruling)
            raise

    def _check(self, st, regime_python, blender_python, runtime):
        s = self.spec
        _, host = self.probe('host')
        hp = host_problems(host)
        self.log('probe', mode='host', rec=host, problems=hp)
        if hp and s['landlock'] == 'refuse':
            self.host_refused('HOST_NO_LANDLOCK', hp)
        _, tim = self.probe('timer', self.cfg.timer_root)
        tp = timer_problems(tim, float(st['deadline']))
        self.log('probe', mode='timer', rec=tim, problems=tp)
        if tp:
            self.host_refused('TIMER_NOT_ARMED', tp)
        _, cg = self.probe('cgroup', self.cfg.cgroup_root)
        cpus, workers = workers_of(cg)
        self.log('probe', mode='cgroup', rec=cg, cpus=cpus, workers=workers)
        if cpus is None and s['quota'] == 'refuse':
            self.host_refused('NO_CPU_QUOTA', [f'cpu.max has no quota: a {self.role} job\'s process count cannot be '
                                               'set (never from nproc)'])
        gpu = self.gpu_facts()
        self.log('probe', mode='gpu', rec=gpu)
        if s['gpu_min_mib'] and (gpu.get('mib') or 0) < s['gpu_min_mib']:
            self.host_refused('GPU_TOO_SMALL', [f'GPU {gpu.get("name")} has {gpu.get("mib")} MiB, under '
                                                f'{s["gpu_min_mib"]}'])
        if runtime is not None:
            if runtime.get('kind') != 'runtime':
                raise BoxError('check() stages only a runtime bundle (the pinned interpreter); data waits for checked')
            self._stage_bundle(runtime)
        unset, sets = declared_env(self.role)
        py = regime_python or self.cfg.box_python
        if s['net'] == 'unix':                           # patch 4 v2, review S1: the lock must hold on this host
            self._netlock_check(py, unset, sets)
        _, reg = self.probe('regime', python=py, unset=unset, sets=sets, timeout=REGIME_TIMEOUT_S)
        rp = regime_problems(reg) if s['regime'] == 'native' else []
        self.log('probe', mode='regime', rec=reg, problems=rp, declared={'unset': list(unset), 'set': list(sets)})
        if rp:
            self.host_refused('REGIME_MISMATCH', rp)
        if s['blender']:
            _, breg = self.probe('regime', python=blender_python, unset=unset, sets=sets, timeout=REGIME_TIMEOUT_S)
            bp = blender_problems(breg)
            self.log('probe', mode='blender_regime', rec=breg, problems=bp)
            if bp:
                self.host_refused('REGIME_MISMATCH', bp)
        _, gm = self.probe('gemm', python=py, unset=unset, sets=sets, timeout=3600)
        gp = gemm_problems(gm)
        self.log('probe', mode='gemm', rec={k: gm.get(k) for k in ('shapes', 'crashes', 'bad', 'env', 'python')},
                 problems=gp)
        if gp:
            self.host_refused('GEMM_CRASH', gp)
        rec = {'cpus': cpus, 'workers': workers, 'landlock_abi': host.get('landlock_abi'), 'kernel': host.get('kernel'),
               'host_record_only': hp, 'core': (reg.get('blas') or {}).get('core'), 'gpu': gpu,
               'cap_eff': host.get('cap_eff'), 'unshare_rn': host.get('unshare_rn')}     # ruling (c): record only
        self.log('checked', **rec)
        return rec

    def _netlock_check(self, py, unset, sets):
        """patch 4 v2, review S1: box_netlock.py --self-test, sent inline the way the probes are, under the role's
        declared environment and the jobs' interpreter. A host whose container refuses no_new_privs, seccomp(2) or
        TSYNC (a custom profile, gVisor), or whose self-test child is not locked, is refused here (NETLOCK_REFUSED:
        torn down, excluded), before any data goes up, instead of stopping the run at its first locked job. No
        answer at all (ssh: rc 124 or 255 without the report) is a BoxFault, as a probe's."""
        with open(self.cfg.netlock, encoding='utf-8') as f:
            src = f.read()
        cmd = ' '.join(x for x in (env_prefix(unset, sets), shlex.quote(py), '-I', '-B', '-c', shlex.quote(src),
                                   '--self-test') if x)
        rc, out = self.ssh(cmd, PROBE_TIMEOUT_S)
        marks = [x for x in (out or '').splitlines() if x.startswith('@@NETLOCK@@ ')]
        last = marks[-1] if marks else ''
        self.log('probe', mode='netlock', rec={'rc': rc, 'python': py, 'report': last[:3000]})
        if not marks and rc in (124, 255):
            raise BoxFault(f'the netlock self-test gave no answer (rc {rc}): {(out or "").strip()[-300:]}')
        if rc != 0 or not last.startswith('@@NETLOCK@@ locked '):
            self.host_refused('NETLOCK_REFUSED', [f'box_netlock --self-test exited {rc}: '
                                                  f'{(last or (out or "").strip())[-300:]}'])

    def gpu_facts(self):
        rc, out = self.ssh('nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader,nounits '
                           '2>/dev/null | head -1; echo @@GPU_DONE@@', 120)
        line = out.split('@@GPU_DONE@@')[0].strip().splitlines()[-1:] if '@@GPU_DONE@@' in out else []
        f = [x.strip() for x in line[0].split(',')] if line else []
        try:
            return {'name': f[0], 'mib': int(float(f[1])), 'driver': f[2] if len(f) > 2 else None}
        except (IndexError, ValueError):
            return {'name': None, 'mib': None, 'driver': None}

    def host_refused(self, category, problems, cause=None):
        """Teardown first (review SHOULD 1), then the exclude entry; HostRefused. A failed exclude write never skips
        the teardown, and a DeleteUnconfirmed (or an interrupt) of the teardown is raised, never replaced."""
        st = self.state()
        self._safe_log('host_refused', category=category, problems=problems, machine_id=st.get('machine_id'))
        notes = self.down(f'host refused: {category}', 'a refused host is deleted at once',
                          exclude=(category, problems), cause=cause)
        e = HostRefused(f'{category}: ' + '; '.join(problems) + ''.join(f' [{n}]' for n in notes))
        if cause is not None:
            raise e from cause
        raise e

    def down(self, reason, ruling, exclude=None, cause=None):
        """Ruling 1 and review SHOULD 1: teardown FIRST; then, when exclude=(category, problems), the host's exclude
        entry. Whatever the exclude write does, an exception of the teardown (DeleteUnconfirmed, an interrupt) is
        raised afterwards, never replaced (cause: the exception that led here, kept as its context). Returns notes on
        what failed after a confirmed teardown."""
        st = self.state()
        err, notes = None, []
        try:
            if self.live(st) or not self.has('closed'):
                self.teardown(reason, ruling)
        except BaseException as e:
            err = e
        if exclude is not None:
            try:
                if not add_exclude(self.cfg, st.get('machine_id'), exclude[0], exclude[1], st.get('id')):
                    notes.append(f'machine {st.get("machine_id")} was on the exclude list already, or has no id')
            except Exception as e:                           # noqa: BLE001 - reported; the teardown already ran
                notes.append(f'the exclude list was not written ({type(e).__name__}: {e})')
                print(f'!!! round {self.round_id}: machine {st.get("machine_id")} NOT EXCLUDED: {notes[-1]} !!!',
                      file=sys.stderr, flush=True)
        if err is not None:
            for n in notes:
                err.add_note(n)
            if cause is not None and err.__context__ is None:
                err.__context__ = cause
            raise err
        return notes

    def fail_down(self, step, e, ruling):
        """Ruling 1: an exception at a step tears the box down (teardown first); the host is excluded when the box
        is at fault (BoxFault). The caller raises e again; a DeleteUnconfirmed of the teardown is raised instead."""
        self._safe_log('step_failed', step=step, error=type(e).__name__, why=str(e)[-300:],
                       host_fault=isinstance(e, BoxFault))
        ex = (EXCLUDE_FAULT, [f'{step}: {e}'[:400]]) if isinstance(e, BoxFault) else None
        if self.live() or not self.has('closed'):
            self.down(f'{step} failed: {type(e).__name__}', ruling, exclude=ex, cause=e)

    # ------------------------------------------------------------------ stage
    def stage(self, desc, ruling):
        _need_ruling(ruling)
        self._need_open()
        self._need_session('stage')
        if not self.has('checked'):
            raise BoxError('no data before the checks pass (check first; only a runtime bundle goes up in check)')
        self._need_live()
        return self._stage_bundle(desc, ruling)

    def _stage_bundle(self, desc, ruling=None):
        name = desc.get('name')
        if desc.get('format') != 'l1a_bundle_v1' or not SAFE.fullmatch(str(name)):
            raise BoxError('not an l1a bundle descriptor')
        if name == M1_BUNDLE:                            # patch 6: only stage_m1 stages the m1 stage
            raise BoxError(f'a bundle may not be named {M1_BUNDLE}: the m1 stage goes up through stage_m1 only')
        if desc.get('role') != self.role:
            raise BoxError(f'bundle {name} is for a {desc.get("role")} box, this is a {self.role} box')
        if self.has('staged', name=name):
            raise BoxError(f'bundle {name} is on this box already')
        if desc.get('difflocks_derived') and any(not (desc.get('rulings') or {}).get(x)
                                                 for x in desc['difflocks_derived']):
            raise BoxError(f'bundle {name}: a DiffLocks-derived number has no ruling')
        for k in ('tar', 'sums'):
            if sha256_file(desc[k]) != desc[f'{k}_sha256']:
                raise BoxError(f'bundle {name}: its {k} changed after it was checked: nothing is sent')
        bad = tar_member_problems(desc['tar']) + [w for w in r3a_name_problems(desc['tar'])]
        if bad:
            raise BoxError(f'bundle {name}: {bad[:5]}')
        if name == TOOLS_BUNDLE:
            bad = self.tools_problems(desc['tar'])
            if bad:
                raise BoxError(f'bundle {name} is not this laptop\'s box tools at HEAD (a stale l1a_tools would run '
                               'jobs through an old box_job that ignores --net, --root and --status-return): '
                               + '; '.join(bad[:6]))
        BG = bundle_guard()
        ok, text = BG.licence_verdict([(desc['tar'], f'{name}.tar'), (desc['sums'], f'{name}.sha256')],
                                      lg=self.cfg.lg)
        if not ok:
            self.licence_stop(name, text)
        W = self.cfg.box_w
        rc, out = self.ssh(f'mkdir -p {W}/upload {W}/b {W}/sums {W}/jobs {W}/out', 60)
        if rc != 0:
            raise BoxFault(f'the box folders could not be made: {out.strip()[-200:]}')
        for local, remote in ((desc['sums'], f'{W}/sums/{name}.sha256'), (desc['tar'], f'{W}/upload/{name}.tar')):
            self._put(local, remote, name)
        unpack = (f'set -e; cd {W}/upload; h=$(sha256sum {name}.tar | cut -c1-64); '
                  f'if [ "$h" != {desc["tar_sha256"]} ]; then rm -f {name}.tar; echo UPLOAD_BAD; exit 1; fi; '
                  f'h2=$(sha256sum {W}/sums/{name}.sha256 | cut -c1-64); '
                  f'if [ "$h2" != {desc["sums_sha256"]} ]; then echo SUMS_BAD; exit 1; fi; '
                  f'mkdir {W}/b/{name}; tar xf {name}.tar -C {W}/b/{name} --no-same-owner --no-same-permissions; '
                  f'rm -f {name}.tar; echo UPLOAD_OK')
        rc, out = self.ssh(unpack, 1800)
        if rc != 0 or 'UPLOAD_OK' not in out:
            raise BoxFault(f'bundle {name}: the box refused the upload: {out.strip()[-300:]}')
        _, sums = self.probe('sums', f'{W}/b/{name}', f'{W}/sums/{name}.sha256', *desc['tops'], timeout=1800)
        if sums.get('n_problems') != 0 or sums.get('files') != desc['files']:
            raise BoxFault(f'bundle {name}: the box-side check failed: {sums.get("problems")}')
        self.log('staged', name=name, kind=desc.get('kind'), tar_sha256=desc['tar_sha256'], files=desc['files'],
                 box_dir=f'{W}/b/{name}', ruling=ruling)
        return {'name': name, 'files': desc['files'], 'box_dir': f'{W}/b/{name}'}

    def tools_problems(self, tar_path):
        """patch 4 v2, review M1 (a): why a tar is not L1a's box tools as committed at the laptop's HEAD now: its
        files must be exactly code/runner/<TOOLS>, and each one's sha256 must be its git blob's at HEAD
        (git_blob_sha256; cfg.git_sha in tests)."""
        git_sha = self.cfg.git_sha or (lambda rel: git_blob_sha256(rel, self.cfg.repo))
        want = {f'code/runner/{n}' for n in TOOLS}
        got, out = {}, []
        with tarfile.open(tar_path) as tf:
            for m in tf.getmembers():
                if not m.isfile():
                    out.append(f'{m.name}: not a regular file')
                    continue
                got[m.name] = sha256_bytes(tf.extractfile(m).read())
        out += [f'{n}: not one of the box tools' for n in sorted(set(got) - want)]
        out += [f'{n}: missing' for n in sorted(want - set(got))]
        for n in sorted(want & set(got)):
            head = git_sha(n[len('code/'):])
            if head is None or got[n] != head:
                out.append(f'{n}: sha256 {got[n][:12]} is not HEAD\'s ({str(head)[:12]})')
        return out

    def _put(self, local, remote, what):
        rc, out = self._vb(['put', local, remote], 4 * 3600)
        if rc == LICENCE_REFUSED_RC:
            self.licence_stop(what, out.strip()[-600:])
        if rc != 0:
            raise BoxError(f'vastbox put of {os.path.basename(local)} failed (rc {rc}): {out.strip()[-300:]}; the box '
                           'stays up to its deadline (retry the stage, or teardown)')
        self.log('put', local=local, remote=remote, sha256=sha256_file(local))

    def licence_stop(self, what, text):
        """must 4: a licence refusal stops the run at once: teardown FIRST (review SHOULD 1), then the stop record
        (kind 'licence'); no retry. A stop record that cannot be written never skips the teardown (LicenceStop says so);
        a DeleteUnconfirmed (or an interrupt) of the teardown is raised, never replaced by LicenceStop."""
        rec = {'run_id': self.run_id, 'kind': 'licence', 'round_id': self.round_id, 'what': str(what),
               'laptop_utc': utc(self.cfg.clock())}
        self._safe_log('licence_stop', what=str(what), text=str(text)[-2000:])
        err = werr = None
        try:
            self.teardown('licence refusal', ruling='must 4: a licence refusal stops the run')
        except BaseException as e:
            err = e
        try:
            res = self.cfg.stops.write(self.run_id, rec)
            self._safe_log('licence_stop_recorded', stop=res)
        except Exception as e:                               # noqa: BLE001 - reported; the teardown already ran
            werr = e
            print(f'!!! run {self.run_id}: the licence stop record was NOT written ({type(e).__name__}: {e}) !!!',
                  file=sys.stderr, flush=True)
        msg = f'licence refusal of {what}: the run {self.run_id} is stopped (no retry)'
        if err is not None:
            err.add_note(msg + (f'; its stop record was not written ({type(werr).__name__})' if werr else ''))
            raise err
        stop = LicenceStop(msg + (f'; ITS STOP RECORD WAS NOT WRITTEN ({type(werr).__name__}: {werr})' if werr else '')
                           + f'\n{text}')
        if werr is not None:
            raise stop from werr
        raise stop

    def stage_m1(self, ruling):
        """A server bundle through scene_server/tests/m1_box_v2.py (push, then verify) with this round's vastbox
        files (M1V2_VASTBOX_*): its own stage (m1_box_v2.STAGE, staged and checked by m1_box_v2 under its PREREG).
        The stage's upload names and its tars' member names pass R3A_DENY here first."""
        _need_ruling(ruling)
        self._need_open()
        self._need_session('stage_m1')
        if not self.spec['blender']:
            raise BoxError('m1_box_v2 bundles go to server and eval boxes only')
        if not self.has('checked'):
            raise BoxError('no data before the checks pass')
        self._need_live()
        sd = self.cfg.m1_stage
        rec = read_json(os.path.join(sd, 'stage.json'), {}) or {}
        bad = []
        for u in (rec.get('uploads') or {}):
            p = os.path.join(sd, u)
            bad += [f'{u}: {w}' for w in r3a_name_problems(u)]
            if u.endswith('.tar') and os.path.isfile(p):
                bad += [f'{u}: {w}' for w in tar_member_problems(p)]
        if bad:
            raise BoxError('the m1 stage holds names R3a never ships: ' + '; '.join(bad[:5]))
        env = dict(os.environ, M1V2_VASTBOX_STATE=self.vb_env()['VASTBOX_STATE'],
                   M1V2_VASTBOX_LOG=self.vb_env()['VASTBOX_LOG'], M1V2_VASTBOX_JOURNAL=self.vb_env()['VASTBOX_JOURNAL'],
                   VASTBOX_SSH_KEY=self.cfg.ssh_key)
        out = ''
        for verb in ('push', 'verify'):
            p = subprocess.run([self.cfg.python, '-I', '-B', self.cfg.m1_box, verb, '--ruling', ruling], env=env,
                               capture_output=True, text=True, stdin=subprocess.DEVNULL)
            out = (p.stdout or '') + (p.stderr or '')
            if p.returncode == LICENCE_REFUSED_RC:
                self.licence_stop(f'm1_box_v2 {verb}', out[-600:])
            if p.returncode != 0:
                raise BoxError(f'm1_box_v2 {verb} failed (rc {p.returncode}): {out.strip()[-400:]}')
        self.log('staged', name='m1_box_v2', kind='m1', ruling=ruling, tail=out.strip()[-200:])
        return out

    # ------------------------------------------------------------------ run
    def run(self, job, bundle, entry, args=(), ruling=None, env=None, records_stop=True, net=None):
        """Start ENTRY (FILE.py:FUNC inside a staged bundle) through box_job.py, detached, under the role's declared
        environment plus CHARGEN_BOX_CPUS / CHARGEN_BOX_WORKERS / BLENDER_THREADS. records_stop: a planned stop or a
        crash of this job writes the run's stop record (the run's own job); False for a helper job such as the judge
        box's setup, whose failure ends the round, not the run. net (patch 4): None = the role's ('unix' on a server
        box: the job's whole tree under the network lock); 'open' on a locked role only for an entry in
        NET_OPEN_ALLOW, before any locked job has started on this box (journalled). ENTRY lies under the bundle's
        code/ tree, and the job's working folder is that tree's root, <W>/b/<bundle>/code (box_job --root; patch 4:
        the tree that holds runner/ and r1_codeact/); box_job sets $CHARGEN_BOX_BUNDLE = <W>/b/<bundle>. An ARG that
        names data/ or has a .. component in any piece split on = : , @ (or an env value that does) is refused
        (relative_arg_problem; patch 4 v2, NIT 1). Patch 5: the m1 stage
        (bundle M1_BUNDLE) runs from its own folder, cfg.m1_w (bundle_root); on a Blender box with the m1 stage no job
        but the converter step and the allowlisted open one starts before the converter step has ended done, nor
        before an HDRI fetch with one full --out has ended done there (hdri_out: MH_ENV_HDRI_DIRS is always set; the
        coordinator, 17 Nov evening), and every job gets round_env()."""
        _need_ruling(ruling)
        self._need_open()
        self._need_session('run')
        if not SAFE.fullmatch(str(job)) or self.has('run', job=job):
            raise BoxError(f'job {job!r}: not a safe name, or it ran on this box already')
        if not self.has('staged', name=bundle) or not self.has('staged', name='l1a_tools'):
            raise BoxError(f'stage {bundle!r} and l1a_tools first')
        conv = (job, bundle, entry) == (CONVERTER_JOB, M1_BUNDLE, CONVERTER_ENTRY)
        if (job == CONVERTER_JOB or entry == CONVERTER_ENTRY) and not conv:
            raise BoxError(f'job {job}: the converter step is {CONVERTER_JOB!r} = {M1_BUNDLE}:{CONVERTER_ENTRY} only '
                           '(install_converter)')
        if self.m1_gated() and not conv and entry not in NET_OPEN_ALLOW and \
                not self.has('job_end', job=CONVERTER_JOB, state='done'):
            raise BoxError(f'job {job}: on a {self.role} box with the m1 stage no job starts before the converter step '
                           'has ended done (install_converter: the converter and the mh01 template, checked in '
                           'headless Blender)')
        if self.m1_gated() and not conv and entry not in NET_OPEN_ALLOW and not self.hdri_out():
            raise BoxError(f'job {job}: on a {self.role} box with the m1 stage no job starts before an HDRI fetch '
                           f'({HDRI_FETCH_ENTRY}, one full --out) has ended done on this box: MH_ENV_HDRI_DIRS '
                           'would be unset')
        why = entry_problem(entry)
        if why:
            raise BoxError(why)
        path, _, func = str(entry).rpartition(':')
        bad = env_problems(self.role, env)
        if bad:
            raise BoxError(f'job {job}: run(env) refused: ' + '; '.join(bad))
        rel = [w for w in (relative_arg_problem(a) for a in list(args) + list((env or {}).values())) if w]
        if rel:
            raise BoxError(f'job {job}: argument(s) or env value(s) name a path relative to the bundle (data/ or ..): '
                           f'{rel[:3]}; the job runs in {self.bundle_root(bundle)}/code: pass '
                           f'{self.bundle_root(bundle)}/data/... absolute, or build it from $CHARGEN_BOX_BUNDLE')
        jnet, status_return = self.job_net(job, entry, net)
        self._need_live()
        chk = self.last('checked') or {}
        W = self.cfg.box_w
        unset, sets = declared_env(self.role)
        sets = list(sets) + [('CHARGEN_BOX_CPUS', chk.get('cpus') or ''), ('CHARGEN_BOX_WORKERS', chk.get('workers') or ''),
                             ('BLENDER_THREADS', BLENDER_THREADS)] + self.round_env() + sorted((env or {}).items())
        for k, _ in sets:
            if not re.fullmatch(r'[A-Z][A-Z0-9_]{0,63}', str(k)):
                raise BoxError(f'environment name {k!r}')
        py = self._job_python()
        status = f'{W}/jobs/{job}'
        root = f'{self.bundle_root(bundle)}/code'        # patch 4: every job's working folder (box_job --root)
        cmd = (f'[ -e {status} ] && {{ echo JOB_EXISTS; exit 1; }}; mkdir -p {status}; cd {root}; '
               f'setsid nohup {env_prefix(unset, sets)} {shlex.quote(py)} -I -B {W}/b/l1a_tools/code/runner/box_job.py '
               f'--status {status} --net {jnet} --root {root}{" --status-return" if status_return else ""} '
               f'--entry {shlex.quote(f"{self.bundle_root(bundle)}/{path}:{func}")} -- '
               + ' '.join(shlex.quote(str(a)) for a in args)
               + f' > {W}/jobs/{job}.log 2>&1 < /dev/null & echo $! > {status}/pid; echo LAUNCHED $(cat {status}/pid)')
        rc, out = self.ssh(cmd, 120)
        if rc != 0 or 'LAUNCHED' not in out:
            raise BoxError(f'job {job} did not start: {out.strip()[-300:]}')
        self.log('run', job=job, bundle=bundle, entry=entry, args=[str(a) for a in args], ruling=ruling,
                 records_stop=bool(records_stop), python=py, env={'unset': list(unset), 'set': [list(x) for x in sets]},
                 net=jnet, net_open_allow=entry in NET_OPEN_ALLOW, status_return=bool(status_return), root=root)
        return job

    def job_net(self, job, entry, net):
        """(box_job's --net, --status-return) for one job, or BoxError (patch 4, ruling (A)): a locked role's jobs run
        under the lock; net='open' there only for an entry in NET_OPEN_ALLOW and only while no locked job has started
        on this box; no locked job starts while an open one has not ended (poll it to its end first)."""
        role_net = self.spec['net']
        if role_net not in ('unix', 'open'):
            raise BoxError(f'the {self.role} role has no network setting ({role_net!r})')
        why = net_problem(entry, net)                    # patch 4 v2, S2 (patch 5: 'unix' for the converter)
        if why:
            raise BoxError(f'job {job}: {why}')
        runs = [e for e in self.events if e.get('ev') == 'run']
        if role_net == 'open' and net != 'unix':
            return 'open', bool(NET_OPEN_ALLOW.get(entry, False))
        if net == 'open':
            if any(e.get('net') != 'open' for e in runs):
                raise BoxError(f'job {job}: net=\'open\' only before any locked job (Blender, an episode) has '
                               'started on this box')
            return 'open', NET_OPEN_ALLOW[entry]
        open_left = [e['job'] for e in runs if e.get('net') == 'open' and not self.has('job_end', job=e['job'])]
        if open_left:
            raise BoxError(f'job {job}: the open job(s) {open_left} have not ended: poll them to their end before a '
                           'locked job starts')
        return 'unix', bool(NET_OPEN_ALLOW.get(entry, False))  # patch 6 (NIT 5): a locked fetch keeps --status-return

    def bundle_root(self, bundle):
        """A staged bundle's folder on the box: <W>/b/<bundle>, or the m1 stage's own folder (cfg.m1_w, m1_box_v2.W)
        for M1_BUNDLE (patch 5)."""
        return self.cfg.m1_w if bundle == M1_BUNDLE else f'{self.cfg.box_w}/b/{bundle}'

    def m1_gated(self):
        """A Blender box (server, eval) that holds the m1 stage: the converter step runs before its other jobs and
        they get round_env() (patch 5)."""
        return bool(self.spec['blender']) and self.has('staged', name=M1_BUNDLE)

    def round_env(self):
        """[(key, value)] run() sets for every job on a Blender box with the m1 stage (patch 5): the converter's
        profile, the box run's template (mh:<m1 W>/mh/template/mh01, for P26b's job and P9's command), PS1's part
        folders (M1_PART_ENV) and, once the box's HDRI fetch has ended done, its --out folder (MH_ENV_HDRI_DIRS,
        env_prims' HDRI folders; the coordinator, 17 Nov evening). Nothing on other roles."""
        if not self.m1_gated():
            return []
        out = [('BLENDER_USER_RESOURCES', f'{self.cfg.m1_w}/profile'),
               ('CHARGEN_BOX_TEMPLATE', f'mh:{self.cfg.m1_w}/{M1_TEMPLATE_REL}')]
        out += [(k, f'{self.cfg.m1_w}/{rel}') for k, rel in M1_PART_ENV]   # PS1's part folders (17 Nov evening)
        hd = self.hdri_out()
        return out + ([('MH_ENV_HDRI_DIRS', hd)] if hd else [])

    def hdri_out(self):
        """The --out folder (absolute) of this box's latest HDRI fetch job that ended done, or None (also when that
        job's arguments do not hold exactly one full --out: out_problem)."""
        for e in reversed(self.events):
            if e.get('ev') == 'run' and e.get('entry') == HDRI_FETCH_ENTRY and \
                    self.has('job_end', job=e.get('job'), state='done'):
                return out_arg(e.get('args') or [])
        return None

    def blender_of(self):
        """The Blender binary beside the checked Blender python (<root>/<x.y>/python/bin/python3.N -> <root>/blender),
        or None."""
        for e in reversed(self.events):
            if e.get('ev') == 'probe' and e.get('mode') == 'blender_regime':
                py = str((e.get('rec') or {}).get('executable') or '')
                parts = py.split('/')
                if len(parts) > 5 and py.startswith('/') and parts[-2:-1] == ['bin'] and parts[-3] == 'python' and \
                        re.fullmatch(r'\d+\.\d+', parts[-4]) and re.fullmatch(r'python3(\.\d+)?', parts[-1]):
                    return '/'.join(parts[:-4] + ['blender'])
                return None
        return None

    def link_env(self, ruling):
        """The env link step (patch 5; the coordinator, 17 Nov evening) on a Blender box after stage_m1: on the box,
        two exact links under env_mnt, made with only their missing parent folders and nothing else:
        chargen_data/server_env/hdri_manifest_63f0221a -> <m1 W>/data/env (the env part's folder, PE.HDRI_MANIFEST_DIR)
        and chargen_data/metahuman/p6_regions/redness_regions_v1.json -> <m1 W>/mh/redness/redness_regions_v1.json
        (the redness part's file, skinlib.SIDE_TABLE's default: the scene worker never gets CHARGEN_REDNESS_TABLE).
        Both are checked before either is made. Refused (BoxError), making nothing, when env_mnt is a mount point on
        the box (os.path.ismount: the laptop's D:), when a target is a link or not a real folder / regular file, when
        an existing ancestor of a link is a link, or when a link exists and points elsewhere (a right link is kept).
        Done once per box (journalled 'env_linked')."""
        _need_ruling(ruling)
        self._need_open()
        self._need_session('link_env')
        if not self.spec['blender']:
            raise BoxError(f'the env link is for Blender boxes (server, eval), not {self.role}')
        if not self.has('staged', name=M1_BUNDLE):
            raise BoxError('the env link needs the m1 stage (stage_m1) on the box: its env part is the target')
        if self.has('env_linked'):
            return self.last('env_linked')
        mnt = self.cfg.env_mnt
        want = [(f'{mnt.rstrip("/")}/{HDRI_LINK_REL}', f'{self.cfg.m1_w}/{M1_ENV_REL}', 'dir'),
                (f'{mnt.rstrip("/")}/{REDNESS_LINK_REL}', f'{self.cfg.m1_w}/{REDNESS_REL}', 'file')]
        cmd = ' '.join([shlex.quote(self.cfg.box_python), '-I', '-B', '-c', shlex.quote(ENV_LINK_SRC), shlex.quote(mnt)]
                       + [shlex.quote(x) for t in want for x in t])
        rc, out = self.ssh(cmd, PROBE_TIMEOUT_S)
        marks = [x for x in (out or '').splitlines() if x.startswith('@@ENVLINK@@ ')]
        rec = _json_or_none(marks[-1][len('@@ENVLINK@@ '):]) if marks else None
        if rec is None and rc in (124, 255):
            raise BoxFault(f'the env link step gave no answer (rc {rc}): {(out or "").strip()[-300:]}')
        got = [(x.get('link'), x.get('target')) for x in (rec or {}).get('links') or [] if isinstance(x, dict)] \
            if isinstance(rec, dict) else []
        if rc != 0 or not isinstance(rec, dict) or rec.get('ok') is not True or got != [w[:2] for w in want]:
            self.log('env_link_refused', rc=rc, rec=rec, out=(out or '').strip()[-300:])
            why = (rec or {}).get('why') or (out or '').strip()[-300:]
            raise BoxError(f'the env link step refused (rc {rc}): {why}')
        return self.log('env_linked', links=rec.get('links'), made=rec.get('made'))

    def install_converter(self, ruling, blender=None, max_wait_s=3600):
        """Patch 5: the converter step on a Blender box, after stage_m1 and the allowlisted open job, before every
        other job: m1_box_v2_side.converter_job [m1 W, Blender] through box_job, under the network lock on every role
        (net='unix'), records_stop=False (the box's check, not the run's). It ends done only when the pinned zip is
        installed offline into <m1 W>/profile, ph_addon.enable() works and the mh01 template loads in headless Blender;
        anything else is a refusal at phase 'check' (box_job exit 11): BoxError, so the session tears the box down.
        blender: the Blender binary (default: beside the checked Blender python)."""
        _need_ruling(ruling)
        self._need_open()
        self._need_session('install_converter')
        if not self.spec['blender']:
            raise BoxError(f'the converter step is for Blender boxes (server, eval), not {self.role}')
        if not self.has('staged', name=M1_BUNDLE):
            raise BoxError('stage the m1 bundle first (stage_m1): it holds the converter zip and the template')
        if self.has('job_end', job=CONVERTER_JOB, state='done'):
            return self.last('converter_ok')
        self.link_env(ruling)                            # the coordinator, 17 Nov evening: before the converter
        bl = blender or self.blender_of()
        if not bl or not str(bl).startswith('/') or relative_arg_problem(bl):
            raise BoxError('no Blender binary: check() with --blender-python first, or give blender (absolute)')
        if not self.has('run', job=CONVERTER_JOB):
            self.run(CONVERTER_JOB, M1_BUNDLE, CONVERTER_ENTRY, [self.cfg.m1_w, bl], ruling, records_stop=False,
                     net='unix')
        try:
            res = self.wait_jobs([CONVERTER_JOB], ruling, max_wait_s=max_wait_s)
        except BoxError as e:
            self._safe_log('converter_refused', why=str(e)[-300:])
            if type(e) is not BoxError:                  # patch 6 (review SHOULD 1): a BoxFault (host excluded), a
                raise                                    # CeilingStop or a dead watchdog keeps its class
            raise BoxError(f'the converter and template check refused on this box (phase check; no fallback): '
                           f'{str(e)[-300:]}') from e
        self.log('converter_ok', blender=bl, record=(res[CONVERTER_JOB].get('result') or {}).get('value'))
        return self.last('converter_ok')

    def _job_python(self):
        for e in reversed(self.events):
            if e.get('ev') == 'probe' and e.get('mode') == 'regime':
                return (e.get('rec') or {}).get('executable') or self.cfg.box_python
        return self.cfg.box_python

    def poll(self, job):
        """{'state': 'running' | 'done' | 'planned' | 'crash' | 'dead', ...} of one job. The process is probed BEFORE
        its status files are read: a job seen dead has written all it will write, so a job that ends between the two
        reads is never taken for a dead one. A poll with no answer (the pid probe or the status read: an ssh blip) is
        'unknown': journalled ('poll_unknown') and tried again after UNKNOWN_PAUSE_S; the UNKNOWN_LIMIT-th unknown in a
        row raises BoxFault (patch 4: one blip never ends a round)."""
        if not self.has('run', job=job):
            raise BoxError(f'job {job!r} never ran on this box')
        for n in range(1, UNKNOWN_LIMIT + 1):
            p = self._poll_once(job)
            if p['state'] != 'unknown':
                if n > 1:
                    self.log('poll_answered', job=job, after_unknown=n - 1)
                return p
            self.log('poll_unknown', job=job, n=n, limit=UNKNOWN_LIMIT, why=str(p.get('why'))[-200:])
            if n < UNKNOWN_LIMIT:
                self.cfg.sleep(UNKNOWN_PAUSE_S)
        raise BoxFault(f'job {job}: {UNKNOWN_LIMIT} polls in a row had no answer from the box, {UNKNOWN_PAUSE_S} s '
                       f'apart: {str(p.get("why"))[-200:]}')

    def _poll_once(self, job):
        W = self.cfg.box_w
        status = f'{W}/jobs/{job}'
        try:
            _, pr = self.probe('pid', f'{status}/pid', 'box_job.py', status, timeout=PROBE_TIMEOUT_S)
        except BoxFault as e:                            # no answer: unknown, as a failed status read is
            return {'state': 'unknown', 'why': f'the pid probe: {e}'[:300]}
        cmd = (f'cd {status} && for f in result.json stop.json progress.json heartbeat started.json netlock.json; '
               f'do echo "@@F $f"; cat $f 2>/dev/null; echo; done; echo "@@F end"')
        rc, out = self.ssh(cmd, 120)
        files, cur = {}, None
        for line in out.splitlines():
            if line.startswith('@@F '):
                cur = line[4:].strip()
                files[cur] = ''
            elif cur:
                files[cur] += line + '\n'
        if rc != 0 or 'end' not in files:
            return {'state': 'unknown', 'why': out.strip()[-200:]}
        res = _json_or_none(files.get('result.json'))
        stop = _json_or_none(files.get('stop.json'))
        prog = _json_or_none(files.get('progress.json')) or {}
        hb = (files.get('heartbeat') or '').strip()
        started = _json_or_none(files.get('started.json'))
        lock = _json_or_none(files.get('netlock.json'))
        if isinstance(res, dict) and res.get('state') == 'done':
            state = 'done'
        elif isinstance(stop, dict) and stop.get('kind') in ('planned', 'crash'):
            state = stop['kind']
        elif pr.get('match'):
            state = 'running'
        else:
            state = 'dead'
        run_ev = next(e for e in self.events if e.get('ev') == 'run' and e.get('job') == job)
        bad = launch_problems(run_ev, state, started, lock, stop, hb, self.cfg.box_w)
        if bad:                                          # patch 4 v2, review M1 (b): never read as an outcome
            self.log('launch_mismatch', job=job, state=state, problems=bad)
            raise BoxError(f'job {job}: box_job did not run it as launched (a stale l1a_tools?): ' + '; '.join(bad))
        if state == 'crash' and run_ev.get('net') == 'unix' and lock_refused(stop, lock):
            if not self.has('job_end', job=job):         # patch 4 v2, review S1: the entry never ran: the host's fault
                self.log('job_end', job=job, state=state, stop=None, netlock_refused=True)
            raise BoxFault(f'job {job}: the network lock could not be installed on this host (NETLOCK_REFUSED; the '
                           f'entry never ran, no run stop record): {str(stop.get("message"))[:300]}')
        self.observe(job, hb, prog.get('counters') if isinstance(prog, dict) else None, state)
        out = {'state': state, 'result': res, 'stop': stop, 'heartbeat': hb, 'counters': prog.get('counters')
               if isinstance(prog, dict) else None}
        if state in ('planned', 'crash', 'dead') and not self.has('job_end', job=job):
            if run_ev.get('records_stop', True):
                self.job_stop(job, state, stop)
            else:
                self.log('job_end', job=job, state=state, stop=None)
        if state == 'done' and not self.has('job_end', job=job):
            self.log('job_end', job=job, state='done')
        return out

    def job_stop(self, job, state, stop):
        """must 2 and 6: a planned stop or a crash of the run's job writes the run's stop record."""
        kind = 'planned' if state == 'planned' else 'crash'
        rec = {'run_id': self.run_id, 'kind': kind, 'round_id': self.round_id, 'job': job,
               'box': (stop or {}).get('exception') if isinstance(stop, dict) else None,
               'message': (str((stop or {}).get('message', ''))[:1000] if isinstance(stop, dict) else
                           'the job died without a result or a stop record'),
               'round': (stop or {}).get('round') if isinstance(stop, dict) else None,
               'groups': (stop or {}).get('groups') if isinstance(stop, dict) else None,
               'dropped': (stop or {}).get('dropped') if isinstance(stop, dict) else None,
               'phase': (stop or {}).get('phase') if isinstance(stop, dict) else 'dead',
               'laptop_utc': utc(self.cfg.clock())}
        res = self.cfg.stops.write(self.run_id, rec)
        self.log('job_end', job=job, state=state, stop=res)
        return res

    def observe(self, job, heartbeat, counters, state):
        """Progress = the heartbeat advanced, a counter grew or the job finished (e7's rule). Journalled ('observe')
        and replayed when the round is loaded (review SHOULD 3): the stall rule holds across CLI calls."""
        cn = {str(k): int(v) for k, v in (counters or {}).items()
              if isinstance(v, (int, float)) and not isinstance(v, bool)}
        hb = None if heartbeat is None else str(heartbeat)[:200]
        t = self.cfg.clock()
        self._apply_observe(job, hb, cn, state, t)
        self.log('observe', job=job, heartbeat=hb, counters=cn, state=state, t=t)

    def _apply_observe(self, job, heartbeat, cn, state, t):
        seen = self.progress['seen']
        old = seen.get(job)
        if old is None or heartbeat != old[0]:
            self.progress['progressed'] = True
        if old is None or any(cn.get(k, 0) > old[1].get(k, 0) for k in cn) or state != 'running':
            self.progress['progressed'] = True
            self.progress['last_growth'] = t
        seen[job] = (heartbeat, dict(cn))

    def tend(self, ruling):
        """The ceilings and the extension rule, once per poll."""
        st = self._need_live()
        d = extension_decision(self.cfg.clock(), float(st['created_at']), float(st['deadline']), float(st['dph']),
                               self.progress['progressed'], self.progress['last_growth'],
                               max_hours=self.spec['max_hours'], max_usd=self.spec['max_usd'])
        if d[0] == 'extend':
            self.extend_to(d[1], ruling)
            self.progress['progressed'] = False
        self.log('tend', decision=list(d))
        return d

    def extend_to(self, minutes, ruling):
        """Make the deadline at least MINUTES from now, never earlier (vastbox `extend N` sets now + N and so can
        shorten it): no call when it is far enough already; never past a ceiling; read back; the on-box timer
        checked again."""
        _need_ruling(ruling)
        st = self._need_live()
        now = self.cfg.clock()
        before = float(st['deadline'])
        left = (before - now) / 60
        if left >= minutes:
            self.log('extend', minutes=minutes, call=False, left=round(left, 1))
            return left
        hours = (now - float(st['created_at'])) / 3600 + minutes / 60 + TIMER_SLACK_S / 3600
        if hours > self.spec['max_hours'] or float(st['dph']) * hours > self.spec['max_usd']:
            raise CeilingStop(f'extending by {minutes} min would pass a ceiling ({self.spec["max_hours"]} h, USD '
                              f'{self.spec["max_usd"]}): fetch and teardown')
        n = int(math.ceil(minutes))
        rc, out = self._vb(['extend', str(n)], 300)
        after = float(self.state().get('deadline') or 0)
        self.log('extend', minutes=n, call=True, rc=rc, before=before, after=after, ruling=ruling)
        if rc != 0:
            raise BoxError(f'vastbox extend failed (rc {rc}): {out.strip()[-200:]}; the box deletes itself at its '
                           'deadline')
        if after < before:
            raise BoxError(f'vastbox extend moved the deadline EARLIER by {(before - after) / 60:.1f} min: CHECK THE BOX')
        if after < now + n * 60 - 60:
            raise BoxError('vastbox extend did not move the deadline as asked: CHECK THE BOX')
        self._need_live()
        _, tim = self.probe('timer', self.cfg.timer_root)
        tp = timer_problems(tim, after)
        if tp:
            raise BoxError(f'after extend the on-box timer is not right: {tp}')
        return (after - self.cfg.clock()) / 60

    # ------------------------------------------------------------------ fetch
    def fetch(self, remote_rel, name, ruling):
        """W/<remote_rel> (a file) to <data_root>/<round>/fetched/<name>: the box's sha256, `vastbox get` (FETCH_TRIES
        tries), the laptop's sha256. D: only; a local file is never replaced."""
        _need_ruling(ruling)
        self._need_session('fetch')
        if not self.cfg.d_up():
            self.log('d_lost', what=remote_rel)
            raise DDown('D: is not mounted: nothing is fetched (MetaHuman-derived outputs never go to ext4). Extend '
                        'within the ceilings and fetch again, or teardown and lose the outputs')
        rel = str(remote_rel)
        if not re.fullmatch(r'[A-Za-z0-9._/-]+', rel) or rel.startswith('/') or '..' in rel.split('/'):
            raise BoxError(f'fetch path {rel!r} is not a relative box path under the work folder')
        if not SAFE.fullmatch(str(name)):
            raise BoxError(f'fetch name {name!r}')
        self._need_live()
        dest_dir = os.path.join(self.data_dir, 'fetched')
        dest = os.path.join(dest_dir, name)
        if os.path.lexists(dest):
            raise BoxError(f'{dest} exists: a fetch never replaces a file')
        W = self.cfg.box_w
        rc, out = self.ssh(f'sha256sum {shlex.quote(f"{W}/{rel}")} | cut -c1-64', 600)
        want = out.strip().splitlines()[-1] if out.strip() else ''
        if rc != 0 or not SHA_RE.fullmatch(want):
            raise BoxError(f'the box gave no sha256 for {rel}: {out.strip()[-200:]}')
        os.makedirs(dest_dir, exist_ok=True)
        tmp = dest + '.part'
        for attempt in range(1, FETCH_TRIES + 1):
            if os.path.lexists(tmp):
                os.unlink(tmp)
            rc, out = self._vb(['get', f'{W}/{rel}', tmp], 4 * 3600)
            got = sha256_file(tmp) if rc == 0 and os.path.isfile(tmp) else None
            if got == want:
                break
            self.log('fetch_try', what=rel, attempt=attempt, rc=rc, sha256=got)
            if attempt == FETCH_TRIES:
                if os.path.lexists(tmp):
                    os.unlink(tmp)
                raise BoxError(f'fetch of {rel}: {FETCH_TRIES} tries, no copy with the box\'s sha256 {want[:16]}')
            self.cfg.sleep(FETCH_GAP_S)
        if os.path.lexists(dest):
            raise BoxError(f'{dest} appeared during the fetch: nothing replaced')
        os.rename(tmp, dest)
        self.log('fetched', what=rel, local=dest, sha256=want, bytes=os.path.getsize(dest), ruling=ruling)
        return dest, want

    # ------------------------------------------------------------------ teardown
    def teardown(self, reason, ruling):
        """Delete the box and confirm it: vastbox delete (2 listings in a row without it), status GONE, boxes exit 0;
        then the cost. DeleteUnconfirmed when any of them fails. The delete is a child in its own session, waited for
        through SIGINT and SIGTERM (review SHOULD 2): an interrupt that came meanwhile is raised once the delete and
        its confirmation are done (a DeleteUnconfirmed first). A journal line that cannot be written never stops it."""
        _need_ruling(ruling)
        st0 = self.state()
        if not st0.get('id'):
            self._safe_log('closed', reason=reason, box=None)
            return {'box': None}
        self._safe_log('teardown', reason=reason, ruling=ruling, box=st0.get('id'))
        rc, out, stopped = self._vb_child(['delete'], capture=True, limit_s=VB_DELETE_LIMIT_S)
        src, sout = self._vb(['status'], 300)
        status = None
        for line in reversed(sout.splitlines()):
            if line.startswith('{'):
                status = (_json_or_none(line) or {}).get('status')
                break
        brc, bout = self._vb(['boxes'], 300)
        st = self.state()
        credit_after = self.cfg.credit(self.vb_env())
        credit_before = (self.last('renting') or {}).get('credit_before')
        confirmed = rc == 0 and st.get('deleted') is True and status == 'GONE' and brc == 0
        cost = {'box': st.get('id'), 'dph': st.get('dph'), 'dph_kind': st.get('dph_kind'),
                'billed_min': st.get('billed_min'), 'billed_usd': st.get('billed_usd'),
                'credit_before': credit_before, 'credit_after': credit_after,
                'credit_change': (round(credit_after - credit_before, 2)
                                  if credit_after is not None and credit_before is not None else None),
                'delete_rc': rc, 'status': status, 'boxes_rc': brc, 'confirmed': confirmed}
        self._safe_log('deleted' if confirmed else 'delete_unconfirmed', reason=reason, **cost)
        print(f'COST box {cost["box"]}: live USD {float(cost["dph"] or 0):.3f}/h ({cost["dph_kind"]}); billed '
              f'{cost["billed_min"]} min -> USD {cost["billed_usd"]}; credit {cost["credit_before"]} -> '
              f'{cost["credit_after"]} (change {cost["credit_change"]})', flush=True)
        if not confirmed:
            msg = (f'!!! box {st.get("id")}: DELETE NOT CONFIRMED (delete rc {rc}, status {status}, boxes rc {brc}): it '
                   f'may be billing; run teardown again and CHECK THE VAST CONSOLE !!!\n{(out + bout).strip()[-600:]}')
            print(msg, file=sys.stderr, flush=True)
            e = DeleteUnconfirmed(msg)
            if stopped is not None:
                e.add_note(f'an interrupt came during the delete: {stopped!r}')
            raise e
        self._safe_log('closed', reason=reason, box=st.get('id'))
        if stopped is not None:
            raise stopped
        return cost

    @contextlib.contextmanager
    def session(self, ruling):
        """Ruling 1: every box step runs inside a session (the CLI's `session` verb, judge_session, prepare_judge).
        Any exception in the body, an interrupt or a SIGTERM (turned into KeyboardInterrupt while a session is open)
        tears the box down at once: teardown first, the host excluded when the box was at fault (BoxFault), and a
        DeleteUnconfirmed of that teardown raised instead of the body's exception (never hidden). A body that ends
        normally tears down too ('session done')."""
        _need_ruling(ruling)
        main = threading.current_thread() is threading.main_thread()
        if main and _SESSIONS['n'] == 0:
            _SESSIONS['old'] = signal.signal(signal.SIGTERM, _sigterm_to_interrupt)
        _SESSIONS['n'] += 1
        self._sessions += 1
        try:
            yield self
        except BaseException as e:
            if self.live() and not self.has('closed'):
                self.fail_down('session', e, ruling)
            raise
        else:
            if self.live() and not self.has('closed'):
                self.teardown('session done', ruling)
        finally:
            self._sessions -= 1
            _SESSIONS['n'] -= 1
            if main and _SESSIONS['n'] == 0:
                signal.signal(signal.SIGTERM, _SESSIONS['old'] or signal.SIG_DFL)

    def in_session(self):
        return self._sessions > 0

    def wait_jobs(self, jobs, ruling, poll_s=None, max_wait_s=None):
        """Poll the jobs until each has ended, with tend() (ceilings, stall rule, extensions) between polls. A stop
        decision raises CeilingStop; a job that ended other than done raises BoxError (its stop record is written by
        poll). Returns {job: its last poll}."""
        _need_ruling(ruling)
        poll_s = self.cfg.poll_s if poll_s is None else poll_s
        t0, left, res = self.cfg.clock(), list(jobs), {}
        while True:
            for j in list(left):
                p = self.poll(j)
                if p['state'] in ('done', 'planned', 'crash', 'dead'):
                    res[j] = p
                    left.remove(j)
            if not left:
                break
            if max_wait_s is not None and self.cfg.clock() - t0 > max_wait_s:
                raise BoxError(f'jobs {left} did not end in {max_wait_s} s')
            d = self.tend(ruling)
            if d[0] == 'stop':
                raise CeilingStop(f'tend: {d[1]}')
            self.cfg.sleep(poll_s)
        bad = {j: p['state'] for j, p in res.items() if p['state'] != 'done'}
        if bad:
            raise BoxError(f'jobs ended {bad}: nothing is fetched (a planned stop or a crash wrote the run\'s stop '
                           'record)')
        return res

    def restart_watchdog(self, ruling):
        """`vastbox watchdog` (run this from a FOREGROUND call: a background task's stop kills its children)."""
        _need_ruling(ruling)
        rc, out = self._vb(['watchdog'], 120)
        self.log('watchdog', rc=rc, alive=self.watchdog_alive())
        return rc, out

    def summary(self):
        st = self.state()
        return {'round': self.round_id, 'run_id': self.run_id, 'role': self.role, 'box': st.get('id'),
                'live': self.live(st), 'deleted': st.get('deleted'), 'delete_unconfirmed': st.get('delete_unconfirmed'),
                'dph': st.get('dph'), 'deadline_in_min': round((float(st['deadline']) - self.cfg.clock()) / 60, 1)
                if st.get('deadline') else None, 'watchdog': self.watchdog_alive(st) if self.live(st) else None,
                'events': [e.get('ev') for e in self.events][-12:], 'closed': self.has('closed')}


# ------------------------------------------------------------------------------------------------ helpers
def _sigterm_to_interrupt(signum, frame):
    raise KeyboardInterrupt(f'signal {signum}')


def _need_ruling(ruling):
    if not isinstance(ruling, str) or len(ruling.strip()) < 8:
        raise BoxError('every box step names the coordinator\'s ruling (--ruling TEXT, at least 8 characters): agents '
                       'run no box command unless the coordinator ruled it for that step')


def lock_refused(stop, lock):
    """patch 4 v2, review S1: box_job's own lock step failed, so the entry never ran: its stop record is a crash at
    phase 'check' (NetLockError, or whatever install() raised) and its netlock.json says ok false (box_job writes
    that file only there, write-once). An entry that raises NetLockError itself ran under a lock whose netlock.json
    says ok true: that is the run's crash, and it writes the run's stop record."""
    return (isinstance(stop, dict) and stop.get('kind') == 'crash' and stop.get('phase') == 'check'
            and isinstance(lock, dict) and lock.get('ok') is False)


def launch_problems(run_ev, state, started, lock, stop, hb, box_w):
    """patch 4 v2, review M1 (b): why a job's own records say box_job did not run it as run() launched it: its
    started.json (written first) must hold the launch's net, root and status_return, and a 'unix' job whose entry has
    run (a heartbeat, a result, a planned stop, or a crash outside phase 'check') must have a netlock.json with ok
    true. A job still starting (no started.json yet, no heartbeat, running) is not judged yet."""
    want = {'net': run_ev.get('net'), 'root': run_ev.get('root') or f'{box_w}/b/{run_ev.get("bundle")}/code',
            'status_return': bool(run_ev.get('status_return'))}
    if not isinstance(started, dict):
        if state in ('done', 'planned', 'crash') or hb:
            return ['started.json is missing or not JSON']
        return []
    out = [f'started.json has {k} {started.get(k)!r}, the launch {v!r}' for k, v in want.items() if started.get(k) != v]
    if out or want['net'] != 'unix':
        return out
    phase = stop.get('phase') if isinstance(stop, dict) else None
    ran = bool(hb) or state in ('done', 'planned') or (state == 'crash' and phase != 'check')
    if ran and not (isinstance(lock, dict) and lock.get('ok') is True):
        out.append(f'the job ran with net \'unix\' but has no netlock.json with ok true ({str(lock)[:200]})')
    return out


def _json_or_none(text):
    try:
        return json.loads(text) if text and text.strip() else None
    except ValueError:
        return None


def exclude_path(cfg):
    p = os.path.join(cfg.home, 'host_exclude_r3a.json')
    if not os.path.exists(p):
        os.makedirs(cfg.home, mode=0o700, exist_ok=True)
        with open(p + '.tmp', 'w') as f:
            json.dump({'machines': {}}, f)
        os.replace(p + '.tmp', p)
    return p


def add_exclude(cfg, machine_id, category, problems, box=None):
    """Adds a machine to L1a's exclude list (vastbox's format: {"machines": {"ID": {...}}}); an entry kept as it is."""
    try:
        mid = str(int(machine_id))
    except (TypeError, ValueError):
        return False
    p = exclude_path(cfg)
    d = read_json(p, None)
    if not isinstance(d, dict) or not isinstance(d.get('machines'), dict):
        raise BoxError(f'the exclude list {p} is not {{"machines": {{...}}}}')
    if mid in d['machines']:
        return False
    d['machines'][mid] = {'category': category, 'added': utc(cfg.clock()), 'box': box, 'why': list(problems)[:5]}
    with open(p + '.tmp', 'w') as f:
        json.dump(d, f, indent=1)
    os.replace(p + '.tmp', p)
    return True


def global_problems(cfg, own=None):
    """Every round whose box may bill unwatched, from its vastbox state AND its vastbox journal (MUST 1: vastbox's
    write-ahead uncertain_create marker lives only in the round's own journal until the state is saved): an uncertain
    create call (state or journal), a box the journal holds open that the state does not record live (a crash orphan),
    a delete never confirmed (state or journal), a live box with no live watchdog (not checked for own, the round
    that resumes). Each names `box_round.py sweep` (vastbox sweep, coordinator-run with --ruling)."""
    out = []
    if not os.path.isdir(cfg.home):
        return out
    for rid in sorted(os.listdir(cfg.home)):
        d = os.path.join(cfg.home, rid)
        sp, jp = os.path.join(d, 'vastbox_state.json'), os.path.join(d, 'vastbox_boxes.jsonl')
        if not os.path.isdir(d) or not (os.path.lexists(sp) or os.path.lexists(jp)):
            continue
        fix = (f' (CHECK THE VAST CONSOLE; then `box_round.py sweep {rid} --ruling TEXT` runs vastbox sweep with that '
               f'round\'s VASTBOX_STATE and JOURNAL, `box_round.py teardown {rid} --ruling TEXT` deletes its recorded '
               'box)')
        st = read_json(sp, None)
        if os.path.lexists(sp) and not isinstance(st, dict):
            out.append(f'round {rid}: its vastbox state cannot be read{fix}')
        st = st if isinstance(st, dict) else {}
        try:
            boxes, marks = vb_journal(jp)
        except (OSError, UnicodeDecodeError) as e:
            out.append(f'round {rid}: its vastbox journal cannot be read ({type(e).__name__}){fix}')
            boxes, marks = {}, {}
        inflight = ('; or a create is running in another process right now: wait a minute and try again (a sweep '
                    'meanwhile is refused safely)')                   # patch 4, v2 review NIT 4
        if st.get('uncertain_create'):
            out.append(f'round {rid}: an uncertain create call in its vastbox state{fix}{inflight}')
        if marks:
            out.append(f'round {rid}: uncertain create call(s) {sorted(map(str, marks))} never resolved in its vastbox '
                       f'journal{fix}{inflight}')
        live = st.get('id') if st.get('id') and not st.get('deleted') else None
        if live:
            if st.get('delete_unconfirmed'):
                out.append(f'round {rid}: box {live} has a delete never confirmed{fix}')
            elif rid != own and not watchdog_of(st.get('watchdog_pid') or 0, live, st.get('vast_label')):
                out.append(f'round {rid}: box {live} is live with no live watchdog{fix}')
        for iid, b in sorted(boxes.items()):
            if b['status'] == 'open' and str(iid) != str(live):
                out.append(f'round {rid}: box {iid} is open in its vastbox journal and the state does not record it '
                           f'live (a crash orphan){fix}')
            elif b['status'] == 'UNCONFIRMED' and not (str(iid) == str(live) and st.get('delete_unconfirmed')):
                out.append(f'round {rid}: box {iid} has a delete never confirmed in its vastbox journal{fix}')
    return out


def sweep_round(cfg, rid, ruling):
    """`vastbox sweep` with one round's VASTBOX_STATE and JOURNAL (coordinator-run, --ruling): it resolves that
    round's uncertain create calls (lists, deletes an orphan of the call, clears the marker). A child in its own
    session, waited for through signals, no time limit. A round folder without round.jsonl (a crash before open
    finished) is swept too; nothing is journalled there. Returns vastbox's exit status."""
    _need_ruling(ruling)
    if not SAFE.fullmatch(str(rid)) or not os.path.isdir(os.path.join(cfg.home, str(rid))):
        raise BoxError(f'no round folder {rid!r} in {cfg.home}')
    r = BoxRound(cfg, rid)
    journal = os.path.isfile(r.journal_path)
    if journal:
        r.log('sweep', ruling=ruling)
    rc, _, stopped = r._vb_child(['sweep'])
    if journal:
        r._safe_log('swept', rc=rc)
    if stopped is not None:
        raise stopped
    return rc


def load_bundle(path):
    d = read_json(path, None)
    if not isinstance(d, dict) or d.get('format') != 'l1a_bundle_v1':
        raise BoxError(f'{path} is not an l1a bundle descriptor')
    return d


PLAN_KEYS = {'rent': dict, 'check': dict, 'stage': list, 'stage_m1': bool, 'run': list, 'fetch': list,
             'poll_s': (int, float), 'max_wait_s': (int, float), 'converter': dict}
PLAN_SUB = {'rent': ('gpu', 'max_dph', 'disk', 'min_cpu', 'min_down'),
            'check': ('regime_python', 'blender_python', 'runtime'),
            'run': ('job', 'bundle', 'entry', 'args', 'net'), 'fetch': ('remote', 'name'),
            'converter': ('blender', 'max_wait_s')}
PLAN_OPTIONAL = {'run': ('args', 'net'), 'fetch': ()}


def plan_problems(plan):
    """Why a session plan (the `session` verb's JSON) is not one: unknown or ill-typed keys are refused, never
    ignored. Patch 4 v2, review NIT 4: the checks run() would make on each job's own fields (a safe job name used
    once, the entry under code/, net 'open' only for an entry in NET_OPEN_ALLOW (S2), no bundle-relative argument)
    run here too, before anything is rented. Patch 5: an HDRI fetch job has exactly one full --out (out_problem).
    Patch 6 (review SHOULD 2): a plan with stage_m1 and any job outside NET_OPEN_ALLOW holds exactly one HDRI fetch."""
    if not isinstance(plan, dict):
        return ['a session plan is a JSON object']
    out = [f'unknown key {k!r}' for k in sorted(set(plan) - set(PLAN_KEYS))]
    out += [f'{k} is not a {PLAN_KEYS[k]}' for k in plan if k in PLAN_KEYS and (
        not isinstance(plan[k], PLAN_KEYS[k]) or isinstance(plan[k], bool) is not (PLAN_KEYS[k] is bool))]
    if out:
        return out
    for k in ('rent', 'check', 'converter'):
        out += [f'{k}: unknown key {x!r}' for x in sorted(set(plan.get(k) or {}) - set(PLAN_SUB[k]))]
    for k in ('run', 'fetch'):
        for i, x in enumerate(plan.get(k) or []):
            if not isinstance(x, dict) or set(x) - set(PLAN_SUB[k]) or any(y not in x for y in PLAN_SUB[k]
                                                                            if y not in PLAN_OPTIONAL[k]):
                out.append(f'{k}[{i}] is an object with exactly the keys {PLAN_SUB[k]} ({PLAN_OPTIONAL[k]} optional)')
            elif k == 'run':
                out += [f'run[{i}]: {w}' for w in run_item_problems(x)]
    jobs = [x.get('job') for x in plan.get('run') or [] if isinstance(x, dict)]
    out += [f'job {j!r} is planned twice' for j in sorted({j for j in jobs if jobs.count(j) > 1}, key=str)]
    if any(not isinstance(x, str) for x in plan.get('stage') or []):
        out.append('stage is a list of bundle descriptor paths')
    if plan.get('fetch') and not plan.get('run'):
        out.append('fetch needs the jobs that write it (run)')
    runs = [x for x in plan.get('run') or [] if isinstance(x, dict)]
    fetches = [x for x in runs if x.get('entry') == HDRI_FETCH_ENTRY]
    if plan.get('stage_m1') and any(x.get('entry') not in NET_OPEN_ALLOW for x in runs) and len(fetches) != 1:
        out.append(f'stage_m1 with a locked job needs exactly one HDRI fetch job ({HDRI_FETCH_ENTRY}), not '
                   f'{len(fetches)}: the fetch gate would refuse every job after the rent and the converter (patch 6)')
    cv = plan.get('converter') or {}
    if cv and not plan.get('stage_m1'):
        out.append('converter needs stage_m1 (the converter step runs from the m1 stage)')
    if 'blender' in cv and (not isinstance(cv['blender'], str) or not cv['blender'].startswith('/')):
        out.append('converter.blender is an absolute path')
    if 'max_wait_s' in cv and (isinstance(cv['max_wait_s'], bool) or not isinstance(cv['max_wait_s'], (int, float))
                               or cv['max_wait_s'] <= 0):
        out.append('converter.max_wait_s is a positive number')
    return out


def run_item_problems(x):
    """Why one planned job would be refused by run() on its own fields (plan_problems, NIT 4)."""
    out = []
    if not SAFE.fullmatch(str(x.get('job'))):
        out.append(f'job {x.get("job")!r} is not a safe name')
    if not SAFE.fullmatch(str(x.get('bundle'))):
        out.append(f'bundle {x.get("bundle")!r} is not a safe name')
    out += [w for w in (entry_problem(x.get('entry')), net_problem(x.get('entry'), x.get('net'))) if w]
    args = x.get('args') or []
    if not isinstance(args, list) or any(isinstance(a, (dict, list, bool)) or a is None for a in args):
        out.append('args is a list of strings and numbers')
    else:
        out += [w for w in (relative_arg_problem(a) for a in args) if w]
        if x.get('entry') == HDRI_FETCH_ENTRY:          # the coordinator, 17 Nov evening: one full --out
            out += [w for w in (out_problem(args),) if w]
    return out


def run_session(rnd, plan, ruling):
    """Ruling 1: rent (or resume a cut create) -> check -> stage -> run -> wait (poll and tend) -> fetch, all inside
    rnd.session(): an exception at any step, an interrupt or a SIGTERM tears the box down; the end tears it down too.
    A step this round has done already is not done again (a session run again after a cut call goes on from there).
    Returns {'jobs': {job: state}, 'fetched': [[local, sha256], ...], 'cost': the teardown's}."""
    _need_ruling(ruling)
    bad = plan_problems(plan)
    if bad:
        raise BoxError('session plan refused: ' + '; '.join(bad))
    if rnd.has('closed'):
        raise BoxError(f'round {rnd.round_id} is closed: open a new round')
    out = {'jobs': {}, 'fetched': []}
    with rnd.session(ruling):
        if not rnd.has('rented'):
            if rnd.has('renting'):
                rnd.resume(ruling)
            else:
                rnd.rent(ruling, **(plan.get('rent') or {}))
        if not rnd.has('checked'):
            ck = dict(plan.get('check') or {})
            rt = ck.pop('runtime', None)
            rnd.check(ruling, runtime=load_bundle(rt) if rt else None, **ck)
        for path in plan.get('stage') or []:
            d = load_bundle(path)
            if not rnd.has('staged', name=d.get('name')):
                rnd.stage(d, ruling)
        if plan.get('stage_m1') and not rnd.has('staged', name='m1_box_v2'):
            rnd.stage_m1(ruling)
        # An entry in NET_OPEN_ALLOW (the HDRI fetch) is a helper (patch 4 v2, review S2: from the allowlist, never
        # from the plan's flag): it runs open, writes no run stop record, and ends before any other job starts. It
        # runs after stage_m1 (review NIT 5): its input, P3's drawable manifest (data/env/*.json, pin-set 'env'),
        # reaches a box only in the m1 stage; no l1a bundle rule carries data to a server box.
        helpers = [j for j in plan.get('run') or [] if j['entry'] in NET_OPEN_ALLOW]
        for j in helpers:
            if not rnd.has('run', job=j['job']):
                rnd.run(j['job'], j['bundle'], j['entry'], j.get('args') or [], ruling, records_stop=False,
                        net='open')
            res = rnd.wait_jobs([j['job']], ruling, poll_s=plan.get('poll_s'), max_wait_s=plan.get('max_wait_s'))
            out['jobs'][j['job']] = res[j['job']]['state']
        if rnd.m1_gated():                               # patch 5: before every other job
            rnd.install_converter(ruling, **(plan.get('converter') or {}))
            out['jobs'][CONVERTER_JOB] = 'done'
        for j in plan.get('run') or []:
            if j['entry'] not in NET_OPEN_ALLOW and not rnd.has('run', job=j['job']):
                rnd.run(j['job'], j['bundle'], j['entry'], j.get('args') or [], ruling)
        jobs = [j['job'] for j in plan.get('run') or [] if j['entry'] not in NET_OPEN_ALLOW]
        if jobs:
            res = rnd.wait_jobs(jobs, ruling, poll_s=plan.get('poll_s'), max_wait_s=plan.get('max_wait_s'))
            out['jobs'].update({j: p['state'] for j, p in res.items()})
        for f in plan.get('fetch') or []:
            if not rnd.has('fetched', what=f['remote']):
                out['fetched'].append(list(rnd.fetch(f['remote'], f['name'], ruling)))
    last = rnd.last('deleted') or {}
    out['cost'] = {k: last.get(k) for k in ('box', 'dph', 'dph_kind', 'billed_min', 'billed_usd', 'credit_before',
                                            'credit_after', 'credit_change', 'confirmed')}
    return out


# ------------------------------------------------------------------------------------------------ CLI
def main(argv=None):
    """The coordinator's verbs. A box goes forward only through `session` (ruling 1: rent, check, stage, run, wait,
    fetch, all inside session(): any exception tears the box down); poll, teardown, watchdog and sweep act on a
    round's recorded box. Every verb that reaches Vast or a box takes --ruling."""
    ap = argparse.ArgumentParser(prog='box_round.py', description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    o = sub.add_parser('open')
    o.add_argument('run_id')
    o.add_argument('role', choices=ROLES)
    o.add_argument('--ruling', required=True)
    b = sub.add_parser('bundle')
    b.add_argument('role', choices=ROLES)
    b.add_argument('name')
    b.add_argument('items', help='JSON: {"items": [[laptop file, box path], ...], "kind": ..., "pinsets": {...}, '
                                 '"difflocks_derived": [], "rulings": {}}')
    b.add_argument('out_dir')
    s = sub.add_parser('status')
    s.add_argument('round', nargs='?')
    for name in ('session', 'poll', 'teardown', 'watchdog', 'sweep'):
        p = sub.add_parser(name)
        p.add_argument('round')
        p.add_argument('--ruling', required=True)
        if name == 'session':
            p.add_argument('plan', help='JSON: {"rent": {...}, "check": {...}, "stage": [descriptor.json, ...], '
                                        '"stage_m1": false, "run": [{"job", "bundle", "entry", "args", "net"}], '
                                        '"fetch": [{"remote", "name"}], "poll_s": 60, "max_wait_s": null}')
        if name == 'poll':
            p.add_argument('job')
        if name == 'teardown':
            p.add_argument('--reason', default='done')
    a = ap.parse_args(argv)
    cfg = Config()
    if a.cmd == 'open':
        r = BoxRound.open(cfg, a.run_id, a.role, a.ruling)
        print(r.round_id)
        return 0
    if a.cmd == 'bundle':
        spec = read_json(a.items, None)
        if not isinstance(spec, dict):
            raise SystemExit(f'{a.items} is not a JSON object')
        d = build_bundle(a.role, a.name, [tuple(x) for x in spec.get('items') or []], a.out_dir,
                         kind=spec.get('kind', 'code'), pinsets=spec.get('pinsets'),
                         difflocks_derived=spec.get('difflocks_derived') or (), rulings=spec.get('rulings'))
        print(json.dumps(d, indent=1, sort_keys=True))
        return 0
    if a.cmd == 'status':
        rounds = [a.round] if a.round else sorted(os.listdir(cfg.home)) if os.path.isdir(cfg.home) else []
        for rid in rounds:
            if os.path.isfile(os.path.join(cfg.home, rid, 'round.jsonl')):
                print(json.dumps(BoxRound.load(cfg, rid).summary(), sort_keys=True))
        for p in global_problems(cfg):
            print('!!!', p)
        return 0
    if a.cmd == 'sweep':
        rc = sweep_round(cfg, a.round, a.ruling)
        for p in global_problems(cfg):
            print('!!!', p)
        return rc
    r = BoxRound.load(cfg, a.round)
    if a.cmd == 'session':
        plan = read_json(a.plan, None)
        print(json.dumps(run_session(r, plan, a.ruling), sort_keys=True, default=str))
    elif a.cmd == 'poll':
        _need_ruling(a.ruling)
        print(json.dumps(r.poll(a.job), sort_keys=True, default=str))
    elif a.cmd == 'teardown':
        print(json.dumps(r.teardown(a.reason, a.ruling), sort_keys=True))
    elif a.cmd == 'watchdog':
        print(r.restart_watchdog(a.ruling))
    return 0


if __name__ == '__main__':
    sys.exit(main())
