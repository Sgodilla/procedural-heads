"""M0 exit 8, the memory log (REVIEW1 must-fix 8; BUILD_PLAN 1.1 Concurrency, Q4a option B), on one RTX 4090 box,
and the first real frame after a face load (the warm-pool saving). WP1, 12 Nov 2026.

  CHARGEN_BLENDER=<blender> CHARGEN_MH_LIB=/root/mhc/lib BLENDER_USER_RESOURCES=/root/mhc/profile \
  CHARGEN_SESSION_BASE=/root/mhc/m0/sess <python3 with numpy> -I -B scene_server/tests/m0_memlog.py \
      --chars /root/mhc/chars --template p052 --faces L2_0887,L2_0528,... --out /root/mhc/m0/memlog \
      [--ns 1,4,8] [--threads 6] [--tiers P0,P1,P2] [--warm]

Per persistent-data setting (on, then off) and per N in --ns: N workers start at once, each serving one episode
(begin; the 'mh' template = the converter import of the template character; persistent data set; its own pilot face
through doc.load_face; materialize) -> sample 'idle'. Then all N render one front view at P0 at the same time, then
P1, then P2; nvidia-smi is sampled every 0.5 s during each step (card total; per process when the container shows
pids) with each worker's RSS (VmRSS) and peak (VmHWM) -> 'render' (peak) and 'after' (settled) samples per tier. A
failed render (CUDA out of memory, a dead worker) is recorded; a step FITS when all N renders finished. The workers
are closed before the next N. --warm adds the warm-pool timing (see warm()). Output: <out>/memlog.json (+ the
nvidia-smi samples in <out>/smi_*.csv). The episode side is this process (one Server per worker, all in one process
here; the laptop measures one episode process's RSS on its own).
"""
import argparse
import json
import os
import resource
import subprocess
import sys
import threading
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
SS = os.path.dirname(HERE)
ROOT = os.path.dirname(SS)
for _p in ('mh_makeup', 'mh_hair', os.path.join('mh_trial', 'blender'), os.path.join('mh_trial', 'scale')):
    if os.path.join(ROOT, _p) not in sys.path:             # e2lib names the laptop's repo path; on a box the code is
        sys.path.insert(0, os.path.join(ROOT, _p))         # elsewhere, so its face_model comes from here
sys.path.insert(0, SS)
for _k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):      # one BLAS thread, before numpy loads
    os.environ[_k] = '1'
os.environ['NUMPY_MADVISE_HUGEPAGE'] = '0'
import backend as B  # noqa: E402
import server as S  # noqa: E402


def smi():
    """(card used MiB, card total MiB, util %, {pid: used MiB}) from nvidia-smi; None on failure."""
    try:
        g = subprocess.run(['nvidia-smi', '--query-gpu=memory.used,memory.total,utilization.gpu',
                            '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=10).stdout
        used, total, util = [float(x) for x in g.strip().splitlines()[0].split(',')]
        a = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader,nounits'],
                           capture_output=True, text=True, timeout=10).stdout
        per = {}
        for ln in a.strip().splitlines():
            p = [x.strip() for x in ln.split(',')]
            if len(p) == 2 and p[0].isdigit():
                try:
                    per[int(p[0])] = float(p[1])
                except ValueError:
                    pass
        return used, total, util, per
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
        return None


def proc_mem(pid):
    out = {}
    try:
        with open(f'/proc/{pid}/status') as f:
            for ln in f:
                if ln.startswith(('VmRSS:', 'VmHWM:')):
                    out[ln.split(':')[0]] = int(ln.split()[1]) // 1024
    except OSError:
        return None
    return {'rss_mib': out.get('VmRSS'), 'hwm_mib': out.get('VmHWM')}


def cgroup_mem():
    try:
        cur = int(open('/sys/fs/cgroup/memory.current').read())
        mx = open('/sys/fs/cgroup/memory.max').read().strip()
        fb = next((int(ln.split()[1]) for ln in open('/sys/fs/cgroup/memory.stat') if ln.startswith('file ')), 0)
        return {'used_mib': (cur - fb) // 2 ** 20, 'max_mib': int(mx) // 2 ** 20 if mx.isdigit() else None}
    except (OSError, ValueError):
        return None


class Sampler:
    """nvidia-smi + RSS every dt seconds into rows; peak() over the rows since mark()."""

    def __init__(self, pids, csv_path, dt=0.5):
        self.pids, self.dt, self.rows, self.stop = list(pids), dt, [], threading.Event()
        self.f = open(csv_path, 'w')
        self.f.write('t,card_used_mib,util,' + ','.join(f'gpu_{p}' for p in self.pids) + ',' +
                     ','.join(f'rss_{p}' for p in self.pids) + ',host_used_mib\n')
        self.t = threading.Thread(target=self.loop, daemon=True)
        self.t.start()

    def sample(self):
        s = smi()
        mem = {p: proc_mem(p) for p in self.pids}
        cg = cgroup_mem()
        row = {'t': time.time(), 'card': s[0] if s else None, 'total': s[1] if s else None, 'util': s[2] if s else None,
               'per': (s[3] if s else {}), 'rss': {p: (m or {}).get('rss_mib') for p, m in mem.items()},
               'host': (cg or {}).get('used_mib')}
        self.rows.append(row)
        self.f.write(f"{row['t']:.2f},{row['card']},{row['util']}," +
                     ','.join(str(row['per'].get(p)) for p in self.pids) + ',' +
                     ','.join(str(row['rss'][p]) for p in self.pids) + f",{row['host']}\n")
        self.f.flush()
        return row

    def loop(self):
        while not self.stop.is_set():
            self.sample()
            self.stop.wait(self.dt)

    def mark(self):
        return len(self.rows)

    def peak(self, since):
        rows = [r for r in self.rows[since:] if r['card'] is not None]
        if not rows:
            return None
        per = {}
        for r in rows:
            for p, v in r['per'].items():
                per[p] = max(per.get(p, 0.0), v)
        rss = {p: max((r['rss'][p] or 0) for r in rows) for p in self.pids}
        return {'card_peak_mib': max(r['card'] for r in rows), 'util_peak': max(r['util'] for r in rows),
                'per_pid_peak_mib': {str(p): v for p, v in per.items()}, 'rss_peak_mib': {str(p): v for p, v in rss.items()},
                'host_peak_mib': max((r['host'] or 0) for r in rows), 'samples': len(rows)}

    def close(self):
        self.stop.set()
        self.t.join(5)
        self.f.close()


def worker_env():
    return {'BLENDER_USER_RESOURCES': os.environ.get('BLENDER_USER_RESOURCES', ''), 'NUMPY_MADVISE_HUGEPAGE': '0',
            'OPENCV_FOR_THREADS_NUM': '2', 'OMP_NUM_THREADS': '6', 'OPENBLAS_NUM_THREADS': '6'}


def open_episode(i, a, face, persistent, log_dir, fa):
    """One episode: worker + backend + server, template loaded, persistent data set, the face materialized."""
    T = {}
    t = time.time()
    w = B.WorkerClient.start(threads=a.threads, env=worker_env(), log_dir=None, timeout=300.0,
                             extra_args=['--device', 'GPU', '--lib', B.MH_LIB])
    T['start_s'] = round(time.time() - t, 2)
    w.call('begin', episode=f'memlog-{i}')
    tpl = {'kind': 'mh', 'char': os.path.join(a.chars, a.template), 'id': f'mh:{a.template}'}
    b = B.BlenderBackend(worker=w, face=fa, mode='generator', template=tpl)
    t = time.time()
    info = b.load_template()
    T['template_s'] = round(time.time() - t, 2)
    w.call('configure', persistent_data=bool(persistent))
    s = S.Server(b, budget=24)
    b.bind(s)
    if face:
        b.load_face(face)
    t = time.time()
    b.materialize()
    T['materialize_s'] = round(time.time() - t, 3)
    return {'w': w, 'b': b, 's': s, 'face': face, 'T': T, 'template': {k: info.get(k) for k in ('kind', 'seconds',
                                                                                                 'device', 'rig')}}


def parallel(fn, items):
    out, th = [None] * len(items), []

    def run(k, x):
        try:
            out[k] = ('ok', fn(k, x))
        except Exception as e:  # noqa: BLE001
            out[k] = ('error', f'{type(e).__name__}: {str(e)[:600]}', traceback.format_exc()[-1500:])
    for k, x in enumerate(items):
        t = threading.Thread(target=run, args=(k, x))
        t.start()
        th.append(t)
    for t in th:
        t.join()
    return out


def oom_in_log(ep):
    try:
        tail = B.WorkerClient._tail(ep['w'].log_path, 4000).lower()
    except Exception:  # noqa: BLE001
        return False
    return 'out of memory' in tail or 'cuda_error_out_of_memory' in tail or 'system is out of gpu' in tail


def one_config(a, n, persistent, fa, faces):
    rec = {'n_workers': n, 'persistent_data': persistent, 'steps': {}}
    base = smi()
    rec['card_before_mib'] = base[0] if base else None
    t0 = time.time()
    opened = parallel(lambda k, f: open_episode(k, a, f, persistent, a.out, fa), [faces[k % len(faces)]
                                                                                for k in range(n)])
    eps = [x[1] for x in opened if x[0] == 'ok']
    rec['open_errors'] = [x[1] for x in opened if x[0] != 'ok']
    rec['open_s'] = round(time.time() - t0, 1)
    rec['episodes'] = [{'face': e['face'], 'pid': e['w'].pid, 'T': e['T'], 'template': e['template']} for e in eps]
    if not eps:
        return rec
    pids = [e['w'].pid for e in eps]
    smp = Sampler(pids, os.path.join(a.out, f"smi_n{n}_pd{int(persistent)}.csv"))
    try:
        time.sleep(2.0)
        m = smp.mark()
        time.sleep(2.0)
        rec['steps']['idle'] = smp.peak(m)
        for tier in a.tiers:
            m = smp.mark()
            t = time.time()
            res = parallel(lambda k, e: e['b'].render(['front'], tier), eps)
            wall = time.time() - t
            pk = smp.peak(m)
            time.sleep(3.0)
            m2 = smp.mark()
            time.sleep(2.0)
            after = smp.peak(m2)
            errs = [{'face': eps[k]['face'], 'error': r[1][:400], 'oom_in_log': oom_in_log(eps[k])}
                    for k, r in enumerate(res) if r[0] != 'ok']
            secs = [r[1][0]['shot'].get('render_s') for r in res if r[0] == 'ok']
            rec['steps'][tier] = {'render': pk, 'after': after, 'wall_s': round(wall, 2), 'render_s': secs,
                                  'finished': len(eps) - len(errs), 'errors': errs, 'fits': not errs}
            print(f"[memlog] n={n} pd={int(persistent)} {tier}: card peak {(pk or {}).get('card_peak_mib')} MiB, "
                  f"after {(after or {}).get('card_peak_mib')} MiB, {len(errs)} failed, wall {wall:.1f} s", flush=True)
        rec['worker_stats'] = []
        for e in eps:
            try:
                rec['worker_stats'].append(e['w'].call('stats', timeout=60))
            except Exception as ex:  # noqa: BLE001
                rec['worker_stats'].append({'error': str(ex)[:200]})
    finally:
        smp.close()
        for e in eps:
            try:
                e['b'].close()
            except Exception:  # noqa: BLE001
                pass
    time.sleep(3.0)
    s = smi()
    rec['card_after_close_mib'] = s[0] if s else None
    return rec


def warm(a, fa, faces):
    """The warm-pool saving (BUILD_PLAN 1.1, should-fix 20). COLD: start -> template -> load_face -> materialize ->
    the first P1. WARM: a worker warmed as the pool warms it (start, template, one throwaway P1 of the template's own
    face), then load_face -> materialize -> the first real P1, a second P1 of the same face, then another face's
    first P1. Persistent data on (the stage's default)."""
    out = {}
    t0 = time.time()
    ep = open_episode(0, a, faces[0], True, a.out, fa)
    t = time.time()
    ep['b'].render(['front'], 'P1')
    out['cold'] = dict(ep['T'], first_p1_s=round(time.time() - t, 2), total_s=round(time.time() - t0, 2))
    ep['b'].close()
    ep = open_episode(1, a, None, True, a.out, fa)
    t = time.time()
    ep['b'].render(['front'], 'P1')                             # the pool's throwaway P1 (the template's own face)
    out['warmup'] = dict(ep['T'], throwaway_p1_s=round(time.time() - t, 2))
    rows = []
    for f in (faces[1], faces[1], faces[2]):
        t = time.time()
        if f != ep['face']:
            ep['b'].load_face(f)
            ep['face'] = f
        t1 = time.time()
        ep['b'].materialize()
        t2 = time.time()
        r = ep['b'].render(['front'], 'P1')
        rows.append({'face': f, 'load_face_s': round(t1 - t, 3), 'materialize_s': round(t2 - t1, 3),
                     'p1_wall_s': round(time.time() - t2, 2), 'render_s': r[0]['shot'].get('render_s')})
    out['warm'] = {'first_real_frame_after_face_load': rows[0], 'second_frame_same_face': rows[1],
                   'first_frame_after_a_second_face': rows[2]}
    ep['b'].close()
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog='m0_memlog.py')
    ap.add_argument('--chars', required=True)
    ap.add_argument('--template', default='p052')
    ap.add_argument('--faces', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--ns', default='1,4,8')
    ap.add_argument('--threads', type=int, default=6)
    ap.add_argument('--tiers', default='P0,P1,P2')
    ap.add_argument('--persistent', default='1,0')
    ap.add_argument('--warm', action='store_true')
    a = ap.parse_args(argv)
    a.tiers = [t for t in a.tiers.split(',') if t]
    os.makedirs(a.out, exist_ok=True)
    faces = [f for f in a.faces.split(',') if f]
    fa = B.FaceAuthority(lib=B.MH_LIB, allow_unpinned=True)   # memory only (W's bytes do not matter): Blender's numpy
                                                              # is not the pinned build; recorded in memlog.json
    res = {'version': 'm0_memlog_v1', 'started': time.strftime('%Y-%m-%dT%H:%M:%S%z'), 'gpu': None, 'configs': [],
           'blender': B.BLENDER, 'threads': a.threads, 'faces': faces, 'template': a.template,
           'authority_unpinned': fa.unpinned, 'authority_blas': fa.blas}
    g = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total,driver_version', '--format=csv,noheader'],
                       capture_output=True, text=True).stdout.strip()
    res['gpu'] = g
    res['cgroup'] = {'memory': cgroup_mem(), 'cpu_max': open('/sys/fs/cgroup/cpu.max').read().strip()
                     if os.path.exists('/sys/fs/cgroup/cpu.max') else None}
    path = os.path.join(a.out, 'memlog.json')

    def save():
        res['episode_process_maxrss_mib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024
        with open(path, 'w') as f:
            json.dump(res, f, indent=1, default=str)
    for pd in [bool(int(x)) for x in a.persistent.split(',') if x]:
        for n in [int(x) for x in a.ns.split(',') if x]:
            t = time.time()
            try:
                res['configs'].append(one_config(a, n, pd, fa, faces))
            except Exception as e:  # noqa: BLE001
                res['configs'].append({'n_workers': n, 'persistent_data': pd, 'error': f'{type(e).__name__}: {e}',
                                       'trace': traceback.format_exc()[-2000:]})
            res['configs'][-1]['config_s'] = round(time.time() - t, 1)
            save()
    if a.warm:
        try:
            res['warm_pool'] = warm(a, fa, faces)
        except Exception as e:  # noqa: BLE001
            res['warm_pool'] = {'error': f'{type(e).__name__}: {e}', 'trace': traceback.format_exc()[-2000:]}
        save()
    save()
    print('@@M0_MEMLOG_DONE@@', path, flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
