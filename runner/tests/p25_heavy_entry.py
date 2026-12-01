"""TEST ONLY (P25's heavy test, m4_submit_blender_test.py): runner/scene_proc.py's main() with two laptop changes.

1. The episode's backend builds env (backend.default_built(template) + ('env',): the topo template's face plus P3's env
   part, as P3's own worker tests build it), so the pinned eval shot's env rows (env.clear_lights, env.set_hdri on the
   pinned eval HDRI) run on the real server, unstripped (review SHOULD 2). On the mh template that set is
   backend.R3A_BUILT; the laptop has no mh character (skin and eyes need it). The wrapper keeps
   BlenderBackend.__init__'s shape (functools.wraps: its signature and source), which P24c's
   scene_proc.backend_shape_problems reads before any worker starts.
2. The trusted start (rebased onto P24c). P24c's op, scene_proc.r3a_start_face, runs in mode 'r3a' only, on
   an mh:<character folder> template, with R2g-a's R3a library tree; this laptop has none of them (P24c's own heavy
   tests skip mode 'r3a' here), and the topo template is mode 'dev''s, where the op refuses. So right after
   scene_proc.attach, before the process serves anything (the op's place: before the setup and the agent's first
   call), this entry runs the op's own start cell, scene_proc.apply_start (P24c's code, unchanged), on
   scene_server's Episode.start_calls(HEAVY_SEED, HEAVY_EPISODE_ID) rows for this template and built (P3's studio
   rig), and hands the start document to the episode's Holder as attach's op branch does:
   Holder.set_start(*start_document(reply)), the reply's ref being gen['load_face'] (None on the topo template, whose
   face is its own) and its rows the rows applied. With env built a document without a world refuses every
   materialize, so the kept rebuild needs the start's rows. A start cell that does not commit (P24c's R3aStartRefused
   'the start rows did not commit') writes its end() reply's status and notes to stderr before the process exits.
The old stand-in (a hand-written start cell run at p25start, after the setup) is gone.
3. The episode's files on D: (fix round S3). This process's CHARGEN_SESSION_BASE is P25_HEAVY_SESSION_ROOTS,
   a folder whose real path is under /data/ on D:'s device (checked here; the process refuses to start without
   one): every scene server's session root (the live one, the kept rebuild pair's, the target's) and every worker's
   and measure service's folder go there, the worker's raw and staged renders among them (they live in its socket
   folder: backend.py's cgw-sock-*, worker.py's raw/ and stage_out/; a first run with only the session roots moved
   showed raw renders under /var/tmp). Their AF_UNIX paths stay short (well under 107 bytes; AF_UNIX works on D:).
   Only the runner's control socket stays on /var/tmp (RunConfig.base_dir, in the parent process).
Everything else is scene_proc's main(), unchanged. Never a run's entry (RunConfig(entry=...) names it in that test
only)."""
import functools
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location('runner_scene_proc',
                                               os.path.join(os.path.dirname(HERE), 'scene_proc.py'))
SP = importlib.util.module_from_spec(_spec)
sys.modules['runner_scene_proc'] = SP
_spec.loader.exec_module(SP)
EP, B, _K, S = SP._import_scene()
HEAVY_SEED, HEAVY_EPISODE_ID = 0, 'p25-heavy'
ROOTS_ENV, D_MOUNT = 'P25_HEAVY_SESSION_ROOTS', '/data'


def roots_on_d():
    """P25_HEAVY_SESSION_ROOTS's real path, which must be an existing folder under D_MOUNT/ on D:'s device (a mount
    point, not the root file system's device); SystemExit otherwise (no fallback: real renders go on D: only)."""
    d = os.environ.get(ROOTS_ENV)
    real = os.path.realpath(d) if d else ''
    try:
        dev = os.stat(D_MOUNT).st_dev
        ok = (os.path.ismount(D_MOUNT) and dev != os.stat('/').st_dev and real.startswith(D_MOUNT + os.sep)
              and os.path.isdir(real) and os.stat(real).st_dev == dev)
    except OSError:
        ok = False
    if not ok:
        raise SystemExit(f'p25_heavy_entry: {ROOTS_ENV} is not a folder on D: (real renders go on D: only)')
    return real


ROOTS = roots_on_d()
os.environ['CHARGEN_SESSION_BASE'] = ROOTS          # item 3: every folder this process makes, on D:
_init = B.BlenderBackend.__init__


@functools.wraps(_init)
def __init__(self, *a, built=None, **kw):
    if built is None:                       # the live episode's backend (a rebuild or target pair passes its own)
        built = B.default_built(kw.get('template')) + ('env',)
    _init(self, *a, built=built, **kw)


B.BlenderBackend.__init__ = __init__
_attach = SP.attach


def heavy_start(ep):
    """P24c's start cell (scene_proc.apply_start) on Episode.start_calls' rows, then the start document to the
    Holder, as the op does (module docstring, 2)."""
    calls, info = EP.start_calls(HEAVY_SEED, HEAVY_EPISODE_ID, built=ep.backend.built)
    rows = [(str(n), dict(kw)) for n, kw in calls]
    end, seen = ep.end, {}

    def kept_end(ok, *a, **k):                 # the end() reply, kept for the diagnosis below
        seen['out'] = out = end(ok, *a, **k)
        return out
    ep.end = kept_end
    try:
        SP.apply_start(ep, rows, dict(info, source='start_calls'), EP.START_DRAWS)
    except SP.R3aStartRefused as e:
        out = seen.get('out')
        st, notes = (out.get('status'), out.get('notes')) if isinstance(out, dict) else (type(out).__name__, None)
        sys.stderr.write(f'p25_heavy_entry: {e}\np25_heavy_entry: end() status {str(st)[:300]!r}; notes '
                         f'{[str(x)[:300] for x in (notes or [])]!r}\n')
        sys.stderr.flush()
        raise
    finally:
        del ep.end                            # the Episode's own end() again
    doc = [{'name': n, 'args': kw} for n, kw in rows]
    reply = {'ref': ep.backend.gen.get('load_face'), 'rows': doc, 'rows_sha256': SP.rows_sha256(doc)}
    ep.runner_p25.set_start(*SP.start_document(reply))


def attach(ep, *a, **kw):
    accepted = _attach(ep, *a, **kw)
    heavy_start(ep)
    return accepted


SP.attach = attach

if __name__ == '__main__':
    sys.exit(SP.main())
