"""P12 tests only: the measure service's socket loop (service.serve) with stub bodies, on venv_tools, so the tests can
run a cut-D registry, a crash and a slow body through the real process, socket and wire. Never an episode's service.

    <venv_tools>/bin/python -I -B scene_server/tests/m2_service_stub.py --sock DIR --built a,b,c [--crash NAME]
        [--sleep NAME:SECONDS] [--rgb NAME] [--evade NAME] [--accept-timeout S] [--parent PID]

--rgb NAME: that body decodes its first image (ctx.rgb: the decoded-size check) before answering.
--evade NAME: that body removes the face-ID import block through a computed attrgetter (review round 2's form; no
face-ID module is ever loaded) and then answers normally: the run-time guard must catch it.
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import m2_common as C  # noqa: E402


def main(argv):
    def opt(name, default=None):
        return argv[argv.index(name) + 1] if name in argv and argv.index(name) + 1 < len(argv) else default
    sock = opt('--sock')
    built = tuple(x for x in (opt('--built') or '').split(',') if x)
    crash = opt('--crash')
    sleep = opt('--sleep')
    sl_name, sl_s = (sleep.split(':') if sleep else (None, '0'))
    rgb = opt('--rgb')
    evade = opt('--evade')
    accept = float(opt('--accept-timeout', '120'))
    parent = int(opt('--parent')) if opt('--parent') is not None else None
    specs = C.stub_specs(built=built)

    def value_fn(name, kw):
        if name == crash:
            os._exit(17)                                     # a crash mid-call (no reply)
        if name == sl_name:
            time.sleep(float(sl_s))
        return C.stub_value(name)
    bodies = C.stub_bodies(specs, value_fn=value_fn)
    if rgb in bodies:
        inner = bodies[rgb]

        def decode_first(ctx, _inner=inner, **kw):
            h = next(v for v in kw.values() if isinstance(v, C.SV.Image))
            arr = ctx.rgb(h)
            assert arr.shape[2] == 3
            return _inner(ctx, **kw)
        bodies[rgb] = decode_first
    if evade in bodies:
        inner_e = bodies[evade]

        def evade_body(ctx, _inner=inner_e, **kw):
            import operator
            finders = operator.attrgetter('meta_' + 'path')(sys)
            for f in [f for f in finders if type(f).__name__ == '_Deny']:
                finders.remove(f)
            return _inner(ctx, **kw)
        bodies[evade] = evade_body
    d = C.SV.Dispatcher(specs=specs, bodies=bodies)
    try:
        C.SV.serve(sock, d, accept_timeout=accept, parent=parent)
    except C.SV.StartRefused as e:
        print(f'stub service refused to start: {e}', file=sys.stderr, flush=True)
        return 3
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
