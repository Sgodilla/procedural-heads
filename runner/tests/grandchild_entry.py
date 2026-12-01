"""TEST ONLY: an entry whose control socket is served by its CHILD, not by the process the link started (review
SHOULD 5, the reviewer's R01). The link must refuse the peer (SO_PEERCRED pid != Popen pid).

    python -I -B runner/tests/grandchild_entry.py --ctl <0700 dir> [ignored args]

The child stays in this process's group (the link's stop reaches it) and both end by LIFE_S on their own.
"""
import os
import subprocess
import sys
import time

LIFE_S = 30.0
LISTENER = ('import os, socket, sys, time\n'
            's = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)\n'
            's.bind(sys.argv[1]); s.listen(4); s.settimeout(float(sys.argv[2]))\n'
            't = time.time() + float(sys.argv[2]); held = []\n'
            'while time.time() < t:\n'
            '    try:\n'
            '        c, _ = s.accept(); held.append(c)\n'
            '    except OSError:\n'
            '        break\n')


def main():
    ctl = sys.argv[sys.argv.index('--ctl') + 1]
    if os.environ.get('CHARGEN_LAPTOP') != '1':
        raise SystemExit('grandchild_entry is a laptop test process (CHARGEN_LAPTOP=1)')
    child = subprocess.Popen([sys.executable, '-I', '-c', LISTENER, os.path.join(ctl, 'control.sock'), str(LIFE_S)],
                             stdin=subprocess.DEVNULL)
    t_end = time.time() + LIFE_S
    while time.time() < t_end and child.poll() is None:
        time.sleep(0.05)
    return 0


if __name__ == '__main__':
    sys.exit(main())
