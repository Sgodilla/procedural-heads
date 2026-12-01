"""python3 -m explorer serve [--config FILE] [--port N]: the page on http://127.0.0.1:6480 (standard library only).
Run it from the repository root. The gallery's small pictures and the 3D panel's meshes come from two offline steps,
explorer/thumbs.py and explorer/meshes.py (see their docstrings); the server runs them by itself when the config
names a Python that has Pillow and numpy (thumb_python)."""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def main(argv=None):
    ap = argparse.ArgumentParser(prog='python3 -m explorer', description='chargen Synthetic Data Explorer (local)')
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('serve', help='serve the page on 127.0.0.1')
    p.add_argument('--config', default=os.path.join(HERE, 'explorer.json'))
    p.add_argument('--port', type=int, default=None)
    a = ap.parse_args(argv)
    from . import server
    return server.main(a.config, a.port)


if __name__ == '__main__':
    sys.exit(main())
