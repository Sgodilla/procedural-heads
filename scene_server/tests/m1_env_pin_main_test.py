"""P3 stage C review MUST 1 (and SHOULD 2's land check): the mh_env pin on THIS checkout. chargen scene_server, 16 Nov
2026. Plain Python, no Blender.
    cd procedural-heads && nice -n 19 ~/venvs/chargen-model/bin/python -I -B scene_server/tests/m1_env_pin_main_test.py
live   worker.mh_env_pin(ROOT, prim/env.MH_ENV_TREE) passes: ROOT/mh_env is the pinned tree (any host, .git or not).
main   git rev-parse MH_ENV_COMMIT:mh_env is MH_ENV_TREE (the records' mh_env_commit names that tree); skipped, with
       the reason printed, where ROOT has no .git (a box's git archive extract). MH_ENV_COMMIT is 7b9ae99 (fix 8
       SHOULD 1 + B1), whose mh_env is MH_ENV_TREE; it is checked against the object store, so it holds on any
       checkout that has that commit.
"""
import os
import subprocess
import sys
import unittest

sys.dont_write_bytecode = True
TESTS = os.path.dirname(os.path.abspath(__file__))
SERVER = os.path.dirname(TESTS)
if SERVER not in sys.path:
    sys.path.insert(0, SERVER)
if os.path.dirname(SERVER) not in sys.path:
    sys.path.append(os.path.dirname(SERVER))
import worker as W  # noqa: E402
from prim import env as E  # noqa: E402
from testneeds import needs_git_object  # noqa: E402

HAS_GIT = os.path.exists(os.path.join(W.ROOT, '.git'))


class MhEnvPin(unittest.TestCase):

    def test_live_tree_is_the_pin(self):
        ok, tree, why = W.mh_env_pin(W.ROOT, E.MH_ENV_TREE)
        self.assertTrue(ok, why)
        self.assertEqual(tree, E.MH_ENV_TREE)

    @unittest.skipUnless(HAS_GIT, f'no .git at {W.ROOT} (a git archive extract): MH_ENV_COMMIT:mh_env is checked on '
                                  'main only')
    @needs_git_object(f'{E.MH_ENV_COMMIT}:mh_env', 'the commit the shot records name as mh_env_commit (prim/env.py '
                      'MH_ENV_COMMIT, a commit of the private history)')
    def test_mh_env_commit_holds_the_pinned_tree(self):
        r = subprocess.run(['git', '-C', W.ROOT, 'rev-parse', f'{E.MH_ENV_COMMIT}:mh_env'], capture_output=True,
                           text=True, env=dict(os.environ, GIT_OPTIONAL_LOCKS='0'))
        self.assertEqual(r.returncode, 0, r.stderr.strip()[:200])
        self.assertEqual(r.stdout.strip(), E.MH_ENV_TREE,
                         f'MH_ENV_COMMIT {E.MH_ENV_COMMIT[:12]} holds mh_env tree {r.stdout.strip()[:12]}, not the '
                         f'pinned MH_ENV_TREE {E.MH_ENV_TREE[:12]}: re-pin both together')


if __name__ == '__main__':
    if not HAS_GIT:
        print(f'SKIP main-only check: no .git at {W.ROOT}', flush=True)
    unittest.main(verbosity=2)
