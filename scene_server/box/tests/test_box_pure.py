"""P22 pure tests (PREREG_P22 draft 1 section 5.1: U1 slot table, U3 environment, U4 host classifier, U5 budget, U8 the
floor's BPF program, and drop's status check). No namespace, no root, no secret: the fake values below are made here.

    cd procedural-heads && nice -n 19 ~/venvs/chargen-model/bin/python -I -B -m unittest discover \
        -s scene_server/box/tests -p 'test_*.py'
"""
import os
import shutil
import struct
import sys
import tempfile
import unittest

BOX = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BOX not in sys.path:
    sys.path.insert(0, BOX)

import drop  # noqa: E402
import envscrub as ES  # noqa: E402
import policy as P  # noqa: E402
import trusted_exec as TE  # noqa: E402

FAKE = 'cgk-' + 'deadbeef' * 4                      # a fake secret value made by this test


def run_bpf(prog, nr, arch=0xC000003E, args=(0, 0, 0, 0, 0, 0)):
    """Evaluate a classic-BPF seccomp program (the subset lockdown emits) on one syscall."""
    data = struct.pack('<iIQ6Q', nr, arch, 0, *[a & 0xFFFFFFFFFFFFFFFF for a in args])
    pc, acc, steps = 0, 0, 0
    while steps < 10000:
        steps += 1
        code, jt, jf, k = prog[pc]
        if code == 0x20:
            acc = struct.unpack_from('<I', data, k)[0]
            pc += 1
        elif code == 0x15:
            pc += 1 + (jt if acc == k else jf)
        elif code == 0x35:
            pc += 1 + (jt if acc >= k else jf)
        elif code == 0x06:
            return k
        else:
            raise AssertionError(f'unknown BPF code {code:#x}')
    raise AssertionError('the program does not end')


class SlotTable(unittest.TestCase):
    def test_ids_distinct_in_range_and_not_trusted_or_reserved(self):
        t = P.slot_table(64)
        self.assertEqual(P.table_problems(t), [])
        uids = [r['uid'] for r in t]
        self.assertEqual(len(set(uids)), 64)
        for u in uids:
            self.assertTrue(P.SLOT_BASE <= u < P.SLOT_BASE + P.MAX_SLOTS)
            self.assertNotIn(u, (0, 65534, P.T_A, P.T_H, P.GID_GPU, P.GID_CODE))

    def test_bad_k(self):
        for k in (0, 65, -1, True, 2.0, '2', None):
            with self.assertRaises(P.PolicyError, msg=repr(k)):
                P.slot_table(k)

    def test_problems_found(self):
        t = P.slot_table(3)
        dup = [dict(r) for r in t]
        dup[2]['uid'] = dup[1]['uid']
        self.assertTrue(any('shared' in p for p in P.table_problems(dup)))
        tr = [dict(r) for r in t]
        tr[0]['uid'] = P.T_A
        self.assertNotEqual(P.table_problems(tr), [])
        nb = [dict(r) for r in t]
        nb[0]['gid'] = 65534
        self.assertTrue(any('reserved' in p for p in P.table_problems(nb)))
        self.assertTrue(any('in use' in p for p in P.table_problems(t, used_uids={P.SLOT_BASE + 1})))
        self.assertTrue(any('trusted uid' in p for p in P.table_problems(t, used_uids={P.T_H})))
        self.assertNotEqual(P.table_problems([]), [])
        self.assertNotEqual(P.table_problems(['x']), [])
        self.assertNotEqual(P.table_problems([{'slot': 1, 'uid': P.SLOT_BASE, 'gid': P.SLOT_BASE}]), [])

    def test_ids_in_passwd(self):
        self.assertEqual(P.ids_in_passwd('root:x:0:0::/root:/bin/sh\nnobody:x:65534:65534::/:/bin/false\nbad\n'),
                         {0, 65534})


class Environment(unittest.TestCase):
    SRC = {'LANG': 'C.UTF-8', 'PATH': '/evil', 'HOME': '/root', 'CONTAINER_API_KEY': FAKE, 'HF_TOKEN': FAKE,
           'VAST_CONTAINERLABEL': FAKE, 'CUDA_VISIBLE_DEVICES': '0', 'CHARGEN_SLOT': '3', 'CHARGEN_API_KEY': FAKE,
           'CHARGEN_HF_TOKEN': FAKE, 'SSH_AUTH_SOCK': FAKE, 'PUBLIC_KEY': FAKE, 'JUPYTER_TOKEN': FAKE,
           'OPENAI_API_KEY': FAKE, 'AWS_SECRET_ACCESS_KEY': FAKE, 'WANDB_API_KEY': FAKE, 'LD_PRELOAD': FAKE,
           'PYTHONPATH': FAKE, 'GH_TOKEN': FAKE, 'MY_PASSWORD': FAKE, 'DB_PASSWD': FAKE, 'X_SECRET': FAKE,
           'ANTHROPIC_API_KEY': FAKE, 'CONTAINER_ID': FAKE, 'OPEN_BUTTON_TOKEN': FAKE}

    def test_allowlist_and_second_check(self):
        env = ES.trusted_env(self.SRC, '/var/chargen/serve', {'CHARGEN_BOX': '1'})
        self.assertNotIn(FAKE, env.values())
        self.assertEqual(env['PATH'], ES.FIXED_PATH)
        self.assertEqual(env['HOME'], '/var/chargen/serve')
        self.assertEqual(env['CHARGEN_SLOT'], '3')
        self.assertEqual(env['CHARGEN_BOX'], '1')
        for k in ('CONTAINER_API_KEY', 'CHARGEN_API_KEY', 'LD_PRELOAD', 'PYTHONPATH', 'SSH_AUTH_SOCK'):
            self.assertNotIn(k, env)
        self.assertNotIn(FAKE, repr(ES.dropped_names(self.SRC, env)))

    def test_extra_cannot_add_a_secret(self):
        env = ES.trusted_env({}, '/h', {'CHARGEN_TOKEN': FAKE, 'CONTAINER_API_KEY': FAKE})
        self.assertNotIn(FAKE, env.values())

    def test_secret_names(self):
        for n in ('CONTAINER_API_KEY', 'HF_TOKEN', 'VAST_X', 'a_secret', 'MY_PASSWD', 'GH_TOKEN', 'SSH_AUTH_SOCK'):
            self.assertTrue(ES.is_secret_name(n), n)
        for n in ('LANG', 'CUDA_VISIBLE_DEVICES', 'CHARGEN_SLOT', 'CHARGEN_KEEPER_FD', 'OMP_NUM_THREADS'):
            self.assertFalse(ES.is_secret_name(n), n)

    def test_names_in_text_never_values(self):
        text = f'export CONTAINER_API_KEY={FAKE}\nLANG=C\n  HF_TOKEN="{FAKE}"\n# X_TOKEN={FAKE}\n'
        names = ES.secret_names_in_text(text)
        self.assertEqual(names, ['CONTAINER_API_KEY', 'HF_TOKEN'])
        self.assertNotIn(FAKE, repr(names))

    def test_scrub_plan_paths_and_modes_only(self):
        files = {'/etc/environment': (0o100644, 0, 0, f'CONTAINER_API_KEY={FAKE}\n'),
                 '/root': (0o40755, 0, 0, None),
                 '/etc/profile': (0o100644, 0, 0, f'export CONTAINER_API_KEY={FAKE}\n'),
                 '/etc/bash.bashrc': (0o100644, 0, 0, 'export LANG=C\n'),
                 '/root/.bashrc': (0o100600, 0, 0, f'export HF_TOKEN={FAKE}\n')}
        plan = ES.scrub_plan(files)
        self.assertNotIn(FAKE, repr(plan))
        got = {p['path']: p['chmod'] for p in plan}
        self.assertEqual(got, {'/etc/environment': 0o600, '/root': 0o700, '/etc/profile': 0o640})
        ok = ES.scrub_plan({'/etc/environment': (0o100600, 0, 0, None), '/root': (0o40700, 0, 0, None)})
        self.assertEqual(ok, [])


class Host(unittest.TestCase):
    GOOD = {'kernel': '5.15.0-91-generic', 'machine': 'x86_64', 'landlock_abi': 1, 'seccomp_filter': True,
            'wsl': False}

    def test_good_host(self):
        r = P.classify_host(self.GOOD)
        self.assertTrue(r['ok'], r)
        self.assertIn('landlock_abi_1_below_6', r['flags'])

    def test_refusals(self):
        cases = {'HOST_NO_LANDLOCK': {'landlock_abi': 0}, 'kernel_below_5_13': {'kernel': '5.12.19'},
                 'no_seccomp_filter': {'seccomp_filter': False}, 'not_x86_64': {'machine': 'aarch64'},
                 'wsl_or_unknown': {'wsl': None}, 'kernel_unknown': {'kernel': 'x'}}
        for code, change in cases.items():
            r = P.classify_host(dict(self.GOOD, **change))
            self.assertFalse(r['ok'], code)
            self.assertIn(code, r['refusals'])
        for bad in (None, '1', True, -1):
            self.assertIn('HOST_NO_LANDLOCK', P.classify_host(dict(self.GOOD, landlock_abi=bad))['refusals'])
        self.assertTrue(P.classify_host(dict(self.GOOD, kernel='5.13.0'))['ok'])
        hive = P.classify_host(dict(self.GOOD, kernel='6.10.0-hiveos', landlock_abi=0))
        self.assertIn('hiveos_kernel', hive['flags'])
        self.assertIn('HOST_NO_LANDLOCK', hive['refusals'])


class KeeperLandlock(unittest.TestCase):
    """T12 must: what start_box.py demands of a keeper's hello report, by host ABI."""

    def test_expected_by_abi(self):
        self.assertEqual(P.keeper_landlock_expected(1), {'abi': 1, 'fs': 0x1FFF, 'net': 0, 'scoped': 0})
        self.assertEqual(P.keeper_landlock_expected(3), {'abi': 3, 'fs': 0x7FFF, 'net': 0, 'scoped': 0})
        self.assertEqual(P.keeper_landlock_expected(4), {'abi': 4, 'fs': 0x7FFF, 'net': 3, 'scoped': 0})
        self.assertEqual(P.keeper_landlock_expected(6), {'abi': 6, 'fs': 0xFFFF, 'net': 3, 'scoped': 3})
        self.assertEqual(P.keeper_landlock_expected(7), {'abi': 7, 'fs': 0xFFFF, 'net': 3, 'scoped': 3})

    def test_problems(self):
        good = {'abi': 7, 'fs': 0xFFFF, 'net': 3, 'scoped': 3, 'rules': 12}
        self.assertEqual(P.keeper_landlock_problems(good, 7), [])
        for bad, abi in ((None, 7), ({}, 7), (dict(good, rules=True), 7), (dict(good, extra=1), 7),
                         (dict(good, scoped=0), 7), (dict(good, fs=0xEFFF), 7), (dict(good, net=0), 7),
                         (dict(good, abi=6), 7), (dict(good, rules=3), 7), (good, 0), (good, None), (good, True)):
            self.assertNotEqual(P.keeper_landlock_problems(bad, abi), [], (bad, abi))


class Budget(unittest.TestCase):
    CG = {'cpu_max': '2400000 100000', 'memory_max': str(85 << 30), 'pids_max': '7680', 'pids_current': '300'}

    def test_cpu_max_not_nproc(self):
        self.assertEqual(P.parse_cpu_max('2400000 100000'), 24.0)
        self.assertIsNone(P.parse_cpu_max('max 100000'))
        r = P.budget(self.CG, 8, host_cpus=128)
        self.assertEqual(r['cpus'], 24.0)                 # cpu.max wins over the host figure
        self.assertTrue(r['ok'], r)
        self.assertEqual(r['k_max'], min(int((24 - 2) // 2), int(((85 << 30) - (8 << 30)) // (6 << 30)),
                                         int((7680 - 300 - 512) // 96)))

    def test_refuse_never_lower(self):
        r = P.budget(dict(self.CG, cpu_max='800000 100000'), 8)
        self.assertFalse(r['ok'])
        self.assertEqual(r['k'], 8)
        self.assertEqual(r['k_max'], 3)

    def test_pids_bound(self):
        r = P.budget(dict(self.CG, pids_max='1200', pids_current='300'), 8)
        self.assertFalse(r['ok'])
        self.assertEqual(r['k_max'], (1200 - 300 - 512) // 96)

    def test_unlimited_needs_host_figures(self):
        cg = {'cpu_max': 'max 100000', 'memory_max': 'max', 'pids_max': 'max', 'pids_current': '5'}
        self.assertFalse(P.budget(cg, 1)['ok'])
        self.assertTrue(P.budget(cg, 1, host_cpus=16, host_mem=64 << 30)['ok'])

    def test_malformed(self):
        for bad in ('', '1 2 3', '-5 100000', 'x y'):
            with self.assertRaises((P.PolicyError, ValueError)):
                P.parse_cpu_max(bad)
        with self.assertRaises(P.PolicyError):
            P.parse_max('12k')
        for k in (0, True, None, 1.5):
            self.assertFalse(P.budget(self.CG, k)['ok'])


class Floor(unittest.TestCase):
    def setUp(self):
        self.prog = TE.floor_program()

    def test_families(self):
        for nr in (41, 53):
            self.assertEqual(run_bpf(self.prog, nr, args=(1, 1, 0, 0, 0, 0)), TE.LD.RET_ALLOW)
            for fam in (2, 10, 16, 17, 40, 0, 1 << 32 | 2):
                want = TE.LD.RET_ERRNO | TE.LD.EPERM
                if fam & 0xFFFFFFFF == 1:
                    want = TE.LD.RET_ALLOW
                self.assertEqual(run_bpf(self.prog, nr, args=(fam, 1, 0, 0, 0, 0)), want, (nr, fam))

    def test_denied_calls(self):
        for name, nr in TE.FLOOR_DENY.items():
            self.assertEqual(run_bpf(self.prog, nr), TE.LD.RET_ERRNO | TE.LD.EPERM, name)
        for name in ('io_uring_setup', 'io_uring_enter', 'io_uring_register', 'ptrace', 'process_vm_readv',
                     'process_vm_writev', 'pidfd_getfd'):
            self.assertIn(name, TE.FLOOR_DENY)

    def test_everything_else_allowed_and_arch_checked(self):
        for nr in (0, 1, 2, 42, 49, 50, 56, 57, 59, 62, 257, 435):
            self.assertEqual(run_bpf(self.prog, nr), TE.LD.RET_ALLOW, nr)
        self.assertEqual(run_bpf(self.prog, 0, arch=0x40000003), TE.LD.RET_KILL_PROCESS)
        self.assertEqual(run_bpf(self.prog, 0x40000000 + 41), TE.LD.RET_KILL_PROCESS)


class KeeperEnv(unittest.TestCase):
    def test_keeper_env_equals_the_sandbox_env(self):
        os.environ['CHARGEN_LAPTOP'] = '1'                 # S66: import sandbox as a laptop harness
        sys.path.insert(0, TE.PROTO)
        try:
            import sandbox
            import slot_keeper
        finally:
            sys.path.remove(TE.PROTO)
        for w in ('/var/chargen/slots/3/sessions/cgs-x/work', '/w'):
            self.assertEqual(slot_keeper.env_for(w), sandbox.env_for(w))


class DropStatus(unittest.TestCase):
    def status(self, uid='61100', gid='61100', groups='', prm='0', eff='0', amb='0', nnp='1'):
        return (f'Name:\tpython\nUid:\t{uid}\t{uid}\t{uid}\t{uid}\nGid:\t{gid}\t{gid}\t{gid}\t{gid}\n'
                f'Groups:\t{groups}\nCapPrm:\t{int(prm):016x}\nCapEff:\t{int(eff):016x}\nCapAmb:\t{int(amb):016x}\n'
                f'NoNewPrivs:\t{nnp}\n')

    def test_pass_and_each_failure(self):
        self.assertEqual(drop.identity_problems(self.status(), 61100, 61100), [])
        self.assertEqual(drop.identity_problems(self.status(groups='61002 61003'), 61100, 61100, (61003, 61002)), [])
        bad = {'uid': self.status(uid='0'), 'gid': self.status(gid='0'), 'groups': self.status(groups='0'),
               'prm': self.status(prm='1'), 'eff': self.status(eff='1'), 'amb': self.status(amb='4'),
               'nnp': self.status(nnp='0')}
        for k, s in bad.items():
            self.assertNotEqual(drop.identity_problems(s, 61100, 61100), [], k)
        mixed = self.status().replace('Uid:\t61100\t61100\t61100\t61100', 'Uid:\t61100\t0\t61100\t61100')
        self.assertNotEqual(drop.identity_problems(mixed, 61100, 61100), [])

    def test_drop_to_root_refused(self):
        for args in ((0, 61100), (61100, 0), (61100, 61100, (0,)), (-1, 5), (True, 5)):
            with self.assertRaises(drop.DropError):
                drop.drop(*args)


class StartSh(unittest.TestCase):
    """start.sh is a thin root entry: bash syntax, an empty environment with a fixed PATH, start_box.py run isolated
    with the fixed code and agent trees, and the caller's arguments passed through."""

    def test_start_sh(self):
        import subprocess
        p = os.path.join(BOX, 'start.sh')
        self.assertEqual(subprocess.run(['bash', '-n', p], capture_output=True).returncode, 0)
        with open(p) as f:
            text = f.read()
        for want in ('exec env -i PATH=', ' -I -B "$HERE/start_box.py"', '--agent /opt/chargen/agent',
                     '--manifest /opt/chargen/agent/MANIFEST.json', '"$@"', 'set -euo pipefail'):
            self.assertIn(want, text)
        self.assertNotIn('$CHARGEN', text)                               # no environment-chosen path as root


class KeeperWorkPath(unittest.TestCase):
    """M33: the keeper starts agent processes only in a work folder inside its own slot's sessions folder, owned by
    the trusted uid with the slot's group, named without a link."""

    def test_work_ok(self):
        import shutil
        import tempfile
        import slot_keeper
        base = tempfile.mkdtemp(prefix='cg-wok-')
        self.addCleanup(shutil.rmtree, base)
        w = os.path.join(base, 'sessions', 'cgs-1', 'work')
        os.makedirs(w)
        out = os.path.join(base, 'elsewhere', 'work')
        os.makedirs(out)
        os.symlink(w, os.path.join(base, 'sessions', 'link'))
        k = slot_keeper.Keeper(0, None, os.path.realpath(base), os.getuid(), '/nonexistent')
        self.assertTrue(k.work_ok(os.path.realpath(w)))
        self.assertFalse(k.work_ok(os.path.realpath(out)))
        self.assertFalse(k.work_ok(os.path.join(os.path.realpath(base), 'sessions', 'link')))
        self.assertFalse(k.work_ok(os.path.realpath(w) + '/../../../elsewhere/work'))
        self.assertFalse(k.work_ok(7))
        k2 = slot_keeper.Keeper(0, None, os.path.realpath(base), os.getuid() + 1, '/nonexistent')
        self.assertFalse(k2.work_ok(os.path.realpath(w)))                 # not owned by the trusted uid


class RootChildren(unittest.TestCase):
    """start_box.root_children on a fake /proc (the S33 final check of 16 Nov, SHOULD 1): the uid is tested right after
    the status read, every thread's children file is walked, a pid that is gone is skipped, and a live pid whose
    status or children cannot be read is bad. The namespace test (N7) checks real processes."""
    TA = '61000\t61000\t61000\t61000'

    def proc(self, procs):
        """procs: {pid: (uid line or None for no status file, {tid: [children] or None for no children file})}."""
        d = tempfile.mkdtemp(prefix='cg-fakeproc-')
        self.addCleanup(shutil.rmtree, d)
        for pid, (uid, tasks) in procs.items():
            base = os.path.join(d, str(pid))
            os.makedirs(os.path.join(base, 'task'))
            if uid is not None:
                with open(os.path.join(base, 'status'), 'w') as f:
                    f.write('Name:\tx\n' + (f'Uid:\t{uid}\n' if uid else '') + 'Gid:\t61000\t61000\t61000\t61000\n')
            for tid, kids in tasks.items():
                os.makedirs(os.path.join(base, 'task', str(tid)))
                if kids is not None:
                    with open(os.path.join(base, 'task', str(tid), 'children'), 'w') as f:
                        f.write(' '.join(map(str, kids)) + (' ' if kids else ''))
        return d

    def rc(self, procs, pids):
        import start_box
        return start_box.root_children(pids, proc=self.proc(procs))

    def test_a_root_child_of_another_thread_is_found(self):
        procs = {100: (self.TA, {100: [101], 105: [102]}), 101: (self.TA, {101: []}), 102: ('0\t0\t0\t0', {102: []})}
        self.assertEqual(self.rc(procs, [100]), [102])

    def test_any_of_the_four_uids(self):
        for uid in ('0\t61000\t61000\t61000', '61000\t0\t61000\t61000', '61000\t61000\t0\t61000',
                    '61000\t61000\t61000\t0'):
            self.assertEqual(self.rc({110: (uid, {110: []})}, [110]), [110], uid)

    def test_a_clean_tree_and_a_gone_pid(self):
        procs = {120: (self.TA, {120: [121, 122]}), 121: (self.TA, {121: []})}       # 122 is gone
        self.assertEqual(self.rc(procs, [120]), [])

    def test_unreadable_children_are_bad(self):
        self.assertEqual(self.rc({130: (self.TA, {130: [], 131: None})}, [130]), [130])

    def test_an_unreadable_status_is_bad(self):
        self.assertEqual(self.rc({140: (None, {140: []})}, [140]), [140])

    def test_no_uid_line_is_bad(self):
        self.assertEqual(self.rc({150: ('', {150: []})}, [150]), [150])


if __name__ == '__main__':
    unittest.main()
