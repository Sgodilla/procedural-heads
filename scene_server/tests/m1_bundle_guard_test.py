"""M1 exit 11 (R2 gate G30 in every M1 box session) and P8's bundle musts: scene_server/bundle_guard.py, the M1 box
script v2 (m1_box_v2.py, m1_box_v2_side.py) and m1_box.py's retirement. Chargen P8, 16 Nov 2026. Claude-written test
code. Plain Python.

    cd procedural-heads && nice -n 19 <the pinned venv python> -I -B scene_server/tests/m1_bundle_guard_test.py

No box, no network, no Vast call, no ssh and no real state. vastbox's state, log and journal paths are resolved inside
a temp HOME and asserted to be there before anything else runs. TS14's guard runs on a fixture list: every one of its
path globals is pointed at this test's temp folder and asserted to be there. The vastbox child gets the same through
a shim. No MetaHuman file is read, except the real-tree checks: the read-only lists of styles2.json and
serverlib/data, git's tracked list, and the HDRI rule's counts. Those print counts only, never an id.

  Allowlist   The guard refuses each of these:
                - a file that is not on the allowlist;
                - a wrong or missing pin (fixed, git, pin-set);
                - a path that two rules match;
                - a '*' that would cross '/';
                - a denied name, also when a rule allows it and in another case or form (the H3 list,
                  h3_shadow_assignments.json, a list file, serverlib/tools/, lash_roots.npz, HDRI images);
                - a MetaHuman file to a judge box, outside mh/, or from a source off D: (a sibling folder with
                  D:'s prefix too);
                - a file whose rule's roles leave out the box's role, whatever its class;
                - an ill-formed or repeated path;
                - an empty plan, an unknown role or a faulty allowlist (these refuse every file);
                - a content check that fails or cannot run; the check reads the archived bytes.
              No verdict prints a path under mh/ in plain.
  Sources     MUST 1: a source path (written or resolved) with a DENY name or part, or under TS14's PRIVATE_DIRS
              or a PRIVATE_NAMES folder, is refused by source_problem() and so by check_plan (src and via); a
              written private path is never resolved; a regular file with more than one link (a hard link) is
              refused; TS14 that raises or does not say ok is a refusal.
  Placed      An mh rule placed at one exact code/ path needs its source folders; its file comes only from them and
              goes only to server and render boxes.
  Tree        check_tree (the box-side check) refuses an extra, missing or changed file, a link, and a path listed
              outside the bundle folders. read_sums refuses malformed, repeated and ill-formed lines.
  BoxSide     m1_box_v2_side.check on a temp work folder, with TS14 shimmed to the fixture list:
                - clean: passes;
                - refused: a DiffLocks groom fetched on the box (under any name), a list file in serverlib/data/, a
                  changed file, the wrong SHA256SUMS.
  Stage       m1_box_v2.stage on the real tree's code (git) plus fixture data parts, both guards in process. It
              covers BUILD_PLAN M1 exit 11's cases:
                - 176f842's styles (mid_wavy, short_wavy_b: .npz, .json and .part names) are refused before any
                  upload, and no stage is written;
                - twists alone passes;
                - a listed file under another name is refused by sha;
                - a missing list, a missing pin or the wrong pin refuses every upload;
                - a part whose pin is TBD, a pin-set that is not the pinned one, a source changed after pinning, and
                  a MetaHuman source off D: are refused;
                - a judge role is refused;
                - the code part holds exactly the 4 serverlib/data files and no list, tools or m1_box.py;
                - the lash_rule record, the B10 manifest (against the staged commit's styles2.json) and the env
                  part (PS1, the coordinator's ruling of 17 Nov: P3's manifest at prim/env.py's pin, the subset it
                  pins and the maps of its rows, every row drawable; nothing else under data/env/) are checked;
                - every pin-set source passes TS14 (as (src, box) pairs) before an archive is built, and the archives
                  pass it after; a source that changes while it is archived is refused;
                - a refusal leaves nothing staged; a failed self-pin stages nothing; a real stage holds exactly its
                  run profile's parts.
  Push        push sends every staged file through vastbox put only, after load_stage derives everything again
              (MUST 2): the registered PREREG and its blob at the commit, the record's commit and profile, exactly
              the profile's uploads, plan.json's bytes and plan, the pin-sets, every tar member (a regular file whose
              name and sha256 are a derived row), SHA256SUMS, then both guards. Each refusal sends nothing (D1, D2,
              D4). put refuses a file that changed between the check and the upload; the real vb() stops on
              vastbox's exit 5; the on-box upload command checks the sha256 before it unpacks (run by a local
              bash); verify needs exit 0 and the exact last line (D3). An unregistered PREREG refuses create and
              push.
  Parts       The run profiles (r3a never ships hair), the eyes part (its pin-set is exactly its index's pattern
              files, with the index's sha256s), and the four settings files: from D: only (their SHA256SUMS is
              no link), placed at their repo paths, never in code.tar, refused to a judge box.
  EnvChecks   The env subset's and maps' checks (PS1, rulings (b) and (c)) on fixture manifests, and the env rules.
  SelfPin     The running m1_box_v2.py, bundle_guard.py, licence_guard.py, hdri_rule.py, prim/env.py,
              prim/hdri_manifest.py and prim/eyes.py must be their blobs at the commit, which must hold the side
              script (a temp git repository).
  Cli         main()'s stage glue: --prereg is for DRYRUN only, --profile and --parts reach stage (the
              reviewer's DemoCli).
  Vastbox     bench/vastbox.py put, run in a child process with HOME and VASTBOX_* in a temp folder (asserted
              first), scp recorded, and TS14 shimmed to the fixture list:
                - a DiffLocks style's file is refused with exit 5 and nothing sent;
                - twists reaches scp;
                - m1_box_v2.put goes through it.
  RealTree    Read-only checks on the real tree:
                - OWN_STYLES are exactly styles2.json's coil and p1 styles (no DiffLocks style);
                - the real code collection holds the 4 serverlib/data files and none of the trusted-side or retired
                  files, and passes the guard with git pins for server and render; a judge box gets all of it but
                  the R3a runner and measure service (runner/*.py, scene_server/measure/), which code.tar holds;
                - the real eyes index passes the cross-check, and its pattern files on D: hash as it says;
                - the side script's lists equal the script's;
                - the real HDRI rule refuses an env manifest, subset or map that holds a reserved id (counts only);
                - the env part's names and pin are this tree's prim/env.py and prim/hdri_manifest.py; the laptop's
                  P3 folder on D: passes the env checks (only when D: is mounted);
                - P6's pins equal the script's, when P6's files are in the tree;
                - the D: copies of the four settings files go to server and render boxes, never a judge's;
                - m1_box.py refuses to run as a script and keeps its STYLES;
                - m1_box_v2.py runs no copy tool itself and starts no process outside git() and vb().
"""
import ast
import contextlib
import hashlib
import io
import json
import os
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
import types
import unittest
import zipfile
from unittest import mock

TESTS = os.path.dirname(os.path.abspath(__file__))
SS = os.path.dirname(TESTS)
ROOT = os.path.dirname(SS)
for _p in (SS, TESTS):
    if _p not in sys.path:
        sys.path.insert(0, _p)
sys.dont_write_bytecode = True

import bundle_guard as BG  # noqa: E402
import m1_box_v2 as MB  # noqa: E402
import m1_box_v2_side as SIDE  # noqa: E402
from prim import hdri_manifest as HMF  # noqa: E402   (P3's manifest form: the env part's fixtures)
if ROOT not in sys.path:
    sys.path.append(ROOT)
from testneeds import file_reason, has_git_object, needs_file, needs_git_object  # noqa: E402

LG = BG.licence_module()
SID1, SID2 = 'c0001_s2_base_11_idx_102', 'c0002_s1_base_12_idx_103'      # fixture DiffLocks source ids (TS14's form)
SCALP = b'ply\nformat ascii 1.0\ncomment fixture SMPL-X scalp\n'
SMPLX = b'ply\nformat ascii 1.0\ncomment base\n'
TMP_BASE = os.environ.get('P8_TEST_TMP') or None
RULING = 'L1a m1 test ruling (stand-ins only)'           # --ruling of the box verbs (L1a fix round 1 NIT)
HELP_FIXTURE = 'design/primitives/proto/chargen'         # a tracked tree at HEAD that stands for the R3a help tree
MHS_SUMS = '195705ee1c8d46d9a1d3e81e56209347dbe6447a9276bc3b2a7ea8c28228d0d6'   # D: mh_settings/SHA256SUMS

# Inputs this repository does not ship. A stage of the real tree archives the code at a commit (a git checkout) and
# reads the stored hair-style table at that commit; the real-tree checks read the files they name.
HAS_HEAD = has_git_object('HEAD')
needs_head = needs_git_object('HEAD', 'a git checkout of this repository (a stage archives the code at a commit)')


def stage_reason():
    """Why a stage of this tree cannot run here, or None."""
    if not HAS_HEAD:
        return ("needs a git checkout of this repository (a stage archives the code at a commit): git object HEAD "
                "is not in this repository's history")
    return file_reason(MB.STYLES_REL, 'the stored hair-style table') or (
        None if has_git_object(f'HEAD:{MB.STYLES_REL}') else
        f"needs the stored hair-style table at the staged commit: git object HEAD:{MB.STYLES_REL} is not in this "
        "repository's history (commit the file)")


STAGE_WHY = stage_reason()
needs_stage = unittest.skipIf(STAGE_WHY is not None, STAGE_WHY or '')
needs_styles = needs_file(MB.STYLES_REL, 'the stored hair-style table')
DATA_REL = 'design/primitives/serverlib/data/'
needs_serverlib_data = [
    needs_file(DATA_REL + 'h3_reserve_registration.json', 'the registration of the held-out view band'),
    needs_file(DATA_REL + 'h3_reserve_list.json', 'the held-out reserve list'),
    needs_file([DATA_REL + n for n in MB.SERVERLIB_DATA], 'the location-group tables the registration pins'),
    needs_file(DATA_REL + 'r3a_eval_shot.json', 'the evaluation-shot table')]
needs_calibration = needs_file(['scene_server/measure/data/shape_calibration_v1.json',
                                'scene_server/measure/data/shape_calibration_v1.json.sha256'],
                               'the shape calibration table (fitted on MetaHuman renders)')


def rnd(label, n):
    return b''.join(hashlib.sha256(b'%s %d' % (label.encode(), i)).digest() for i in range(-(-n // 32)))[:n]


def npy(data):
    head = "{'descr': '|u1', 'fortran_order': False, 'shape': (%d,), }" % len(data)
    head += ' ' * (-(10 + len(head) + 1) % 64) + '\n'
    return b'\x93NUMPY\x01\x00' + struct.pack('<H', len(head)) + head.encode('latin-1') + data


def npz(members):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w') as z:
        for n, data in members:
            z.writestr(zipfile.ZipInfo(n, date_time=(1980, 1, 1, 0, 0, 0)), data, compress_type=zipfile.ZIP_STORED)
    return buf.getvalue()


def write(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'wb') as f:
        f.write(data if isinstance(data, bytes) else data.encode('utf-8'))
    return path


def rd(path, mode='rb'):
    with open(path, mode) as f:
        return f.read()


def sha(b):
    return hashlib.sha256(b if isinstance(b, bytes) else b.encode('utf-8')).hexdigest()


def head_help_pin(commit, tree=HELP_FIXTURE):
    """The sha256 of a help tree's manifest at commit, derived here on its own (git ls-tree and cat-file): the
    bundle_guard sums text of '<sha256>  code/<path>' over every tracked file under tree."""
    rows = {}
    for rec in MB.git('ls-tree', '-r', '-z', commit, '--', tree).split('\0'):
        if rec:
            path = rec.split('\t', 1)[1]
            rows['code/' + path] = sha(MB.git('cat-file', 'blob', f'{commit}:{path}', binary=True))
    return sha(''.join(f'{rows[p]}  {p}\n' for p in sorted(rows)))


def under(p, top):
    rp, rt = os.path.realpath(p), os.path.realpath(top)
    return rp == rt or rp.startswith(rt + os.sep)


def env_part(ids, md5_of=None):
    """A fixture env part in P3's form (prim/hdri_manifest: its canonical JSON, made-up rows; ids fit its ID_RE):
    {box: bytes} of the manifest, its subset and one map per row (made-up bytes). md5_of: {id: md5} for rows whose md5
    is given (else one made from the id)."""
    files, rows, stats = {}, [], {}
    for i, hid in enumerate(sorted(ids)):
        md5 = (md5_of or {}).get(hid) or hashlib.md5(f'p3 fixture file {hid}'.encode()).hexdigest()
        blob = rnd(f'fixture map {hid}', 700)
        e = {'hdri_id': hid, 'md5': md5, 'map_sha256': sha(blob), 'version': 'v3', 'mean_lum': 1.0 + i}
        stats[HMF.stats_key(md5)] = e
        rows.append({'id': hid, 'class': 'studio', 'md5': md5, 'files_hash': None, 'whitebalance_k': None,
                     'map_sha256': e['map_sha256'], 'entry_sha256': sha(HMF.canonical(e))})
        files[f'{MB.ENV_MAPS}/{HMF.map_name(md5)}'] = blob
    sub = HMF.canonical({'meta': {'n': len(rows)}, 'stats': stats})
    files[MB.ENV_SUBSET] = sub
    files[MB.ENV_MANIFEST] = HMF.canonical({'schema': HMF.SCHEMA, 'n': len(rows), 'rows': rows,
                                            'subset': {'file': HMF.SUBSET_NAME, 'sha256': sha(sub)},
                                            'sources': {k: 'e' * 64 for k in HMF.SOURCE_KEYS}})
    return files


def env_prims_of(case, files, pin=None, laptop=True):
    """Patch MB.ENV_PRIMS (restored at the case's cleanup) to a stand-in prim/env.py whose pin is the sha256 of files'
    manifest (or pin) and whose laptop folder (a new temp folder) holds that manifest (laptop=False: an
    empty folder), with the real prim/hdri_manifest. Returns the folder."""
    top = getattr(case, 'tmp', None)
    if top is None:                                         # a case with no temp folder of its own (RealTree)
        top = tempfile.mkdtemp(prefix='p8env-', dir=TMP_BASE)
        case.addCleanup(shutil.rmtree, top, True)
    d = tempfile.mkdtemp(prefix='laptop_env_', dir=top)
    if laptop:
        write(os.path.join(d, 'hdri_manifest.json'), files[MB.ENV_MANIFEST])
    pe = types.SimpleNamespace(HDRI_MANIFEST_SHA256=pin or sha(files[MB.ENV_MANIFEST]), HDRI_MANIFEST_DIR=d,
                               HDRI_MANIFEST_NAME='hdri_manifest.json')
    p = mock.patch.object(MB, 'ENV_PRIMS', types.SimpleNamespace(pe=pe, hmf=HMF))
    p.start()
    case.addCleanup(p.stop)
    return d


class Fixture:
    """TS14's fixture layout: the hair library manifest names mid_wavy and short_wavy_b (DiffLocks) and twists (p1);
    the store holds their grooms; two body_data copies of the raw MPI files lie in a licensed stand-in; a private
    folder; the list and its pin. d_root stands in for D: (MH_LOCAL_ROOTS)."""

    def __init__(self, tmp):
        j = os.path.join
        self.tmp = tmp
        self.manifest = j(tmp, 'repo', 'mh_hair2', 'styles2.json')
        self.store = j(tmp, 'store')
        self.dl, self.mpi = j(tmp, 'licensed_a'), j(tmp, 'licensed_b')
        body1, body2 = j(self.dl, 'converted_h0', 'body_data'), j(self.dl, 'extracted', 'ds', 'body_data')
        self.private = j(tmp, 'private_area')
        self.list = j(tmp, 'frozen', 'licence_list.json')
        self.pin = self.list + '.sha256'
        self.spool = j(tmp, 'spool')
        self.d_root = j(tmp, 'd_drive')
        for d in (self.spool, os.path.dirname(self.list), self.private, self.mpi, self.d_root):
            os.makedirs(d, exist_ok=True)
        self.groom = {'mid_wavy': npz([('main__pts.npy', npy(rnd('fixture DiffLocks groom a', 6000)))]),
                      'short_wavy_b': npz([('main__pts.npy', npy(rnd('fixture DiffLocks groom b', 6000)))]),
                      'twists': npz([('main__pts.npy', npy(rnd('fixture own twists', 6000)))])}
        styles = {'mid_wavy': {'params': {'source': {'kind': 'difflocks', 'style': SID1}}},
                  'short_wavy_b': {'params': {'source': {'kind': 'difflocks', 'style': SID2}}},
                  'twists': {'params': {'source': {'kind': 'p1'}}}}
        write(self.manifest, json.dumps({'_what': 'P8 fixture hair library', 'styles': styles}, indent=1))
        self.side = {}
        for s, v in styles.items():
            write(j(self.store, s + '.npz'), self.groom[s])
            src = v['params']['source']
            self.side[s] = json.dumps({'style': s, 'kind': src['kind'], 'params': {'source': src}})
            write(j(self.store, s + '.json'), self.side[s])
        for d in (body1, body2):
            write(j(d, 'scalp.ply'), SCALP)
            write(j(d, 'smplx_base.ply'), SMPLX)
        self.globals = {'LIST_PATH': self.list, 'PIN_PATH': self.pin, 'MANIFEST': self.manifest, 'STORE': self.store,
                        'BODY_DIRS': [body1, body2], 'PACK_DIR': j(self.dl, 'h1_pack'),
                        'CONVERTED_DIR': j(self.dl, 'converted_h0'), 'LICENSED_ROOTS': [self.dl, self.mpi],
                        'PRIVATE_DIRS': [self.private], 'SPOOL_DIR': self.spool}

    def apply(self, case, lg=LG):
        """Point every TS14 path global at the fixture (asserted under tmp), build and adopt the list; restored at the
        case's cleanup."""
        case.assertEqual(sorted(lg.PATH_GLOBALS), sorted(self.globals))
        old = {k: getattr(lg, k) for k in lg.PATH_GLOBALS}
        case.addCleanup(lambda: [setattr(lg, k, v) for k, v in old.items()])
        for k, v in self.globals.items():
            setattr(lg, k, tuple(v) if isinstance(v, list) else v)
            for p in ([v] if isinstance(v, str) else v):
                case.assertTrue(under(p, self.tmp), f'{k} is not under the test folder')
        lg.write_list(lg.build_list('b'), self.list)
        write(self.pin, f'{sha(rd(self.list))}  licence_list.json\n')

    def rebuild(self, lg=LG):
        """The list built again (after a test adds a file to a licensed folder), and its pin."""
        lg.write_list(lg.build_list('b'), self.list, replace=True)
        write(self.pin, f'{sha(rd(self.list))}  licence_list.json\n')


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='p8bg-', dir=TMP_BASE)
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.assertNotIn('/home/', os.path.realpath(self.tmp) + '/')        # TS14's write_list refuses /home/ lists

    def roots(self, *r):
        p = mock.patch.object(BG, 'MH_LOCAL_ROOTS', tuple(r))
        p.start()
        self.addCleanup(p.stop)


R = BG.Rule
ALL = frozenset(BG.ROLES)
SR = frozenset(('server', 'render'))
H = {k: sha(k) for k in ('a', 'b', 'c', 'd')}


def entry(box, data=None, src=None, via=None, digest=None):
    return {'box': box, 'sha256': digest or sha(data if data is not None else box), 'src': src, 'via': via}


class Allowlist(Base):
    def setUp(self):
        super().setUp()
        self.mh_src = write(os.path.join(self.tmp, 'D', 'x', 'f.bin'), b'mh bytes')
        self.roots(os.path.join(self.tmp, 'D'))
        self.rules = [R('code', 'code', 'code/pkg/*.py', 'git', ALL),
                      R('fixed', 'code', 'code/fixed.json', H['a'], ALL),
                      R('mh', 'mh', 'mh/lib/**', 'pinset:lib', SR, unless=('mh/lib/skip/**',)),
                      R('data', 'data', 'data/env/*.json', 'pinset:env', SR)]
        self.pins = {'git': {'code/pkg/a.py': sha('code/pkg/a.py')},
                     'pinset:lib': {'mh/lib/x/f.bin': sha(b'mh bytes')},
                     'pinset:env': {'data/env/m.json': sha('data/env/m.json')}}

    def good(self):
        return [entry('code/pkg/a.py'), entry('code/fixed.json', digest=H['a']),
                entry('mh/lib/x/f.bin', b'mh bytes', src=self.mh_src), entry('data/env/m.json')]

    def verdict(self, plan, role='server', rules=None, pins=None, content=None):
        return BG.check_plan(plan, self.rules if rules is None else rules, role, self.pins if pins is None else pins,
                             content=content)

    def refused(self, plan, text, role='server', rules=None, pins=None, content=None):
        v = self.verdict(plan, role, rules, pins, content)
        self.assertFalse(v['ok'])
        why = ' | '.join(w for r in v['refused'] for w in r['why'])
        self.assertIn(text, why)
        return v

    def test_the_clean_plan_passes_for_server_and_render(self):
        for role in ('server', 'render'):
            v = self.verdict(self.good(), role)
            self.assertTrue(v['ok'], BG.verdict_text(v))
            self.assertEqual(v['files'], 4)

    def test_a_file_not_on_the_allowlist_is_refused(self):
        for box in ('code/pkg/b.txt', 'code/other.py', 'mh/other/f.bin', 'data/env/sub/m.json', 'vendor/x.zip'):
            with self.subTest(box):
                self.refused(self.good() + [entry(box)], 'not on the allowlist')

    def test_every_sha_is_checked(self):
        bad = dict(self.good()[0], sha256=H['b'])
        self.refused([bad] + self.good()[1:], 'is not the pinned')                        # git pin
        bad = dict(self.good()[1], sha256=H['b'])
        self.refused(self.good()[:1] + [bad] + self.good()[2:], 'is not the pinned')      # fixed pin
        bad = dict(self.good()[2], sha256=H['b'])
        self.refused(self.good()[:2] + [bad] + self.good()[3:], 'is not the pinned')      # pin-set
        self.refused(self.good() + [entry('code/pkg/z.py')], 'no pin for this file')      # no git pin
        for s in (None, 'ABC', H['a'].upper(), H['a'][:63]):
            with self.subTest(s):
                self.refused([dict(self.good()[0], sha256=s)] + self.good()[1:], 'no valid sha256')

    def test_two_matching_rules_are_refused(self):
        rules = self.rules + [R('also', 'code', 'code/pkg/a.*', 'git', ALL)]
        self.refused(self.good(), 'matches more than one rule', rules=rules)

    def test_a_star_never_crosses_a_slash_and_a_double_star_needs_a_part(self):
        self.assertFalse(BG.match('code/pkg/*.py', 'code/pkg/sub/a.py'))
        self.assertFalse(BG.match('mh/lib/**', 'mh/lib'))
        self.assertTrue(BG.match('mh/lib/**', 'mh/lib/a/b/c'))
        self.refused(self.good() + [entry('code/pkg/sub/a.py')], 'not on the allowlist')
        self.refused(self.good() + [entry('mh/lib/skip/f.bin', src=self.mh_src)], 'not on the allowlist')   # unless
        for p in ('**', 'a/**/b', 'a/b**', '/a', 'a//b'):
            with self.subTest(p):
                self.assertTrue(BG.pattern_problem(p))

    def test_the_deny_list_wins_in_any_case_or_form(self):
        rules = self.rules + [R('wide', 'code', 'code/design/primitives/serverlib/**', 'git', ALL),
                              R('wide_mh', 'mh', 'mh/hair/**', 'pinset:lib', SR)]
        boxes = ['code/design/primitives/serverlib/data/h3_reserve_list.json',
                 'code/design/primitives/serverlib/data/H3_Reserve_List.JSON',
                 'code/design/primitives/serverlib/data/h3_shadow_assignments.json',
                 'code/design/primitives/serverlib/data/drawable_list_v2.json',
                 'code/design/primitives/serverlib/tools/compute_h3_reserve.py',
                 'code/design/primitives/serverlib/hdri_frozen/x.json',
                 'mh/hair/lash_roots.npz', 'mh/hair/sky.exr', 'mh/hair/sky.HDR', 'mh/hair/Face_Cavity.png',
                 'mh/hair/scalp.ply', 'mh/hair/x_difflocks.npz', 'code/design/primitives/serverlib/m1_box.py',
                 'code/design/primitives/serverlib/HDRI_Frozen/x.json',               # 'part:', case-folded
                 'code/design/primitives/serverlib/Tools/compute.py',                 # 'path:', case-folded
                 'code/design/primitives/serverlib/data/Drawable_LIST_v2.json']
        for box in boxes:
            with self.subTest(BG.label(box)):
                pins = dict(self.pins, git={box: sha(box)}, **{'pinset:lib': {box: sha(box)}})
                self.refused(self.good() + [entry(box, src=self.mh_src)], 'denied:', rules=rules, pins=pins)
        self.assertTrue(BG.denied('code/x/h3_reserve_list.json'))
        self.assertTrue(BG.denied('code/x/H3\u200b_reserve_list.json'))          # a format character is removed
        self.assertTrue(BG.denied('mh/lash_roots.NPZ'))

    def test_a_rule_s_roles_hold_for_every_class(self):
        rules = self.rules + [R('code_sr', 'code', 'code/sr.json', 'git', SR)]
        pins = dict(self.pins, git=dict(self.pins['git'], **{'code/sr.json': sha('code/sr.json')}))
        plan = [entry('code/pkg/a.py'), entry('code/sr.json')]
        self.assertTrue(self.verdict(plan, 'render', rules, pins)['ok'])
        v = self.refused(plan, 'rule code_sr does not go to a judge box', 'judge', rules, pins)
        self.assertEqual([r['file'] for r in v['refused']], ['code/sr.json'])

    def test_metahuman_files_go_to_server_and_render_boxes_only(self):
        v = self.refused(self.good(), 'goes only to', role='judge')
        self.assertEqual([r['file'] for r in v['refused'] if any('only to' in w for w in r['why'])],
                         [BG.label('mh/lib/x/f.bin')])
        leaky = [R('mh', 'mh', 'mh/lib/**', 'pinset:lib', ALL)] + self.rules[:2]
        self.refused(self.good()[:3], 'an mh rule may name only the roles', rules=leaky)    # the allowlist itself
        outside = [R('mh_out', 'mh', 'vendor/**', 'pinset:lib', SR)]
        self.refused([entry('vendor/a', src=self.mh_src)], f'an mh rule lies under {BG.MH_PREFIX}', rules=outside)

    def test_a_metahuman_source_off_d_is_refused(self):
        off = write(os.path.join(self.tmp, 'ext4', 'f.bin'), b'mh bytes')
        for src, via in ((off, None), (self.mh_src, off), (None, None)):
            with self.subTest(src=bool(src), via=bool(via)):
                bad = dict(self.good()[2], src=src, via=via)
                self.refused(self.good()[:2] + [bad] + self.good()[3:], 'is not on D:')
        link = os.path.join(self.tmp, 'D', 'link.bin')
        os.symlink(off, link)
        self.refused(self.good()[:2] + [dict(self.good()[2], src=link)] + self.good()[3:], 'is not on D:')
        sibling = write(os.path.join(self.tmp, 'D_x', 'f.bin'), b'mh bytes')        # a sibling with D's prefix
        self.refused(self.good()[:2] + [dict(self.good()[2], src=sibling)] + self.good()[3:], 'is not on D:')
        self.assertFalse(BG.under_roots(sibling, (os.path.join(self.tmp, 'D'),)))

    def test_ill_formed_and_repeated_paths_are_refused(self):
        for box in ('/abs/a.py', 'code/../x.py', 'code/./a.py', 'code//a.py', 'code/-r.py', 'code/a b.py',
                    'code\\a.py', '', None, 'code/caf\u00e9.py'):
            with self.subTest(repr(box)):
                self.assertFalse(self.verdict(self.good() + [entry(box) if box else {'box': box}])['ok'])
        self.refused(self.good() + [self.good()[0]], 'the same box path')

    def test_empty_plan_unknown_role_and_faulty_allowlist_refuse_everything(self):
        self.refused([], 'the plan is empty')
        self.refused(self.good(), 'unknown box role', role='laptop')
        self.refused(self.good(), 'unknown box role', role=None)
        for rules, text in (([], 'the allowlist is empty'),
                            (self.rules + [self.rules[0]], 'the name is used twice'),
                            (self.rules + [R('x', 'secret', 'code/x', 'git', ALL)], 'unknown class'),
                            (self.rules + [R('x', 'code', 'code/x', 'git', frozenset({'laptop'}))], 'roles must'),
                            (self.rules + [R('x', 'code', 'code/x', 'sha', ALL)], 'the pin is not'),
                            (self.rules + [R('x', 'code', 'other/x', 'git', ALL)], 'a code rule lies under code/'),
                            (self.rules + [R('x', 'data', 'mh/x', 'git', SR)], 'only an mh rule lies under')):
            with self.subTest(text):
                self.refused(self.good(), text, rules=rules)
        self.refused(self.good(), 'no pins', pins=[])

    def test_a_content_check_that_fails_or_cannot_run_refuses(self):
        def boom(data, box):
            raise ValueError('no')
        content = {'data/env/m.json': b'{}'}
        for check, text in ((lambda d, b: 'bad bytes', 'bad bytes'), (boom, 'its content check failed (ValueError)')):
            with self.subTest(text):
                rules = [r._replace(check=check) if r.name == 'data' else r for r in self.rules]
                self.refused(self.good(), text, rules=rules, content=content)

    def test_content_checks_read_the_archived_bytes(self):
        """NIT 3: the check sees content[box] (the bytes as archived), not the source; a file with no archived bytes
        is refused; with no content at all (a caller with only sources), the source's bytes."""
        rules = [r._replace(check=lambda d, b: None if d == b'good' else 'bad bytes') if r.name == 'data' else r
                 for r in self.rules]
        good_src = write(os.path.join(self.tmp, 'src', 'good.json'), b'good')
        evil_src = write(os.path.join(self.tmp, 'src', 'evil.json'), b'evil')
        plan = lambda src: self.good()[:3] + [entry('data/env/m.json', src=src)]      # noqa: E731
        self.refused(plan(good_src), 'bad bytes', rules=rules, content={'data/env/m.json': b'evil'})
        self.assertTrue(self.verdict(plan(evil_src), rules=rules, content={'data/env/m.json': b'good'})['ok'])
        self.refused(plan(good_src), 'its content check failed (LookupError)', rules=rules, content={})
        self.assertTrue(self.verdict(plan(good_src), rules=rules)['ok'])
        self.refused(plan(evil_src), 'bad bytes', rules=rules)

    def test_a_long_refusal_keeps_its_summary_and_goes_only_to_lines(self):
        """L1a patch 4 v2: verdict_text cuts only the row list; the summary and every 'goes only to' reason stay
        (a judge refusal of 47 or 52 rows had lost it at the 40-row limit)."""
        mh = [entry(f'mh/lib/m{i:02d}/f.bin', src=self.mh_src) for i in range(3)]
        other = [{'box': f'code/zz_not_allowed_{i:02d}.txt', 'sha256': '0' * 64, 'src': self.mh_src}
                 for i in range(60)]
        v = {'ok': False, 'role': 'judge', 'files': 63,
             'refused': [{'file': e['box'], 'why': ['no rule allows it']} for e in other]
             + [{'file': BG.label(e['box']), 'why': ['no rule', 'a MetaHuman file goes only to [\'render\', '
                 '\'server\'] boxes, not to a judge box (P6 Q37)']} for e in mh]}
        text = BG.verdict_text(v)
        lines = text.splitlines()
        self.assertTrue(lines[0].startswith('bundle guard: REFUSED, 63 refused of 63 files to a judge box'))
        self.assertIn("goes only to ['render', 'server'] boxes, not to a judge box (P6 Q37) (3 files)", lines[1])
        self.assertIn('... and 23 more', lines[-1])
        self.assertEqual(len(lines), 1 + 1 + 40 + 1)
        self.assertEqual(sum('goes only to' in x for x in lines), 1)          # the rows that held it were cut

    def test_no_verdict_prints_a_metahuman_path(self):
        secret = 'mh/lib/very_private_name/f.bin'
        v = self.verdict(self.good() + [entry(secret, src=self.mh_src)], role='judge')
        text = BG.verdict_text(v)
        self.assertNotIn('very_private_name', text)
        self.assertIn(BG.label(secret), text)
        self.assertTrue(BG.label(secret).startswith('mh/#'))


class Sources(Base):
    """MUST 1: the laptop source of every file, not only its box path. bundle_guard.source_problem() refuses,
    on the written and on the resolved path, a DENY name or part anywhere in the path and anything under TS14's
    PRIVATE_DIRS or a PRIVATE_NAMES folder (TS14's own helper); check_plan applies it to src and via."""

    def setUp(self):
        super().setUp()
        self.D = os.path.join(self.tmp, 'D')
        self.private = os.path.join(self.tmp, 'private_area')
        self.roots(self.D)
        p = mock.patch.object(LG, 'PRIVATE_DIRS', (self.private,))
        p.start()
        self.addCleanup(p.stop)
        self.ok = write(os.path.join(self.D, 'x', 'f.bin'), b'mh bytes')
        self.secret = write(os.path.join(self.private, 'k', 'f.bin'), b'mh bytes')
        self.rules = [R('code', 'code', 'code/pkg/*.py', 'git', ALL),
                      R('mh', 'mh', 'mh/lib/**', 'pinset:lib', SR),
                      R('vendor', 'vendor', 'vendor/**', 'pinset:vendor', SR)]
        self.pins = {'git': {'code/pkg/a.py': sha('code/pkg/a.py')},
                     'pinset:lib': {'mh/lib/f.bin': sha(b'mh bytes')},
                     'pinset:vendor': {'vendor/t.bin': sha(b'mh bytes')}}

    def test_the_source_path_is_checked_written_and_resolved(self):
        link_private = os.path.join(self.D, 'l1.bin')
        os.symlink(self.secret, link_private)
        ssh_dir = write(os.path.join(self.tmp, 'ext', '.SSH', 'k.bin'), b'k')
        link_key = os.path.join(self.D, 'l2.bin')
        os.symlink(ssh_dir, link_key)
        j = os.path.join
        cases = ((None, 'not an absolute path'), ('', 'not an absolute path'), ('x/f.bin', 'not an absolute path'),
                 (j(self.D, '.ssh', 'k'), 'denied: a key folder'),
                 (j(self.D, 'NERSEMBLE_data', 'x.bin'), 'denied: a private folder'),         # case-folded
                 (j(self.D, 'nersemble​_data', 'x.bin'), 'denied: a private folder'),   # a format character
                 (j(self.D, 'x', 'key.PEM'), 'denied: a key'),
                 (j(self.D, 'difflocks_cache', 'x.bin'), 'denied: DiffLocks'),
                 (j(self.D, 'x_smplx', 'f.bin'), 'denied: MPI'),                            # a 'name:' glob, any part
                 (self.secret, 'its source is inside a private folder'),                      # TS14's PRIVATE_DIRS
                 (link_private, 'its source is inside a private folder'),                     # resolved
                 (link_key, 'denied: a key folder'))                                          # resolved, case-folded
        for src, text in cases:
            with self.subTest(text=text, src=os.path.relpath(src, self.tmp) if src else repr(src)):
                why = BG.source_problem(src)
                self.assertIsNotNone(why)
                self.assertIn(text, why)
        self.assertIsNone(BG.source_problem(self.ok))
        self.assertIsNone(BG.source_problem(os.path.join(self.tmp, 'D_x', 'f.bin')))       # no file is needed

    def test_ts14_private_names_hold_wherever_the_folder_is(self):
        with mock.patch.object(LG, 'PRIVATE_NAMES', ('own_secret_dir',)):
            why = BG.source_problem(os.path.join(self.D, 'own_secret_dir', 'f.bin'))
        self.assertIsNotNone(why)
        self.assertIn('inside a private folder named', why)

    def test_a_helper_that_cannot_run_refuses(self):
        def boom(path, walk):
            raise OSError('no')
        for lg in (types.SimpleNamespace(), types.SimpleNamespace(_private_reason=boom)):
            with self.subTest(lg=sorted(vars(lg))):
                why = BG.source_problem(self.ok, lg=lg)
                self.assertIsNotNone(why)
                self.assertIn("TS14's private-path helper could not run", why)

    def test_a_written_private_path_is_never_resolved(self):
        """NIT 2: the written form is judged first, so a private path is refused before realpath (which
        lstats every part) touches it; a path that passes as written is then resolved."""
        seen, real = [], os.path.realpath

        def spy(path, *a, **k):
            seen.append(path)
            return real(path, *a, **k)
        j = os.path.join
        for src in (self.secret, j(self.D, '.ssh', 'k'), j(self.D, 'nersemble_data', 'x.bin')):
            with self.subTest(src=os.path.relpath(src, self.tmp)):
                seen.clear()
                with mock.patch('os.path.realpath', spy):
                    why = BG.source_problem(src)
                self.assertIsNotNone(why)
                self.assertEqual([p for p in seen if os.path.abspath(str(p)) == src], [])
        seen.clear()
        with mock.patch('os.path.realpath', spy):
            self.assertIsNone(BG.source_problem(self.ok))
        self.assertIn(self.ok, seen)                                       # the spy does see a resolved path

    def test_a_hard_linked_source_is_refused(self):
        """NIT 5: a hard link shows no private path, so a regular file with more than one link is refused,
        by source_problem and so by check_plan."""
        j = os.path.join
        hl = j(self.D, 'h', 'f.bin')
        os.makedirs(os.path.dirname(hl))
        os.link(self.secret, hl)                                           # both inside this test's temp folder
        why = BG.source_problem(hl)
        self.assertIsNotNone(why)
        self.assertIn('a regular file with 2 links', why)
        twin = j(self.D, 'x', 'twin.bin')
        os.link(self.ok, twin)                                             # two ordinary D: names: refused too
        for src in (self.ok, twin):
            with self.subTest(src=os.path.relpath(src, self.tmp)):
                self.assertIn('a regular file with 2 links', BG.source_problem(src) or '')
        plan = [entry('code/pkg/a.py', src='git:0123:pkg/a.py'), entry('mh/lib/f.bin', b'mh bytes', src=hl)]
        v = BG.check_plan(plan, self.rules, 'server', self.pins)
        self.assertFalse(v['ok'])
        self.assertIn('its src: its source is a regular file with 2 links',
                      ' | '.join(w for r in v['refused'] for w in r['why']))
        os.remove(twin)
        self.assertIsNone(BG.source_problem(self.ok))                      # one link again

    def test_check_plan_refuses_a_denied_or_private_src_or_via(self):
        good = [entry('code/pkg/a.py', src='git:0123:pkg/a.py'), entry('mh/lib/f.bin', b'mh bytes', src=self.ok),
                entry('vendor/t.bin', b'mh bytes', src=self.ok)]
        self.assertTrue(BG.check_plan(good, self.rules, 'server', self.pins)['ok'])
        link = os.path.join(self.D, 'l.bin')
        os.symlink(self.secret, link)
        for i, k, v, text in ((1, 'src', link, 'its src: its source is inside a private folder'),
                              (1, 'via', self.secret, 'its via: its source is inside a private folder'),
                              (2, 'src', os.path.join(self.D, '.ssh', 'k'), 'its src: its source path is denied'),
                              (2, 'src', 'rel/t.bin', 'its src: the source is not an absolute path')):
            with self.subTest(text):
                plan = [dict(e) for e in good]
                plan[i][k] = v
                v = BG.check_plan(plan, self.rules, 'server', self.pins)
                self.assertFalse(v['ok'])
                self.assertIn(text, ' | '.join(w for r in v['refused'] for w in r['why']))

    def test_licence_verdict_fails_closed(self):
        """R15: TS14 that raises, or answers anything but ok True, is a refusal."""
        def boom(*a, **k):
            raise RuntimeError('no')
        items = [(self.ok, 'mh/lib/f.bin')]
        for lg, text in ((types.SimpleNamespace(manifest_from_paths=boom, check_bundle=boom), 'could not run'),
                         (types.SimpleNamespace(manifest_from_paths=lambda i: [], check_bundle=boom), 'could not run'),
                         (types.SimpleNamespace(manifest_from_paths=lambda i: [], check_bundle=lambda m: {'ok': 1}),
                          'REFUSED'),
                         (types.SimpleNamespace(manifest_from_paths=lambda i: [], check_bundle=lambda m: {}),
                          'REFUSED')):
            with self.subTest(text):
                ok, out = BG.licence_verdict(items, lg=lg)
                self.assertFalse(ok)
                self.assertIn(text, out)
        ok, out = BG.licence_verdict(items, lg=types.SimpleNamespace(
            manifest_from_paths=lambda i: [], check_bundle=lambda m: {'ok': True, 'files': 1}))
        self.assertTrue(ok, out)
        self.assertFalse(BG.licence_verdict([], lg=LG)[0])


class Placed(Base):
    """An mh rule for one MetaHuman file placed at an exact code/ path (the four settings files of 16 Nov): only with
    its source folders, only from them, only to server and render boxes."""

    def setUp(self):
        super().setUp()
        self.D = os.path.join(self.tmp, 'D')
        self.roots(self.D)
        self.ms = os.path.join(self.D, 'ms')
        self.src = write(os.path.join(self.ms, 'mh_trial', 'x.json'), b'{"settings": 1}')
        self.rule = R('ms', 'mh', 'code/mh_trial/x.json', 'pinset:ms', SR, src_roots=(self.ms,))
        self.rules = [R('code', 'code', 'code/pkg/*.py', 'git', ALL), self.rule]
        self.pins = {'git': {'code/pkg/a.py': sha('code/pkg/a.py')},
                     'pinset:ms': {'code/mh_trial/x.json': sha(b'{"settings": 1}')}}

    def plan(self, src=None):
        return [entry('code/pkg/a.py', src='git:0123:pkg/a.py'),
                entry('code/mh_trial/x.json', b'{"settings": 1}', src=self.src if src is None else src)]

    def test_the_allowlist_takes_a_placed_rule_only_in_its_form(self):
        self.assertEqual(BG.allowlist_problems(self.rules), [])
        for bad, text in ((self.rule._replace(pattern='code/mh_trial/*.json'), 'an mh rule lies under mh/'),
                          (self.rule._replace(src_roots=()), 'an mh rule lies under mh/'),
                          (self.rule._replace(unless=('code/mh_trial/y.json',)), 'an mh rule lies under mh/'),
                          (self.rule._replace(roles=ALL), 'an mh rule may name only the roles'),
                          (self.rule._replace(src_roots=('rel/ms',)), 'src_roots are absolute folders'),
                          (R('c', 'code', 'code/y.py', 'git', ALL, src_roots=(self.ms,)),
                           'src_roots are absolute folders')):
            with self.subTest(text):
                self.assertTrue(any(text in p for p in BG.allowlist_problems([bad])), BG.allowlist_problems([bad]))

    def test_a_placed_file_goes_from_its_folder_to_server_and_render_only(self):
        for role in ('server', 'render'):
            v = BG.check_plan(self.plan(), self.rules, role, self.pins)
            self.assertTrue(v['ok'], BG.verdict_text(v))
        v = BG.check_plan(self.plan(), self.rules, 'judge', self.pins)
        self.assertEqual([r['file'] for r in v['refused']], ['code/mh_trial/x.json'])
        other = write(os.path.join(self.D, 'other', 'x.json'), b'{"settings": 1}')
        off = write(os.path.join(self.tmp, 'repo', 'mh_trial', 'x.json'), b'{"settings": 1}')
        for src, text in ((other, "rule ms: its src is not under the rule's source folders"),
                          (off, 'its src is not on D:'), ('git:0123:mh_trial/x.json', 'its src is not on D:')):
            with self.subTest(text):
                v = BG.check_plan(self.plan(src), self.rules, 'server', self.pins)
                self.assertFalse(v['ok'])
                self.assertIn(text, ' | '.join(w for r in v['refused'] for w in r['why']))
        sib = write(os.path.join(self.D, 'ms_x', 'x.json'), b'{"settings": 1}')         # a sibling with the prefix
        self.assertFalse(BG.check_plan(self.plan(sib), self.rules, 'server', self.pins)['ok'])


class Tree(Base):
    def make(self):
        w = os.path.join(self.tmp, 'W')
        files = {'code/a.py': b'a', 'code/sub/b.json': b'{}', 'mh/lib/x.bin': b'x'}
        for p, b in files.items():
            write(os.path.join(w, p), b)
        return w, {p: sha(b) for p, b in files.items()}

    def test_the_exact_tree_passes(self):
        w, s = self.make()
        self.assertEqual(BG.check_tree(w, s, ('code', 'mh', 'data')), [])

    def test_extra_missing_changed_link_and_outside_are_refused(self):
        w, s = self.make()
        write(os.path.join(w, 'code', 'extra.py'), b'e')
        self.assertTrue(any('an extra file' in p for p in BG.check_tree(w, s, ('code', 'mh'))))
        os.remove(os.path.join(w, 'code', 'extra.py'))
        os.remove(os.path.join(w, 'code', 'a.py'))
        self.assertTrue(any('missing' in p for p in BG.check_tree(w, s, ('code', 'mh'))))
        write(os.path.join(w, 'code', 'a.py'), b'A')
        self.assertTrue(any('sha256 differs' in p for p in BG.check_tree(w, s, ('code', 'mh'))))
        write(os.path.join(w, 'code', 'a.py'), b'a')
        os.symlink(os.path.join(w, 'code', 'a.py'), os.path.join(w, 'mh', 'lnk'))
        self.assertTrue(any('a link or special file' in p for p in BG.check_tree(w, s, ('code', 'mh'))))
        os.remove(os.path.join(w, 'mh', 'lnk'))
        self.assertTrue(any('listed outside' in p for p in BG.check_tree(w, dict(s, **{'top.txt': H['a']}),
                                                                           ('code', 'mh'))))
        self.assertTrue(BG.check_tree(w, s, ('code/x',)))

    def test_read_sums_refuses_bad_lines(self):
        good = BG.sums_text({'code/a.py': H['a'], 'mh/b': H['b']})
        self.assertEqual(BG.read_sums(good), {'code/a.py': H['a'], 'mh/b': H['b']})
        for text in ('', f'{H["a"]} code/a.py\n', f'{H["a"]}  ../a\n', f'{H["a"]}  a\n{H["b"]}  a\n',
                     f'{H["a"].upper()}  a\n', f'{H["a"]}  /abs\n'):
            with self.subTest(text[:20]):
                with self.assertRaises(BG.GuardError):
                    BG.read_sums(text)


SHIM = r'''"""P8 test shim: TS14's guard, unchanged, with every path global patched to the test's temp folder."""
import importlib.util, json, os, sys
_d = os.path.dirname(os.path.abspath(__file__))
with open(os.environ['P8_SHIM_CFG'], encoding='utf-8') as f:
    cfg = json.load(f)
spec = importlib.util.spec_from_file_location('licence_guard', cfg['guard'])
lg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lg)
root = os.path.realpath(cfg['root'])
for k in lg.PATH_GLOBALS:
    v = cfg['globals'][k]
    setattr(lg, k, tuple(v) if isinstance(v, list) else v)
    for p in ([v] if isinstance(v, str) else v):
        rp = os.path.realpath(os.path.expanduser(p))
        if rp != root and not rp.startswith(root + os.sep):
            sys.exit(f'shim: {k} is not under the test folder')
with open(cfg['calls'], 'a', encoding='utf-8') as f:
    f.write(json.dumps({'argv': sys.argv[1:]}) + '\n')
sys.exit(lg.main(sys.argv[1:]))
'''


class ShimBase(Base):
    def shim(self, F):
        cfg = os.path.join(self.tmp, 'shim_cfg.json')
        self.calls = os.path.join(self.tmp, 'shim_calls.jsonl')
        write(cfg, json.dumps({'guard': LG.__file__, 'root': self.tmp, 'globals': F.globals, 'calls': self.calls}))
        p = mock.patch.dict(os.environ, {'P8_SHIM_CFG': cfg})
        p.start()
        self.addCleanup(p.stop)
        return SHIM


class BoxSide(ShimBase):
    def setUp(self):
        super().setUp()
        self.F = Fixture(os.path.join(self.tmp, 'fx'))
        self.F.apply(self)
        self.w = os.path.join(self.tmp, 'W')
        files = {SIDE.GUARD_REL: self.shim(self.F), 'code/scene_server/x.py': 'print(1)\n',
                 'mh/lib/own.bin': rnd('own bytes', 5000), 'mh/hair/twists.npz': self.F.groom['twists']}
        for n in SIDE.SERVERLIB_DATA:
            files[f'{SIDE.DATA_REL}/{n}'] = '{"fixture": "%s"}\n' % n
        for p, b in files.items():
            write(os.path.join(self.w, p), b)
        self.sums = BG.sums_text({p: sha(b) for p, b in files.items()})
        write(os.path.join(self.w, 'SHA256SUMS'), self.sums)
        self.sums_sha = sha(self.sums)

    def run_check(self, sums_sha=None):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = SIDE.check(self.w, sums_sha or self.sums_sha)
        return rc, out.getvalue()

    def test_a_clean_work_folder_passes(self):
        rc, out = self.run_check()
        self.assertEqual(rc, 0, out)
        self.assertIn('@@BOX_CHECK_OK@@', out)
        self.assertIn('licence guard: CLEAN, ', out)
        argv = [json.loads(x)['argv'] for x in rd(self.calls, 'r').splitlines()]
        self.assertEqual(argv, [['check', '--path', self.w]])

    def test_a_difflocks_groom_fetched_on_the_box_is_refused_under_any_name(self):
        write(os.path.join(self.w, 'out', 'fetched.bin'), self.F.groom['mid_wavy'])      # outside the bundle folders
        rc, out = self.run_check()
        self.assertEqual(rc, 1, out)
        self.assertIn('the licence guard did not say CLEAN', out)
        self.assertNotIn('@@BOX_CHECK_OK@@', out)

    def test_a_list_file_in_serverlib_data_is_refused(self):
        write(os.path.join(self.w, SIDE.DATA_REL, 'h3_reserve_list.json'), '{}\n')
        rc, out = self.run_check()
        self.assertEqual(rc, 1)
        self.assertIn('serverlib/data/ does not hold exactly the allowlisted files', out)
        self.assertIn('an extra file', out)

    def test_a_changed_file_or_the_wrong_sums_is_refused(self):
        rc, out = self.run_check(sums_sha=H['a'])
        self.assertEqual(rc, 1)
        self.assertIn('SHA256SUMS is missing or is not the staged one', out)
        write(os.path.join(self.w, 'mh/lib/own.bin'), b'changed')
        rc, out = self.run_check()
        self.assertEqual(rc, 1)
        self.assertIn('sha256 differs', out)
        self.assertNotIn('own.bin', out)                                     # mh paths print as hashes


class StageBase(ShimBase):
    """A DRYRUN-free stage of the real tree's code at HEAD plus fixture parts, in the test's temp folder. The run
    profile is the fixture's 'fx' (STAGE_PARTS) unless a test names its own (own()); the self-pin is recorded, not run
    (SelfPin tests it on a temp repository); the PREREG at the staged commit is the one the test staged under."""
    STAGE_PARTS = ('authority', 'env', 'hair')

    def setUp(self):
        super().setUp()
        self.F = Fixture(os.path.join(self.tmp, 'fx'))
        self.F.apply(self)
        self.D = self.F.d_root
        self.roots(self.D)
        self.pinsets = os.path.join(self.D, 'pinsets')
        self.stage_dir = os.path.join(self.D, 'stage')
        os.makedirs(self.pinsets)
        self.hdri = mock.Mock()
        self.hdri.reserved.side_effect = lambda i: (i.startswith('res'), 'reserved' if i.startswith('res') else '')
        self.hdri.drawable.side_effect = lambda i, md5=None: (i.startswith('ok'), '' if i.startswith('ok') else 'no')
        for p in (mock.patch.object(MB, 'HDRI_RULE', self.hdri),
                  mock.patch.object(MB, 'ENV_VB', {'VASTBOX_STATE': os.path.join(self.tmp, 'st.json'),
                                                   'VASTBOX_LOG': os.path.join(self.tmp, 'vb.log')})):
            p.start()
            self.addCleanup(p.stop)
        self.srcs = {'authority': {'mh/authority/e2/pool.bin': rnd('authority', 7000),
                                   'mh/authority/e9/summary.json': '{"n": 1}\n'},
                     'env': env_part(('ok_1', 'ok_2')),
                     'hair': {'mh/hair/twists.npz': self.F.groom['twists'],
                              'mh/hair/twists.json': self.F.side['twists'],
                              'mh/hair/catalogue.json': json.dumps({'styles': ['twists'],
                                                                    'lash': dict(MB.LASH_RULE)}),
                              f'mh/hair/{MB.HAIR_MANIFEST}': json.dumps({'styles': ['twists'], 'kind': 'p1'})}}
        self.head = MB.git('rev-parse', 'HEAD').strip() if HAS_HEAD else None   # None: a test that stages is skipped
        # the four settings files' D: folder (the fixture's bytes differ from git's, so a row shows where it came from)
        self.mhs = os.path.join(self.D, 'mh_settings')
        self.mhs_files = {rel: ('{"fixture settings": "%s"}\n' % rel).encode() for rel in MB.MH_SETTINGS}
        for rel, b in self.mhs_files.items():
            write(os.path.join(self.mhs, rel), b)
        self.mhs_pin = sha(rd(write(os.path.join(self.mhs, 'SHA256SUMS'), ''.join(
            f'{sha(self.mhs_files[rel])}  ./{rel}\n' for rel in sorted(MB.MH_SETTINGS)))))
        env_prims_of(self, self.srcs['env'])               # the env part's pin and the laptop's copy of its manifest
        self.text, self.pinned = None, []
        for p in (mock.patch.object(MB, 'MH_SETTINGS_DIR', self.mhs), mock.patch.object(MB, 'PINSET_DIR', self.pinsets),
                  mock.patch.object(MB, 'STAGE', os.path.join(self.D, 'no_default_stage')),
                  mock.patch.object(MB, 'self_pin', lambda cid: self.pinned.append(cid)),
                  mock.patch.object(MB, 'prereg_at', lambda cid: self.text if self.text is not None else ''),
                  mock.patch.dict(MB.PROFILES, {'fx': self.STAGE_PARTS}),
                  mock.patch.dict(MB.OPTIONAL_PARTS, {'fx': ()})):
            p.start()
            self.addCleanup(p.stop)

    def own(self, parts):
        """A fixture run profile of exactly these parts (for a test of one part's checks)."""
        MB.PROFILES['fx_own'] = tuple(parts)
        MB.OPTIONAL_PARTS['fx_own'] = ()
        return 'fx_own'

    def eyes_files(self, names=('P1', 'P2', 'P3')):
        """A fixture eyes part (no MetaHuman name): MB.EYES_PRIM is a stand-in whose pattern names are names, whose
        pattern file is 'pattern.bin' and whose pinned index is this one. Returns {box: bytes}."""
        pats = {n: rnd(f'eyes pattern {n}', 3000) for n in names}
        index = json.dumps({'variants': {n: {'variant': n, 'sha256': sha(b)} for n, b in pats.items()}}).encode()
        stand_in = types.SimpleNamespace(PATTERNS=tuple(names), PATTERN_FILE='pattern.bin', INDEX_SHA256=sha(index))
        p = mock.patch.object(MB, 'EYES_PRIM', stand_in)
        p.start()
        self.addCleanup(p.stop)
        out = {MB.EYES_INDEX: index}
        out.update({f'{MB.EYES}/{n}/pattern.bin': b for n, b in pats.items()})
        return out

    def eyes_faults(self):
        """(eyes files, the index sha256 the server pins, the refusal's text) for each way an eyes pin-set and its
        index can disagree. The pinned sha is the fault's own index (but in the first case), so the check after the
        index pin is the one that refuses."""
        good = self.eyes_files()
        idx = MB.EYES_INDEX
        p1, p2, p3 = sorted(b for b in good if b != idx)
        var = json.loads(good[idx])['variants']
        missing = json.dumps({'variants': {k: v for k, v in var.items() if k != 'P3'}}).encode()
        nosha = json.dumps({'variants': dict(var, P2={'variant': 'P2'})}).encode()
        return [(dict(good, **{idx: good[idx] + b' '}), sha(good[idx]),
                 'its eyes_index.json is not the one the server pins'),
                ({idx: missing, p1: good[p1], p2: good[p2]}, sha(missing),
                 "its eyes_index.json does not list exactly the server's pattern names"),
                (dict(good, **{idx: nosha}), sha(nosha), 'its eyes_index.json has no sha256 for pattern #1'),
                ({k: v for k, v in good.items() if k != p3}, sha(good[idx]),
                 "its pattern rows are not exactly the index's 3 pattern files (2 rows)"),
                (dict(good, **{f'{MB.EYES}/P3/other.bin': b'x'}), sha(good[idx]),
                 "its pattern rows are not exactly the index's 3 pattern files (4 rows)"),
                (dict(good, **{p2: good[p2] + b'!'}), sha(good[idx]), "1 pattern row(s) differ from the index's")]

    def pinset(self, part, files, pin=True):
        """Write files under D:/src/<part>/ and a pin-set naming them; returns its sha256 (the PREREG's pin)."""
        rows = []
        for box, data in files.items():
            src = write(os.path.join(self.D, 'src', part, box.replace('/', '__')), data)
            rows.append({'box': box, 'src': src, 'sha256': sha(data)})
        p = write(os.path.join(self.pinsets, f'{part}.json'),
                  json.dumps({'format': MB.PINSET_FORMAT, 'part': part, 'files': rows}))
        return sha(rd(p))

    def prereg(self, pins):
        rows = '\n'.join(f'{pins.get(p) or "TBD"}  {p}' for p in MB.PARTS)
        return f'# fixture PREREG\n\npins: PINSETS\n```\n{rows}\n```\n'

    def stage(self, parts=None, srcs=None, pins_override=None, dry=False, profile='fx'):
        parts = self.STAGE_PARTS if parts is None else parts
        srcs = dict(self.srcs, **(srcs or {}))
        pins = {p: self.mhs_pin if p == 'mh_settings' else None if srcs.get(p) is None else self.pinset(p, srcs[p])
                for p in parts}                      # srcs[p] None: the test wrote that pin-set itself
        pins.update(pins_override or {})
        text = self.text = self.prereg(pins)
        out = io.StringIO()
        with mock.patch.object(MB, 'PREREG_SHA256', sha(text)), contextlib.redirect_stdout(out):
            try:
                rec = MB.stage('DRYRUN' if dry else self.head, parts, stage_dir=self.stage_dir,
                               pinset_dir=self.pinsets, prereg_text=text, profile=profile)
                return rec, out.getvalue()
            except SystemExit as e:
                return None, out.getvalue() + '\n@@EXIT@@ ' + str(e)

    def verdicts(self):
        """Every bundle guard verdict from here on (a list, filled as BG.check_plan runs, in stage and in push). Stage
        and push print only verdict_text's first 40 rows, so a test of one kind of refusal reads the verdict's rows."""
        seen, real = [], BG.check_plan

        def record(*a, **kw):
            v = real(*a, **kw)
            seen.append(v)
            return v
        p = mock.patch.object(BG, 'check_plan', record)
        p.start()
        self.addCleanup(p.stop)
        return seen

    @staticmethod
    def mh_judge_rows(seen):
        """The refused rows of the judge-box verdicts that are refused as MetaHuman files ('goes only to')."""
        return [r for v in seen if v['role'] == 'judge' for r in v['refused']
                if any('goes only to' in w for w in r['why'])]

    def members(self, name):
        """{member name: sha256} of a staged tar, read as a stream."""
        with contextlib.redirect_stdout(io.StringIO()):
            return MB.tar_members(os.path.join(self.stage_dir, name))[0]


class Stage(StageBase):
    @needs_stage
    @needs_serverlib_data[0]
    @needs_serverlib_data[2]
    def test_a_clean_stage_and_what_it_holds(self):
        rec, out = self.stage()
        self.assertIsNotNone(rec, out)
        self.assertIn('bundle guard: CLEAN', out)
        self.assertIn('licence guard: CLEAN', out)
        self.assertEqual(sorted(rec['uploads']), ['SHA256SUMS', 'authority.tar', 'code.tar', 'env.tar', 'hair.tar'])
        sums = BG.read_sums(rd(os.path.join(self.stage_dir, 'SHA256SUMS'), 'r'))
        data = sorted(p.rsplit('/', 1)[1] for p in sums if p.startswith('code/design/primitives/serverlib/data/'))
        self.assertEqual(data, sorted(MB.SERVERLIB_DATA))
        for p in sums:
            self.assertFalse(BG.denied(p), BG.label(p))
            self.assertNotIn('serverlib/tools/', p)
            self.assertFalse(p.endswith('/m1_box.py'))
        for rel in MB.MH_SETTINGS:                          # never from git: not in code.tar, even while tracked
            self.assertNotIn('code/' + rel, sums)
            self.assertNotIn('code/' + rel, self.members('code.tar'))
        self.assertEqual(self.pinned, [self.head])          # the self-pin ran on the staged commit
        self.assertIn('code/scene_server/tests/m1_box_v2_side.py', sums) if os.path.isfile(
            os.path.join(ROOT, 'scene_server/tests/m1_box_v2_side.py')) and MB.git(
            'ls-files', 'scene_server/tests/m1_box_v2_side.py').strip() else None
        hair = {p for p in sums if p.startswith('mh/hair/')}
        self.assertEqual(hair, set(self.srcs['hair']))
        self.assertEqual(rec['role'], 'server')
        self.assertFalse(rec['dryrun'])
        for name in rec['uploads']:                                           # every upload lies on D: (the stand-in)
            self.assertTrue(BG.under_roots(os.path.join(self.stage_dir, name)))

    @needs_stage
    def test_the_styles_of_176f842_are_refused_before_any_upload(self):
        """BUILD_PLAN M1 exit 11's first case: m1_box.py's STYLES (mid_wavy, short_wavy_b, twists) as a hair part,
        their .npz and .json and the .part names m1_box.py used, are refused; nothing is staged."""
        for names in (('npz', 'json'), ('npz.part', 'json')):
            with self.subTest(names):
                hair = dict(self.srcs['hair'])
                for s in ('mid_wavy', 'short_wavy_b'):
                    hair[f'mh/hair/{s}.{names[0]}'] = self.F.groom[s]
                    hair[f'mh/hair/{s}.{names[1]}'] = self.F.side[s]
                rec, out = self.stage(srcs={'hair': hair})
                self.assertIsNone(rec, out)
                self.assertIn('the pin-set sources: licence guard: REFUSED', out)        # TS14 on the sources ...
                self.assertIn('refused by the licence guard on a source: nothing is staged', out)
                self.assertFalse(os.path.exists(self.stage_dir))          # NIT 4: a refusal leaves nothing staged
                rows = MB.read_pinset('hair', sha(rd(os.path.join(self.pinsets, 'hair.json'))), self.pinsets)
                plan = [{'box': b, 'sha256': h, 'src': src, 'via': None} for b, (src, h) in rows.items()]
                v = BG.check_plan(plan, MB.rules(('hair',)), 'server', {'pinset:hair': {b: h for b, (_, h) in
                                                                                           rows.items()}},
                                  content={b: rd(src) for b, (src, _) in rows.items()})
                self.assertEqual(sorted(r['why'] for r in v['refused']), [['not on the allowlist']] * 4)  # ... and BG

    @needs_stage
    def test_twists_alone_passes(self):
        rec, out = self.stage(parts=('hair',), profile=self.own(('hair',)))
        self.assertIsNotNone(rec, out)

    @needs_stage
    def test_a_listed_file_under_another_name_is_refused_by_sha(self):
        """It is allowlisted and pinned, and TS14 refuses its bytes: at its source, before any archive is built."""
        hair = dict(self.srcs['hair'], **{'mh/hair/twists.npz': self.F.groom['mid_wavy']})
        rec, out = self.stage(srcs={'hair': hair})
        self.assertIsNone(rec, out)
        self.assertIn('the pin-set sources: licence guard: REFUSED', out)
        self.assertIn('is on the licence list', out)
        self.assertIn('refused by the licence guard on a source', out)
        self.assertFalse(os.path.exists(self.stage_dir))

    @needs_stage
    def test_the_licence_guard_runs_on_the_archives_too(self):
        """TS14 on the uploads (code.tar, every part tar, SHA256SUMS) after the bundle guard: its refusal stops the
        stage and leaves nothing staged."""
        real, seen = BG.licence_verdict, []

        def verdict(items, lg=None):
            seen.append([b for _, b in items])
            if items and items[0][1].startswith(f'{MB.W}/upload/'):
                return False, 'licence guard: REFUSED, fixture refusal of the archives'
            return real(items, lg)
        with mock.patch.object(BG, 'licence_verdict', verdict):
            rec, out = self.stage()
        self.assertIsNone(rec, out)
        self.assertIn('stage refused by the licence guard: nothing may be sent', out)
        self.assertEqual(seen[-1], [f'{MB.W}/upload/{u}' for u in ('code.tar', 'authority.tar', 'env.tar',
                                                                     'hair.tar', 'SHA256SUMS')])
        self.assertFalse(os.path.exists(self.stage_dir))

    def hand_pinset(self, part, box, src, data):
        """A pin-set written by hand (not by make_pinset): one row, its source written first."""
        write(src, data)
        p = write(os.path.join(self.pinsets, f'{part}.json'), json.dumps(
            {'format': MB.PINSET_FORMAT, 'part': part, 'files': [{'box': box, 'src': src, 'sha256': sha(data)}]}))
        return sha(rd(p))

    @needs_head
    def test_a_pinset_row_with_a_denied_or_private_source_is_refused(self):
        """MUST 1 in read_pinset (stage and push read every pin-set through it): D6, D7 and an env row."""
        j = os.path.join
        for part, box, src, text in (
                ('vendor', 'vendor/tool.bin', j(self.F.private, 'keys', 'id_fixture'),
                 'part vendor: pin-set row 0 (sorted): its source is inside a private folder'),             # D6
                ('authority', 'mh/authority/e2/pool2.bin', j(self.D, 'nersemble_data', 'x', 'scan.bin'),
                 'part authority: pin-set row 0 (sorted): its source path is denied: a private folder'),    # D7
                ('env', 'data/env/m.json', j(self.D, 'Ext', '.SSH', 'm.json'),
                 'part env: pin-set row 0 (sorted): its source path is denied: a key folder')):
            with self.subTest(part):
                pin = self.hand_pinset(part, box, src, rnd(part, 3000))
                rec, out = self.stage(parts=(part,), profile=self.own((part,)), pins_override={part: pin},
                                      srcs={part: None})
                self.assertIsNone(rec, out)
                self.assertIn(text, out)
                self.assertNotIn('licence guard', out)                       # refused before TS14 reads anything
                self.assertFalse(os.path.exists(self.stage_dir))

    @needs_head
    def test_a_hard_linked_pinset_source_is_refused(self):
        """NIT 5 (D13): a pin-set row whose source is a hard link to a private fixture file is refused at stage, and
        build_part_tar refuses a source that gains a second link after the pin-set was read (the opened file)."""
        j = os.path.join
        secret = write(j(self.F.private, 'k', 'f.bin'), rnd('secret', 2000))
        src = j(self.D, 'v', 'hl.bin')
        os.makedirs(os.path.dirname(src))
        os.link(secret, src)                                               # both inside this test's temp folder
        p = write(j(self.pinsets, 'vendor.json'), json.dumps(
            {'format': MB.PINSET_FORMAT, 'part': 'vendor',
             'files': [{'box': 'vendor/hl.bin', 'src': src, 'sha256': sha(rd(src))}]}))
        rec, out = self.stage(parts=('vendor',), profile=self.own(('vendor',)), pins_override={'vendor': sha(rd(p))},
                              srcs={'vendor': None})
        self.assertIsNone(rec, out)
        self.assertIn('part vendor: pin-set row 0 (sorted): its source is a regular file with 2 links', out)
        self.assertFalse(os.path.exists(self.stage_dir))
        os.makedirs(self.stage_dir)
        tar = j(self.stage_dir, 'vendor.tar')
        with self.assertRaises(SystemExit) as cm:
            MB.build_part_tar('vendor', {'vendor/hl.bin': (src, sha(rd(src)))}, tar)
        self.assertIn('the source is not a regular file with one link', str(cm.exception))
        self.assertEqual(os.listdir(self.stage_dir), [])                   # no archive, no partial one
        os.remove(secret)
        plan, _ = MB.build_part_tar('vendor', {'vendor/hl.bin': (src, sha(rd(src)))}, tar)
        self.assertEqual([e['box'] for e in plan], ['vendor/hl.bin'])      # one link again: archived

    @needs_stage
    def test_a_source_in_a_licensed_folder_is_refused_by_ts14(self):
        """A vendor row (not MetaHuman: no D: rule) read from TS14's licensed folder: TS14 on the (src, box) pairs
        refuses it, though its bytes are on no list and its box path is allowlisted."""
        src = os.path.join(self.F.dl, 'tools', 'tool.bin')
        pin = self.hand_pinset('vendor', 'vendor/tool.bin', src, rnd('a licensed tool', 3000))
        self.F.rebuild()                                    # the list is current: it holds the new file
        rec, out = self.stage(parts=('vendor',), profile=self.own(('vendor',)), pins_override={'vendor': pin},
                              srcs={'vendor': None})
        self.assertIsNone(rec, out)
        self.assertIn('the pin-set sources: licence guard: REFUSED', out)
        self.assertIn('inside the licensed folder', out)
        self.assertFalse(os.path.exists(self.stage_dir))

    @needs_stage
    def test_a_missing_list_refuses_every_upload(self):
        os.remove(self.F.list)
        rec, out = self.stage(parts=('authority',), profile=self.own(('authority',)))
        self.assertIsNone(rec, out)
        self.assertIn('licence guard: REFUSED', out)
        self.assertIn('list refused', out)

    @needs_stage
    def test_a_wrong_list_pin_refuses_every_upload(self):
        write(self.F.pin, f'{H["a"]}  licence_list.json\n')
        rec, out = self.stage(parts=('authority',), profile=self.own(('authority',)))
        self.assertIsNone(rec, out)
        self.assertIn('list refused', out)

    @needs_head
    def test_pin_faults_are_refused_before_anything_is_written(self):
        rec, out = self.stage(parts=('authority',), pins_override={'authority': None})
        self.assertIn('its pin-set is TBD', out)
        rec, out = self.stage(parts=('authority',), pins_override={'authority': H['a']})
        self.assertIn('is not the pinned', out)
        self.assertFalse(os.path.exists(self.stage_dir))
        rec, out = self.stage(parts=('skins',), pins_override={'skins': None}, srcs={'skins': {}})
        self.assertIn('part skins: its pin-set is TBD', out)

    @needs_stage
    def test_a_source_changed_after_pinning_is_refused(self):
        pin = self.pinset('authority', self.srcs['authority'])
        src = os.path.join(self.D, 'src', 'authority', 'mh__authority__e2__pool.bin')
        write(src, b'changed after the pin-set')
        text = self.prereg({'authority': pin})
        with mock.patch.object(MB, 'PREREG_SHA256', sha(text)), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit) as cm:
                MB.stage(self.head, ('authority',), stage_dir=self.stage_dir, pinset_dir=self.pinsets,
                         prereg_text=text, profile=self.own(('authority',)))
        self.assertIn('sha256 is not its pin-set row', str(cm.exception))
        self.assertFalse(os.path.exists(os.path.join(self.stage_dir, 'authority.tar')))
        self.assertFalse(os.path.exists(os.path.join(self.stage_dir, 'authority.tar.tmp')))

    @needs_stage
    def test_a_source_changed_while_it_is_archived_is_refused(self):
        """R10: the pin is checked on the bytes that went into the archive, not on a second read of the source (here
        the source holds other bytes while it is archived and its pinned bytes again right after)."""
        pin = self.pinset('authority', self.srcs['authority'])
        box = 'mh/authority/e2/pool.bin'
        src = os.path.join(self.D, 'src', 'authority', box.replace('/', '__'))
        real = tarfile.TarFile.addfile

        def addfile(t, ti, fileobj=None):
            if ti.name == box:
                write(src, rnd('other bytes', 7000))
                r = real(t, ti, fileobj)
                write(src, self.srcs['authority'][box])
                return r
            return real(t, ti, fileobj)
        text = self.text = self.prereg({'authority': pin})
        with mock.patch.object(MB, 'PREREG_SHA256', sha(text)), contextlib.redirect_stdout(io.StringIO()), \
                mock.patch.object(tarfile.TarFile, 'addfile', addfile):
            with self.assertRaises(SystemExit) as cm:
                MB.stage(self.head, ('authority',), stage_dir=self.stage_dir, pinset_dir=self.pinsets,
                         prereg_text=text, profile=self.own(('authority',)))
        self.assertIn('sha256 is not its pin-set row', str(cm.exception))
        self.assertFalse(os.path.exists(self.stage_dir))

    @needs_stage
    def test_a_metahuman_source_off_d_is_refused(self):
        p = mock.patch.object(BG, 'MH_LOCAL_ROOTS', (os.path.join(self.tmp, 'elsewhere'),))
        p.start()
        self.addCleanup(p.stop)
        rec, out = self.stage(parts=('authority',), profile=self.own(('authority',)))
        self.assertIsNone(rec, out)
        self.assertIn('the stage folder must be on D:', out)

    @needs_stage
    def test_a_judge_role_is_refused(self):
        """Both MetaHuman files of the authority part are refused to a judge box, and nothing is staged. The check reads
        the verdict's rows, not the printed text (PS1): verdict_text prints 40 rows, and since 4f366a3 more
        than 40 code files (runner/, measure/) are refused to a judge box before the first mh/ row."""
        seen = self.verdicts()
        with mock.patch.object(MB, 'ROLE', 'judge'):
            rec, out = self.stage(parts=('authority',), profile=self.own(('authority',)))
        self.assertIsNone(rec, out)
        self.assertIn('bundle guard: REFUSED', out)
        self.assertEqual(len(self.mh_judge_rows(seen)), 2, out[-1500:])
        self.assertFalse(os.path.exists(self.stage_dir))

    @needs_head
    def test_a_refusal_keeps_a_stage_folder_that_was_there_as_it_was(self):
        keep = write(os.path.join(self.stage_dir, 'keep.txt'), b'not the stage\'s')
        with mock.patch.object(MB, 'ROLE', 'judge'):
            rec, out = self.stage(parts=('authority',), profile=self.own(('authority',)))
        self.assertIsNone(rec, out)
        self.assertEqual(os.listdir(self.stage_dir), ['keep.txt'])
        self.assertEqual(rd(keep), b'not the stage\'s')

    @needs_head
    def test_a_failed_self_pin_stages_nothing(self):
        def refuse(cid):
            raise SystemExit('self-pin: fixture refusal')
        with mock.patch.object(MB, 'self_pin', refuse):
            rec, out = self.stage()
        self.assertIsNone(rec, out)
        self.assertIn('self-pin: fixture refusal', out)
        self.assertFalse(os.path.exists(self.stage_dir))

    @needs_stage
    def test_a_real_stage_needs_its_run_profile_s_parts(self):
        """SHOULD 5: a stage (not DRYRUN) holds exactly its profile's parts."""
        for parts, profile in ((('authority',), 'fx'), (self.STAGE_PARTS, 'r3a'), (self.STAGE_PARTS, 'nope')):
            with self.subTest(parts=parts, profile=profile):
                rec, out = self.stage(parts=parts, profile=profile)
                self.assertIsNone(rec, out)
                self.assertIn(f'the run profile {profile!r} is not one of' if profile == 'nope' else
                              f'the {profile} profile needs exactly the parts', out)
                self.assertFalse(os.path.exists(self.stage_dir))
        rec, out = self.stage(parts=('authority',), dry=True, profile='r3a')           # DRYRUN: any parts
        self.assertIsNotNone(rec, out)
        self.assertIsNone(rec['profile'])

    @needs_stage
    def test_styles_come_from_the_staged_commit(self):
        """NIT 5: check_styles and the hair manifest's check read styles2.json at the staged commit (the working tree's
        only for DRYRUN)."""
        with mock.patch.object(MB, 'styles_doc', wraps=MB.styles_doc) as sd:
            rec, out = self.stage()
        self.assertIsNotNone(rec, out)
        self.assertEqual(sd.call_args_list, [mock.call(self.head)])
        doc = {'styles': {'own_x': {'params': {'source': {'kind': 'p1'}}},
                          'other_y': {'params': {'source': {'kind': 'difflocks'}}}}}
        check = MB.hair_manifest_check_of(doc)
        self.assertIsNone(check(json.dumps({'styles': ['own_x', 'mid_wavy']}).encode(), 'mh/hair/m.json'))
        self.assertIsNotNone(check(json.dumps({'styles': ['Other_Y']}).encode(), 'mh/hair/m.json'))

    @needs_head
    def test_an_unregistered_prereg_refuses_stage(self):
        text = self.prereg({})
        with mock.patch.object(MB, 'PREREG_SHA256', None), self.assertRaises(SystemExit) as cm:
            MB.stage(self.head, (), stage_dir=self.stage_dir, pinset_dir=self.pinsets, prereg_text=text)
        self.assertIn('not the registered one', str(cm.exception))
        with mock.patch.object(MB, 'PREREG_SHA256', H['a']), self.assertRaises(SystemExit):
            MB.stage(self.head, (), stage_dir=self.stage_dir, pinset_dir=self.pinsets, prereg_text=text)

    @needs_stage
    def test_the_lash_rule_record_is_checked(self):
        for cat, text in ((json.dumps({'lash': dict(MB.LASH_RULE, tau_mm=0.5)}), 'is not the ruled one'),
                          (json.dumps({'lash': dict(MB.LASH_RULE, min_card_verts=4.0)}), 'is not the ruled one'),
                          (json.dumps({'a': dict(MB.LASH_RULE), 'b': dict(MB.LASH_RULE)}), 'holds 2 lash_rule'),
                          (json.dumps({'styles': []}), 'holds 0 lash_rule'),
                          (json.dumps({'lash': dict(MB.LASH_RULE), 'f': 'lash_roots.npz'}), 'names lash_roots')):
            with self.subTest(text):
                rec, out = self.stage(parts=('hair',), profile=self.own(('hair',)),
                                      srcs={'hair': dict(self.srcs['hair'], **{'mh/hair/catalogue.json': cat})})
                self.assertIsNone(rec, out)
                self.assertIn(text, out)
                shutil.rmtree(self.stage_dir, True)

    @needs_stage
    def test_the_hair_manifest_names_no_difflocks_style(self):
        for mfst in (json.dumps({'styles': ['twists', 'mid_wavy']}), json.dumps({'kind': 'DiffLocks'})):
            with self.subTest(mfst):
                rec, out = self.stage(parts=('hair',), profile=self.own(('hair',)), srcs={'hair': dict(
                    self.srcs['hair'], **{f'mh/hair/{MB.HAIR_MANIFEST}': mfst})})
                self.assertIsNone(rec, out)
                self.assertIn('the hair manifest names a DiffLocks style or kind', out)
                shutil.rmtree(self.stage_dir, True)

    @needs_stage
    def test_the_env_manifest_is_drawable_only(self):
        """Ruling (a): the manifest is P3's form at prim/env.py's pin (prim/hdri_manifest.parse) and every row is
        drawable with its md5 (the stand-in rule: 'ok' ids), none reserved ('res' ids); counted, never named. P8's old
        {id, md5} list and a manifest off the pin are refused. Nothing is staged."""
        old = json.dumps({'hdris': [{'id': 'ok_1', 'md5': '0' * 32}]}).encode()                 # P8's old form
        for ids, mfst, pin, text in (
                (('ok_1', 'res_1'), None, None, '1 reserved and 1 not drawable of 2 ids'),
                (('no_1',), None, None, '0 reserved and 1 not drawable of 1 ids'),
                (('ok_1',), old, sha(old), "not P3's drawable manifest at prim/env.py's pin (the HDRI manifest is not"),
                (('ok_1',), None, '0' * 64, "not P3's drawable manifest at prim/env.py's pin (the HDRI manifest "
                                            "hdri_manifest.json has sha256")):
            with self.subTest(text, ids=ids):
                files = env_part(ids)
                if mfst is not None:
                    files[MB.ENV_MANIFEST] = mfst
                env_prims_of(self, files, pin=pin)
                rec, out = self.stage(parts=('env',), profile=self.own(('env',)), srcs={'env': files})
                self.assertIsNone(rec, out)
                self.assertIn('rule env_manifest: ' + text, out)
                for i in ids:
                    self.assertNotIn(f"'{i}'", out)
                self.assertFalse(os.path.exists(self.stage_dir))

    @needs_stage
    def test_the_env_subset_and_maps_are_the_pinned_manifest_s(self):
        """Rulings (b) and (c) at stage: a subset that is not the one the pinned manifest pins, a map whose md5 is no
        row of it, a row's map with other bytes, a map name not of P3's form and any other file under data/env/ are
        refused, and nothing is staged; the clean part stages exactly its manifest, subset and maps."""
        base = env_part(('ok_1', 'ok_2'))
        maps = sorted(b for b in base if b.startswith(MB.ENV_MAPS + '/'))
        other = env_part(('ok_3',))
        omap = next(b for b in other if b.startswith(MB.ENV_MAPS + '/'))
        cases = ((dict(base, **{MB.ENV_SUBSET: base[MB.ENV_SUBSET] + b' '}),
                  "rule env_subset: not the stats subset P3's pinned manifest pins"),
                 (dict(base, **{omap: other[omap]}), 'rule env_maps: a map whose md5 is not a row of the pinned'),
                 (dict(base, **{maps[0]: base[maps[0]] + b'!'}),
                  "rule env_maps: a map that is not its pinned manifest row's bytes"),
                 (dict(base, **{maps[0].replace('_256x128', '_512x256'): base[maps[0]]}),
                  "rule env_maps: not a map name of P3's form"),
                 (dict(base, **{'data/env/other.json': b'{}'}), 'not on the allowlist'),
                 (dict(base, **{f'{MB.ENV_MAPS}/x.bin': b'x'}), 'not on the allowlist'),
                 (dict(base, **{f'{MB.ENV_MAPS}/sub/{maps[0].rsplit("/", 1)[1]}': base[maps[0]]}),
                  'not on the allowlist'))
        env_prims_of(self, base)
        for files, text in cases:
            with self.subTest(text):
                rec, out = self.stage(parts=('env',), profile=self.own(('env',)), srcs={'env': files})
                self.assertIsNone(rec, out)
                self.assertIn(text, out)
                self.assertFalse(os.path.exists(self.stage_dir))
        rec, out = self.stage(parts=('env',), profile=self.own(('env',)), srcs={'env': base})
        self.assertIsNotNone(rec, out)
        self.assertEqual(sorted(self.members('env.tar')), sorted(base))
        self.assertEqual(len(base), 4)

    @needs_stage
    def test_the_env_checks_need_the_laptop_s_pinned_manifest(self):
        """The subset's and the maps' checks read P3's manifest at its pin from the laptop's folder: with no copy there
        (or another file at that name), every one of them refuses and nothing is staged."""
        base = env_part(('ok_1', 'ok_2'))
        for laptop, text in ((False, 'the pinned HDRI manifest cannot be read on the laptop (the HDRI manifest '
                                     'hdri_manifest.json is not readable'),
                             ('other', 'the pinned HDRI manifest cannot be read on the laptop (the HDRI manifest '
                                       'hdri_manifest.json has sha256')):
            with self.subTest(text):
                d = env_prims_of(self, base, laptop=False)
                if laptop:
                    write(os.path.join(d, 'hdri_manifest.json'), env_part(('ok_9',))[MB.ENV_MANIFEST])
                rec, out = self.stage(parts=('env',), profile=self.own(('env',)), srcs={'env': base})
                self.assertIsNone(rec, out)
                self.assertEqual(out.count(text), 3, out[-2000:])           # the subset and both maps
                self.assertNotIn('rule env_manifest', out)                  # the shipped manifest's own check passes
                self.assertFalse(os.path.exists(self.stage_dir))

    @needs_stage
    def test_a_dryrun_stage_is_never_sent(self):
        rec, out = self.stage(parts=('authority',), dry=True)
        self.assertIsNotNone(rec, out)
        self.assertTrue(rec['dryrun'])
        self.assertEqual(self.pinned, [])                   # DRYRUN: the working tree, no self-pin
        with self.assertRaises(SystemExit) as cm:
            MB.load_stage(self.stage_dir + '_dryrun')
        self.assertIn('a DRYRUN stage is never sent', str(cm.exception))


class Pinset(StageBase):
    def spec(self, files, part='authority'):
        m = {}
        for box, data in files.items():
            m[box] = write(os.path.join(self.D, 'src', part, box.replace('/', '__')), data)
        return write(os.path.join(self.tmp, f'spec_{part}.json'), json.dumps(m))

    def make(self, part, spec):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            try:
                return MB.make_pinset(part, spec, d=self.pinsets), out.getvalue()
            except SystemExit as e:
                return None, out.getvalue() + '\n@@EXIT@@ ' + str(e)

    @needs_stage
    def test_a_pinset_made_here_stages(self):
        h, out = self.make('authority', self.spec(self.srcs['authority']))
        self.assertIsNotNone(h, out)
        self.assertIn('"files": 2', out)
        for box in self.srcs['authority']:
            self.assertNotIn(box.rsplit('/', 1)[1], out)                # counts only
        text = self.prereg({'authority': h})
        with mock.patch.object(MB, 'PREREG_SHA256', sha(text)), contextlib.redirect_stdout(io.StringIO()):
            rec = MB.stage(self.head, ('authority',), stage_dir=self.stage_dir, pinset_dir=self.pinsets,
                           prereg_text=text, profile=self.own(('authority',)))
        self.assertEqual(rec['parts'], ['authority'])
        sums = BG.read_sums(rd(os.path.join(self.stage_dir, 'SHA256SUMS'), 'r'))
        self.assertEqual({p: h for p, h in sums.items() if p.startswith('mh/')},
                         {b: sha(v) for b, v in self.srcs['authority'].items()})

    def test_pinset_refusals(self):
        h, out = self.make('authority', self.spec(self.srcs['authority']))
        self.assertIsNotNone(h, out)
        _, out = self.make('authority', self.spec(self.srcs['authority']))
        self.assertIn('is never overwritten', out)
        for files in ({'mh/lib/x.bin': b'x'}, {'mh/redness/lash_roots.npz': b'x'}, {'mh/redness/../x.bin': b'x'}):
            with self.subTest(list(files)[0]):
                _, out = self.make('redness', self.spec(files, 'redness_x'))
                self.assertIn('is not a box path under mh/redness/ (or it is denied)', out)
        off = write(os.path.join(self.tmp, 'ext4', 'f.bin'), b'mh bytes')
        sp = write(os.path.join(self.tmp, 'spec_off.json'), json.dumps({'mh/redness/f.bin': off}))
        _, out = self.make('redness', sp)
        self.assertIn('a MetaHuman source is not on D:', out)
        link = os.path.join(self.D, 'link.bin')
        os.symlink(off, link)
        sp = write(os.path.join(self.tmp, 'spec_link.json'), json.dumps({'mh/redness/f.bin': link}))
        _, out = self.make('redness', sp)
        self.assertIn('not an absolute path to a regular file', out)
        _, out = self.make('nope', sp)
        self.assertIn('is not a part of', out)
        with mock.patch.object(BG, 'MH_LOCAL_ROOTS', (os.path.join(self.tmp, 'elsewhere'),)):
            _, out = self.make('env', sp)
        self.assertIn('pin-sets live on D:', out)
        self.assertFalse(os.path.exists(os.path.join(self.pinsets, 'redness.json')))
        _, out = self.make('mh_settings', sp)
        self.assertIn('mh_settings is pinned by its own SHA256SUMS', out)

    def test_pinset_refuses_a_denied_or_private_source(self):
        """MUST 1 in make_pinset: vendor, env and mh rows alike, before the source is opened (D6, D7)."""
        j = os.path.join
        link = j(self.D, 'lnk.bin')
        os.symlink(write(j(self.F.private, 'k', 'f.bin'), b'secret'), link)
        cases = (('vendor', 'vendor/tool.bin', write(j(self.F.private, 'keys', 'id_fixture'), b'secret'),
                  'its source is inside a private folder'),                                      # D6
                 ('authority', 'mh/authority/e2/pool2.bin', write(j(self.D, 'nersemble_data', 'x', 'scan.bin'),
                                                                  rnd('private', 3000)),
                  'its source path is denied: a private folder'),                                # D7
                 ('env', 'data/env/m.json', write(j(self.D, 'ext', '.ssh', 'm.json'), b'{}'),
                  'its source path is denied: a key folder'),
                 ('authority', 'mh/authority/l.bin', link, 'its source is inside a private folder'))   # resolved
        for part, box, src, text in cases:
            with self.subTest(text, part=part):
                sp = write(j(self.tmp, f'spec_{part}_x.json'), json.dumps({box: src}))
                h, out = self.make(part, sp)
                self.assertIsNone(h, out)
                self.assertIn(text, out)
                self.assertFalse(os.path.exists(j(self.pinsets, f'{part}.json')))

    def test_an_eyes_pinset_holds_its_index(self):
        files = self.eyes_files()
        pat = sorted(b for b in files if b != MB.EYES_INDEX)[0]
        for bad in ({pat: files[pat]}, {MB.EYES_INDEX: files[MB.EYES_INDEX]}):
            with self.subTest(sorted(bad)):
                h, out = self.make('eyes', self.spec(bad, 'eyes'))
                self.assertIsNone(h, out)
                self.assertIn(f'the eyes pin-set must hold {MB.EYES_INDEX}', out)
        h, out = self.make('eyes', self.spec(files, 'eyes'))
        self.assertIsNotNone(h, out)

    def test_an_eyes_pinset_is_exactly_its_index_s_pattern_files(self):
        """NIT 7: make_pinset cross-checks the index's names and sha256s against the rows."""
        for files, pinned, text in self.eyes_faults():
            with self.subTest(text):
                MB.EYES_PRIM.INDEX_SHA256 = pinned
                h, out = self.make('eyes', self.spec(files, 'eyes'))
                self.assertIsNone(h, out)
                self.assertIn(text, out)
                self.assertFalse(os.path.exists(os.path.join(self.pinsets, 'eyes.json')))


class Push(StageBase):
    def push(self, registered=None):
        """push() with vb and ssh as recorders; the registered PREREG is the staged one unless given."""
        sent, cmds = [], []

        def vb(*args, **kw):
            sent.append(args)
            return subprocess.CompletedProcess(args, 0, '', '')

        def ssh(cmd, timeout=900, check=True):
            cmds.append(cmd)
            return 'UPLOAD_OK'
        out = io.StringIO()
        reg = registered or (sha(self.text) if self.text is not None else H['a'])
        with mock.patch.object(MB, 'vb', vb), mock.patch.object(MB, 'ssh', ssh), \
                mock.patch.object(MB, 'PREREG_SHA256', reg), contextlib.redirect_stdout(out):
            try:
                MB.push(self.stage_dir)
                err = None
            except SystemExit as e:
                err = str(e)
        return sent, cmds, err, out.getvalue()

    @needs_stage
    def test_push_sends_every_staged_file_through_vastbox_put_only(self):
        rec, out = self.stage()
        self.assertIsNotNone(rec, out)
        sent, cmds, err, out = self.push()
        self.assertIsNone(err, out)
        self.assertEqual([a[0] for a in sent], ['put'] * len(rec['uploads']))
        self.assertEqual([a[1] for a in sent], [os.path.join(self.stage_dir, u) for u in rec['uploads']])
        self.assertEqual([a[2] for a in sent], [f'{MB.W}/upload/{u}' for u in rec['uploads']])
        self.assertTrue(all(a[3:] == ('--limit-kbps', MB.LIM) for a in sent))
        for u, h in rec['uploads'].items():                                # each one checked on the box before use
            self.assertTrue(any(f'sha256sum {u}' in c and h in c for c in cmds), u)
        self.assertEqual(self.pinned, [self.head, self.head])              # the self-pin at stage and at push

    @needs_stage
    def test_a_staged_file_changed_after_stage_sends_nothing(self):
        rec, out = self.stage()
        with open(os.path.join(self.stage_dir, 'hair.tar'), 'ab') as f:
            f.write(b'\0' * 512)
        sent, cmds, err, out = self.push()
        self.assertEqual(sent, [])
        self.assertIn('hair.tar changed after stage', err)

    @needs_stage
    def test_a_restaged_difflocks_archive_sends_nothing(self):
        """The upload, its record, the plan and SHA256SUMS rewritten together (as a mutant stage or a hand edit
        would): push derives the plan again from the PREREG's pin-set, so nothing is sent."""
        rec, out = self.stage()
        import tarfile
        tar = os.path.join(self.stage_dir, 'hair.tar')
        with tarfile.open(tar, 'w') as t:
            ti = tarfile.TarInfo('mh/hair/twists.npz')
            ti.size = len(self.F.groom['mid_wavy'])
            t.addfile(ti, io.BytesIO(self.F.groom['mid_wavy']))
        pj = json.loads(rd(os.path.join(self.stage_dir, 'plan.json')))
        for e in pj['plan']:
            if e['box'] == 'mh/hair/twists.npz':
                e['sha256'] = sha(self.F.groom['mid_wavy'])
        pj['pins']['pinset:hair']['mh/hair/twists.npz'] = sha(self.F.groom['mid_wavy'])
        write(os.path.join(self.stage_dir, 'plan.json'), json.dumps(pj))
        write(os.path.join(self.stage_dir, 'SHA256SUMS'), BG.sums_text({e['box']: e['sha256'] for e in pj['plan']}))
        rec['uploads']['hair.tar'] = BG.sha_file(tar)
        rec['uploads']['SHA256SUMS'] = BG.sha_file(os.path.join(self.stage_dir, 'SHA256SUMS'))
        rec['plan_sha256'] = BG.sha_file(os.path.join(self.stage_dir, 'plan.json'))
        write(os.path.join(self.stage_dir, 'stage.json'), json.dumps(rec))
        sent, cmds, err, out = self.push()
        self.assertEqual(sent, [])
        self.assertIn('plan.json is not the plan derived again from the commit and the pin-sets', err)
        pins = json.loads(rd(os.path.join(self.pinsets, 'hair.json')))     # and the pin-set rewritten as well
        for r in pins['files']:
            if r['box'] == 'mh/hair/twists.npz':
                r['sha256'] = sha(self.F.groom['mid_wavy'])
        write(os.path.join(self.pinsets, 'hair.json'), json.dumps(pins))
        sent, cmds, err, out = self.push()
        self.assertEqual(sent, [])
        self.assertIn('part hair: the pin-set file is missing or is not the pinned', err)

    @needs_stage
    def test_a_missing_list_after_stage_sends_nothing(self):
        rec, out = self.stage()
        os.remove(self.F.list)
        sent, cmds, err, out = self.push()
        self.assertEqual(sent, [])
        self.assertIn('refused by the licence guard', err)

    def test_put_refuses_a_file_changed_between_the_check_and_the_upload(self):
        f = write(os.path.join(self.tmp, 'u.tar'), b'staged')
        h = sha(b'staged')
        write(f, b'swapped')
        with mock.patch.object(MB, 'vb') as vb, self.assertRaises(SystemExit) as cm:
            MB.put(f, 'u.tar', h)
        vb.assert_not_called()
        self.assertIn('changed after the check', str(cm.exception))
        write(f, b'staged')
        with mock.patch.object(MB, 'vb') as vb:
            MB.put(f, 'u.tar', h)
        vb.assert_called_once_with('put', f, f'{MB.W}/upload/u.tar', '--limit-kbps', MB.LIM)

    @needs_stage
    def test_an_unregistered_prereg_refuses_create_and_push(self):
        """A good stage is in place (STAGE points at it), so only the registration can refuse; vb and ssh are
        recorders, never the real calls."""
        rec, out = self.stage()
        self.assertIsNotNone(rec, out)
        for what in ('create', 'push'):
            with self.subTest(what):
                with mock.patch.object(MB, 'PREREG_SHA256', None), mock.patch.object(MB, 'STAGE', self.stage_dir), \
                        mock.patch.object(MB, 'vb') as vb, mock.patch.object(MB, 'ssh') as ssh, \
                        contextlib.redirect_stdout(io.StringIO()):
                    try:
                        MB.main(['m1_box_v2.py', what, '--ruling', RULING])
                        err = None
                    except SystemExit as e:
                        err = str(e)
                self.assertIn('is not registered', str(err))
                vb.assert_not_called()
                ssh.assert_not_called()

    # ---- MUST 2: push derives everything again; nothing in stage.json or plan.json is trusted
    def restage(self, name, extra=(), drop=(), swap=None):
        """Rewrite the staged tar name: its members, minus drop, with swap {member: bytes}, plus extra
        [(TarInfo, bytes)]; stage.json gets the new sha256 (as a hand edit would)."""
        tar = os.path.join(self.stage_dir, name)
        with tarfile.open(tar) as t:
            members = [(m, t.extractfile(m).read()) for m in t.getmembers() if m.name not in drop]
        with tarfile.open(tar, 'w', format=tarfile.PAX_FORMAT) as t:
            for m, b in members:
                if swap and m.name in swap:
                    b = swap[m.name]
                    m.size = len(b)
                t.addfile(m, io.BytesIO(b))
            for ti, b in extra:
                t.addfile(ti, io.BytesIO(b) if b is not None else None)
        self.set_upload(name, BG.sha_file(tar))

    def set_upload(self, name, h):
        st = json.loads(rd(os.path.join(self.stage_dir, 'stage.json')))
        if h is None:
            st['uploads'].pop(name, None)
        else:
            st['uploads'][name] = h
        write(os.path.join(self.stage_dir, 'stage.json'), json.dumps(st))

    def edit_record(self, **kw):
        st = json.loads(rd(os.path.join(self.stage_dir, 'stage.json')))
        st.update(kw)
        write(os.path.join(self.stage_dir, 'stage.json'), json.dumps(st))

    def refused_push(self, text, **kw):
        sent, cmds, err, out = self.push(**kw)
        self.assertEqual(sent, [], out)
        self.assertEqual(cmds, [], out)
        self.assertIsNotNone(err, out)
        self.assertIn(text, err)
        return err, out

    @needs_stage
    def test_d1_a_tar_member_not_in_the_plan_is_refused(self):
        rec, out = self.stage()
        self.assertIsNotNone(rec, out)
        ti = tarfile.TarInfo('out/not_allowlisted.bin')
        ti.size = 20
        self.restage('hair.tar', extra=[(ti, b'not on the allowlist')])
        self.refused_push('hair.tar: its members are not exactly the derived rows (name and sha256)')

    @needs_stage
    def test_a_tar_member_with_other_bytes_missing_or_not_a_file_is_refused(self):
        rec, out = self.stage()
        self.assertIsNotNone(rec, out)
        box = 'mh/authority/e2/pool.bin'
        self.restage('authority.tar', swap={box: rnd('other', 7000)})
        self.refused_push('authority.tar: its members are not exactly the derived rows')
        shutil.rmtree(self.stage_dir)
        self.stage()
        self.restage('authority.tar', drop=(box,))
        self.refused_push('authority.tar: its members are not exactly the derived rows')
        shutil.rmtree(self.stage_dir)
        self.stage()
        ln = tarfile.TarInfo('mh/authority/e2/link.bin')
        ln.type, ln.linkname = tarfile.SYMTYPE, '/root/.ssh/id_x'
        self.restage('authority.tar', extra=[(ln, None)])
        self.refused_push('authority.tar: a member is not a regular file')
        shutil.rmtree(self.stage_dir)
        self.stage()
        dup = tarfile.TarInfo(box)
        dup.size = 7000
        self.restage('authority.tar', extra=[(dup, self.srcs['authority'][box])])
        self.refused_push('authority.tar: a member name is ill-formed or repeated')

    def test_tar_members_takes_regular_files_only(self):
        d = os.path.join(self.tmp, 'tars')
        os.makedirs(d)
        cases = []
        for typ, extra in ((tarfile.SYMTYPE, {'linkname': 'a.bin'}), (tarfile.LNKTYPE, {'linkname': 'a.bin'}),
                           (tarfile.DIRTYPE, {}), (tarfile.FIFOTYPE, {}), (tarfile.CHRTYPE, {})):
            p = os.path.join(d, f'{len(cases)}.tar')
            with tarfile.open(p, 'w', format=tarfile.PAX_FORMAT) as t:
                ti = tarfile.TarInfo('mh/x/a.bin')
                ti.size = 3
                t.addfile(ti, io.BytesIO(b'abc'))
                ti = tarfile.TarInfo('mh/x/b')
                ti.type = typ
                for k, v in extra.items():
                    setattr(ti, k, v)
                t.addfile(ti)
            cases.append(p)
        for p in cases:
            with self.subTest(os.path.basename(p)):
                with self.assertRaises(BaseException) as cm:
                    MB.tar_members(p)
                self.assertIsInstance(cm.exception, SystemExit)
                self.assertIn('a member is not a regular file', str(cm.exception))
        ok = os.path.join(d, 'ok.tar')
        with tarfile.open(ok, 'w', format=tarfile.PAX_FORMAT) as t:
            for n, b in (('mh/x/a.bin', b'abc'), ('mh/x/c.json', b'{}')):
                ti = tarfile.TarInfo(n)
                ti.size = len(b)
                t.addfile(ti, io.BytesIO(b))
        self.assertEqual(MB.tar_members(ok, keep=('mh/x/c.json',)),
                         ({'mh/x/a.bin': sha(b'abc'), 'mh/x/c.json': sha(b'{}')}, {'mh/x/c.json': b'{}'}))

    @needs_stage
    def test_d2_the_uploads_are_exactly_the_profile_s(self):
        rec, out = self.stage()
        self.assertIsNotNone(rec, out)
        x = write(os.path.join(self.stage_dir, 'extra.tar'), b'')
        with tarfile.open(x, 'w') as t:
            ti = tarfile.TarInfo('tmp/x.bin')
            ti.size = 3
            t.addfile(ti, io.BytesIO(b'abc'))
        self.set_upload('extra.tar', BG.sha_file(x))
        self.refused_push('the uploads are not exactly code.tar, one tar per part and SHA256SUMS')
        self.set_upload('extra.tar', None)
        self.set_upload('env.tar', None)
        self.refused_push('the uploads are not exactly code.tar, one tar per part and SHA256SUMS')

    @needs_stage
    def test_d4_a_stage_under_another_prereg_is_refused(self):
        rec, out = self.stage()
        self.assertIsNotNone(rec, out)
        self.assertNotEqual(rec['prereg_sha256'], H['a'])
        self.refused_push('the stage was not made under the registered PREREG', registered=H['a'])
        good = sha(self.text)
        self.text += '\n'                                         # the PREREG blob at the staged commit differs
        self.refused_push('the PREREG at the staged commit is not the registered one', registered=good)

    @needs_stage
    def test_the_record_s_commit_and_profile_are_checked(self):
        rec, out = self.stage()
        self.assertIsNotNone(rec, out)
        for kw, text in (({'commit': 'HEAD'}, 'the staged commit is not a commit of this repository'),
                         ({'commit': '0' * 40}, 'git rev-parse'),
                         ({'profile': 'r3a'}, 'the r3a profile needs exactly the parts'),
                         ({'profile': None}, 'the run profile None is not one of'),
                         ({'parts': ['authority', 'env', 'hair', 'hair']}, 'the staged parts are not names of PARTS'),
                         ({'dryrun': True}, 'a DRYRUN stage is never sent'),
                         ({'dryrun': None}, 'a DRYRUN stage is never sent')):
            with self.subTest(kw):
                self.edit_record(**kw)
                self.refused_push(text)
                self.edit_record(**{k: rec[k] for k in kw})
        sent, cmds, err, out = self.push()
        self.assertIsNone(err, out)

    @needs_stage
    def test_a_commit_that_is_not_40_hex_never_reaches_git(self):
        """The record's commit must be 40 lower-case hex before any git call: no rev syntax, no option."""
        rec, out = self.stage()
        self.assertIsNotNone(rec, out)
        real, seen = MB.git, []

        def spy(*args, **kw):
            seen.append(args)
            return real(*args, **kw)
        for cid in ('HEAD', rec['commit'][:12], rec['commit'].upper(), '--git-dir', rec['commit'] + '\n'):
            with self.subTest(cid=cid):
                seen.clear()
                self.edit_record(commit=cid)
                with mock.patch.object(MB, 'git', spy):
                    self.refused_push('the staged commit is not a commit of this repository')
                self.assertEqual([a for a in seen if any(cid in str(x) for x in a)], [])
        self.edit_record(commit=rec['commit'])
        sent, cmds, err, out = self.push()
        self.assertIsNone(err, out)

    @needs_stage
    def test_plan_json_is_the_staged_bytes_and_the_derived_plan(self):
        rec, out = self.stage()
        self.assertIsNotNone(rec, out)
        pj = os.path.join(self.stage_dir, 'plan.json')
        doc = json.loads(rd(pj))
        write(pj, json.dumps(doc, indent=1))                      # R12: the same plan, other bytes
        self.refused_push('plan.json is not the staged one')
        doc['plan'] = [e for e in doc['plan'] if e['box'] != MB.ENV_MANIFEST]
        write(pj, json.dumps(doc))
        self.edit_record(plan_sha256=BG.sha_file(pj))
        self.refused_push('plan.json is not the plan derived again from the commit and the pin-sets')

    @needs_stage
    def test_sha256sums_is_the_derived_plan(self):
        """R13: SHA256SUMS edited and its sha256 re-recorded: refused."""
        rec, out = self.stage()
        self.assertIsNotNone(rec, out)
        p = os.path.join(self.stage_dir, 'SHA256SUMS')
        write(p, rd(p) + f'{H["b"]}  code/extra.py\n'.encode())
        self.set_upload('SHA256SUMS', BG.sha_file(p))
        self.refused_push('SHA256SUMS is not the staged plan')

    @needs_stage
    def test_the_bundle_guard_runs_again_at_push(self):
        """R14: a plan that the bundle guard refuses at push time (here: the box role became a judge's) is not sent; its
        six MetaHuman files (authority 2, hair 4) are refused as such. The check reads the verdict's rows (PS1, 17 Nov:
        verdict_text prints 40 rows, fewer than the code files refused to a judge box before them)."""
        rec, out = self.stage()
        self.assertIsNotNone(rec, out)
        seen = self.verdicts()
        with mock.patch.object(MB, 'ROLE', 'judge'):
            err, out = self.refused_push('the staged plan is refused by the bundle guard')
        self.assertIn('bundle guard: REFUSED', out)
        self.assertEqual(len(self.mh_judge_rows(seen)), 6, out[-1500:])

    @needs_stage
    def test_a_pinset_changed_after_stage_is_refused(self):
        rec, out = self.stage()
        self.assertIsNotNone(rec, out)
        p = os.path.join(self.pinsets, 'authority.json')
        write(p, rd(p) + b'\n')
        self.refused_push('part authority: the pin-set file is missing or is not the pinned')

    @needs_stage
    def test_push_checks_the_archived_bytes_not_the_source(self):
        """NIT 3: the env manifest's source on D: changed after stage (to one with a reserved id) is not what is sent:
        the check reads the bytes in env.tar, which are the staged ones."""
        rec, out = self.stage()
        self.assertIsNotNone(rec, out)
        src = os.path.join(self.D, 'src', 'env', MB.ENV_MANIFEST.replace('/', '__'))
        write(src, env_part(('ok_1', 'res_9'))[MB.ENV_MANIFEST])
        sent, cmds, err, out = self.push()
        self.assertIsNone(err, out)
        self.assertEqual(len(sent), len(rec['uploads']))

    @needs_stage
    def test_the_real_vb_wrapper_stops_on_vastbox_s_exit_5(self):
        """R16: vb() runs the real child process (here a fake vastbox that records its argv and exits 5, as vastbox
        put does when TS14 refuses): put raises and push sends nothing more."""
        rec, out = self.stage()
        self.assertIsNotNone(rec, out)
        calls = os.path.join(self.tmp, 'fake_vb_calls.jsonl')
        fake = write(os.path.join(self.tmp, 'fake_vb', 'vastbox.py'),
                     'import json, os, sys\n'
                     f'with open({calls!r}, "a") as f:\n'
                     '    f.write(json.dumps([sys.argv[1:], os.environ.get("VASTBOX_STATE")]) + "\\n")\n'
                     'sys.exit(int(os.environ.get("P8_FAKE_RC", "5")))\n')
        f = os.path.join(self.stage_dir, 'code.tar')
        with mock.patch.object(MB, 'VB', fake), self.assertRaises(SystemExit) as cm:
            MB.put(f, 'code.tar', rec['uploads']['code.tar'])
        self.assertIn('vastbox put failed (5)', str(cm.exception))
        got = [json.loads(x) for x in rd(calls, 'r').splitlines()]
        self.assertEqual(got, [[['put', f, f'{MB.W}/upload/code.tar', '--limit-kbps', MB.LIM],
                                MB.ENV_VB['VASTBOX_STATE']]])
        with mock.patch.dict(os.environ, {'P8_FAKE_RC': '0'}), mock.patch.object(MB, 'VB', fake):
            MB.put(f, 'code.tar', rec['uploads']['code.tar'])
        os.remove(calls)
        cmds = []
        with mock.patch.object(MB, 'VB', fake), mock.patch.object(MB, 'ssh', lambda c, **k: cmds.append(c) or ''), \
                mock.patch.object(MB, 'PREREG_SHA256', sha(self.text)), contextlib.redirect_stdout(io.StringIO()), \
                self.assertRaises(SystemExit) as cm:
            MB.push(self.stage_dir)
        self.assertIn('vastbox put failed (5)', str(cm.exception))
        self.assertEqual(len(rd(calls, 'r').splitlines()), 1)                    # the first put, then nothing
        self.assertEqual(len(cmds), 1)                                            # only the mkdir

    def test_the_on_box_upload_command_checks_the_sha_before_use(self):
        """R18, by behaviour: upload_cmd run by a local bash in a temp work folder (never a box)."""
        w = os.path.join(self.tmp, 'W')
        os.makedirs(os.path.join(w, 'upload'))
        os.makedirs(os.path.join(w, 'ready'))
        t = os.path.join(w, 'upload', 'code.tar')
        with tarfile.open(t, 'w', format=tarfile.PAX_FORMAT) as tf:
            ti = tarfile.TarInfo('code/a.py')
            ti.size = 6
            tf.addfile(ti, io.BytesIO(b'print\n'))
        h = BG.sha_file(t)

        def run(u, hh):
            return subprocess.run(['bash', '-c', MB.upload_cmd(u, hh, w)], capture_output=True, text=True,
                                  timeout=60, stdin=subprocess.DEVNULL)
        r = run('code.tar', H['a'])                                  # a wrong sha: removed, never unpacked
        self.assertNotEqual(r.returncode, 0)
        self.assertIn('UPLOAD_BAD code.tar', r.stdout)
        self.assertFalse(os.path.exists(t))
        self.assertFalse(os.path.exists(os.path.join(w, 'code')))
        self.assertEqual(os.listdir(os.path.join(w, 'ready')), [])
        with tarfile.open(t, 'w', format=tarfile.PAX_FORMAT) as tf:
            ti = tarfile.TarInfo('code/a.py')
            ti.size = 6
            tf.addfile(ti, io.BytesIO(b'print\n'))
        r = run('code.tar', h)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn('UPLOAD_OK code.tar', r.stdout)
        self.assertEqual(rd(os.path.join(w, 'code', 'a.py')), b'print\n')
        self.assertFalse(os.path.exists(t))
        self.assertEqual(rd(os.path.join(w, 'ready', 'code.tar'), 'r').strip(), h)
        write(os.path.join(w, 'upload', 'SHA256SUMS'), b'sums\n')
        r = run('SHA256SUMS', sha(b'sums\n'))
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(rd(os.path.join(w, 'SHA256SUMS')), b'sums\n')

    @needs_stage
    def test_verify_needs_exit_0_and_the_exact_last_line(self):
        """SHOULD 3 (D3): '@@BOX_CHECK_OK@@ <n> files' as the whole last line, n the SHA256SUMS rows, and exit 0."""
        rec, out = self.stage()
        self.assertIsNotNone(rec, out)
        n = len(BG.read_sums(rd(os.path.join(self.stage_dir, 'SHA256SUMS'), 'r')))
        ok = f'licence guard: CLEAN, 9 files\n@@BOX_CHECK_OK@@ {n} files\n'
        seen = []

        def verify(reply):
            def ssh(cmd, timeout=900, check=True):
                seen.append((cmd, check))
                return reply
            with mock.patch.object(MB, 'ssh', ssh), contextlib.redirect_stdout(io.StringIO()):
                try:
                    MB.verify(self.stage_dir)
                    return None
                except SystemExit as e:
                    return str(e)
        self.assertIsNone(verify(ok))
        cmd, check = seen[-1]
        self.assertTrue(check)
        self.assertIn(rec['uploads']['SHA256SUMS'], cmd)
        self.assertTrue(cmd.endswith(' 2>&1'), cmd)
        for reply in ('BOX_CHECK_REFUSED code/@@BOX_CHECK_OK@@: not in SHA256SUMS (an extra file)\n',
                      f'BOX_CHECK_REFUSED x\n@@BOX_CHECK_OK@@ {n + 1} files\n',
                      f'@@BOX_CHECK_OK@@ {n} files\nBOX_CHECK_REFUSED x\n',
                      f'@@BOX_CHECK_OK@@ {n} files and more\n', ''):
            with self.subTest(reply[-40:]):
                self.assertIn('the box-side check did not pass', verify(reply) or '')
        r = subprocess.CompletedProcess([], 1, ok, '')                 # exit 1 with the right last line
        with mock.patch.object(MB, 'vb', return_value=r) as vb, contextlib.redirect_stdout(io.StringIO()), \
                self.assertRaises(SystemExit) as cm:
            MB.verify(self.stage_dir)
        self.assertIn('box command failed (1)', str(cm.exception))
        self.assertEqual(vb.call_args[0][0], 'ssh')
        p = os.path.join(self.stage_dir, 'SHA256SUMS')
        write(p, rd(p) + b'\n')
        seen.clear()
        self.assertIn('the staged SHA256SUMS is missing or changed', verify(ok) or '')
        self.assertEqual(seen, [])

    def test_an_unregistered_box_step_is_refused(self):
        with mock.patch.object(MB, 'ssh') as ssh, self.assertRaises(SystemExit):
            MB.step('render_everything')
        ssh.assert_not_called()


class Parts(StageBase):
    """SHOULD 5 (run profiles), the eyes part and the four settings files of 16 Nov (SHOULD 6 and its addition)."""

    def test_the_run_profiles(self):
        self.assertEqual(MB.PROFILES['r3a'], ('authority', 'lib_core', 'skins', 'redness', 'env', 'vendor',
                                              'template', 'eyes', 'mh_settings'))    # patch 5: vendor, template
        self.assertEqual(MB.OPTIONAL_PARTS['r3a'], ())                                     # r3a never ships hair
        self.assertEqual(set(MB.PROFILES['full']), {'authority', 'lib_core', 'skins', 'redness', 'env', 'vendor',
                                                    'template', 'eyes', 'mh_settings'})
        self.assertEqual(MB.OPTIONAL_PARTS['full'], ('hair',))
        ok = ((MB.PROFILES['r3a'], 'r3a'), (MB.PROFILES['full'], 'full'), (MB.PROFILES['full'] + ('hair',), 'full'))
        for parts, prof in ok:
            with self.subTest(prof, parts=parts):
                MB.profile_check(prof, parts)
        r3a = MB.PROFILES['r3a']
        bad = ((r3a + ('hair',), 'r3a'), (tuple(p for p in r3a if p != 'eyes'), 'r3a'),
               (tuple(p for p in r3a if p != 'mh_settings'), 'r3a'),
               (tuple(p for p in r3a if p != 'vendor'), 'r3a'), (tuple(p for p in r3a if p != 'template'), 'r3a'),
               (tuple(p for p in MB.PROFILES['full'] if p != 'template'), 'full'),
               (tuple(p for p in MB.PROFILES['full'] if p != 'vendor'), 'full'), (r3a, 'x'), (r3a, None))
        for parts, prof in bad:
            with self.subTest(prof, parts=parts), self.assertRaises(SystemExit):
                MB.profile_check(prof, parts)

    @needs_stage
    def test_the_eyes_files_have_a_part_of_their_own(self):
        files = self.eyes_files()
        idx, pat = MB.EYES_INDEX, sorted(b for b in files if b != MB.EYES_INDEX)[0]
        both = MB.rules(('lib_core', 'eyes'))
        for box, want in ((idx, ['mh_eyes']), (pat, ['mh_eyes']), ('mh/lib/x.bin', ['mh_lib'])):
            self.assertEqual([r.name for r in BG.matching_rules(both, box)], want, BG.label(box))
        self.assertEqual(BG.matching_rules(MB.rules(('lib_core',)), pat), [])        # no eyes part: not allowlisted
        self.assertEqual(BG.allowlist_problems(both), [])
        rec, out = self.stage(parts=('eyes',), profile=self.own(('eyes',)), srcs={'eyes': files})
        self.assertIsNotNone(rec, out)
        sums = BG.read_sums(rd(os.path.join(self.stage_dir, 'SHA256SUMS'), 'r'))
        self.assertEqual({b: h for b, h in sums.items() if b.startswith('mh/')}, {b: sha(v) for b, v in files.items()})
        shutil.rmtree(self.stage_dir)
        for bad in ({pat: files[pat]}, {idx: files[idx]}):                     # a hand-written pin-set without them
            with self.subTest(sorted(bad)):
                rec, out = self.stage(parts=('eyes',), profile=self.own(('eyes',)), srcs={'eyes': bad})
                self.assertIsNone(rec, out)
                self.assertIn(f'the eyes pin-set must hold {MB.EYES_INDEX}', out)

    @needs_stage
    def test_a_stage_and_a_push_cross_check_the_eyes_index(self):
        """NIT 7: read_pinset (stage, and load_stage at push) refuses a hand-written eyes pin-set that is
        not exactly its index's pattern files with its sha256s, and an index source changed after pinning."""
        for files, pinned, text in self.eyes_faults():
            with self.subTest(text):
                MB.EYES_PRIM.INDEX_SHA256 = pinned
                rec, out = self.stage(parts=('eyes',), profile=self.own(('eyes',)), srcs={'eyes': files})
                self.assertIsNone(rec, out)
                self.assertIn('part eyes: ' + text, out)
                self.assertFalse(os.path.exists(self.stage_dir))
        files = self.eyes_files()
        rec, out = self.stage(parts=('eyes',), profile=self.own(('eyes',)), srcs={'eyes': files})
        self.assertIsNotNone(rec, out)
        sent, cmds, err, out = Push.push(self)
        self.assertIsNone(err, out)
        doc = json.loads(rd(os.path.join(self.pinsets, 'eyes.json')))
        src = [r['src'] for r in doc['files'] if r['box'] == MB.EYES_INDEX][0]
        write(src, files[MB.EYES_INDEX] + b' ')                            # the index changed after pinning
        sent, cmds, err, out = Push.push(self)
        self.assertEqual(sent, [], out)
        self.assertIn('part eyes: its index cannot be read as pinned', err or '')

    def test_a_linked_settings_sums_is_refused(self):
        """NIT 3: the settings' SHA256SUMS must be a regular file, not a link to a same-bytes copy."""
        p = os.path.join(self.mhs, 'SHA256SUMS')
        copy = write(os.path.join(self.D, 'elsewhere', 'SHA256SUMS'), rd(p))
        os.remove(p)
        os.symlink(copy, p)
        with self.assertRaises(SystemExit) as cm:
            MB.read_pinset('mh_settings', self.mhs_pin)
        self.assertIn('part mh_settings: its SHA256SUMS is missing or is not the pinned', str(cm.exception))

    @needs_stage
    def test_the_settings_files_come_from_d_placed_at_their_repo_paths(self):
        """SHOULD 6 addition: the four files are read from MH_SETTINGS_DIR only (its SHA256SUMS is the pin), placed at
        code/<repo path>, in mh_settings.tar, never in code.tar."""
        rec, out = self.stage(parts=('mh_settings',), profile=self.own(('mh_settings',)))
        self.assertIsNotNone(rec, out)
        want = {f'code/{rel}': sha(b) for rel, b in self.mhs_files.items()}
        self.assertEqual(self.members('mh_settings.tar'), want)                    # the D: bytes, not git's
        sums = BG.read_sums(rd(os.path.join(self.stage_dir, 'SHA256SUMS'), 'r'))
        self.assertEqual({b: h for b, h in sums.items() if b in want}, want)
        code = self.members('code.tar')
        self.assertEqual(set(code) & set(want), set())
        plan = json.loads(rd(os.path.join(self.stage_dir, 'plan.json')))['plan']
        self.assertEqual({e['box']: e['src'] for e in plan if e['box'] in want},
                         {f'code/{rel}': os.path.join(self.mhs, rel) for rel in MB.MH_SETTINGS})
        sent, cmds, err, out = Push.push(self)
        self.assertIsNone(err, out)

    @needs_head
    def test_the_judge_refuses_the_settings_files_and_the_r3a_service_code(self):
        rows = MB.read_pinset('mh_settings', self.mhs_pin)
        files = MB.code_files(self.head, dry=False)
        plan = [{'box': b, 'sha256': h, 'src': src, 'via': None} for b, (src, h) in rows.items()]
        plan += [{'box': 'code/' + p, 'sha256': sha(d), 'src': f'git:{p}', 'via': None} for p, (d, _m) in files.items()]
        pins = {'git': MB.git_pins(self.head, sorted(files)),
                'pinset:mh_settings': {b: h for b, (_, h) in rows.items()}}
        rs = MB.rules(('mh_settings',))
        content = {'code/' + p: d for p, (d, _m) in files.items()}
        for role in ('server', 'render'):
            v = BG.check_plan(plan, rs, role, pins, content=content)
            self.assertTrue(v['ok'], BG.verdict_text(v))
        v = BG.check_plan(plan, rs, 'judge', pins, content=content)
        service = sorted('code/' + p for p in files                # patch 5 R2: the template code goes to
                         if p.startswith(('runner/', 'scene_server/measure/'))   # server and render boxes
                         or p in MB.TEMPLATE_CODE)                              # only, like the service
        self.assertTrue(service)
        self.assertEqual(sorted(r['file'] for r in v['refused']),
                         sorted([f'code/{rel}' for rel in MB.MH_SETTINGS] + service))
        for r in v['refused']:                                   # for its role only
            if r['file'] in service:                             # SHOULD 1 of the final check: server/render code
                self.assertEqual(len(r['why']), 1, r['why'])
                self.assertIn('does not go to a judge box', r['why'][0])
                continue
            self.assertEqual(len(r['why']), 2, r['why'])
            self.assertIn('does not go to a judge box', r['why'][0])
            self.assertIn('a MetaHuman file goes only to', r['why'][1])
        for rel in MB.MH_SETTINGS:                                     # from git (the repo tree): refused
            with self.subTest(rel):
                bad = [dict(e, src=os.path.join(ROOT, rel)) if e['box'] == f'code/{rel}' else e for e in plan]
                v = BG.check_plan(bad, rs, 'server', pins, content=content)
                self.assertFalse(v['ok'])
                why = ' | '.join(w for r in v['refused'] for w in r['why'])
                self.assertIn("its src is not under the rule's source folders", why)

    def test_the_settings_sums_list_exactly_the_four(self):
        p = os.path.join(self.mhs, 'SHA256SUMS')
        good = rd(p, 'r')
        lines = good.splitlines(True)
        for text, why in ((''.join(lines[:3]), 'does not list exactly the four'),
                          (good + f'{H["a"]}  ./mh_trial/other.json\n', 'does not list exactly the four'),
                          (good + lines[0], 'a path twice'),
                          (good.replace('  ./', ' ./', 1), 'is not "sha256  path"'),
                          (good.replace('./mh_character/', './mh_character//', 1), 'does not list exactly the four')):
            with self.subTest(why, text=text[-60:]):
                write(p, text)
                with self.assertRaises(SystemExit) as cm:
                    MB.read_pinset('mh_settings', sha(text))
                self.assertIn(why, str(cm.exception))
        write(p, good)
        with self.assertRaises(SystemExit) as cm:
            MB.read_pinset('mh_settings', H['a'])
        self.assertIn('is not the pinned', str(cm.exception))
        self.assertEqual(sorted(MB.read_pinset('mh_settings', self.mhs_pin)),
                         sorted(f'code/{r}' for r in MB.MH_SETTINGS))


class EnvChecks(Base):
    """Rulings (b) and (c), the checks themselves (stand-in prim/env.py and HDRI rule; the real prim/hdri_manifest):
    the subset's entries must be exactly the pinned manifest's rows, each its row's, every row drawable; a map must be
    a drawable row's, by its name's md5 and its bytes. Counts only: no id or md5 in a refusal."""

    def setUp(self):
        super().setUp()
        rule = mock.Mock()
        rule.reserved.side_effect = lambda i: (i.startswith('res'), 'reserved' if i.startswith('res') else '')
        rule.drawable.side_effect = lambda i, md5=None: (i.startswith('ok'), '' if i.startswith('ok') else 'no')
        p = mock.patch.object(MB, 'HDRI_RULE', rule)
        p.start()
        self.addCleanup(p.stop)

    @staticmethod
    def repin(files, sub):
        """files with sub as the subset and a manifest that pins it (rows unchanged)."""
        d = json.loads(files[MB.ENV_MANIFEST])
        d['subset']['sha256'] = sha(sub)
        return dict(files, **{MB.ENV_SUBSET: sub, MB.ENV_MANIFEST: HMF.canonical(d)})

    def test_the_subset_is_exactly_the_pinned_manifest_s_rows(self):
        base = env_part(('ok_1', 'ok_2'))
        doc = json.loads(base[MB.ENV_SUBSET])
        extra = dict(doc, stats=dict(doc['stats'], **{HMF.stats_key('f' * 32): {'md5': 'f' * 32}}))
        k0 = sorted(doc['stats'])[0]
        fewer = dict(doc, stats={k: v for k, v in doc['stats'].items() if k != k0})
        moved = dict(doc, stats=dict(doc['stats'], **{k0: dict(doc['stats'][k0], map_sha256='0' * 64)}))
        other = dict(doc, stats=dict(doc['stats'], **{k0: dict(doc['stats'][k0], mean_lum=99.0)}))
        cases = ((base, None), (self.repin(base, HMF.canonical(extra)), "entries are not the pinned manifest's rows"),
                 (self.repin(base, HMF.canonical(fewer)), "entries are not the pinned manifest's rows"),
                 (self.repin(base, HMF.canonical(moved)), "a stats subset entry is not its pinned manifest row's"),
                 (self.repin(base, HMF.canonical(other)), "a stats subset entry is not its pinned manifest row's"),
                 (self.repin(base, b'not json'), 'the stats subset does not parse'),
                 (env_part(('ok_1', 'res_1')), 'the stats subset holds 1 reserved and 1 not drawable of 2 rows'),
                 (env_part(('no_1', 'ok_1')), 'the stats subset holds 0 reserved and 1 not drawable of 2 rows'))
        for files, text in cases:
            with self.subTest(text):
                env_prims_of(self, files)
                why = MB.env_subset_check(files[MB.ENV_SUBSET], MB.ENV_SUBSET)
                if text is None:
                    self.assertIsNone(why)
                else:
                    self.assertIsNotNone(why)
                    self.assertIn(text, why)
        env_prims_of(self, base)
        self.assertIn("not the stats subset P3's pinned manifest pins",
                      MB.env_subset_check(env_part(('ok_3',))[MB.ENV_SUBSET], MB.ENV_SUBSET))

    def test_a_map_is_a_drawable_row_s_by_name_and_bytes(self):
        files = env_part(('no_1', 'ok_1', 'ok_2', 'res_1'))
        mfst = HMF.parse(files[MB.ENV_MANIFEST], sha(files[MB.ENV_MANIFEST]))
        box = {i: f'{MB.ENV_MAPS}/{HMF.map_name(mfst.rows[i]["md5"])}' for i in mfst.ids}
        env_prims_of(self, files)
        for i in ('ok_1', 'ok_2'):
            self.assertIsNone(MB.env_map_check(files[box[i]], box[i]))
        for i in ('no_1', 'res_1'):
            self.assertEqual(MB.env_map_check(files[box[i]], box[i]), 'a map of a row that is reserved or not drawable')
        self.assertEqual(MB.env_map_check(files[box['ok_1']] + b'!', box['ok_1']),
                         "a map that is not its pinned manifest row's bytes (map_sha256)")
        self.assertEqual(MB.env_map_check(files[box['ok_2']], box['ok_1']),
                         "a map that is not its pinned manifest row's bytes (map_sha256)")
        stray = f'{MB.ENV_MAPS}/{HMF.map_name("e" * 32)}'
        self.assertEqual(MB.env_map_check(b'x', stray), 'a map whose md5 is not a row of the pinned HDRI manifest')
        name = box['ok_1'].rsplit('/', 1)[1]
        for bad in (f'data/env/{name}', f'{MB.ENV_MAPS}/{name.upper()}', f'{MB.ENV_MAPS}/{name[:31]}_256x128.npy',
                    f'{MB.ENV_MAPS}/{name[:32]}.npy', f'{MB.ENV_MAPS}/x/{name}'):
            with self.subTest(bad=bad[-12:]):
                self.assertEqual(MB.env_map_check(files[box['ok_1']], bad),
                                 "not a map name of P3's form (data/env/maps/<md5>_256x128.npy)")
        for why in [MB.env_map_check(files[box[i]], box[i]) or '' for i in mfst.ids]:
            for i in mfst.ids:
                self.assertNotIn(i, why)
                self.assertNotIn(mfst.rows[i]['md5'], why)

    def test_the_rule_is_asked_with_each_row_s_md5(self):
        """hdri_rule.drawable() gets each row's own md5 (P3 fetches by name and md5) in all three checks: a stand-in
        that is drawable only with the row's md5 passes them, so a check that asks without it would refuse."""
        files = env_part(('ok_1', 'ok_2'))
        mfst = HMF.parse(files[MB.ENV_MANIFEST], sha(files[MB.ENV_MANIFEST]))
        md5s = {i: mfst.rows[i]['md5'] for i in mfst.ids}
        MB.HDRI_RULE.drawable.side_effect = lambda i, md5=None: (md5 is not None and md5s.get(i) == md5, '')
        env_prims_of(self, files)
        self.assertIsNone(MB.env_manifest_check(files[MB.ENV_MANIFEST], MB.ENV_MANIFEST))
        self.assertIsNone(MB.env_subset_check(files[MB.ENV_SUBSET], MB.ENV_SUBSET))
        for i in mfst.ids:
            b = f'{MB.ENV_MAPS}/{HMF.map_name(md5s[i])}'
            self.assertIsNone(MB.env_map_check(files[b], b))
        self.assertEqual(MB.HDRI_RULE.drawable.call_count, 3 * len(mfst.ids))

    def test_the_rules_ship_the_env_part_to_server_and_render_only(self):
        """Each env file matches exactly one rule, pinned by the env pin-set, with its own check; a judge box gets
        none; no rule allows another file under data/env/ (an HDRI image is denied by name as well)."""
        rs = MB.rules(('env',))
        boxes = {MB.ENV_MANIFEST: 'env_manifest', MB.ENV_SUBSET: 'env_subset',
                 f'{MB.ENV_MAPS}/{HMF.map_name("a" * 32)}': 'env_maps'}
        checks = {'env_manifest': MB.env_manifest_check, 'env_subset': MB.env_subset_check,
                  'env_maps': MB.env_map_check}
        for b, name in boxes.items():
            with self.subTest(name):
                got = BG.matching_rules(rs, b)
                self.assertEqual([r.name for r in got], [name])
                self.assertEqual((got[0].pin, got[0].roles, got[0].cls), ('pinset:env', SR, 'data'))
                self.assertIs(got[0].check, checks[name])
        for b in ('data/env/other.json', 'data/env/hdri_stats_frozen.json', 'data/env/maps/a.json',
                  'data/env/maps/x/a.npy', 'data/env/SHA256SUMS', 'data/env/x.exr'):
            self.assertEqual(BG.matching_rules(rs, b), [], b)
        self.assertTrue(BG.denied('data/env/maps/x.exr'))
        self.assertEqual(MB.PART_PREFIX['env'], 'data/env/')


class SelfPin(Base):
    """SHOULD 4: m1_box_v2.py and bundle_guard.py must be their blobs at the staged commit, and the commit must hold the
    side script. Run on a temp git repository (MB.ROOT pointed at it)."""

    def git(self, repo, *args):
        env = dict(os.environ, GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM='1', GIT_AUTHOR_NAME='p8',
                   GIT_AUTHOR_EMAIL='p8', GIT_COMMITTER_NAME='p8', GIT_COMMITTER_EMAIL='p8', GIT_OPTIONAL_LOCKS='0')
        return subprocess.run(['git', '-C', repo, *args], capture_output=True, text=True, check=True, env=env,
                              stdin=subprocess.DEVNULL).stdout.strip()

    def commit(self, repo, files, drop=()):
        for rel, b in files.items():
            write(os.path.join(repo, rel), b)
        for rel in drop:
            self.git(repo, 'rm', '-q', rel)
        self.git(repo, 'add', '-A')
        self.git(repo, 'commit', '-q', '--allow-empty', '-m', 'p8 fixture')
        return self.git(repo, 'rev-parse', 'HEAD')

    def test_the_running_scripts_must_be_the_commit_s(self):
        repo = os.path.join(self.tmp, 'repo')
        os.makedirs(repo)
        self.git(repo, 'init', '-q')
        real = {MB.SELF_REL: rd(MB.__file__), MB.GUARD_REL: rd(BG.__file__), MB.SIDE_REL: rd(SIDE.__file__)}
        mods = (MB.LICENCE_REL, MB.HDRI_REL, MB.ENV_PRIM_REL, MB.HMF_REL, MB.EYES_PRIM_REL)    # NIT 6 (PS1: env)
        for rel in mods:
            real[rel] = rd(os.path.join(ROOT, rel))
        self.assertEqual([rel for rel, _ in MB.self_pinned()], [MB.SELF_REL, MB.GUARD_REL, *mods])
        c1 = self.commit(repo, real)
        c2 = self.commit(repo, {MB.SELF_REL: real[MB.SELF_REL] + b'# another script\n'})
        c3 = self.commit(repo, real)
        c4 = self.commit(repo, {MB.GUARD_REL: real[MB.GUARD_REL] + b'# another guard\n'})
        other = {rel: self.commit(repo, dict(real, **{rel: real[rel] + b'# another module\n'})) for rel in mods}
        c5 = self.commit(repo, real, drop=(MB.SIDE_REL,))                   # the working tree is the real files
        with mock.patch.object(MB, 'ROOT', repo):
            for cid in (c1, c3):
                MB.self_pin(cid)
            cases = [(c2, f'the running {MB.SELF_REL} is not its blob'),
                     (c4, f'the running {MB.GUARD_REL} is not its blob'),
                     (c5, f'holds no {MB.SIDE_REL}')]
            cases += [(cid, f'the running {rel} is not its blob') for rel, cid in other.items()]
            for cid, text in cases:
                with self.subTest(text), self.assertRaises(SystemExit) as cm:
                    MB.self_pin(cid)
                self.assertIn(text, str(cm.exception))
            os.remove(os.path.join(repo, MB.HDRI_REL))                     # a running module that is not there
            with self.assertRaises(SystemExit) as cm:
                MB.self_pin(c1)
            self.assertIn(f'the running {MB.HDRI_REL} is not its blob', str(cm.exception))


class Cli(Base):
    """NIT 4: main()'s stage glue, with stage a recorder (the reviewer's DemoCli)."""

    def run_main(self, argv):
        calls = []
        with mock.patch.object(MB, 'stage', lambda *a, **k: calls.append((a, k))), \
                contextlib.redirect_stdout(io.StringIO()):
            try:
                return MB.main(['m1_box_v2.py'] + argv), calls, None
            except SystemExit as e:
                return None, calls, str(e)

    def test_cli_profile_and_prereg(self):
        tmp = write(os.path.join(self.tmp, 'demo_prereg.md'), 'x')
        for path in (os.path.join(self.tmp, 'nonexistent.md'), tmp):      # refused before the file is opened
            with self.subTest(exists=os.path.exists(path)):
                try:
                    rc, calls, err = self.run_main(['stage', 'abc123', '--prereg', path])
                except OSError as e:
                    self.fail(f'--prereg was opened for a real stage ({type(e).__name__})')
                self.assertIn('DRYRUN only', str(err))
                self.assertEqual(calls, [])
        rc, calls, err = self.run_main(['stage', 'abc123'])
        self.assertEqual(calls[0][1]['profile'], 'r3a')
        self.assertIsNone(calls[0][0][1])
        self.assertIsNone(calls[0][1]['prereg_text'])
        rc, calls, err = self.run_main(['stage', 'abc123', '--profile', 'full', '--parts', 'authority,,env'])
        self.assertEqual(calls[0][1]['profile'], 'full')
        self.assertEqual(calls[0][0][1], ('authority', 'env'))
        rc, calls, err = self.run_main(['stage', 'DRYRUN', '--prereg', tmp])
        self.assertEqual(calls[0][1]['prereg_text'], 'x')


VB_CHILD = r'''
import contextlib, io, json, os, sys
cfg = json.loads(sys.argv[1])
tmp = os.path.realpath(cfg['tmp'])
sys.path.insert(0, os.path.dirname(cfg['vastbox']))
import vastbox as V
for k in ('SCRATCH', 'STATE_PATH', 'LOGP', 'JOURNAL_PATH', 'KEYDIR'):          # before anything else: temp state only
    p = os.path.realpath(getattr(V, k))
    if not p.startswith(tmp + os.sep):
        print('@@VB@@' + json.dumps({'error': f'{k} is not under the test folder'}))
        sys.exit(3)
with open(V.STATE_PATH, 'w') as f:
    json.dump({'id': 1, 'host': 'fixture.invalid', 'port': 1, 'deadline': 0}, f)
V.LICENCE_GUARD = cfg['shim']
copies = []
V.ssh_raw = lambda st, cmd, timeout=600: (copies.append(['ssh', cmd, 0]) or (0, ''))   # never a real ssh
V.scp = lambda st, src, dst, recursive=False, timeout=3600, limit_kbps=0: copies.append([src, dst, limit_kbps])
out = {}
for name, local in cfg['puts']:
    sys.argv = ['vastbox.py', 'put', local, '/root/m1v2/upload/' + os.path.basename(local), '--limit-kbps', '20000']
    copies.clear()
    err = io.StringIO()
    try:
        with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
            V.main()
        code = 0
    except SystemExit as e:
        code = e.code
    out[name] = {'code': code, 'copies': list(copies), 'clean': 'licence guard: CLEAN' in err.getvalue()}
sys.path.insert(0, cfg['tests'])
import m1_box_v2 as MB
local = cfg['puts'][-1][1]
copies.clear()
def vb(*args, **kw):
    sys.argv = ['vastbox.py', *args]
    with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
        V.main()
MB.vb = vb
try:
    MB.put(local, os.path.basename(local), MB.BG.sha_file(local))
    out['m1_box_v2.put'] = {'code': 0, 'copies': list(copies)}
except SystemExit as e:
    out['m1_box_v2.put'] = {'code': e.code, 'copies': list(copies)}
import m1_box as M1                        # A1's retired script, imported (never run): its data step's puts
M1.STORE, M1.PV2UP = cfg['store'], os.path.join(tmp, 'no_pilot_upload')
M1.vb = vb
M1.ssh = lambda cmd, timeout=900, check=True: ''
for name, run in (('m1_box.data mid_wavy', lambda: M1.data(['style_mid_wavy'])),
                  ('m1_box.data short_wavy_b', lambda: M1.data(['style_short_wavy_b'])),
                  ('m1_box.data all STYLES', lambda: M1.data([f'style_{s}' for s in M1.STYLES])),
                  ('m1_box.put mid_wavy .part', lambda: M1.put(os.path.join(cfg['store'], 'mid_wavy.npz'),
                                                               '/root/mhc/store/mid_wavy.npz.part')),
                  ('m1_box.data twists', lambda: M1.data(['style_twists']))):
    copies.clear()
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            run()
        code = 0
    except SystemExit as e:
        code = e.code
    out[name] = {'code': code, 'copies': [c for c in copies if c[0] != 'ssh']}
print('@@VB@@' + json.dumps(out))
'''


class Vastbox(ShimBase):
    @needs_file('bench/vastbox.py', 'the rented-box tool (private box tooling, not in this repository)')
    def test_vastbox_put_refuses_a_difflocks_style_and_m1_box_v2_put_goes_through_it(self):
        F = Fixture(os.path.join(self.tmp, 'fx'))
        F.apply(self)
        shim = write(os.path.join(self.tmp, 'shim', 'licence_guard.py'), self.shim(F))
        home = os.path.join(self.tmp, 'home')
        os.makedirs(home)
        env = {k: v for k, v in os.environ.items() if not k.startswith('VASTBOX_')}
        env.update(HOME=home, VASTBOX_HOME=os.path.join(home, 'vb'),
                   VASTBOX_STATE=os.path.join(home, 'vb', 'state.json'), VASTBOX_LOG=os.path.join(home, 'vb', 'l.log'),
                   VASTBOX_JOURNAL=os.path.join(home, 'vb', 'j.jsonl'), PYTHONDONTWRITEBYTECODE='1')
        for k in ('VASTBOX_HOME', 'VASTBOX_STATE', 'VASTBOX_LOG', 'VASTBOX_JOURNAL', 'HOME'):
            self.assertTrue(under(env[k], self.tmp), k)                          # asserted before the child starts
        puts = [['mid_wavy.npz', os.path.join(F.store, 'mid_wavy.npz')],
                ['mid_wavy.json', os.path.join(F.store, 'mid_wavy.json')],
                ['renamed', write(os.path.join(self.tmp, 'stage', 'x.bin'), F.groom['short_wavy_b'])],
                ['twists.npz', os.path.join(F.store, 'twists.npz')]]
        cfg = {'tmp': self.tmp, 'vastbox': os.path.join(ROOT, 'bench', 'vastbox.py'), 'shim': shim, 'puts': puts,
               'tests': TESTS, 'store': F.store}
        r = subprocess.run([sys.executable, '-I', '-B', '-c', VB_CHILD, json.dumps(cfg)], capture_output=True,
                           text=True, env=env, timeout=600)
        self.assertIn('@@VB@@', r.stdout, r.stderr[-2000:])
        out = json.loads(r.stdout.split('@@VB@@', 1)[1])
        self.assertNotIn('error', out)
        for name in ('mid_wavy.npz', 'mid_wavy.json', 'renamed'):
            self.assertEqual(out[name]['code'], 5, name)
            self.assertEqual(out[name]['copies'], [], name)
        self.assertEqual(out['twists.npz']['code'], 0)
        self.assertTrue(out['twists.npz']['clean'])
        self.assertEqual(len(out['twists.npz']['copies']), 1)
        self.assertEqual(out['m1_box_v2.put']['code'], 0)
        self.assertEqual(len(out['m1_box_v2.put']['copies']), 1)
        self.assertEqual(out['m1_box_v2.put']['copies'][0][0], puts[-1][1])
        self.assertEqual(out['m1_box_v2.put']['copies'][0][2], 20000)
        # BUILD_PLAN M1 exit 11's first case on m1_box.py's own data step (176f842's STYLES): refused at the first
        # put (the .json, then the .npz under its .part name), nothing sent; twists alone passes.
        for name in ('m1_box.data mid_wavy', 'm1_box.data short_wavy_b', 'm1_box.data all STYLES',
                     'm1_box.put mid_wavy .part'):
            self.assertEqual(out[name]['code'], 5, name)
            self.assertEqual(out[name]['copies'], [], name)
        self.assertEqual(out['m1_box.data twists']['code'], 0)
        self.assertEqual(sorted(os.path.basename(c[1]) for c in out['m1_box.data twists']['copies']),
                         ['', 'twists.npz.part'])
        self.assertFalse(os.path.exists(os.path.join(home, '.local')))            # vastbox made no state outside


class RealTree(unittest.TestCase):
    @needs_styles
    def test_own_styles_are_styles2_json_s_coil_and_p1_styles(self):
        try:
            MB.check_styles()
        except SystemExit as e:
            self.fail(f'check_styles refused: {e}')
        dl = MB.difflocks_styles()
        self.assertEqual(len(MB.OWN_STYLES), 10)
        self.assertEqual(set(MB.OWN_STYLES) & dl, set())
        self.assertTrue({'mid_wavy', 'short_wavy_b'} <= dl)
        with mock.patch.object(MB, 'OWN_STYLES', MB.OWN_STYLES + ('mid_wavy',)), self.assertRaises(SystemExit):
            MB.check_styles()
        names = {r.pattern for r in MB.rules(MB.PARTS)}
        for s in dl:
            self.assertFalse(any(s in p for p in names), 'a DiffLocks style is named by a rule')

    @needs_head
    @needs_serverlib_data[0]
    @needs_serverlib_data[1]
    @needs_serverlib_data[2]
    @needs_serverlib_data[3]
    def test_the_real_code_collection_and_serverlib_data(self):
        head = MB.git('rev-parse', 'HEAD').strip()
        files = MB.code_files(head, dry=False)
        data_dir = os.path.join(ROOT, 'design', 'primitives', 'serverlib', 'data')
        tracked = sorted(os.path.basename(p) for p in MB.git('ls-files', data_dir).split())
        self.assertIn('h3_reserve_list.json', tracked)                       # it exists, and is left out
        shipped = sorted(p.rsplit('/', 1)[1] for p in files if p.startswith('design/primitives/serverlib/data/'))
        self.assertEqual(shipped, sorted(MB.SERVERLIB_DATA))
        # P25 tracks r3a_eval_shot.json here: it names the eval HDRI id, which is named nowhere else, and
        # P26b's dataset job stages it on its own (r3a_dataset_prep, eval/), so the code bundle leaves it out for
        # every role, as SERVERLIB_DATA's allowlist does (L1a patch 6).
        self.assertEqual(sorted(set(tracked) - set(shipped)), ['h3_reserve_list.json', 'r3a_eval_shot.json'])
        self.assertNotIn('r3a_eval_shot.json', MB.SERVERLIB_DATA)
        for profile in ('full', 'r3a'):
            self.assertFalse([p for p in MB.code_files(head, False, profile) if p.endswith('/r3a_eval_shot.json')])
        for p in files:
            self.assertFalse(p.startswith('design/primitives/serverlib/tools/'), p)
            self.assertNotEqual(os.path.basename(p), 'm1_box.py')
            self.assertTrue(p.endswith(('.py', '.json', '.npy', '.sha256')), p)       # no shell script, no data
        pins = {'git': MB.git_pins(head, sorted(files))}
        plan = [{'box': 'code/' + p, 'sha256': sha(b), 'src': f'git:{p}', 'via': None} for p, (b, _m) in files.items()]
        # the user's decision of 16 Nov: the four settings files never come from git, even while they are tracked
        tracked = [p for p in MB.MH_SETTINGS if MB.git('ls-files', '--', p).strip()]
        self.assertEqual(set(files) & set(MB.MH_SETTINGS), set())
        content = {'code/' + p: b for p, (b, _m) in files.items()}
        for role in ('server', 'render'):
            v = BG.check_plan(plan, MB.rules(()), role, pins, content=content)
            self.assertTrue(v['ok'], BG.verdict_text(v))
        v = BG.check_plan(plan, MB.rules(()), 'judge', pins, content=content)
        service = sorted('code/' + p for p in files                # patch 5 R2: the template code goes to
                         if p.startswith(('runner/', 'scene_server/measure/'))   # server and render boxes
                         or p in MB.TEMPLATE_CODE)                              # only, like the service
        self.assertEqual(sorted(r['file'] for r in v['refused']), service)  # a judge: all but service + template
        sys.stderr.write(f'\nP8 real code collection: {len(files)} tracked files at {head[:7]}; '
                         f'{len(tracked)} of the 4 settings files still tracked, none collected\n')

    @needs_head
    @needs_calibration
    def test_code_tar_holds_the_r3a_runner_and_the_measure_service(self):
        """SHOULD 1 of the final check: R3a runs runner/scene_proc.py and P12's measure service on the
        server/render box, so code.tar holds runner/*.py and scene_server/measure/*.py (with the service's tracked
        calibration and its pin), server and render only; runner/tests/ stays home; none of them is a settings file."""
        head = MB.git('rev-parse', 'HEAD').strip()
        files = MB.code_files(head, dry=False)
        tracked = MB.git('ls-tree', '-r', '--name-only', head, '--', 'runner', 'scene_server/measure').split()
        runner = sorted(p for p in tracked if p.startswith('runner/') and p.count('/') == 1 and p.endswith('.py'))
        measure = sorted(p for p in tracked if p.startswith('scene_server/measure/') and p.count('/') == 2
                         and p.endswith('.py'))
        calib = ['scene_server/measure/data/shape_calibration_v1.json',
                 'scene_server/measure/data/shape_calibration_v1.json.sha256']
        self.assertIn('runner/scene_proc.py', runner)
        self.assertIn('scene_server/measure/service.py', measure)
        got = sorted(p for p in files if p.startswith(('runner/', 'scene_server/measure/')))
        self.assertEqual(got, sorted(runner + measure + calib))
        self.assertFalse([p for p in tracked if p.startswith('runner/tests/') and p in files])
        self.assertEqual(set(got) & set(MB.MH_SETTINGS), set())
        rs = MB.rules(MB.PARTS)
        for p in got:
            hit = BG.matching_rules(rs, 'code/' + p)
            self.assertEqual(len(hit), 1, p)
            self.assertEqual((hit[0].cls, hit[0].pin, hit[0].roles), ('code', 'git', MB.SERVER_RENDER), p)
            self.assertNotIn(p, MB.MH_SETTINGS)
        sys.stderr.write(f'\nP8 R3a service code: {len(runner)} runner, {len(measure)} measure, {len(calib)} '
                         f'calibration files at {head[:7]}\n')

    def test_the_real_eyes_index_passes_the_cross_check(self):
        """NIT 7 on the real index (MH_LIB on D:, read-only): this tree's prim/eyes.py pins it, it lists exactly
        the server's pattern names, and each pattern file at <MH_LIB>/eyes/patterns/<name>/<the server's file>
        hashes as it says. Counts only; no name printed."""
        lib = '/data/chargen_data/metahuman/lib_2026-11-10/mh_lib'
        p = os.path.join(lib, 'eyes', 'patterns', 'eyes_index.json')
        if not os.path.isfile(p):
            self.skipTest(file_reason(p, 'the MetaHuman library'))
        index = rd(p)
        E = MB.eyes_prim()
        var = json.loads(index)['variants']
        rows = {MB.EYES_INDEX: sha(index)}
        n = 0
        for name in E.PATTERNS:
            f = os.path.join(lib, 'eyes', 'patterns', name, E.PATTERN_FILE)
            self.assertTrue(os.path.isfile(f), f'pattern #{n}')
            rows[f'{MB.EYES}/{name}/{E.PATTERN_FILE}'] = BG.sha_file(f)
            self.assertEqual(rows[f'{MB.EYES}/{name}/{E.PATTERN_FILE}'], var[name]['sha256'], f'pattern #{n}')
            n += 1
        self.assertIsNone(MB.eyes_index_problem(rows, index))
        sys.stderr.write(f'\nP8 real eyes index: {n} pattern files hash as it says\n')

    def test_the_real_settings_files_on_d(self):
        """The D: copies of the four settings files (read-only; pinned by their SHA256SUMS, sha256 MHS_SUMS):
        read_pinset takes them, server and render boxes get them, a judge box gets none of them. Hashes only: no
        content read."""
        if not os.path.isfile(os.path.join(MB.MH_SETTINGS_DIR, 'SHA256SUMS')):
            self.skipTest(file_reason(os.path.join(MB.MH_SETTINGS_DIR, 'SHA256SUMS'),
                                      'the private copies of the four settings files (pinned by their SHA256SUMS)'))
        with contextlib.redirect_stdout(io.StringIO()):
            rows = MB.read_pinset('mh_settings', MHS_SUMS)
        self.assertEqual(sorted(rows), sorted(f'code/{rel}' for rel in MB.MH_SETTINGS))
        plan = [{'box': b, 'sha256': h, 'src': src, 'via': None} for b, (src, h) in rows.items()]
        pins = {'pinset:mh_settings': {b: h for b, (_, h) in rows.items()}}
        rs = MB.rules(('mh_settings',))
        for role in ('server', 'render'):
            v = BG.check_plan(plan, rs, role, pins)
            self.assertTrue(v['ok'], BG.verdict_text(v))
        v = BG.check_plan(plan, rs, 'judge', pins)
        self.assertEqual(sorted(r['file'] for r in v['refused']), sorted(rows))

    @needs_styles
    def test_the_side_script_s_lists_are_the_script_s(self):
        self.assertEqual(SIDE.SERVERLIB_DATA, MB.SERVERLIB_DATA)
        self.assertEqual(SIDE.TOPS, MB.TOPS)
        for r in MB.rules(MB.PARTS):
            self.assertIn(r.pattern.split('/', 1)[0], MB.TOPS, r.name)
        self.assertEqual({p.split('/', 1)[0] for p in MB.PART_PREFIX.values()} - set(MB.TOPS), set())

    def test_the_real_hdri_rule_refuses_a_reserved_id_in_the_env_manifest(self):
        p = os.path.join(ROOT, 'design', 'primitives', 'serverlib')
        if p not in sys.path:
            sys.path.insert(0, p)
        import hdri_rule as HR
        why = file_reason([os.path.relpath(HR.H3_REGISTRATION, ROOT), os.path.relpath(HR.H3_LIST, ROOT), HR.CATALOGUE,
                           HR.PEOPLE_DETECT, HR.FROZEN_STATS],
                          'the HDRI place data (the held-out reserve files, the catalogue, the people-detector file '
                          'and the frozen stats; they name the places)')
        if why:
            self.skipTest(why)
        st, why = HR._h3()
        if st is None:
            self.skipTest('the HDRI rule refuses its pinned data here: ' + why)
        held = sorted(st['held'])
        fz = HR.frozen_md5s()[0] or {}
        ok = sorted(i for i in HR.drawable_ids() if isinstance(fz.get(i), str))
        self.assertTrue(held and ok)
        self.assertEqual(set(held) & set(ok), set())
        md5_of = {i: fz[i] for i in ok[:5] + held[:1] if isinstance(fz.get(i), str)}
        good, bad = env_part(ok[:5], md5_of), env_part(ok[:5] + held[:1], md5_of)      # P3's form
        bm = HMF.parse(bad[MB.ENV_MANIFEST], sha(bad[MB.ENV_MANIFEST]))
        hmap = f'{MB.ENV_MAPS}/{HMF.map_name(bm.rows[held[0]]["md5"])}'                  # the reserved row's map
        with mock.patch.object(MB, 'HDRI_RULE', None):
            env_prims_of(self, good)
            self.assertIsNone(MB.env_manifest_check(good[MB.ENV_MANIFEST], MB.ENV_MANIFEST))
            self.assertIsNone(MB.env_subset_check(good[MB.ENV_SUBSET], MB.ENV_SUBSET))
            for b in good:
                if b.startswith(MB.ENV_MAPS + '/'):
                    self.assertIsNone(MB.env_map_check(good[b], b))
            env_prims_of(self, bad)
            why = MB.env_manifest_check(bad[MB.ENV_MANIFEST], MB.ENV_MANIFEST)
            why_s = MB.env_subset_check(bad[MB.ENV_SUBSET], MB.ENV_SUBSET)
            why_m = MB.env_map_check(bad[hmap], hmap)
        self.assertTrue(why.startswith('1 reserved and 1 not drawable of 6 ids'), 'counts only')
        self.assertEqual(why_s, 'the stats subset holds 1 reserved and 1 not drawable of 6 rows')
        self.assertEqual(why_m, 'a map of a row that is reserved or not drawable')
        for i in held + ok[:5]:
            for w in (why, why_s, why_m):
                self.assertNotIn(i, w)

    def test_an_hdri_rule_from_another_folder_is_refused(self):
        """The env check uses the self-pinned hdri_rule.py of this tree only (NIT 6): a module of that name loaded
        from elsewhere refuses every manifest, before it is asked anything."""
        fake = types.ModuleType('hdri_rule')
        fake.__file__ = os.path.join(tempfile.gettempdir(), 'elsewhere', 'hdri_rule.py')
        fake.reserved = mock.Mock(return_value=(False, ''))
        fake.drawable = mock.Mock(return_value=(True, ''))
        files = env_part(('ok_1',))
        env_prims_of(self, files)
        m = next(b for b in files if b.startswith(MB.ENV_MAPS + '/'))
        with mock.patch.object(MB, 'HDRI_RULE', None), mock.patch.dict(sys.modules, {'hdri_rule': fake}):
            got = [MB.env_manifest_check(files[MB.ENV_MANIFEST], MB.ENV_MANIFEST),
                   MB.env_subset_check(files[MB.ENV_SUBSET], MB.ENV_SUBSET), MB.env_map_check(files[m], m)]
        self.assertEqual(got, ['hdri_rule was not loaded from this tree (the self-pinned one)'] * 3)
        fake.reserved.assert_not_called()
        fake.drawable.assert_not_called()

    def test_the_env_part_s_names_and_prims_are_this_tree_s(self):
        """env_prims() loads this tree's prim/env.py and prim/hdri_manifest.py (by path, under names of their own); the
        script's env box paths are their names (HDRI_MANIFEST_NAME, SUBSET_NAME, MAPS_DIR, map_name()), and the pin is
        prim/env.py's."""
        from prim import env as PE
        with mock.patch.object(MB, 'ENV_PRIMS', None):
            ep = MB.env_prims()
            self.assertIs(MB.env_prims(), ep)                                  # loaded once
        self.assertEqual(os.path.realpath(ep.pe.__file__), os.path.realpath(os.path.join(ROOT, MB.ENV_PRIM_REL)))
        self.assertEqual(os.path.realpath(ep.hmf.__file__), os.path.realpath(os.path.join(ROOT, MB.HMF_REL)))
        self.assertEqual((ep.pe.__name__, ep.hmf.__name__), ('m1v2_prim_env', 'm1v2_prim_hdri_manifest'))
        self.assertEqual(ep.pe.HDRI_MANIFEST_SHA256, PE.HDRI_MANIFEST_SHA256)
        self.assertEqual(ep.pe.HDRI_MANIFEST_DIR, PE.HDRI_MANIFEST_DIR)
        self.assertEqual(MB.ENV_MANIFEST, MB.PART_PREFIX['env'] + ep.pe.HDRI_MANIFEST_NAME)
        self.assertEqual(MB.ENV_SUBSET, MB.PART_PREFIX['env'] + ep.hmf.SUBSET_NAME)
        self.assertEqual(MB.ENV_MAPS, MB.PART_PREFIX['env'] + ep.hmf.MAPS_DIR)
        self.assertEqual(ep.hmf.map_name('a' * 32), 'a' * 32 + '_256x128.npy')

    def test_the_real_env_part_on_d_passes_its_checks(self):
        """The laptop's P3 manifest folder (prim/env.py's HDRI_MANIFEST_DIR, read in place on D:, nothing copied) passes
        the three checks with the real HDRI rule: the manifest, its subset and three of its maps (counts only); one
        byte more refuses each. Only when D: is mounted (os.path.ismount: a box's /data is a plain folder)."""
        from prim import env as PE
        d = PE.HDRI_MANIFEST_DIR
        if not os.path.ismount('/data'):
            self.skipTest('needs the drawable HDRI manifest folder on the mounted data drive: /data is not a mount '
                          'point here')
        why = file_reason(os.path.join(d, PE.HDRI_MANIFEST_NAME), 'the drawable HDRI manifest (built from the HDRI files)')
        if why:
            self.skipTest(why)
        rp = os.path.realpath(d)
        self.assertTrue(rp.startswith('/data/'))
        self.assertEqual(os.stat(rp).st_dev, os.stat('/data').st_dev)
        mfst = HMF.load(os.path.join(d, PE.HDRI_MANIFEST_NAME), PE.HDRI_MANIFEST_SHA256)
        raw, sub = rd(os.path.join(d, PE.HDRI_MANIFEST_NAME)), rd(os.path.join(d, HMF.SUBSET_NAME))
        maps = [f'{MB.ENV_MAPS}/{HMF.map_name(mfst.rows[i]["md5"])}' for i in mfst.ids[:3]]
        data = {b: rd(os.path.join(d, HMF.MAPS_DIR, b.rsplit('/', 1)[1])) for b in maps}
        with mock.patch.object(MB, 'HDRI_RULE', None), mock.patch.object(MB, 'ENV_PRIMS', None):
            self.assertIsNone(MB.env_manifest_check(raw, MB.ENV_MANIFEST))
            self.assertIsNone(MB.env_subset_check(sub, MB.ENV_SUBSET))
            for b in maps:
                self.assertIsNone(MB.env_map_check(data[b], b))
            got = [MB.env_manifest_check(raw + b' ', MB.ENV_MANIFEST), MB.env_subset_check(sub + b' ', MB.ENV_SUBSET),
                   MB.env_map_check(data[maps[0]] + b' ', maps[0])]
        self.assertTrue(got[0].startswith("not P3's drawable manifest at prim/env.py's pin"))
        self.assertEqual(got[1:], ["not the stats subset P3's pinned manifest pins (sha256)",
                                   "a map that is not its pinned manifest row's bytes (map_sha256)"])

    def test_p6_pins_equal_the_script_s_when_p6_is_here(self):
        skinlib = os.path.join(SS, 'prim', 'skinlib.py')
        skin_find = os.path.join(SS, 'prim', 'skin_find.py')
        if not (os.path.isfile(skinlib) and os.path.isfile(skin_find)):
            self.skipTest("P6's skinlib.py and skin_find.py are not in this tree yet (P6's diff)")
        got = {}
        for f in (skinlib, skin_find):
            for node in ast.parse(rd(f, 'r')).body:
                if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant):
                    for t in node.targets:
                        if isinstance(t, ast.Name):
                            got[t.id] = node.value.value
        self.assertEqual(got.get('PINNED_INDEX_SHA256'), MB.SKINS_INDEX_SHA256)
        self.assertEqual(got.get('SIDE_TABLE_SHA256'), MB.REDNESS_SHA256)
        self.assertEqual(got.get('LABELS_SHA256'), MB.SKIN_LABELS_SHA256)
        self.assertEqual(got.get('EPIC_SHA256'), MB.EPIC_ATTR_SHA256)

    @needs_styles
    def test_the_p6_items_are_pinned_rules(self):
        rs = {r.name: r for r in MB.rules(('skins', 'redness'))}
        self.assertEqual(rs['mh_skins_index'].pin, MB.SKINS_INDEX_SHA256)
        self.assertEqual(rs['mh_skin_labels'].pin, MB.SKIN_LABELS_SHA256)
        self.assertEqual(rs['mh_epic_attributes'].pin, MB.EPIC_ATTR_SHA256)
        self.assertEqual(rs['mh_redness'].pin, MB.REDNESS_SHA256)
        self.assertEqual(rs['skin_labels_py'].pin, 'git')
        for b in (f'{MB.SKINS}/skin_labels.json', f'{MB.SKINS}/labels/epic_texture_attributes.json',
                  f'{MB.SKINS}/skins_index.json'):
            self.assertEqual(len(BG.matching_rules(list(rs.values()), b)), 1, BG.label(b))
        self.assertEqual(BG.matching_rules(list(rs.values()), f'{MB.SKINS}/labels/sheet.jpg'), [])
        self.assertEqual(BG.allowlist_problems(MB.rules(MB.PARTS)), [])

    def test_m1_box_py_refuses_to_run_and_keeps_its_styles(self):
        """m1_box.py is never run here, not even to see it refuse (the agents' rule): its first statement after the
        docstring must be the refusal, and only that statement is executed, as __main__."""
        path = os.path.join(TESTS, 'm1_box.py')
        text = rd(path, 'r')
        tree = ast.parse(text)
        self.assertIsInstance(tree.body[0], ast.Expr)                     # the docstring
        first = tree.body[1]
        self.assertIsInstance(first, ast.If)
        self.assertEqual(ast.unparse(first.test), "__name__ == '__main__'")
        self.assertEqual(len(first.body), 1)
        self.assertIsInstance(first.body[0], ast.Raise)
        self.assertEqual(first.orelse, [])
        self.assertIn('ruling (h)', ast.get_source_segment(text, first))
        only = compile(ast.Module(body=[first], type_ignores=[]), path, 'exec')
        with self.assertRaises(SystemExit) as cm:
            exec(only, {'__name__': '__main__'})
        self.assertIn('ruling (h)', str(cm.exception.code))
        exec(only, {'__name__': 'm1_box'})                               # imported: no refusal
        styles = [n for n in tree.body if isinstance(n, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == 'STYLES' for t in n.targets)]
        self.assertEqual(ast.literal_eval(styles[0].value), ('mid_wavy', 'short_wavy_b', 'twists'))

    def test_m1_box_v2_runs_no_copy_tool_itself(self):
        tree = ast.parse(rd(os.path.join(TESTS, 'm1_box_v2.py'), 'r'))
        tools = {'sc' + 'p', 'rs' + 'ync', 'sf' + 'tp'}
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                self.assertNotIn(node.value, tools)
        calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                 and n.func.id == 'vb' and n.args and isinstance(n.args[0], ast.Constant)]
        self.assertEqual([ast.get_source_segment(rd(os.path.join(TESTS, 'm1_box_v2.py'), 'r'), n.args[1])
                          for n in calls if n.args[0].value == 'put'], ['local'])          # put() is the only sender

    def test_m1_box_v2_starts_no_process_outside_git_and_vb(self):
        """R23: every use of subprocess lies in git() or vb(); no os.system, os.popen, os.exec*, os.spawn* or
        os.posix_spawn*, no other import of subprocess, and no dynamic import."""
        tree = ast.parse(rd(os.path.join(TESTS, 'm1_box_v2.py'), 'r'))
        where = []

        def visit(node, fn):
            for ch in ast.iter_child_nodes(node):
                f = ch.name if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) else fn
                if isinstance(ch, ast.Name) and ch.id == 'subprocess':
                    where.append(f)
                if isinstance(ch, ast.Attribute) and isinstance(ch.value, ast.Name) and ch.value.id == 'os':
                    self.assertFalse(ch.attr in ('system', 'popen', 'fork', 'forkpty') or
                                     ch.attr.startswith(('exec', 'spawn', 'posix_spawn')), f'os.{ch.attr} in {f}')
                if isinstance(ch, ast.ImportFrom):
                    self.assertNotIn(ch.module, ('subprocess', 'os', 'pty', 'multiprocessing'), f)
                if isinstance(ch, ast.Import):
                    for a in ch.names:
                        self.assertNotIn(a.name, ('pty', 'multiprocessing', 'importlib', 'shutil'), f)
                        if a.name == 'subprocess':
                            self.assertIsNone(f)
                            self.assertIsNone(a.asname)
                if isinstance(ch, ast.Name) and ch.id in ('__import__', 'exec', 'eval'):
                    self.fail(f'{ch.id} in {f}')
                visit(ch, f)
        visit(tree, None)
        self.assertEqual(sorted(set(where)), ['git', 'vb'])


class L1aF2(StageBase):
    """L1a F2 (the coordinator's ruling on the L1a note, 16 Nov about 22:00): the r3a profile ships no
    presets_meta.json (a three-file mh_settings part); a box round's own vastbox files; extend never shortens; fetch
    checks the sha256; finish reports the cost; PREREG_SHA256 stays None."""

    def r3a_only_settings(self, help_pin=True):
        """The r3a profile of the mh_settings part alone, shipping HELP_FIXTURE as its help tree (pinned by its
        manifest at HEAD unless help_pin is a sha or None)."""
        pin = head_help_pin(self.head) if help_pin is True else help_pin
        for p in (mock.patch.dict(MB.PROFILES, {'r3a': ('mh_settings',)}),
                  mock.patch.dict(MB.OPTIONAL_PARTS, {'r3a': ()}),
                  mock.patch.object(MB, 'R3A_HELP', HELP_FIXTURE), mock.patch.dict(MB.PROFILE_CODE, {'r3a': (HELP_FIXTURE,)}),
                  mock.patch.object(MB, 'R3A_HELP_MANIFEST_SHA256', pin)):
            p.start()
            self.addCleanup(p.stop)
        return pin

    @needs_stage
    def test_the_r3a_profile_ships_three_settings_files(self):
        self.assertEqual(MB.settings_of('r3a'), tuple(x for x in MB.MH_SETTINGS if not x.endswith('presets_meta.json')))
        self.assertEqual(MB.settings_of('full'), MB.MH_SETTINGS)
        self.r3a_only_settings()
        rec, out = self.stage(parts=('mh_settings',), profile='r3a')
        self.assertIsNotNone(rec, out)
        want = {f'code/{rel}': sha(b) for rel, b in self.mhs_files.items() if not rel.endswith('presets_meta.json')}
        self.assertEqual(len(want), 3)
        self.assertEqual(self.members('mh_settings.tar'), want)
        self.assertNotIn(MB.PRESETS_META, self.members('code.tar'))
        plan = json.loads(rd(os.path.join(self.stage_dir, 'plan.json')))['plan']
        self.assertFalse([e for e in plan if e['box'].endswith('presets_meta.json')])
        self.assertNotIn('presets_meta', rd(os.path.join(self.stage_dir, 'SHA256SUMS'), 'r'))
        sent, cmds, err, out = Push.push(self)                               # load_stage derives the same three
        self.assertIsNone(err, out)

    def test_an_r3a_plan_with_presets_meta_is_refused_three_ways(self):
        rows = MB.read_pinset('mh_settings', self.mhs_pin)                 # all four (no profile)
        self.assertIn(MB.PRESETS_META, rows)
        self.assertNotIn(MB.PRESETS_META, MB.read_pinset('mh_settings', self.mhs_pin, profile='r3a'))
        plan = [{'box': b, 'sha256': h, 'src': src, 'via': None} for b, (src, h) in rows.items()]
        pins = {'git': {}, 'pinset:mh_settings': {b: h for b, (_, h) in rows.items()}}
        v = BG.check_plan(plan, MB.rules(('mh_settings',), profile='r3a'), 'server', pins, deny=MB.deny_of('r3a'))
        self.assertEqual([r['file'] for r in v['refused']], [MB.PRESETS_META])
        why = ' | '.join(v['refused'][0]['why'])
        self.assertIn('presets_meta.json never ships in an R3a bundle', why)
        self.assertIn('not on the allowlist', why)
        v = BG.check_plan(plan, MB.rules(('mh_settings',), profile='full'), 'server', pins, deny=MB.deny_of('full'))
        self.assertTrue(v['ok'], BG.verdict_text(v))
        with self.assertRaises(SystemExit) as cm:
            MB.r3a_check(plan, 'r3a')
        self.assertIn('ships no presets_meta.json', str(cm.exception))
        MB.r3a_check(plan, 'full')

    def test_the_d_sums_must_still_list_all_four_for_r3a(self):
        p = os.path.join(self.mhs, 'SHA256SUMS')
        text = ''.join(x for x in rd(p, 'r').splitlines(True) if 'presets_meta' not in x)
        write(p, text)
        with self.assertRaises(SystemExit) as cm:
            MB.read_pinset('mh_settings', sha(text), profile='r3a')
        self.assertIn('does not list exactly the four', str(cm.exception))

    @needs_file(MB.PREREG_REL, 'the pre-registration document of the box script v2 (a private decision record)')
    def test_prereg_stays_unregistered(self):
        self.assertTrue(MB.BG.HEX64.fullmatch(MB.PREREG_SHA256 or ''))
        p = os.path.join(ROOT, MB.PREREG_REL)
        self.assertEqual(MB.sha_text(rd(p, 'r')), MB.PREREG_SHA256)


class L1aF2Box(Base):
    """The box verbs of L1a F2, with vb and ssh as stand-ins (no vastbox, no box)."""

    def setUp(self):
        super().setUp()
        self.files = {k: os.path.join(self.tmp, 'vb', n) for k, n in zip(
            MB.VB_OVERRIDE, ('state.json', 'vastbox.log', 'boxes.jsonl'))}
        p = mock.patch.dict(os.environ, self.files)
        p.start()
        self.addCleanup(p.stop)
        self.state({'id': 7, 'deadline': MB.time.time() + 600, 'dph': 0.5, 'dph_kind': 'live'})
        self.calls = []

    def state(self, st):
        write(self.files['M1V2_VASTBOX_STATE'], json.dumps(st))

    def test_the_vastbox_files_come_from_the_override(self):
        self.assertEqual(MB.env_vb(), {'VASTBOX_STATE': self.files['M1V2_VASTBOX_STATE'],
                                       'VASTBOX_LOG': self.files['M1V2_VASTBOX_LOG'],
                                       'VASTBOX_JOURNAL': self.files['M1V2_VASTBOX_JOURNAL']})
        with mock.patch.dict(os.environ, {'M1V2_VASTBOX_LOG': ''}), self.assertRaises(SystemExit):
            MB.env_vb()                                                        # some but not all
        with mock.patch.dict(os.environ, {'M1V2_VASTBOX_LOG': 'rel.log'}), self.assertRaises(SystemExit):
            MB.env_vb()
        with mock.patch.dict(os.environ, {'M1V2_VASTBOX_LOG': os.path.join(ROOT, 'x.log')}), \
                self.assertRaises(SystemExit):
            MB.env_vb()
        with mock.patch.dict(os.environ, {k: '' for k in MB.VB_OVERRIDE}):
            self.assertEqual(MB.env_vb(), MB.ENV_VB)
        log = os.path.join(self.tmp, 'calls.jsonl')
        fake = write(os.path.join(self.tmp, 'fake_vb', 'vastbox.py'),
                     'import json, os, sys\n'
                     f'open({log!r}, "a").write(json.dumps([sys.argv[1:]] + [os.environ.get(k) for k in '
                     '("VASTBOX_STATE", "VASTBOX_LOG", "VASTBOX_JOURNAL")]) + "\\n")\n')
        with mock.patch.object(MB, 'VB', fake):
            MB.vb('status')
        self.assertEqual(json.loads(rd(log, 'r')), [['status'], self.files['M1V2_VASTBOX_STATE'],
                                                    self.files['M1V2_VASTBOX_LOG'],
                                                    self.files['M1V2_VASTBOX_JOURNAL']])

    def fake_vb(self, extend_to=None, delete_rc=0, deleted=True):
        def vb(*args, **kw):
            self.calls.append(args)
            st = json.loads(rd(self.files['M1V2_VASTBOX_STATE'], 'r'))
            if args[0] == 'extend':
                st['deadline'] = MB.time.time() + (extend_to if extend_to is not None else float(args[1]) * 60)
            if args[0] == 'delete' and delete_rc == 0:
                st.update(deleted=deleted, billed_min=12.0, billed_usd=0.1)
            if args[0] == 'get':
                write(args[2], self.get_bytes)
            self.state(st)
            return subprocess.CompletedProcess(args, delete_rc if args[0] == 'delete' else 0, '', '')
        return mock.patch.object(MB, 'vb', vb)

    def test_extend_never_shortens(self):
        with self.fake_vb(), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit) as cm:
                MB.main(['m1_box_v2.py', 'extend', '5', '--ruling', RULING])     # 10 min left: would shorten
            self.assertIn('would shorten it', str(cm.exception))
            self.assertEqual(self.calls, [])
            before = json.loads(rd(self.files['M1V2_VASTBOX_STATE'], 'r'))['deadline']
            MB.main(['m1_box_v2.py', 'extend', '30', '--ruling', RULING])
        self.assertEqual(self.calls, [('extend', '30')])
        self.assertGreater(json.loads(rd(self.files['M1V2_VASTBOX_STATE'], 'r'))['deadline'], before)
        for bad in ('0', '-5', '86', 'x'):
            with self.subTest(bad), self.assertRaises(SystemExit):
                MB.extend(bad)
        with self.fake_vb(extend_to=60), contextlib.redirect_stdout(io.StringIO()), \
                self.assertRaises(SystemExit) as cm:                           # vastbox moved it to now + 1 min
            MB.extend('80')
        self.assertIn('CHECK THE BOX', str(cm.exception))
        self.state({'id': 7, 'deleted': True, 'deadline': MB.time.time() + 600})
        with self.assertRaises(SystemExit):
            MB.extend('30')

    def test_fetch_checks_the_sha(self):
        fetch_dir = os.path.join(self.tmp, 'fetched')
        self.get_bytes = b'out tgz bytes'
        good = sha(self.get_bytes)
        answers = []

        def ssh(cmd, timeout=900, check=True):
            answers.append(cmd)
            return (good + '\n') if 'sha256sum' in cmd else ''
        with mock.patch.object(MB, 'FETCH', fetch_dir), mock.patch.object(MB, 'ssh', ssh), self.fake_vb(), \
                contextlib.redirect_stdout(io.StringIO()):
            self.get_bytes = b'corrupt'
            with self.assertRaises(SystemExit) as cm:
                MB.fetch()
            self.assertIn('nothing kept', str(cm.exception))
            self.assertEqual(os.listdir(fetch_dir), [])
            self.get_bytes = b'out tgz bytes'
            dest, h = MB.fetch()
            self.assertEqual((h, sha(rd(dest))), (good, good))
            self.assertEqual(rd(dest + '.sha256', 'r'), f'{good}  out.tgz\n')
            with self.assertRaises(SystemExit):
                MB.fetch()                                                      # never over a fetch

    def test_finish_reports_the_cost(self):
        with self.fake_vb(), contextlib.redirect_stdout(io.StringIO()) as out:
            MB.main(['m1_box_v2.py', 'finish', '--ruling', RULING])
        self.assertIn('COST box 7: USD 0.500/h (live); billed 12.0 min -> USD 0.1; deleted True', out.getvalue())
        self.assertEqual([c[0] for c in self.calls], ['delete', 'status'])
        self.state({'id': 8, 'dph': 0.5})
        with self.fake_vb(delete_rc=3), contextlib.redirect_stdout(io.StringIO()) as out, \
                self.assertRaises(SystemExit) as cm:
            MB.finish()
        self.assertIn('DELETE NOT CONFIRMED', str(cm.exception))
        self.assertIn('COST box 8', out.getvalue())


class L1aHelpTree(StageBase):
    """The coordinator's ruling (L1a fix round 1): the r3a profile ships R2g-a's R3a help tree from git, every
    file, and its manifest's sha256 is pinned and recorded in stage.json; load_stage derives it again. Until the tree
    lands, HELP_FIXTURE (a tracked tree at HEAD) stands for it, and a temp repository holds a fixture tree."""
    r3a_only_settings = L1aF2.r3a_only_settings

    @needs_stage
    def test_the_tree_is_not_pinned_yet(self):
        """With R3A_HELP_MANIFEST_SHA256 unset (None), an r3a stage refuses on the pin and fails closed: no
        stage.json, no code.tar. A help tree that is not at the staged commit still refuses on its own reason."""
        self.assertEqual(MB.R3A_HELP, 'design/primitives/proto/chargen_r3a')
        self.assertTrue(MB.BG.HEX64.fullmatch(MB.R3A_HELP_MANIFEST_SHA256 or ''))
        self.assertEqual(MB.PROFILE_CODE, {'r3a': (MB.R3A_HELP,)})
        self.assertTrue(MB.git('ls-tree', '-r', '--name-only', self.head, '--', MB.R3A_HELP).split())  # at HEAD now
        absent = MB.R3A_HELP + '_not_at_head'
        for tree, text in ((MB.R3A_HELP, "the R3a help tree's manifest sha256 is not pinned yet "
                                         '(R3A_HELP_MANIFEST_SHA256): nothing is staged or sent'),
                           (absent, f'the r3a profile ships the R3a help tree {absent}/, which is not at the staged '
                                    'commit: nothing is staged or sent')):
            with self.subTest(tree=tree), mock.patch.object(MB, 'R3A_HELP_MANIFEST_SHA256', None), \
                    mock.patch.dict(MB.PROFILES, {'r3a': ('mh_settings',)}), \
                    mock.patch.dict(MB.OPTIONAL_PARTS, {'r3a': ()}), mock.patch.object(MB, 'R3A_HELP', tree), \
                    mock.patch.dict(MB.PROFILE_CODE, {'r3a': (tree,)}):
                try:
                    rec, out = self.stage(parts=('mh_settings',), profile='r3a')
                except Exception as e:  # noqa: BLE001 - a refusal is a SystemExit with its reason, never another error
                    self.fail(f'{tree}: the stage raised {type(e).__name__}: {e}')
                self.assertIsNone(rec)
                self.assertIn(text, out)
                self.assertFalse(os.path.exists(os.path.join(self.stage_dir, 'stage.json')))
                self.assertFalse(os.path.exists(os.path.join(self.stage_dir, 'code.tar')))

    @needs_stage
    def test_an_r3a_stage_ships_the_pinned_help_tree(self):
        pin = self.r3a_only_settings()
        rec, out = self.stage(parts=('mh_settings',), profile='r3a')
        self.assertIsNotNone(rec, out)
        self.assertEqual(rec['r3a_help_manifest_sha256'], pin)
        tree = MB.git('ls-tree', '-r', '--name-only', self.head, '--', HELP_FIXTURE).split()
        self.assertEqual(len(tree), 24)
        code = self.members('code.tar')
        self.assertEqual(sorted(m for m in code if m.startswith(f'code/{HELP_FIXTURE}/')),
                         sorted(f'code/{p}' for p in tree))                  # every file of the tree
        sent, cmds, err, out = Push.push(self)                               # load_stage derives the same pin
        self.assertIsNone(err, out)
        sj = os.path.join(self.stage_dir, 'stage.json')
        good = rd(sj)
        write(sj, json.dumps(dict(json.loads(good), r3a_help_manifest_sha256=None)))
        sent, cmds, err, out = Push.push(self)                               # a stage recorded without it
        self.assertIn('another R3a help tree manifest', str(err))
        self.assertEqual(sent, [])
        write(sj, good)
        with mock.patch.object(MB, 'R3A_HELP_MANIFEST_SHA256', '0' * 64):
            sent, cmds, err, out = Push.push(self)
        self.assertIn('not the pinned one', str(err))
        self.assertEqual(sent, [])

    @needs_stage
    def test_a_stage_without_the_pin_or_with_another_is_refused(self):
        for pin, text in ((None, 'is not pinned yet'), ('1' * 64, 'is not the pinned one')):
            with self.subTest(pin=pin):
                self.r3a_only_settings(help_pin=pin)
                try:
                    rec, out = self.stage(parts=('mh_settings',), profile='r3a')
                except Exception as e:  # noqa: BLE001 - a refusal is a SystemExit with its reason, never another error
                    self.fail(f'pin {pin}: the stage raised {type(e).__name__}: {e}')
                self.assertIsNone(rec)
                self.assertIn(text, out)
                self.assertFalse(os.path.exists(os.path.join(self.stage_dir, 'code.tar')))   # nothing left

    @needs_head
    def test_the_full_profile_never_ships_it(self):
        self.r3a_only_settings()
        files = MB.code_files(self.head, False, 'full')
        self.assertFalse([p for p in files if p.startswith(HELP_FIXTURE + '/')])
        self.assertIsNone(MB.r3a_help_check(files, 'full'))
        files = MB.code_files(self.head, False, 'r3a')
        self.assertEqual(len([p for p in files if p.startswith(HELP_FIXTURE + '/')]), 24)
        self.assertEqual(len(files), len(set(files)))

    def test_a_fixture_tree_in_a_temp_repository(self):
        """.py, .json, .md and .txt ship; any other file under the tree refuses the stage (never skipped)."""
        repo = os.path.join(self.tmp, 'repo')
        os.makedirs(repo)
        SP = SelfPin('test_the_running_scripts_must_be_the_commit_s')
        SP.git(repo, 'init', '-q')
        T = 'design/primitives/proto/chargen_r3a'
        good = {f'{T}/README.md': '# R3a help\n', f'{T}/skills/eyes.py': 'X = 1\n', f'{T}/index.json': '{}\n',
                f'{T}/notes/limits.txt': 'limits\n', 'design/primitives/proto/top.py': 'Y = 2\n'}
        c1 = SP.commit(repo, good)
        c2 = SP.commit(repo, {f'{T}/data/table.bin': b'\x00\x01'})
        with mock.patch.object(MB, 'ROOT', repo):
            files = MB.code_files(c1, False, 'r3a')
            self.assertEqual(sorted(files), sorted(good))
            text, n = MB.help_manifest(files)
            self.assertEqual(n, 4)
            self.assertEqual(text, ''.join(f'{sha(good[p])}  code/{p}\n' for p in sorted(good) if p.startswith(T)))
            pin = sha(text)
            self.assertEqual(pin, head_help_pin(c1, T))
            with mock.patch.object(MB, 'R3A_HELP_MANIFEST_SHA256', pin):
                self.assertEqual(MB.r3a_help_check(files, 'r3a'), pin)
            plan = [{'box': 'code/' + p, 'sha256': sha(d), 'src': f'git:{c1}:{p}', 'via': None}
                    for p, (d, _) in files.items()]
            pins = {'git': {e['box']: e['sha256'] for e in plan}}
            content = {e['box']: files[e['box'][5:]][0] for e in plan}
            v = BG.check_plan(plan, MB.rules((), profile='r3a'), 'server', pins, content=content,
                              deny=MB.deny_of('r3a'))
            self.assertTrue(v['ok'], BG.verdict_text(v))
            self.assertEqual(sorted(MB.code_files(c1, False, 'full')), ['design/primitives/proto/top.py'])
            files2 = MB.code_files(c2, False, 'r3a')
            self.assertIn(f'{T}/data/table.bin', files2)                     # collected, then refused
            plan2 = [{'box': 'code/' + p, 'sha256': sha(d), 'src': f'git:{c2}:{p}', 'via': None}
                     for p, (d, _) in files2.items()]
            v = BG.check_plan(plan2, MB.rules((), profile='r3a'), 'server',
                              {'git': {e['box']: e['sha256'] for e in plan2}},
                              content={e['box']: files2[e['box'][5:]][0] for e in plan2}, deny=MB.deny_of('r3a'))
            self.assertEqual([r['file'] for r in v['refused']], [f'code/{T}/data/table.bin'])
            self.assertIn('not a help file of the R3a help tree', ' '.join(v['refused'][0]['why']))
            with mock.patch.object(MB, 'R3A_HELP_MANIFEST_SHA256', pin), self.assertRaises(SystemExit):
                MB.r3a_help_check(files2, 'r3a')                             # another manifest


class L1aRulingVerbs(Base):
    """NIT (L1a fix round 1): every verb that reaches Vast or the box needs --ruling (8 characters or more); the
    laptop verbs do not."""

    def test_box_verbs_need_a_ruling(self):
        names = ('vb', 'ssh', 'push', 'verify', 'step', 'fetch', 'finish', 'extend', 'registered', 'load_stage')
        self.assertEqual(MB.BOX_VERBS, ('create', 'status', 'delete', 'extend', 'smi', 'push', 'verify', 'run', 'log',
                                        'fetch', 'finish'))
        for verb in MB.BOX_VERBS:
            for extra in ([], ['--ruling', 'short'], ['--ruling', '        ']):
                with self.subTest(verb=verb, extra=extra), contextlib.ExitStack() as es:
                    ms = [es.enter_context(mock.patch.object(MB, n)) for n in names]
                    es.enter_context(contextlib.redirect_stdout(io.StringIO()))
                    with self.assertRaises(SystemExit) as cm:
                        MB.main(['m1_box_v2.py', verb, '30'] + extra)
                    self.assertIn('needs --ruling TEXT', str(cm.exception))
                    for m in ms:
                        m.assert_not_called()
            with self.subTest(verb=verb, ruled=True), contextlib.ExitStack() as es:
                ms = {n: es.enter_context(mock.patch.object(MB, n)) for n in names}
                out = es.enter_context(contextlib.redirect_stdout(io.StringIO()))
                self.assertEqual(MB.main(['m1_box_v2.py', verb, '30', '--ruling', RULING]), 0)
                self.assertIn(f'@@RULING@@ {verb}: {RULING}', out.getvalue())
                self.assertTrue(any(m.called for m in ms.values()))
        with mock.patch.object(MB, 'load_stage') as ls, contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(MB.main(['m1_box_v2.py', 'check']), 0)              # a laptop verb
        ls.assert_called_once_with()


if __name__ == '__main__':
    unittest.main(verbosity=2)
