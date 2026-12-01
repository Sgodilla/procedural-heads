"""TS14 / G30: the box-bundle licence guard (serverlib/licence_guard.py), on fixtures only. Claude-written test code.

    nice -n 19 ~/venvs/chargen-model/bin/python -I -B proto/tests/run_tests.py -k test_licence_guard
    nice -n 19 python3 -I -B proto/tests/test_licence_guard.py          (alone; the system python3 too)
Every fixture tree is made with tempfile: set TMPDIR to a scratch folder on a Linux file system (ext4 or tmpfs: the
tests make symbolic links and FIFOs there; on a drive without FIFOs those cases are skipped), outside /home/ and
outside the repository: the guard refuses to write a list that holds such a path (round 3).

ISOLATION. Every test builds its own fixture tree under a fresh temp dir:
  - a small hair-library manifest (3 DiffLocks styles, 3 own) and its store, with sidecars and a decoy; every .npz is
    a real zip of .npy members (np.savez's layout), so the list records member shas;
  - DiffLocks body_data (two copies), packed and converted sources, and other files in the licensed folders (code, a
    dump .npz no style names, an empty file, and a folder named nersemble_data that the walk must never enter);
  - an MPI folder and a private folder;
  - the list and its pin (what the coordinator writes when it adopts a list).
setUp points EVERY path global of the guard (PATH_GLOBALS) at that tree and asserts it before the body runs. The
originals come back through addCleanup. An audit hook records any open, listing or write of a path under the guard's
REAL defaults while a test runs, and tearDown fails the test if there was one. The real defaults are the D: DiffLocks,
MPI and hair-store folders, the real list, pin and manifest, and the private folders. So a test run alone, shuffled,
or with its class fixtures bypassed reads nothing real (with LG_EACH_ALONE=1, TestIsolation runs each one alone, in a
shuffled order, to show it). The command-line subprocess test passes every file it uses, the pin included; its root
rule resolves the real DiffLocks and MPI folder names (metadata only) and reads nothing in them, and the fixture list,
built for other licensed folders, is refused before any folder is listed. Its second form patches every path global
first, as G30W's wrapper does. No test opens an image, a MetaHuman file or a real DiffLocks file. The mutants are
compiled from source text in memory; no code copy is written.

ACCEPTANCE (R2 plan v2, TS14):
  1 refused by name and by sha                         TestRefusedByNameAndSha, TestManifests, TestContainers
  2 built from the manifest's named paths and the      TestListFromManifest, TestLicensedFolders
    licensed folders (F2)
  3 a mutant that skips the sha check is killed        TestMutants (and every other mutant in MUTANTS)
  4 fail closed: an unreadable list refuses the bundle TestFailClosed, TestOutOfDate
  5 U3 (a): only the list changes; raw MPI files stay  TestLaneA
FIX ROUND 1 (the coordinator's rulings R1-R8):
  R1 content decides            test_containers_under_leaf_names_are_opened, test_npz_members_are_hashed_and_checked
  R2 containers                 TestContainers (tar tail, polyglots, V7, unopenable magics; zip and stream tails)
  R3 the pin is the default     test_the_pin_is_the_default, test_an_unusable_list_refuses_every_bundle
  R4 the reviewer's six         test_a_link_into_a_private_folder_is_never_opened,
                                test_a_link_to_a_folder_holding_a_private_folder_is_never_walked,
                                test_check_parts_tsv_refuses_a_difflocks_style,
                                test_neutral_bzip2_and_xz_copies_are_refused_by_sha,
                                test_neutral_rar_and_lz4_are_refused_as_unopenable
  R5 list v2: member shas       test_npz_entries_record_their_members, test_renamed_copies_are_refused_by_sha_alone
  R6 absent optional paths      test_an_optional_file_that_appears_refuses_every_bundle
  R7 the list-refusal message   test_a_refused_list_is_reported_as_one
  R8 name forms                 test_copy_backup_and_invisible_name_forms
FIX ROUND 2 (the coordinator's rulings on the final check's F1-F3):
  F1 a zip's or gzip's own bytes  test_an_archive_in_a_zip_comment_is_refused,
                                  test_an_archive_in_a_gap_before_the_zip_directory_is_refused,
                                  test_a_tar_in_stored_zip_data_on_a_512_byte_boundary_is_refused,
                                  test_a_cpio_in_a_gzip_extra_field_is_refused; G30W's note: test_an_own_npz_sharing_
                                  a_small_member_with_a_listed_file_passes_clean
  F2 the licensed folders         TestLicensedFolders: every file there listed and refused by sha (a copy under a
                                  neutral name), a new, removed or changed file makes the list stale (the rebuild
                                  command named), nersemble_data never entered, the build fails closed
  F3 small part__ members         no code change: the guard's docstring and the report
FIX ROUND 3 (the coordinator's commit blocker):
  no home path in the list        test_the_list_holds_no_home_path (the manifest recorded as mh_hair2/styles2.json;
                                  write_list refuses '/home/' or ROOT in any string)
FIX ROUND 4 (the coordinator's round-4 ruling): archive members in the licensed folders, TestArchiveMembers
  listed, refused by sha          test_archive_members_are_listed_and_refused_by_sha (zip, tar, tgz, tbz, txz, a tgz
                                  under a neutral name; a nested archive by its own sha, one level deep; 7z, plain .gz
                                  hashed whole)
  the member rule                 test_a_member_under_4096_bytes_stays_free (a zip member: its stored ratio; a tar
                                  member: a ratio of 1)
  fail closed                     test_the_build_fails_closed_on_archives (corrupt, truncated, bad CRC, data after a
                                  tar's end, encrypted, symbolic and hard links, a device, FIFOs)
  folder members                  test_folder_members_are_skipped
FIX ROUND 5 (the coordinator's round-5 rulings), TestArchiveMembers and TestMutants
  MPI members, whatever size      test_mpi_members_are_refused_whatever_their_size (zip, tar, tgz, .npz; 0 B free),
                                  test_the_every_rule_is_decided_on_the_canonical_path; the floor elsewhere:
                                  test_a_member_under_4096_bytes_stays_free (now in F.dl)
  hashed member names             test_archive_member_names_are_hashed_and_never_printed (build, show, check and
                                  BuildError output; the list's names are 64 hex); a plain name on a list: bad_lists
  a clean tree per mutant         test_the_harness_cleans_the_tree_between_mutants (clean_tree_run: every file under
                                  the tree and a private temp base is snapshot before each mutant; what it leaves is
                                  removed and recorded, a changed or removed file stops the run)
FIX ROUND 6 (the coordinator's ruling on round 5's finding), TestArchiveMembers
  check prints no member name     test_a_staged_copy_of_a_licensed_archive_prints_no_member_name (stdout, stderr,
                                  --json and LicenceRefusal; the copy named .zip and .npz; '#N:' and the name's hex;
                                  'member' in --json; a .npz's array key still prints; a sha hit's label names a
                                  listed .npz member that is no array key by its hex),
                                  test_a_corrupt_copy_prints_the_reader_error_type_only,
                                  test_name_rule_reasons_give_the_rule_pattern_only,
                                  test_the_member_index_is_its_place_in_the_archive_listing; the other tests find a
                                  member's row by its plain chain through printed() (GuardCase.rows and row)
PROTO_DIR (tests/mutate.py) names a prototype copy; a copy without serverlib/ skips this file (its mutants never touch
the guard). LG_MUTANT_REPORT (optional) names a JSON file for the mutant kill table.
"""
import bz2
import contextlib
import gzip
import hashlib
import importlib.util
import io
import json
import lzma
import os
import random
import re
import shutil
import signal
import stat
import struct
import subprocess
import sys
import tarfile
import tempfile
import threading
import types
import unittest
import zipfile
import zlib

sys.dont_write_bytecode = True
TESTS = os.path.dirname(os.path.abspath(__file__))
PROTO = os.path.realpath(os.environ.get('PROTO_DIR') or os.path.dirname(TESTS))
HERE = os.path.dirname(PROTO)
GUARD_PATH = os.path.join(HERE, 'serverlib', 'licence_guard.py')
if not os.path.isfile(GUARD_PATH) and os.environ.get('PROTO_DIR'):
    raise unittest.SkipTest(f'{GUARD_PATH} is not in this prototype copy')


def load_guard(path, name='licence_guard_under_test'):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_source(text, name):
    """A guard module from source text (a mutant) with the real file's place; nothing is written anywhere."""
    mod = types.ModuleType(name)
    mod.__file__ = GUARD_PATH
    exec(compile(text, f'<{name}>', 'exec'), mod.__dict__)
    return mod


GUARD = load_guard(GUARD_PATH)
NOT_PATHS = ('HERE', 'PRIM', 'ROOT')                # derived from the module's own place; never opened as such


# ------------------------------------------------------------------------------------------------ the audit hook
def _paths_of(v):
    return [v] if isinstance(v, str) else [x for x in (v or ()) if isinstance(x, str)]


REAL_DEFAULTS = sorted({os.path.abspath(os.path.expanduser(p)) for k in GUARD.PATH_GLOBALS
                        for p in _paths_of(getattr(GUARD, k))})
_REAL_CF = tuple(p.casefold().rstrip('/') for p in REAL_DEFAULTS)
WATCH = {'on': False, 'hits': [], 'recorders': []}
_EVENTS = {'open': 1, 'os.listdir': 1, 'os.scandir': 1, 'glob.glob': 1, 'glob.glob/2': 1, 'os.remove': 1,
           'os.rmdir': 1, 'os.mkdir': 1, 'os.chmod': 1, 'os.truncate': 1, 'os.utime': 1, 'shutil.rmtree': 1,
           'os.rename': 2, 'os.replace': 2, 'os.link': 2, 'os.symlink': 2, 'shutil.copyfile': 2, 'shutil.move': 2}


def _audit(event, args):
    """Records only while a test watches (WATCH); it never raises, since an audit hook that raises would fail the
    operation it audits, in any test of the process."""
    n = _EVENTS.get(event)
    if not n or not (WATCH['on'] or WATCH['recorders']):
        return
    try:
        for a in args[:n]:
            if isinstance(a, int) or a is None:
                continue
            try:
                p = os.path.abspath(os.fsdecode(a))
            except (TypeError, ValueError, OSError):     # OSError: a removed working folder (abspath's getcwd)
                continue
            for r in WATCH['recorders']:
                r.append((event, p))
            if WATCH['on']:
                c = p.casefold()
                if any(c == q or c.startswith(q + '/') for q in _REAL_CF):
                    WATCH['hits'].append((event, p))
    except Exception:                                    # noqa: BLE001 (see the docstring)
        pass


sys.addaudithook(_audit)


@contextlib.contextmanager
def recording():
    rec = []
    WATCH['recorders'].append(rec)
    try:
        yield rec
    finally:
        WATCH['recorders'].remove(rec)


@contextlib.contextmanager
def no_block(seconds=60):
    """A read that blocks (a FIFO opened without O_NONBLOCK, say) fails the test instead of hanging the run. SIGALRM
    works in the main thread only; elsewhere this does nothing."""
    if not hasattr(signal, 'setitimer') or threading.current_thread() is not threading.main_thread():
        yield
        return

    def blocked(_signum, _frame):
        raise TimeoutError(f'a read blocked for {seconds} s')
    old = signal.signal(signal.SIGALRM, blocked)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


# ------------------------------------------------------------------------------------------------ bytes
def sha(b):
    return hashlib.sha256(b).hexdigest()


def hn(name):
    """How the list names a member of a zip, tar or compressed tar (round 5): the sha256 hex of its UTF-8 name."""
    return sha(name.encode('utf-8'))


def npz_name(name):
    """Whether a plain name is a .npz's (case-folded, a transfer suffix such as .part aside)."""
    n = name.casefold()
    for suf in ('.part', '.tmp', '.partial', '.incomplete', '.download', '.crdownload'):
        if n.endswith(suf):
            n = n[:-len(suf)]
    return n.endswith('.npz')


def printed(path):
    """The regex of the row path check prints for a chain written plainly as 'top!member!member' (round 6): the
    top-level name as written; a .npz's array key ('<key>.npy', no folder) as written; any other member, of a zip, a
    tar, a compressed file or a .npz, as '#N:' and the sha256 hex of its name. A trailing '!' stands for any member."""
    segs = path.split('!')
    out = [re.escape(segs[0])]
    for prev, seg in zip(segs, segs[1:]):
        key = npz_name(prev) and seg.endswith('.npy') and '/' not in seg
        out.append('' if seg == '' else re.escape(seg) if key else r'#\d+:' + hn(seg))
    return '!'.join(out)


def rnd(label, n):
    """n pseudo-random (incompressible) bytes, the same for the same label."""
    out = b''.join(hashlib.sha256(b'%s %d' % (label.encode(), i)).digest() for i in range(-(-n // 32)))
    return out[:n]


def npy(data):
    """A numpy .npy file (format 1.0) of a uint8 vector holding data, laid out as np.save writes it."""
    head = "{'descr': '|u1', 'fortran_order': False, 'shape': (%d,), }" % len(data)
    head += ' ' * (-(10 + len(head) + 1) % 64) + '\n'
    return b'\x93NUMPY\x01\x00' + struct.pack('<H', len(head)) + head.encode('latin-1') + data


def npz(members, compressed=False):
    """A numpy .npz: a zip of .npy members, stored as np.savez writes them (deflated: np.savez_compressed)."""
    buf = io.BytesIO()
    kind = zipfile.ZIP_DEFLATED if compressed else zipfile.ZIP_STORED
    with zipfile.ZipFile(buf, 'w') as z:
        for n, data in members:
            z.writestr(zipfile.ZipInfo(n, date_time=(1980, 1, 1, 0, 0, 0)), data, compress_type=kind)
    return buf.getvalue()


def zip_bytes(members):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w', zipfile.ZIP_DEFLATED) as z:
        for n, data in members:
            z.writestr(n, data)
    return buf.getvalue()


def tar_bytes(members):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w', format=tarfile.GNU_FORMAT) as t:
        for n, data in members:
            ti = tarfile.TarInfo(n)
            ti.size = len(data)
            t.addfile(ti, io.BytesIO(data))
    return buf.getvalue()


def tar_member(name, data):
    """One tar header and its data blocks, with no end blocks."""
    ti = tarfile.TarInfo(name)
    ti.size = len(data)
    return ti.tobuf(tarfile.GNU_FORMAT, 'utf-8', 'surrogateescape') + data + bytes(-len(data) % 512)


def v7_tar(members):
    """A V7 tar (no ustar magic): headers as tarfile writes them, with the magic, version, owner names and prefix
    cleared and the checksum redone."""
    out = b''
    for n, data in members:
        ti = tarfile.TarInfo(n)
        ti.size = len(data)
        h = bytearray(ti.tobuf(tarfile.USTAR_FORMAT, 'utf-8', 'strict'))
        h[257:500] = bytes(243)
        h[148:156] = b' ' * 8
        h[148:156] = b'%06o\x00 ' % sum(h)
        out += bytes(h) + data + bytes(-len(data) % 512)
    return out + bytes(1024)


def cpio_newc(name, data):
    """One newc cpio member (no trailer)."""
    nb = name.encode() + b'\x00'
    head = b'070701' + b''.join(b'%08X' % f for f in (1, 0o100644, 0, 0, 1, 0, len(data), 0, 0, 0, 0, len(nb), 0))
    head += nb + bytes(-(len(head) + len(nb)) % 4)
    return head + data + bytes(-len(data) % 4)


def zip_stored(members, comment=b''):
    """A zip of stored (uncompressed) members and a comment, as zipfile writes them."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w') as z:
        for n, data in members:
            z.writestr(zipfile.ZipInfo(n, date_time=(1980, 1, 1, 0, 0, 0)), data, compress_type=zipfile.ZIP_STORED)
        z.comment = comment
    return buf.getvalue()


def zip_with_gap(data, blob):
    """The zip data with blob between its last member and its central directory, from a 512-byte boundary of the file
    on, and the end record's directory offset moved past it: zipfile and unzip read the zip as before, and its
    directory names nothing in the gap."""
    eocd = data.rfind(b'PK\x05\x06')
    size, off = struct.unpack('<II', data[eocd + 12:eocd + 20])
    gap = b'G' * (-off % 512) + blob
    end = data[eocd:eocd + 16] + struct.pack('<I', off + len(gap)) + data[eocd + 20:]
    return data[:off] + gap + data[off:off + size] + end


def gz_with_extra(extra, content=b'own text\n'):
    """A gzip of content whose header carries an FEXTRA field (one RFC 1952 subfield) holding extra."""
    co = zlib.compressobj(9, zlib.DEFLATED, -15)
    body = co.compress(content) + co.flush()
    sub = b'Ap' + struct.pack('<H', len(extra)) + extra
    head = b'\x1f\x8b\x08\x04' + struct.pack('<I', 0) + b'\x00\xff' + struct.pack('<H', len(sub)) + sub
    data = head + body + struct.pack('<II', zlib.crc32(content) & 0xffffffff, len(content))
    assert gzip.decompress(data) == content
    return data


CPIO_TRAILER = cpio_newc('TRAILER!!!', b'')
STORED, DEFLATED = zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED


def zinfo(name, mode=stat.S_IFREG | 0o644):
    """A ZipInfo made on Unix whose mode (external_attr) is mode: a regular file, a folder, a link, a FIFO."""
    zi = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
    zi.create_system, zi.external_attr = 3, mode << 16
    return zi


def zip_of(entries):
    """A zip of (name or ZipInfo, data, compress type) entries, as zipfile writes them."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w') as z:
        for info, data, kind in entries:
            info = zinfo(info) if isinstance(info, str) else info
            info.compress_type = kind
            z.writestr(info, data)
    return buf.getvalue()


def zip_encrypted(data):
    """The zip with the encryption bit (general purpose flag bit 0) set on its members, in the local headers and the
    central directory; the data stays plain (nothing gets as far as reading it)."""
    b = bytearray(data)
    for sig, off in ((b'PK\x03\x04', 6), (b'PK\x01\x02', 8)):
        i = b.find(sig)
        while i >= 0:
            b[i + off] |= 1
            i = b.find(sig, i + 4)
    return bytes(b)


def tinfo(name, kind=tarfile.REGTYPE, linkname=''):
    ti = tarfile.TarInfo(name)
    ti.type, ti.linkname = kind, linkname
    return ti


def tar_of(entries):
    """A tar of (name or TarInfo, data) entries; data None: a member without data (a folder, a link, a device)."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w', format=tarfile.GNU_FORMAT) as t:
        for ti, data in entries:
            ti = tinfo(ti) if isinstance(ti, str) else ti
            if data is None:
                t.addfile(ti)
            else:
                ti.size = len(data)
                t.addfile(ti, io.BytesIO(data))
    return buf.getvalue()


# ------------------------------------------------------------------------------------------------ fixtures
SIDS = {'dl_short': 'c0001_s1_base_10_idx_101', 'dl_bob': 'c0001_s2_base_11_idx_102',
        'dl_long': 'c0002_s0_base_5_idx_7'}
OWN = {'coil_x': 'coil', 'coil_y': 'coil', 'p1_twists': 'p1'}
SCALP, SMPLX = b'ply\nformat ascii 1.0\ncomment fixture SMPL-X scalp\n', b'ply\nformat ascii 1.0\ncomment base\n'
# dl_long's groom array is larger than the guard's CHUNK plus HEAD, so every hash path reads it in pieces
BIG_GROOM = b''.join(hashlib.sha256(b'fixture dl_long groom %d' % i).digest() for i in range(52000))
BIG_NPY = npy(BIG_GROOM)
SCALAR_NPY = npy(b'\x07')            # a tiny member DiffLocks and own grooms share: recorded on the list, never refused
ZERO_MASK = npy(bytes(65536))        # a constant member they share: zlib packs it far below 1/64, so never refused
INFORMATIVE = ('main__pts.npy', 'roots.npy')        # the members the list refuses by sha
GROOM_N, OWN_N, SOURCE_N, REF_N = 3, 3, 2, 1        # members per fixture .npz


def groom_members(k):
    pts = BIG_GROOM if k == 'dl_long' else rnd(f'DiffLocks groom {k} pts', 6000)
    return [('main__pts.npy', npy(pts)), ('main__mask.npy', ZERO_MASK), ('meta.npy', SCALAR_NPY)]


def own_members(k):
    return [('main__pts.npy', npy(rnd(f'own groom {k} pts', 6000))), ('main__mask.npy', ZERO_MASK),
            ('meta.npy', SCALAR_NPY)]


def source_members(label):
    return [('roots.npy', npy(rnd(f'DiffLocks source {label}', 5000))), ('style_index.npy', SCALAR_NPY)]


def write(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'wb') as f:
        f.write(data if isinstance(data, bytes) else data.encode('utf-8'))
    return path


def jload(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def readb(path):
    with open(path, 'rb') as f:
        return f.read()


def make_fixture(tmp):
    F = types.SimpleNamespace(tmp=tmp)
    j = os.path.join
    F.manifest = j(tmp, 'repo', 'mh_hair2', 'styles2.json')
    F.store = j(tmp, 'store')
    F.dl = j(tmp, 'licensed_a')                       # stands in for D:'s DiffLocks folder (a neutral name: root rule)
    F.mpi = j(tmp, 'licensed_b')                      # stands in for D:'s MPI folder
    F.body1 = j(F.dl, 'converted_h0', 'body_data')
    F.body2 = j(F.dl, 'extracted', 'difflocks_dataset', 'body_data')
    F.pack = j(F.dl, 'h1_pack')
    F.conv = j(F.dl, 'converted_h0')
    F.private = j(tmp, 'private_area')
    F.list = j(tmp, 'frozen', 'licence_list.json')
    F.pin = j(tmp, 'frozen', 'licence_list.json.sha256')
    F.stage = j(tmp, 'stage')
    F.spool = j(tmp, 'spool')
    for d in (F.spool, os.path.dirname(F.list), F.stage):
        os.makedirs(d)
    styles = {}
    F.bytes, F.members = {}, {}
    for k, sid in SIDS.items():
        styles[k] = {'type': 1, 'label': f'fixture {k}', 'params': {'source': {'kind': 'difflocks', 'style': sid,
                                                                                'class': '1'}}}
        F.members[k] = groom_members(k)
        F.bytes[f'{k}.npz'] = npz(F.members[k])
        F.bytes[f'{k}.json'] = json.dumps({'style': k, 'kind': 'difflocks', 'params': {'source': {
            'kind': 'difflocks', 'style': sid}}, 'bytes': len(F.bytes[f'{k}.npz'])}).encode()
    for k, kind in OWN.items():
        styles[k] = {'type': 4, 'label': f'fixture {k}', 'params': {'source': {'kind': kind}}}
        F.members[k] = own_members(k)
        F.bytes[f'{k}.npz'] = npz(F.members[k])
        F.bytes[f'{k}.json'] = json.dumps({'style': k, 'kind': kind, 'params': {'source': {'kind': kind}}}).encode()
    write(F.manifest, json.dumps({'_what': 'fixture hair library', 'styles': styles}, indent=1))
    for name, data in F.bytes.items():
        write(j(F.store, name), data)
    F.ref_head = write(j(F.store, 'ref_head.npz'), npz([('verts.npy', npy(rnd('own reference head', 5000)))]))
    F.decoy = write(j(F.store, 'dl_decoy.npz'), npz([('a.npy', npy(rnd('a store file no manifest names', 4500)))]))
    for d in (F.body1, F.body2):
        write(j(d, 'scalp.ply'), SCALP)
        write(j(d, 'smplx_base.ply'), SMPLX)
    F.src, F.src_members = {}, {}

    def source(label, path):
        F.src_members[label] = source_members(label)
        F.src[label] = write(path, npz(F.src_members[label]))
    for k in ('dl_short', 'dl_bob'):                     # dl_long has no pack (a note, not an error)
        source(f'pack {k}', j(F.pack, SIDS[k] + '.npz'))
    for k in ('dl_short', 'dl_long'):                    # dl_bob has no converted file
        source(f'conv {k}', j(F.conv, SIDS[k].split('_', 1)[0], SIDS[k] + '.npz'))
    source('full dl_short', j(F.conv, 'c0001', SIDS['dl_short'] + '_full256.npz'))
    F.absent = sorted([j(F.pack, SIDS['dl_long'] + '.npz'), j(F.conv, 'c0001', SIDS['dl_bob'] + '.npz'),
                       j(F.conv, 'c0001', SIDS['dl_bob'] + '_full256.npz'),
                       j(F.conv, 'c0002', SIDS['dl_long'] + '_full256.npz')])
    F.unnamed_conv = write(j(F.conv, 'c0001', 'c0001_s7_base_70_idx_999.npz'), npz(source_members('unnamed')))
    F.mpi_file = write(j(F.mpi, 'scans', 'subject_01.obj'), b'fixture MPI scan')
    # other files in the licensed folders (F2): no style names them, so only the walk of the folders lists them
    F.dl_code = write(j(F.dl, 'repo_files', 'train_model.py'), b'# fixture: code that came with the licensed data\n')
    F.dump_strands = npy(rnd('fixture h1 dump strands', 6000))
    F.dump = write(j(F.dl, 'h1_dumps', 'dump_0001.npz'),
                   npz([('strands.npy', F.dump_strands), ('meta.npy', SCALAR_NPY)]))
    F.dl_empty = write(j(F.dl, 'notes', 'empty.txt'), b'')
    F.dl_private = write(j(F.dl, 'extracted', 'nersemble_data', 'subject_02.bin'), b'private, inside a licensed folder')
    F.secret = write(j(F.private, 'secret.txt'), b'private')
    F.data = j(tmp, 'data')                              # a folder that holds a folder named in PRIVATE_NAMES
    F.named_private = write(j(F.data, 'nersemble_data', 'subject.bin'), b'private by its folder name')
    F.data_ok = write(j(F.data, 'ok.bin'), b'an ordinary file')
    return F


def patch(lg, F):
    lg.LIST_PATH = F.list
    lg.PIN_PATH = F.pin
    lg.MANIFEST = F.manifest
    lg.STORE = F.store
    lg.BODY_DIRS = (F.body1, F.body2)
    lg.PACK_DIR = F.pack
    lg.CONVERTED_DIR = F.conv
    lg.LICENSED_ROOTS = (F.dl, F.mpi)
    lg._ROOT_MEMBER_RULE = {F.mpi: 'every'}            # as the guard marks D:'s MPI folder (round 5, ruling 1)
    lg.PRIVATE_DIRS = (F.private,)
    lg.SPOOL_DIR = F.spool


def pin_of(path):
    """The sha256 of a regular file (never opened otherwise: a FIFO must not block), else 64 zeros."""
    try:
        if stat.S_ISREG(os.stat(path).st_mode):
            return sha(readb(path))
    except OSError:
        pass
    return '0' * 64


class GuardCase(unittest.TestCase):
    lg = None                                         # the guard under test; a mutant run sets its own

    def setUp(self):
        self.lg = type(self).lg or GUARD
        saved = {k: getattr(self.lg, k) for k in self.lg.PATH_GLOBALS + ('_ROOT_MEMBER_RULE',)}
        self.addCleanup(lambda: [setattr(self.lg, k, v) for k, v in saved.items()])
        for _try in range(20):           # a temp name whose random part trips a name rule ('smpl', ...) is not used
            self.tmp = tempfile.mkdtemp(prefix='lgtest-')
            self.addCleanup(shutil.rmtree, self.tmp, True)
            if not GUARD._name_reasons(os.path.join(self.tmp, 'x'), GUARD.Deny('b', None, None, None)):
                break
        self.F = make_fixture(self.tmp)
        patch(self.lg, self.F)
        root = os.path.realpath(self.tmp)
        for k in self.lg.PATH_GLOBALS:                  # every path global lies under THIS test's temp dir
            vals = _paths_of(getattr(self.lg, k))
            self.assertTrue(vals, k)
            for p in vals:
                rp = os.path.realpath(os.path.expanduser(p))
                self.assertTrue(rp == root or rp.startswith(root + os.sep), f'{k} = {p} is not under {root}')
        for p in self.lg._ROOT_MEMBER_RULE:             # and the folders of the member rule (round 5)
            rp = os.path.realpath(p)
            self.assertTrue(rp == root or rp.startswith(root + os.sep),
                            f'_ROOT_MEMBER_RULE names {p}, not under {root}')
        WATCH['hits'] = []
        WATCH['on'] = True
        self.addCleanup(self._stop_watch)
        self.build('b', self.F.list)
        self.adopt(self.F.list)

    def _stop_watch(self):
        WATCH['on'] = False

    def tearDown(self):
        WATCH['on'] = False
        self.assertEqual(WATCH['hits'], [], 'the test touched a real path')

    # helpers
    def build(self, lane, out, replace=False):
        obj = self.lg.build_list(lane)
        self.lg.write_list(obj, out, replace=replace)
        return obj

    def adopt(self, path):
        """What the coordinator does when it adopts a list: the file's sha256sum line at PIN_PATH."""
        write(self.F.pin, f'{pin_of(path)}  licence_list.json\n')

    def main(self, argv):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = self.lg.main(argv)
        self.out = buf.getvalue()
        return code

    def cli(self, argv):
        """main(argv) with stdout and stderr captured: (exit status, all it printed)."""
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = self.lg.main(argv)
        return code, out.getvalue() + err.getvalue()

    def stage(self, rel, data):
        return write(os.path.join(self.F.stage, rel), data)

    def check(self, items, **kw):
        return self.lg.check_bundle(self.lg.manifest_from_paths(items), **kw)

    def rows(self, v, part):
        """The refused rows whose path holds part, a chain written plainly (printed(): a member as check prints it)."""
        rx = re.compile(printed(part))
        return [r for r in v['refused'] if rx.search(r['path'])]

    def row(self, v, path):
        """The reasons of the refused row with exactly this path, written plainly ([] when it passed)."""
        rx = re.compile(printed(path))
        for r in v['refused']:
            if rx.fullmatch(r['path']):
                return r['why']
        return []

    def top(self, v):
        return [r for r in v['refused'] if '!' not in r['path']]

    def why(self, v, part):
        out = []
        for r in self.rows(v, part):
            out += r['why']
        return out

    def assert_refused_by(self, v, part, name=None, by_sha=None):
        self.assertFalse(v['ok'], v)
        w = self.why(v, part)
        self.assertTrue(w, f'{part} was not refused: {v["refused"]}')
        if name is not None:
            self.assertEqual(any(x.startswith('name ') or 'folder ' in x or 'holds' in x for x in w), name, (part, w))
        if by_sha is not None:
            self.assertEqual(any(x.startswith('sha256 ') for x in w), by_sha, (part, w))
        return w

    def assert_groom_found(self, v, path, style='dl_bob'):
        w = self.row(v, path)
        self.assertTrue(any(x.startswith('sha256 ') and f'difflocks_groom of style {style}' in x for x in w),
                        (path, v['refused']))

    def assert_error(self, v, path, text):
        self.assertTrue(any(text in x for x in self.row(v, path)), (path, text, v['refused']))

    def own_items(self):
        F = self.F
        items = [(os.path.join(F.store, f'{k}{e}'), f'store/{k}{e}') for k in OWN for e in ('.npz', '.json')]
        items.append((F.ref_head, 'store/ref_head.npz'))
        return items

    def lane_list(self, lane):
        p = os.path.join(self.tmp, 'frozen', f'licence_list_{lane}.json')
        self.build(lane, p)
        return p

    def assert_all_refused(self, v, text):
        self.assertFalse(v['ok'])
        self.assertEqual([r['path'] for r in v['refused']], ['*'])
        self.assertIn('fail closed', v['refused'][0]['why'][0])
        self.assertIn(text, v['refused'][0]['why'][0])

    def walk_listings(self, rec):
        """The folder listings in rec other than the staleness check's, which lists the licensed folders with
        os.scandir (names and metadata only, F2); manifest_from_paths walks with os.listdir."""
        roots = (self.F.dl, self.F.mpi)
        return [(ev, p) for ev, p in rec if ev == 'os.listdir'
                or (ev == 'os.scandir' and not any(p == r or p.startswith(r + os.sep) for r in roots))]

    def licensed_tree(self):
        """(files, folders) under the fixture's licensed folders, the pruned nersemble_data left out: this test's own
        walk, made outside any recording."""
        files, folders = set(), set()
        for top in (self.F.dl, self.F.mpi):
            for d, subs, names in os.walk(top):
                subs[:] = [s for s in subs if s != 'nersemble_data']
                folders.add(d)
                files |= {os.path.join(d, n) for n in names}
        return files, folders


def flat_entries(es, parent=''):
    """(path, entry) of every entry of a manifest and of its members, a member's path as parent!member."""
    for e in es:
        path = f"{parent}!{e['path']}" if parent else e['path']
        yield path, e
        yield from flat_entries(e.get('members') or (), path)


def rewrite_list(path, edit, rehash=True, lg=GUARD):
    obj = jload(path)
    edit(obj)
    if rehash:
        obj['entries_sha256'] = lg.entries_sha256(obj)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f)


# ------------------------------------------------------------------------------------------------ acceptance 1
class TestRefusedByNameAndSha(GuardCase):
    def test_difflocks_style_files_are_refused_by_name_and_by_sha(self):
        F = self.F
        for k in SIDS:
            v = self.check([(os.path.join(F.store, k + '.npz'), f'/root/mhc/store/{k}.npz.part'),
                            (os.path.join(F.store, k + '.json'), '/root/mhc/store/')])
            self.assertEqual(v['files'], 2 + GROOM_N)
            for e in ('.npz', '.json'):
                w = self.assert_refused_by(v, k + e, name=True, by_sha=True)
                self.assertTrue(any('on the licence list (difflocks_groom of style ' + k in x for x in w), w)
            w = self.row(v, f'/root/mhc/store/{k}.npz.part!main__pts.npy')       # its array, by its member sha
            self.assertTrue(w and w[0].startswith('sha256 ') and 'member main__pts.npy of difflocks_groom' in w[0], w)

    def test_scalp_and_smplx_base_are_refused_by_name_and_by_sha(self):
        a = self.stage('box/body/scalp.ply', SCALP)
        b = self.stage('box/body/smplx_base.ply', SMPLX)
        v = self.check([a, b])
        for n in ('scalp.ply', 'smplx_base.ply'):
            w = self.assert_refused_by(v, n, name=True, by_sha=True)
            self.assertTrue(any('raw DiffLocks / MPI file' in x for x in w), w)       # the constant, every lane
            self.assertTrue(any('on the licence list (raw MPI ' + n in x for x in w), w)

    def test_renamed_copies_are_refused_by_sha_alone(self):
        """The sha check alone: every listed file's bytes, and every refused member of a listed .npz saved as a
        plain .npy, under a neutral name and path."""
        F = self.F
        obj = jload(F.list)
        srcs = {e['sha256']: e['path'] for e in obj['entries']}
        self.assertEqual(len(srcs), 13)
        items = [(self.stage(f'neutral/item_{i}.bin', readb(p)), f'work/item_{i}.bin')
                 for i, (_h, p) in enumerate(sorted(srcs.items()))]
        loose = [d for ms in list(F.members.values()) + list(F.src_members.values()) for n, d in ms
                 if n in INFORMATIVE and ms not in [F.members[k] for k in OWN]]
        self.assertEqual(len({sha(d) for d in loose}), len(SIDS) + len(F.src))
        arrays = [(self.stage(f'neutral/array_{i}.npy', d), f'work/array_{i}.npy') for i, d in enumerate(loose)]
        v = self.check(items + arrays)
        self.assertEqual(len(self.top(v)), len(items) + len(arrays), v['refused'])
        for _p, box in items + arrays:
            w = self.row(v, box)
            self.assertEqual(len(w), 1, (box, w))
            self.assertTrue(w[0].startswith('sha256 '), w)

    def test_same_names_with_other_bytes_are_refused_by_name_alone(self):
        names = ['dl_short.npz', 'dl_bob.json', 'scalp.ply', 'smplx_base.ply', SIDS['dl_short'] + '.npz',
                 SIDS['dl_long'] + '_full256.npz']

        def other(n):
            data = b'other bytes of ' + n.encode()
            return npz([('a.npy', npy(data))]) if n.endswith('.npz') else data
        items = [(self.stage(f'other/{n}', other(n)), f'work/{n}') for n in names]
        v = self.check(items)
        for n in names:
            self.assert_refused_by(v, n, name=True, by_sha=False)

    def test_every_listed_sha_is_refused_in_a_given_manifest(self):
        obj = jload(self.F.list)
        members = [m for e in obj['entries'] for m in e.get('members') or ()]
        m = [{'path': f'x/{i}.bin', 'sha256': e['sha256'].upper()} for i, e in enumerate(obj['entries'])]
        m += [{'path': f'y/{i}.npy', 'sha256': mm['sha256']} for i, mm in enumerate(members)]
        v = self.lg.check_bundle(m)
        want = {f'x/{i}.bin' for i in range(len(obj['entries']))}
        want |= {f'y/{i}.npy' for i, mm in enumerate(members) if mm['refused']}
        self.assertEqual({r['path'] for r in v['refused']}, want)
        self.assertTrue(all(any(w.startswith('sha256 ') for w in r['why']) for r in v['refused']))
        self.assertEqual((len(members), sum(mm['refused'] for mm in members)),
                         (GROOM_N * len(SIDS) + SOURCE_N * len(self.F.src), len(SIDS) + len(self.F.src)))

    def test_raw_dataset_and_mpi_names_are_refused_whatever_their_bytes(self):
        names = ['full_strands.npz', 'a/guide_strands.npz', 'interpolated_strands.npz', 'flame/generic_model.pkl',
                 'models/SMPLX_NEUTRAL.npz', 'seq/famos_subject_3.npz', 'x/generated_hairstyles/rgb.png',
                 'x/base_32_idx_93855/metadata.json', 'NoW_Dataset/scan.obj', 'smplx/model.pkl', 'mpi/a.bin',
                 'difflocks_dataset_body_data.7z', 'h1/h1_difflocks_gz.tgz', 'mesh/smpl_template.ply',
                 'mesh/my_scalp_v2.ply', 'x/c0065_s1_base_40_idx_50852/strands.npz', 'body_data/readme.bin',
                 'FLAME2020/generic_model.pkl', 'smpl-x/a.npz', 'code/smplx/body_models.py']
        m = [{'path': n, 'sha256': sha(n.encode()), 'members': []} for n in names]
        v = self.lg.check_bundle(m)
        self.assertEqual(sorted(r['path'] for r in v['refused']), sorted(names))
        for r in v['refused']:
            self.assertFalse(any(w.startswith('sha256 ') for w in r['why']), r)

    def test_names_are_normalised(self):
        cases = ['Scalp.PLY', 'store\\DL_SHORT.npz', 'ｓｃａｌｐ.ply', 'scalp.ply.part',
                 'x/./smplx_base.ply.tmp.part', 'DL_Bob.JSON~', 'Body_Data/x.bin', 'C0001_S1_BASE_10_IDX_101.NPZ',
                 'up/dl_long.npz.', 'up/dl_bob.json .part']          # Windows drops trailing dots and spaces
        v = self.lg.check_bundle([{'path': c, 'sha256': sha(c.encode()), 'members': []} for c in cases])
        self.assertEqual(sorted(r['path'] for r in v['refused']), sorted(cases))

    def test_copy_backup_and_invisible_name_forms(self):
        """R8: a name is matched as written and as the name it copies: without format characters and other invisible
        code points, backup suffixes, copy markers and rsync's temporary form, in folders too; a data extension
        before a code extension keeps the data rules. Names only (every entry lists its members as none)."""
        refused = ['sc​alp.ply', 'full​_strands.npz', 'SM​PLX_NEUTRAL.npz', 'scalp⁠.ply',
                   '﻿scalp.ply', 'sca­lp.ply', 'scalp️.ply', 'dl‍_bob.npz', 'scalp.ply.bak',
                   'smplx_base.ply.orig', 'scalp.ply.old', 'dl_short.json.backup', 'full_strands.npz.1',
                   'scalp.ply.~2~', 'dl_bob.npz.bak', 'dl_long.npz.3', 'scalp (1).ply', 'scalp(2).ply',
                   'scalp - Copy.ply', 'scalp - Copy (2).ply', 'Copy of scalp.ply', 'Copy (2) of smplx_base.ply',
                   'scalp copy.ply', 'scalp copy 2.ply', 'scalp (copy).ply', 'scalp (another copy).ply',
                   'scalp (3rd copy).ply', 'dl_bob (1).npz', 'dl_bob - Copy.npz', 'up/dl_long (2).npz.part',
                   '.scalp.ply.Xa1b2c', 'smplx_neutral.npz.txt', 'body_data (1)/x.bin', 'mpi - Copy/a.bin',
                   'C0001_S1_BASE_10_IDX_101 (1).npz']
        passes = ['model_a.npz', 'notes (draft).txt', 'v1.2.3.json', 'copy.py', 'copy_of_things.py',
                  'Copy of notes.md', 'coil_x (1).npz', 'coil_x - Copy.npz', 'readme.txt.bak', 'scalpel.txt',
                  'smpl_notes.md', 'x.json.1', 'a (1)/b (2).bin', '.config.yaml1']
        m = [{'path': n, 'sha256': sha(n.encode('utf-8')), 'members': []} for n in refused + passes]
        v = self.lg.check_bundle(m)
        self.assertEqual(sorted(r['path'] for r in v['refused']), sorted(refused))

    def test_own_styles_code_and_the_reference_head_pass(self):
        code = {'harness/difflocks_import.py': b'# own importer', 'bench/h0_difflocks_convert.py': b'# own',
                'harness/mpi_download.py': b'# own', 'mh_hair2/styles2.json': readb(self.F.manifest),
                'notes/smplx_notes.md': b'# notes', 'mh_hair2/box/box2_clean.sh': b'#!/bin/sh'}
        tree = os.path.join(self.F.stage, 'code')
        for rel, data in code.items():
            write(os.path.join(tree, rel), data)
        v = self.check(self.own_items() + [(tree, 'code')])
        self.assertTrue(v['ok'], v['refused'])
        self.assertEqual(v['files'], len(self.own_items()) + OWN_N * len(OWN) + REF_N + len(code))

    def test_store_folder_walk_refuses_exactly_the_difflocks_files(self):
        v = self.check([(self.F.store, '/root/mhc/store')])
        refused = sorted(os.path.basename(r['path']) for r in self.top(v))
        self.assertEqual(refused, sorted(f'{k}{e}' for k in SIDS for e in ('.npz', '.json')))
        self.assertEqual(v['files'], 2 * (len(SIDS) + len(OWN)) + 2               # with ref_head and the decoy
                         + GROOM_N * len(SIDS) + OWN_N * len(OWN) + REF_N + 1)     # and their members

    def test_folder_walk_follows_links_as_scp_does(self):
        F = self.F
        elsewhere = write(os.path.join(self.tmp, 'elsewhere', 'neutral.bin'), F.bytes['dl_bob.npz'])
        d = os.path.join(F.stage, 'linked')
        os.makedirs(d)
        os.symlink(elsewhere, os.path.join(d, 'a.bin'))
        os.symlink(os.path.join(F.store, 'dl_short.npz'), os.path.join(d, 'b.bin'))
        os.symlink(os.path.join(F.store, 'coil_x.npz'), os.path.join(d, 'c.bin'))
        os.symlink(d, os.path.join(d, 'loop'))
        v = self.check([(d, 'box/linked')])
        self.assert_refused_by(v, 'linked/a.bin', name=False, by_sha=True)
        self.assert_refused_by(v, 'linked/b.bin', name=True, by_sha=True)     # the link's target name is checked too
        self.assertFalse(self.rows(v, 'linked/c.bin'), v['refused'])
        self.assertTrue(any('loop' in w for w in self.why(v, 'linked/loop')), v['refused'])


class TestManifests(GuardCase):
    def tar_of(self, name, members, mode='w:gz'):
        p = os.path.join(self.F.stage, name)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with tarfile.open(p, mode) as t:
            for n, data in members:
                ti = tarfile.TarInfo(n)
                ti.size = len(data)
                t.addfile(ti, io.BytesIO(data))
        return p

    def test_archives_are_opened_and_their_members_checked(self):
        F = self.F
        flame_npz = zip_bytes([('flame_dynamic_embedding.npy', b'x'), ('a.npy', b'y')])
        a = self.tar_of('a.tar.gz', [('payload/x.bin', F.bytes['dl_long.npz']), ('ok/coil.npz', F.bytes['coil_x.npz']),
                                     ('m/model.npz', flame_npz)])
        inner = io.BytesIO()
        with tarfile.open(fileobj=inner, mode='w') as t:
            ti = tarfile.TarInfo('deep/data.bin')
            ti.size = len(SCALP)
            t.addfile(ti, io.BytesIO(SCALP))
        b = os.path.join(F.stage, 'b.zip')
        with zipfile.ZipFile(b, 'w') as z:
            z.writestr('inner.tar', inner.getvalue())
            z.writestr('readme.txt', b'own')
        c = write(os.path.join(F.stage, 'c.npz.gz'), gzip.compress(F.bytes['dl_short.npz']))
        d = write(os.path.join(F.stage, 'd.bin.bz2'), bz2.compress(F.bytes['dl_bob.json']))
        e = write(os.path.join(F.stage, 'e.xz'), lzma.compress(SMPLX))
        f = write(os.path.join(F.stage, 'f.data'), gzip.compress(readb(a)))      # a .tar.gz.gz, no telling name
        v = self.check([a, b, c, d, e, f])
        self.assert_refused_by(v, 'a.tar.gz!a.tar!payload/x.bin', name=False, by_sha=True)
        self.assertFalse(self.rows(v, 'a.tar.gz!a.tar!ok/coil.npz'))
        self.assertTrue(any(w.startswith('array flame_dynamic_embedding.npy') for w in
                            self.why(v, 'a.tar.gz!a.tar!m/model.npz')), v['refused'])     # a nested npz (spooled)
        self.assert_refused_by(v, 'b.zip!inner.tar!deep/data.bin', name=False, by_sha=True)
        self.assert_refused_by(v, 'c.npz.gz!c.npz', by_sha=True)
        self.assert_refused_by(v, 'd.bin.bz2!d.bin', by_sha=True)
        self.assert_refused_by(v, 'e.xz!e', by_sha=True)
        self.assert_refused_by(v, 'f.data!f.data!f.data!payload/x.bin', by_sha=True)
        for top in ('a.tar.gz', 'b.zip', 'c.npz.gz', 'd.bin.bz2', 'e.xz', 'f.data'):  # the outer files pass alone
            self.assertFalse(self.row(v, top), v['refused'])

    def test_big_files_are_hashed_whole_on_every_path(self):
        """Files larger than CHUNK plus HEAD: the guard's sha256 covers every byte, as a plain file and as a gzip,
        tar, zip and nested-zip member, and the list's sha256s do too (the groom file and its big array member).
        Each copy is refused by sha."""
        F = self.F
        big = BIG_NPY
        self.assertGreater(len(big), self.lg.CHUNK + self.lg.HEAD)
        want = sha(big)
        listed = [e for e in jload(F.list)['entries'] if e['name'] == 'dl_long.npz']
        self.assertEqual([e['sha256'] for e in listed], [sha(F.bytes['dl_long.npz'])])
        self.assertIn({'name': 'main__pts.npy', 'size': len(big), 'sha256': want, 'refused': True},
                      listed[0]['members'])
        plain = self.stage('big/plain.npy', big)
        groom = self.stage('big/groom.bin', F.bytes['dl_long.npz'])
        gz = self.stage('big/one.gz', gzip.compress(big, 1))
        tar = self.tar_of('big/t.tar', [('in/big.npy', big)], mode='w')
        zp = self.stage('big/z.zip', zip_bytes([('in/big.npy', big)]))
        nested = self.stage('big/n.tar', b'')
        with tarfile.open(nested, 'w') as t:
            data = zip_bytes([('deep/big.npy', big)])
            ti = tarfile.TarInfo('inner.zip')
            ti.size = len(data)
            t.addfile(ti, io.BytesIO(data))
        tops = (plain, groom, gz, tar, zp, nested)
        entries = self.lg.manifest_from_paths([(p, 'w/' + os.path.basename(p)) for p in tops])

        def flat(es, parent=''):
            for e in es:
                path = f"{parent}!{e['path']}" if parent else e['path']
                yield path, e
                yield from flat(e.get('members') or (), path)
        got = {p: e.get('sha256') for p, e in flat(entries)}
        for p in tops:
            self.assertEqual(got['w/' + os.path.basename(p)], sha(readb(p)), p)
        inner = ('w/plain.npy', 'w/one.gz!one', 'w/t.tar!in/big.npy', 'w/z.zip!in/big.npy',
                 'w/n.tar!inner.zip!deep/big.npy', 'w/groom.bin!main__pts.npy')
        for p in inner:
            self.assertEqual(got.get(p), want, (p, sorted(got)))
        v = self.lg.check_bundle(entries)
        for p in inner + ('w/groom.bin',):
            w = self.row(v, p)
            self.assertTrue(w and all(x.startswith('sha256 ') for x in w), (p, v['refused']))

    def test_npz_files(self):
        """A .npz is a zip of .npy arrays: hashed whole, every member hashed and checked, its array names checked."""
        F = self.F
        own = write(os.path.join(F.stage, 'own_arrays.npz'), zip_bytes([('roots.npy', b'r'), ('widths.npy', b'w')]))
        flame = write(os.path.join(F.stage, 'model.npz'), zip_bytes([('flame_dynamic_embedding.npy', b'x'),
                                                                     ('a.npy', b'y')]))
        smpl = write(os.path.join(F.stage, 'shape.npz'), zip_bytes([('smplx_shapedirs.npy', b'x')]))
        hidden = write(os.path.join(F.stage, 'hidden.npz'), zip_bytes([('payload.bin', SCALP), ('a.npy', b'y')]))
        v = self.check([own, flame, smpl, hidden])
        self.assertFalse(self.rows(v, 'own_arrays.npz'), v['refused'])
        self.assertTrue(any(w.startswith('array flame_dynamic_embedding.npy') for w in self.why(v, 'model.npz')))
        self.assertTrue(any(w.startswith('array smplx_shapedirs.npy') for w in self.why(v, 'shape.npz')))
        self.assert_refused_by(v, 'hidden.npz!payload.bin', name=False, by_sha=True)
        self.assertFalse(self.rows(v, 'hidden.npz!a.npy'))
        self.assertEqual(v['files'], 4 + 7)

    def test_npz_members_are_hashed_and_checked(self):
        """R1, R5: every member of a .npz is hashed and checked against the list's member shas, however the arrays
        travel: in an own-named .npz, re-packed with savez_compressed, unzipped as a plain .npy, or a source's array
        in another .npz (refused in lane a too). The scalar and constant members DiffLocks grooms share with own
        grooms are on the list but not refused, so the own grooms pass."""
        F = self.F
        pts = dict(F.members['dl_bob'])['main__pts.npy']
        roots = dict(F.src_members['pack dl_short'])['roots.npy']
        own_pack = (self.stage('npz/own_pack.npz', npz([('roots.npy', pts), ('widths.npy', npy(rnd('own', 5000)))])),
                    'w/own_pack.npz')
        repacked = (self.stage('npz/repacked.npz', npz(F.members['dl_short'], compressed=True)), 'w/repacked.npz')
        loose = (self.stage('npz/loose.npy', pts), 'w/loose.npy')
        src = (self.stage('npz/src_member.npz', npz([('r.npy', roots)])), 'w/src_member.npz')
        own_groom = (os.path.join(F.store, 'coil_x.npz'), 'w/coil_x.npz')
        v = self.check([own_pack, repacked, loose, src, own_groom])
        self.assertEqual(sorted(r['path'] for r in v['refused']),
                         ['w/loose.npy', 'w/own_pack.npz!roots.npy', 'w/repacked.npz!main__pts.npy',
                          'w/src_member.npz!r.npy'])
        self.assertTrue(any('member main__pts.npy of difflocks_groom of style dl_bob' in w
                            for w in self.row(v, 'w/own_pack.npz!roots.npy')), v['refused'])
        for _p, box in (own_pack, repacked, loose, src):
            self.assertTrue(all(w.startswith('sha256 ') for r in self.rows(v, box) for w in r['why']), v['refused'])
        la = self.lane_list('a')
        va = self.check([own_pack, src, loose, own_groom], list_path=la, expect_sha256=pin_of(la))
        self.assertEqual([r['path'] for r in va['refused']], ['w/src_member.npz!r.npy'])

    def test_an_archive_of_own_files_passes(self):
        F = self.F
        a = self.tar_of('own.tgz', [(f'store/{k}.npz', F.bytes[f'{k}.npz']) for k in OWN])
        v = self.check([(a, '/root/mhc/upload/own.tgz.part')])
        self.assertTrue(v['ok'], v['refused'])
        self.assertEqual(v['files'], 2 + len(OWN) + OWN_N * len(OWN))   # the .tgz, its .tar layer, members, arrays

    def test_unopenable_broken_and_linked_archives_are_refused(self):
        F = self.F
        seven = b"7z\xbc\xaf'\x1c\x00\x04" + b'\x00' * 40
        whole = gzip.compress(BIG_GROOM[:20000])                     # incompressible bytes: about 20 KB of stream
        cut_gz = whole[:len(whole) // 2]
        self.assertGreater(len(whole), 10000)
        items = [write(os.path.join(F.stage, 'x.7z'), seven), write(os.path.join(F.stage, 'disguised.bin'), seven),
                 write(os.path.join(F.stage, 'y.tar.zst'), b'\x28\xb5\x2f\xfd' + b'\x00' * 20),
                 write(os.path.join(F.stage, 'scene.blend'), b'\x28\xb5\x2f\xfd' + b'\x00' * 20),
                 write(os.path.join(F.stage, 'bad.tar.gz'), gzip.compress(b'not a tar archive at all' * 30)),
                 write(os.path.join(F.stage, 'cut.gz'), cut_gz),                  # the stream stops half way
                 write(os.path.join(F.stage, 'early.gz'), cut_gz[:30])]           # stops inside the first block
        lk = os.path.join(F.stage, 'links.tar')
        with tarfile.open(lk, 'w') as t:
            ti = tarfile.TarInfo('scalp_link')
            ti.type, ti.linkname = tarfile.SYMTYPE, '/root/difflocks/body_data/scalp.ply'
            t.addfile(ti)
        zl = os.path.join(F.stage, 'links.zip')
        with zipfile.ZipFile(zl, 'w') as z:
            zi = zipfile.ZipInfo('l')
            zi.external_attr = (stat.S_IFLNK | 0o777) << 16
            z.writestr(zi, '/etc/passwd')
        v = self.check(items + [lk, zl])
        for n in ('x.7z', 'disguised.bin', 'y.tar.zst', 'scene.blend'):
            self.assertTrue(any('cannot open' in w for w in self.why(v, n)), (n, v['refused']))
        for n in ('bad.tar.gz', 'cut.gz', 'early.gz'):
            self.assertTrue(any('cannot be read' in w for w in self.why(v, n)), (n, v['refused']))
        self.assertTrue(any('link member' in w for w in self.why(v, 'links.tar!scalp_link')), v['refused'])
        self.assertTrue(any('link member' in w for w in self.why(v, 'links.zip!l')), v['refused'])
        plain = write(os.path.join(F.stage, 'plain.blend'), b'BLENDER-v300 fixture')
        self.assertTrue(self.check([plain])['ok'])

    def test_neutral_bzip2_and_xz_copies_are_refused_by_sha(self):
        """R4: a bzip2 or xz stream of a listed file under a neutral name is opened, and its content refused."""
        g = self.F.bytes['dl_bob.npz']
        b = self.stage('neutral/x.data', bz2.compress(g))
        x = self.stage('neutral/y.data', lzma.compress(g))
        v = self.check([(b, 'w/x.data'), (x, 'w/y.data')])
        self.assert_groom_found(v, 'w/x.data!x.data')
        self.assert_groom_found(v, 'w/y.data!y.data')
        self.assertFalse(self.row(v, 'w/x.data') + self.row(v, 'w/y.data'), v['refused'])

    def test_neutral_rar_and_lz4_are_refused_as_unopenable(self):
        """R4: rar and lz4 bytes under a neutral name are refused: this guard cannot open them."""
        items = {'r4.data': b'Rar!\x1a\x07\x00', 'r5.data': b'Rar!\x1a\x07\x01\x00', 'l.data': b'\x04\x22\x4d\x18',
                 'l0.data': b'\x02\x21\x4c\x18'}
        v = self.check([(self.stage(f'neutral/{n}', m + rnd(n, 300)), f'w/{n}') for n, m in items.items()])
        for n in items:
            self.assert_error(v, f'w/{n}', 'cannot open')

    def test_entries_that_cannot_be_checked_are_refused(self):
        good = sha(b'own')
        m = [{'path': 'a.bin'}, {'path': 'b.bin', 'sha256': 'abc'}, {'path': 'c.bin', 'sha256': good, 'error': 'x'},
             'not an object', {'sha256': good}, {'path': 'd.bin', 'sha256': good, 'members': 'x'},
             {'path': 'e.tgz', 'sha256': good}, {'path': 'f.bin', 'sha256': good, 'members': [{'path': 'g.bin'}]},
             {'path': 'h.npz', 'sha256': good, 'arrays': 'x'}, {'path': 'ok.bin', 'sha256': good},
             {'path': 'i.npz', 'sha256': good, 'arrays': ['a.npy']}, {'path': 'j.npz', 'sha256': good}]
        v = self.lg.check_bundle(m)
        self.assertEqual(len(v['refused']), 11, v['refused'])
        self.assertFalse(self.rows(v, 'ok.bin'))
        for p in ('e.tgz', 'i.npz', 'j.npz'):                  # a .npz's members must be listed
            self.assertTrue(any('members are not listed' in w for w in self.why(v, p)), (p, v['refused']))
        self.assertFalse(self.lg.check_bundle({'files': 'x'})['ok'])
        self.assertFalse(self.lg.check_bundle(None)['ok'])
        self.assertTrue(self.lg.check_bundle({'files': [{'path': 'ok.bin', 'sha256': good}]})['ok'])

    def test_sources_in_licensed_folders_are_refused_unread(self):
        """A bundle source inside a licensed folder is refused unread, whatever its bytes; only the staleness check
        lists the folders (metadata, F2). The new file makes the list stale, so it is rebuilt and adopted first."""
        F = self.F
        neutral = write(os.path.join(F.dl, 'misc', 'neutral.bin'), b'unlisted bytes in the DiffLocks folder')
        self.build('b', F.list, replace=True)
        self.adopt(F.list)
        via = os.path.join(F.stage, 'via_link.bin')
        os.symlink(neutral, via)
        with recording() as rec:
            v = self.check([neutral, F.mpi_file, via, (F.pack, 'box/pack')])
        opened = {p for ev, p in rec if ev == 'open'}
        self.assertFalse([p for p in opened if p.startswith((F.dl, F.mpi))], opened)
        self.assertFalse(self.walk_listings(rec), rec)
        for n in ('neutral.bin', 'subject_01.obj', 'via_link.bin', 'box/pack'):
            self.assertTrue(any('inside the licensed folder' in w for w in self.why(v, n)), (n, v['refused']))
        m = [{'path': 'w/a.bin', 'sha256': sha(b'q'), 'local': os.path.join(F.mpi, 'x.bin')}]
        self.assertTrue(any('local source inside' in w for r in self.lg.check_bundle(m)['refused'] for w in r['why']))

    def test_private_folders_are_never_read(self):
        F = self.F
        with recording() as rec:
            v1 = self.check([F.secret])
            v2 = self.check([(self.tmp, 'everything')])
        opened = {p for ev, p in rec if ev == 'open'}
        listed = self.walk_listings(rec)
        self.assertNotIn(F.secret, opened)
        self.assertFalse(listed, listed)                                  # the walk of a parent never started
        self.assertTrue(any('private folder' in w for w in self.why(v1, 'secret.txt')), v1['refused'])
        self.assertTrue(any('holds a private folder' in w for w in self.why(v2, 'everything')), v2['refused'])
        # a folder named in PRIVATE_NAMES, wherever it is: its files are not read, and a walk never lists it
        with recording() as rec:
            v3 = self.check([F.named_private])
            v4 = self.check([(F.data, 'box/data')])
        nested = os.path.dirname(F.named_private)
        self.assertFalse([p for ev, p in rec if p == nested or p.startswith(nested + os.sep)], rec)
        self.assertTrue(any('private folder named nersemble_data' in w for w in self.why(v3, 'subject.bin')),
                        v3['refused'])
        self.assertTrue(any('private folder named' in w for w in self.why(v4, 'box/data/nersemble_data')),
                        v4['refused'])
        self.assertFalse(self.rows(v4, 'box/data/ok.bin'), v4['refused'])

    def test_a_link_into_a_private_folder_is_never_opened(self):
        """R4: a symbolic link whose target lies in a private folder is refused and its target never opened."""
        F = self.F
        link = os.path.join(F.stage, 'innocent.txt')
        os.symlink(F.secret, link)
        dlink = os.path.join(F.stage, 'innocent_dir')
        os.symlink(F.private, dlink)
        with recording() as rec:
            v = self.check([(link, 'w/innocent.txt'), (dlink, 'w/innocent_dir')])
        touched = [(ev, p) for ev, p in rec if p == F.private or p.startswith(F.private + os.sep)]
        self.assertFalse(touched, touched)
        self.assert_error(v, 'w/innocent.txt', 'private folder')
        self.assertTrue(any('private folder' in w for w in self.why(v, 'w/innocent_dir')), v['refused'])

    def test_a_link_to_a_folder_holding_a_private_folder_is_never_walked(self):
        """R4: a link to a folder that holds a private folder is refused before anything is listed."""
        link = os.path.join(self.F.stage, 'tree')
        os.symlink(self.tmp, link)
        with recording() as rec:
            v = self.check([(link, 'w/tree')])
        self.assertFalse(self.walk_listings(rec), rec)
        self.assert_error(v, 'w/tree/', 'holds a private folder')

    def test_parts_tsv_upload_plans(self):
        F = self.F
        lists = os.path.join(F.stage, 'push', 'lists')
        write(os.path.join(lists, 'own.txt'), ''.join(f'{k}.npz\n' for k in OWN))
        ok = [['own', 'archive_gz', F.store, 'lib', os.path.join(lists, 'own.txt'), '1', '3'],
              ['ref_head', 'file', F.store, 'store', '-', '1', '1'],
              ['style:coil_y', 'style', F.store, 'store', '-', '1', '2']]
        p = write(os.path.join(F.stage, 'push', 'parts.tsv'), ''.join('\t'.join(r) + '\n' for r in ok))
        v = self.lg.check_bundle(self.lg.manifest_from_parts_tsv(p))
        self.assertTrue(v['ok'], v['refused'])
        self.assertEqual(v['files'], 3 + 1 + 2 + OWN_N * len(OWN) + REF_N + OWN_N)
        bad = ok + [['style:dl_bob', 'style', F.store, 'store', '-', '1', '2'],
                    ['nope', 'mystery', F.store, 'x', '-', '1', '1'],
                    ['gone', 'archive', F.store, 'x', os.path.join(lists, 'missing.txt'), '1', '1'], ['short']]
        p2 = write(os.path.join(F.stage, 'push', 'parts2.tsv'), ''.join('\t'.join(r) + '\n' for r in bad))
        v = self.lg.check_bundle(self.lg.manifest_from_parts_tsv(p2))
        self.assert_refused_by(v, 'store/dl_bob.npz', name=True, by_sha=True)
        self.assert_refused_by(v, 'store/dl_bob.json', name=True, by_sha=True)
        self.assertEqual(len(self.top(v)), 5, v['refused'])
        self.assertFalse(self.lg.check_bundle(self.lg.manifest_from_parts_tsv(p2 + '.missing'))['ok'])


class TestContainers(GuardCase):
    """R1 and R2: the bytes decide how a file is read, and nothing a standard tool would extract stays unchecked."""

    def groom(self):
        return self.F.bytes['dl_bob.npz']

    def test_containers_under_leaf_names_are_opened(self):
        """R1: a tar.gz or a zip under every LEAF_EXT name is opened; a gzip .blend opens to its raw .blend."""
        g = self.groom()
        tgz = gzip.compress(tar_bytes([('w/x.bin', g)]))
        zp = zip_bytes([('w/x.bin', g)])
        items = []
        for ext in self.lg.LEAF_EXT:
            items.append((self.stage(f'leaf/tgz/model{ext}', tgz), f'box/tgz/model{ext}'))
            items.append((self.stage(f'leaf/zip/model{ext}', zp), f'box/zip/model{ext}'))
        blend = (self.stage('leaf/scene.blend', gzip.compress(SCALP)), 'box/scene.blend')
        own_blend = (self.stage('leaf/own.blend', gzip.compress(b'BLENDER-v300 own scene')), 'box/own.blend')
        weights = (self.stage('leaf/adapter.safetensors', struct.pack('<Q', 7) + b'{"a":1}' + rnd('own weights', 400)),
                   'box/adapter.safetensors')
        v = self.check(items + [blend, own_blend, weights])
        self.assertEqual(len(self.lg.LEAF_EXT), 11)
        for ext in self.lg.LEAF_EXT:
            self.assert_groom_found(v, f'box/tgz/model{ext}!model{ext}!w/x.bin')
            self.assert_groom_found(v, f'box/zip/model{ext}!w/x.bin')
        self.assertTrue(any('raw MPI scalp.ply' in w for w in self.row(v, 'box/scene.blend!scene.blend')),
                        v['refused'])
        self.assertFalse(self.rows(v, 'box/own.blend') + self.rows(v, 'box/adapter.safetensors'), v['refused'])

    def test_data_after_the_end_of_a_tar_is_refused(self):
        """R2: a header tarfile stops at (GNU tar skips to the next one), a second tar after the first, or a second
        gzip member: anything but zero bytes after the last member refuses the tar."""
        g = self.groom()
        own = tar_bytes([('ok/a.txt', b'own')])
        items = {'junk.tar': tar_member('ok/readme.txt', b'own') + b'J' * 512 + tar_member('hidden/x.bin', g)
                 + bytes(1024),
                 'cat.tar': own + tar_bytes([('hidden/x.bin', g)]),
                 'two.tgz': gzip.compress(own) + gzip.compress(tar_bytes([('hidden/x.bin', g)])),
                 'padded.tar': own + bytes(20480),
                 'no_end.tar': tar_member('ok/a.txt', b'own')}            # no end blocks: tarfile and GNU tar read it
        v = self.check([(self.stage(f'tails/{n}', d), f'w/{n}') for n, d in items.items()])
        for p in ('w/junk.tar', 'w/cat.tar', 'w/two.tgz!two.tar'):
            self.assert_error(v, p, 'data after the end of the tar archive')
        self.assertFalse(self.rows(v, 'w/padded.tar') + self.rows(v, 'w/no_end.tar'), v['refused'])

    def test_tar_zip_polyglots_are_refused(self):
        """R2: bytes that are a tar (a valid first header) and also start like a zip or bzip2 are refused."""
        g = self.groom()
        poly = tar_bytes([('PK\x03\x04pad', b'x' * 20), ('hidden/dl_payload.bin', g)]) + zip_bytes([('r.txt', b'own')])
        bzpoly = tar_bytes([('BZh91AY&SYpad', b'x'), ('hidden/x.bin', g)])
        v = self.check([(self.stage('poly/poly.tar', poly), 'w/poly.tar'),
                        (self.stage('poly/b.tar', bzpoly), 'w/b.tar')])
        for p in ('w/poly.tar', 'w/b.tar'):
            self.assert_error(v, p, 'a polyglot')

    def test_v7_tars_are_opened(self):
        """R2: a first block with a valid tar checksum is a tar (V7, no ustar magic), whatever the name."""
        data = v7_tar([('w/x.bin', self.groom())])
        self.assertNotIn(b'ustar', data)
        v = self.check([(self.stage('v7/old.bin', data), 'w/old.bin')])
        self.assert_groom_found(v, 'w/old.bin!w/x.bin')

    def test_unopenable_magics_are_refused_under_any_name(self):
        """R2: cpio, ar, compress, lzip, lzop and the other containers this guard cannot open are refused by their
        first bytes under a neutral name; a NO_OPEN_EXT name refuses bytes no sniff knows."""
        magics = {'cpio_newc': b'070701' + b'0' * 104, 'cpio_crc': b'070702' + b'0' * 104,
                  'cpio_odc': b'070707' + b'0' * 70, 'cpio_bin_le': b'\xc7\x71', 'cpio_bin_be': b'\x71\xc7',
                  'ar': b'!<arch>\n', 'ar_thin': b'!<thin>\n', 'compress': b'\x1f\x9d\x90', 'pack': b'\x1f\x1e',
                  'lzh': b'\x1f\xa0', 'lzip': b'LZIP\x01', 'lzop': b'\x89LZO\x00\r\n\x1a\n', 'cab': b'MSCF\x00\x00',
                  'xar': b'xar!\x00\x1c', 'rpm': b'\xed\xab\xee\xdb', 'squashfs': b'hsqs', 'squashfs_be': b'sqsh',
                  'snappy': b'\xff\x06\x00\x00sNaPpY', 'zstd': b'\x28\xb5\x2f\xfd', 'zstd_skip': b'\x5a\x2a\x4d\x18',
                  'lz4': b'\x04\x22\x4d\x18', 'lz4_legacy': b'\x02\x21\x4c\x18', '7z': b"7z\xbc\xaf'\x1c",
                  'rar': b'Rar!\x1a\x07\x01\x00'}
        items = [(self.stage(f'magic/{k}.data', m + rnd(k, 600)), f'w/{k}.data') for k, m in magics.items()]
        items.append((self.stage('magic/disk.iso', b'ISO fixture ' * 60), 'w/disk.iso'))
        v = self.check(items)
        for _p, box in items:
            self.assert_error(v, box, 'cannot open')

    def test_zip_directories_at_the_end_of_other_files_are_refused(self):
        """R2: a zip appended to other bytes (a self-extracting zip) is refused; a tar whose last member is a .npz
        passes, the .npz being checked as a file of its own."""
        sfx = b'MZ fixture stub ' * 64 + zip_bytes([('hidden/x.bin', self.groom())])
        tar_npz_last = tar_bytes([('a.txt', b'own'), ('own.npz', self.F.bytes['coil_x.npz'])])
        v = self.check([(self.stage('sfx/s.bin', sfx), 'w/s.bin'), (self.stage('sfx/t.tar', tar_npz_last), 'w/t.tar')])
        self.assert_error(v, 'w/s.bin', 'a zip directory at the end')
        self.assertFalse(self.rows(v, 'w/t.tar'), v['refused'])

    def test_archives_inside_plain_files_are_refused(self):
        """A plain file holding a tar header at a 512-byte boundary (GNU tar skips to it), a 7-Zip or RAR signature
        or a cpio header is refused; text that only names them, and a tar off the 512-byte grid, pass. (The hidden
        payload is not a zip, so the zip-directory check does not refuse these first.)"""
        lead = rnd('leading bytes', 1024)
        items = {'tar_after.bin': lead + tar_bytes([('hidden/x.bin', SCALP)]),
                 'sevenzip_after.bin': lead[:1000] + b"7z\xbc\xaf'\x1c\x00\x04" + rnd('7z body', 200),
                 'rar_after.bin': lead[:777] + b'Rar!\x1a\x07\x01\x00' + rnd('rar body', 200),
                 'cpio_after.bin': lead[:333] + cpio_newc('hidden/x.bin', SCALP)}
        ok = {'text.txt': b'a note about ustar, 070701 and Rar! in plain text\n' * 40,
              'unaligned.bin': lead[:1000] + tar_bytes([('a.txt', b'own')])}
        v = self.check([(self.stage(f'inside/{n}', d), f'w/{n}') for n, d in {**items, **ok}.items()])
        for n in items:
            self.assert_error(v, f'w/{n}', 'of a plain file')
        for n in ok:
            self.assertFalse(self.rows(v, f'w/{n}'), v['refused'])

    def test_data_after_a_compressed_stream_is_refused(self):
        """bunzip2 and xz read every concatenated stream; the bz2 and lzma modules skip what follows the last one.
        Anything but zero bytes there is refused (gzip refuses it itself)."""
        z = zip_bytes([('hidden/x.bin', self.groom())])
        items = {'b.data': bz2.compress(b'own text') + z, 'x.data': lzma.compress(b'own text') + z,
                 'g.data': gzip.compress(b'own text') + z}
        ok = {'two.bz2': bz2.compress(b'own ') + bz2.compress(b'text'), 'pad.xz': lzma.compress(b'own text') + bytes(8)}
        v = self.check([(self.stage(f'streams/{n}', d), f'w/{n}') for n, d in {**items, **ok}.items()])
        self.assert_error(v, 'w/b.data', 'data after the end of the bz2 stream')
        self.assert_error(v, 'w/x.data', 'data after the end of the xz stream')
        self.assert_error(v, 'w/g.data', 'cannot be read')
        for n in ok:
            self.assertFalse(self.rows(v, f'w/{n}'), v['refused'])

    def test_zip_with_data_after_its_end_is_refused(self):
        """A zip followed by other bytes (zipfile and unzip read the zip; GNU tar finds a tar after it) is refused;
        zero padding passes."""
        z = zip_bytes([('readme.txt', b'own')])
        items = {'tail.zip': z + tar_bytes([('hidden/scalp.bin', SCALP)]), 'zeros.zip': z + bytes(4096)}
        v = self.check([(self.stage(f'ztail/{n}', d), f'w/{n}') for n, d in items.items()])
        self.assert_error(v, 'w/tail.zip', 'data after the end of the zip archive')
        self.assertFalse(self.rows(v, 'w/zeros.zip'), v['refused'])

    def test_raw_lzma_streams_are_opened(self):
        """A raw .lzma stream (no magic; xz and GNU tar read it) under a neutral name is opened."""
        data = lzma.compress(self.groom(), format=lzma.FORMAT_ALONE)
        v = self.check([(self.stage('lz/a.data', data), 'w/a.data')])
        self.assert_groom_found(v, 'w/a.data!a.data')

    # F1 (fix round 2): a zip's or gzip's own bytes are searched as a plain file's are
    OWN_ZIP = [('readme.txt', b'own text\n')]

    def assert_container_hit(self, v, box, kind):
        w = self.row(v, box)
        self.assertTrue(any(f"of the {kind} file's own bytes" in x for x in w), (box, v['refused']))

    def test_an_archive_in_a_zip_comment_is_refused(self):
        """F1: a zip whose comment holds a tar on a 512-byte boundary of the file (GNU tar skips to it), a cpio
        archive (GNU cpio skips leading junk to it), or a 7-Zip or RAR signature is refused, though its members
        pass. Text that only names them, and a tar off the 512-byte grid, pass."""
        base = zip_stored(self.OWN_ZIP)
        tar = tar_bytes([('hidden/scalp.bin', SCALP)])
        items = {'tar_comment.zip': b'C' * (-len(base) % 512) + tar,
                 'cpio_comment.zip': b'CCC' + cpio_newc('hidden/scalp.bin', SCALP) + CPIO_TRAILER,
                 'sevenzip_comment.zip': b'C' * 5 + b"7z\xbc\xaf'\x1c\x00\x04" + rnd('7z body', 200),
                 'rar_comment.zip': b'Rar!\x1a\x07\x01\x00' + rnd('rar body', 200)}
        ok = {'text_comment.zip': b'a note about ustar, 070701 and Rar! in plain text\n' * 20,
              'unaligned_comment.zip': b'C' * (-len(base) % 512 + 100) + tar}
        made = {n: zip_stored(self.OWN_ZIP, comment=c) for n, c in {**items, **ok}.items()}
        self.assertEqual(made['tar_comment.zip'].find(tar) % 512, 0)
        for d in made.values():
            with zipfile.ZipFile(io.BytesIO(d)) as z:
                self.assertEqual(z.namelist(), ['readme.txt'])
        v = self.check([(self.stage(f'comment/{n}', d), f'w/{n}') for n, d in made.items()])
        for n in items:
            self.assert_container_hit(v, f'w/{n}', 'zip')
            self.assertFalse(self.rows(v, f'w/{n}!'), v['refused'])               # the member itself passes
        for n in ok:
            self.assertFalse(self.rows(v, f'w/{n}'), v['refused'])

    def test_an_archive_in_a_gap_before_the_zip_directory_is_refused(self):
        """F1: bytes between a zip's last member and its central directory, which the directory does not name (zip
        tools skip them): a tar there on a 512-byte boundary, or a cpio archive anywhere, is refused."""
        base = zip_stored(self.OWN_ZIP)
        made = {'tar_gap.zip': zip_with_gap(base, tar_bytes([('hidden/x.bin', self.groom())])),
                'cpio_gap.zip': zip_with_gap(base, b'GGG' + cpio_newc('hidden/x.bin', self.groom()) + CPIO_TRAILER)}
        for d in made.values():
            with zipfile.ZipFile(io.BytesIO(d)) as z:
                self.assertEqual(z.namelist(), ['readme.txt'])
                self.assertEqual(z.read('readme.txt'), b'own text\n')
        v = self.check([(self.stage(f'gap/{n}', d), f'w/{n}') for n, d in made.items()])
        for n in made:
            self.assert_container_hit(v, f'w/{n}', 'zip')

    def test_a_tar_in_stored_zip_data_on_a_512_byte_boundary_is_refused(self):
        """F1: a stored member whose data holds a tar header on a 512-byte boundary of the zip file, though not of
        the member (GNU tar finds it; the member alone is a plain file with no tar on its grid), is refused. The side
        effect the coordinator accepted: an own tar stored in a zip whose data starts on that boundary is refused
        too. An own tar stored off the boundary passes, its members checked."""
        tar = tar_bytes([('hidden/scalp.bin', SCALP)])
        hidden = None
        for pad in range(1, 1024):
            data = b'J' * pad + tar
            z = zip_stored(self.OWN_ZIP + [('a.bin', data)])
            at = z.find(tar)
            if at % 512 == 0 and (at - z.find(data)) % 512:
                hidden = z
                break
        self.assertIsNotNone(hidden)
        own_tar = tar_bytes([('own/a.txt', b'own text\n')])
        placed = {}
        for pad in range(512):
            z = zip_stored([('pad.txt', b'P' * pad), ('own.tar', own_tar)])
            placed.setdefault(z.find(own_tar) % 512 == 0, z)
        made = {'hidden.zip': hidden, 'own_on_grid.zip': placed[True], 'own_off_grid.zip': placed[False]}
        entries = self.lg.manifest_from_paths([(self.stage(f'stored/{n}', d), f'w/{n}') for n, d in made.items()])
        self.assertIn('w/own_off_grid.zip!own.tar!own/a.txt', [p for p, _e in flat_entries(entries)])
        v = self.lg.check_bundle(entries)
        self.assert_container_hit(v, 'w/hidden.zip', 'zip')
        self.assertFalse(self.rows(v, 'w/hidden.zip!'), v['refused'])          # the member alone is plain
        self.assert_container_hit(v, 'w/own_on_grid.zip', 'zip')                # the accepted side effect
        self.assertFalse(self.rows(v, 'w/own_off_grid.zip'), v['refused'])

    def test_a_cpio_in_a_gzip_extra_field_is_refused(self):
        """F1: a gzip whose header's extra field holds a cpio archive (GNU cpio skips the header bytes to it), or a
        tar on a 512-byte boundary of the file, is refused; its compressed content alone is own text. A gzip of own
        text with an extra field of plain bytes passes."""
        cpio = cpio_newc('hidden/scalp.bin', SCALP) + CPIO_TRAILER
        tar = tar_bytes([('hidden/scalp.bin', SCALP)])
        made = {'cpio_extra.gz': gz_with_extra(b'EEE' + cpio), 'tar_extra.gz': gz_with_extra(b'E' * 496 + tar),
                'plain_extra.gz': gz_with_extra(rnd('plain extra bytes', 3000))}
        self.assertEqual(made['tar_extra.gz'].find(tar), 512)
        v = self.check([(self.stage(f'extra/{n}', d), f'w/{n}') for n, d in made.items()])
        for n in ('cpio_extra.gz', 'tar_extra.gz'):
            self.assert_container_hit(v, f'w/{n}', 'gz')
            self.assertFalse(self.rows(v, f'w/{n}!'), v['refused'])               # the content alone passes
        self.assertFalse(self.rows(v, 'w/plain_extra.gz'), v['refused'])

    def test_an_own_npz_sharing_a_small_member_with_a_listed_file_passes_clean(self):
        """G30W's note: an own groom whose meta.npy (129 bytes, under MEMBER_MIN_BYTES) is identical to a
        listed DiffLocks groom's, and to a member of a .npz in the licensed folders, passes CLEAN, stored or
        deflated: the member rule leaves the small member free, and the raw-byte search of a zip (F1) looks only for
        tar, cpio, 7-Zip and RAR signatures."""
        F = self.F
        self.assertLess(len(SCALAR_NPY), self.lg.MEMBER_MIN_BYTES)
        self.assertEqual(dict(F.members['dl_bob'])['meta.npy'], SCALAR_NPY)
        listed = jload(F.list)
        shared = [m for e in listed['entries'] + listed['roots']['files'] for m in e.get('members') or ()
                  if m['sha256'] == sha(SCALAR_NPY)]
        self.assertTrue(shared and not any(m['refused'] for m in shared), shared)
        members = [('main__pts.npy', npy(rnd('own coil copy', 6000))), ('main__mask.npy', ZERO_MASK),
                   ('meta.npy', SCALAR_NPY)]
        stored = self.stage('own/coil_copy.npz', npz(members))
        deflated = self.stage('own/coil_copy_c.npz', npz(members, compressed=True))
        v = self.check([(stored, 'store/coil_copy.npz'), (deflated, 'store/coil_copy_c.npz')])
        self.assertTrue(v['ok'], v['refused'])
        self.assertEqual(v['files'], 2 + 2 * len(members))
        self.assertEqual(self.main(['check', '--put', stored, '/root/mhc/in/store/coil_copy.npz']), 0)
        self.assertTrue(self.out.startswith('licence guard: CLEAN, '), self.out)


# ------------------------------------------------------------------------------------------------ acceptance 2
class TestListFromManifest(GuardCase):
    def test_entries_follow_the_manifest(self):
        F = self.F
        obj = jload(F.list)
        got = sorted((e['class'], e.get('style'), e.get('role'), e['name'], e['sha256']) for e in obj['entries'])
        want = [('raw_mpi', None, None, 'scalp.ply', sha(SCALP)), ('raw_mpi', None, None, 'smplx_base.ply', sha(SMPLX))]
        want += want                                                   # both body_data copies, each with its path
        for k in SIDS:
            want += [('difflocks_groom', k, 'store_json', k + '.json', sha(F.bytes[k + '.json'])),
                     ('difflocks_groom', k, 'store_npz', k + '.npz', sha(F.bytes[k + '.npz']))]
        for label, p in F.src.items():
            role = {'pack': 'pack', 'conv': 'converted', 'full': 'converted_full256'}[label.split()[0]]
            want.append(('difflocks_source', label.split()[1], role, os.path.basename(p), sha(readb(p))))
        self.assertEqual(got, sorted(want))
        self.assertEqual(obj['difflocks_styles'], SIDS)
        self.assertEqual(obj['absent'], F.absent)                      # R6: the optional paths the build did not find
        b = obj['built']
        self.assertEqual(b['own_styles'], sorted(OWN))
        self.assertEqual(b['manifest']['sha256'], sha(readb(F.manifest)))
        self.assertEqual((b['manifest']['styles'], b['manifest']['difflocks']), (6, 3))
        self.assertEqual(b['member_rule'], {
            'min_bytes': 4096, 'max_ratio': 64, 'zlib': zlib.ZLIB_RUNTIME_VERSION,
            'packed': 'npz: zlib level 1; zip: its stored size; tar: its size (ratio 1)',
            'every_member_refused_in': [os.path.realpath(F.mpi)],
            'every_member': 'refused whatever its size or ratio, except a 0-byte member',
            'names': 'npz: the array key; zip, tar, compressed tar: sha256 hex of the UTF-8 name'})
        self.assertTrue(any('dl_long: no pack' in n for n in b['notes']), b['notes'])
        self.assertTrue(any('dl_bob: no converted file' in n for n in b['notes']), b['notes'])
        self.assertEqual(obj['entries_sha256'], self.lg.entries_sha256(obj))
        for e in obj['entries']:                                       # each entry: the file as it was hashed
            st = os.stat(e['path'])
            self.assertEqual((e['size'], e['mtime_ns']), (st.st_size, st.st_mtime_ns), e['path'])
            self.assertEqual(e['sha256'], sha(readb(e['path'])), e['path'])
        self.assertEqual(sorted(e['path'] for e in obj['entries'] if e['class'] == 'raw_mpi'),
                         sorted(os.path.join(d, n) for d in (F.body1, F.body2)
                                for n in ('scalp.ply', 'smplx_base.ply')))
        again = self.lg.build_list('b')                                            # deterministic
        self.assertEqual((again['entries'], again['entries_sha256']), (obj['entries'], obj['entries_sha256']))

    def test_npz_entries_record_their_members(self):
        """R5: every listed .npz records each member's name, size and sha256, and whether the guard refuses it: the
        informative arrays yes, the scalar and constant members no. No other entry has members."""
        F = self.F
        by_path = {p: label for label, p in F.src.items()}

        def members(pairs):
            return sorted(({'name': n, 'size': len(d), 'sha256': sha(d), 'refused': n in INFORMATIVE}
                           for n, d in pairs), key=lambda m: (m['name'], m['sha256']))
        npzs = 0
        for e in jload(F.list)['entries']:
            if e['name'].endswith('.npz'):
                npzs += 1
                pairs = F.members[e['style']] if e['class'] == 'difflocks_groom' else F.src_members[by_path[e['path']]]
                self.assertEqual(e['members'], members(pairs), e['path'])
            else:
                self.assertNotIn('members', e)
        self.assertEqual(npzs, len(SIDS) + len(F.src))
        d = self.lg.load_list()
        self.assertEqual(d.members, len(SIDS) + len(F.src))
        self.assertNotIn(sha(SCALAR_NPY), d.sha)
        self.assertNotIn(sha(ZERO_MASK), d.sha)

    def test_the_build_reads_named_paths_and_the_licensed_folders_only(self):
        """The build opens the manifest, the store sidecars, the named grooms, sources and body_data copies, and every
        file in the licensed folders (F2), each once; it lists only the licensed folders (os.scandir), never the
        pruned nersemble_data, and it writes nothing. --plan reads the JSON files and lists the folders, hashing
        nothing."""
        F = self.F
        j = os.path.join
        files, folders = self.licensed_tree()
        with recording() as rec:
            self.lg.build_list('b')
        named = {F.manifest} | {j(F.store, f'{k}.json') for k in list(SIDS) + list(OWN)}
        named |= {j(F.store, f'{k}.npz') for k in SIDS}
        named |= set(F.src.values()) | {j(d, n) for d in (F.body1, F.body2) for n in ('scalp.ply', 'smplx_base.ply')}
        opens = [p for ev, p in rec if ev == 'open' and p != os.path.abspath(GUARD_PATH)]
        self.assertEqual(set(opens), named | files)
        there = [p for p in opens if p in files]
        self.assertEqual(len(there), len(set(there)), there)                     # a named file there: read once
        self.assertTrue(set(F.src.values()) <= files and F.unnamed_conv in files and F.mpi_file in files)
        self.assertEqual({p for ev, p in rec if ev == 'os.scandir'}, folders)
        self.assertFalse([x for x in rec if x[0] not in ('open', 'os.scandir')], rec)   # no os.listdir, glob or write
        for p in (F.decoy, F.ref_head, F.secret, F.pin, F.dl_private, F.named_private, F.data_ok):
            self.assertNotIn(p, opens)
        with recording() as rec:
            self.assertEqual(self.main(['build', '--lane', 'b', '--plan']), 0)
        self.assertEqual({p for ev, p in rec if ev != 'os.scandir'},
                         {F.manifest} | {j(F.store, f'{k}.json') for k in list(SIDS) + list(OWN)})
        self.assertEqual({p for ev, p in rec if ev == 'os.scandir'}, folders)
        plan = json.loads(self.out)
        self.assertEqual(len(plan['difflocks']), 3)
        self.assertEqual(plan['absent'], F.absent)
        self.assertEqual(plan['roots'], {'paths': [F.dl, F.mpi], 'files': len(files),
                                         'bytes': sum(os.path.getsize(p) for p in files),
                                         'pruned': [os.path.dirname(F.dl_private)], 'missing': [],
                                         'links_or_special': []})

    def test_body_copies_that_differ_are_all_listed(self):
        write(os.path.join(self.F.body2, 'scalp.ply'), SCALP + b'another copy')
        obj = self.lg.build_list('b')
        raw = sorted((e['name'], e['sha256']) for e in obj['entries'] if e['class'] == 'raw_mpi')
        self.assertEqual(raw, sorted([('scalp.ply', sha(SCALP)), ('scalp.ply', sha(SCALP + b'another copy')),
                                      ('smplx_base.ply', sha(SMPLX)), ('smplx_base.ply', sha(SMPLX))]))
        os.remove(os.path.join(self.F.body1, 'smplx_base.ply'))              # one copy of each is enough
        obj = self.lg.build_list('b')
        self.assertEqual(sum(e['name'] == 'smplx_base.ply' for e in obj['entries']), 1)
        self.assertIn(os.path.join(self.F.body1, 'smplx_base.ply'), obj['absent'])     # the missing copy

    def test_the_build_fails_closed(self):
        F = self.F
        mfst = jload(F.manifest)

        def with_manifest(edit):
            m = json.loads(json.dumps(mfst))
            edit(m)
            write(F.manifest, json.dumps(m))

        def side(k, **kw):
            d = json.loads(F.bytes[k + '.json'])
            d.update(kw)
            write(os.path.join(F.store, k + '.json'), json.dumps(d))

        absent_pack = os.path.join(F.pack, SIDS['dl_long'] + '.npz')
        cases = {
            'unknown kind': lambda: with_manifest(lambda m: m['styles']['coil_x']['params']['source'].update(
                kind='e3grow')),
            'no kind': lambda: with_manifest(lambda m: m['styles']['coil_x'].pop('params')),
            'sidecar kind': lambda: side('coil_y', kind='difflocks'),
            'sidecar style': lambda: side('dl_bob', style='dl_other'),
            'sidecar source': lambda: side('dl_bob', params={'source': {'kind': 'difflocks',
                                                                         'style': SIDS['dl_short']}}),
            'source id': lambda: with_manifest(lambda m: m['styles']['dl_bob']['params']['source'].update(
                style='bob_v2')),
            'bad key': lambda: with_manifest(lambda m: m['styles'].update({'../x': m['styles']['coil_x']})),
            'no store npz': lambda: os.remove(os.path.join(F.store, 'dl_long.npz')),
            'no sidecar': lambda: os.remove(os.path.join(F.store, 'coil_x.json')),
            'empty npz': lambda: write(os.path.join(F.store, 'dl_short.npz'), b''),
            'no scalp': lambda: [os.remove(os.path.join(d, 'scalp.ply')) for d in (F.body1, F.body2)],
            'manifest unreadable': lambda: (os.remove(F.manifest), os.makedirs(F.manifest)),
            'manifest not JSON': lambda: write(F.manifest, b'{"styles": '),
            'no styles': lambda: write(F.manifest, b'{"styles": {}}'),
            'no DiffLocks style': lambda: with_manifest(lambda m: [m['styles'].pop(k) for k in SIDS]),
            'a groom that is not a zip': lambda: write(os.path.join(F.store, 'dl_bob.npz'), b'not a zip archive'),
            'a source that is not a zip': lambda: write(F.src['pack dl_short'], b'not a zip archive'),
            'a folder at an absent path': lambda: os.makedirs(absent_pack),
        }
        lane_b_only = {'a groom that is not a zip'}               # lane a never hashes the grooms
        touched = [F.manifest] + [os.path.join(F.store, n) for n in ('coil_x.json', 'coil_y.json', 'dl_bob.json',
                                                                       'dl_bob.npz', 'dl_long.npz', 'dl_short.npz')]
        touched += [os.path.join(d, 'scalp.ply') for d in (F.body1, F.body2)] + [F.src['pack dl_short']]
        saved = {p: readb(p) for p in touched}

        def restore():                                  # every case starts from the fixture as built
            for d in (F.manifest, absent_pack):
                if os.path.isdir(d):
                    os.rmdir(d)
            for p, data in saved.items():
                write(p, data)

        out = os.path.join(self.tmp, 'out.json')
        for label, breaker in cases.items():
            with self.subTest(label):
                restore()
                breaker()
                for lane in ('b', 'a'):
                    if os.path.lexists(out):            # a failed case never spoils the next one
                        os.remove(out)
                    if lane == 'a' and label in lane_b_only:
                        self.assertEqual(self.main(['build', '--lane', 'a', '--out', out]), 0)
                        continue
                    with self.assertRaises(self.lg.BuildError):
                        self.lg.build_list(lane)
                    self.assertEqual(self.main(['build', '--lane', lane, '--out', out]), 3)
                    self.assertFalse(os.path.exists(out))
        restore()
        if os.path.lexists(out):
            os.remove(out)
        self.assertEqual(self.main(['build', '--lane', 'a', '--out', out]), 0)    # the restored tree builds

    def test_write_list_never_overwrites_and_never_writes_into_data(self):
        obj = self.lg.build_list('b')
        with self.assertRaises(self.lg.BuildError):
            self.lg.write_list(obj, self.F.list)
        self.lg.write_list(obj, self.F.list, replace=True)
        for d in (self.F.store, self.F.dl, self.F.body1):
            with self.assertRaises(self.lg.BuildError):
                self.lg.write_list(obj, os.path.join(d, 'l.json'))
        bad = dict(obj, lane='a')
        with self.assertRaises(self.lg.BuildError):
            self.lg.write_list(bad, os.path.join(self.tmp, 'bad.json'))

    def test_the_list_holds_no_home_path(self):
        """Round 3: the list is committed, so no string in it may hold a home path. With ROOT at the fixture's repo
        folder (it holds mh_hair2/styles2.json, as the repository does), the manifest is recorded relative to it,
        with its sha256, and the written file holds neither '/home/' nor ROOT. write_list refuses (BuildError,
        nothing written) a list in which any string holds '/home/' or starts with ROOT: the manifest path, a data
        path, a note, a dict key, or a path in absent (a hashed field: its entries_sha256 redone)."""
        F, lg = self.F, self.lg
        repo = os.path.join(F.tmp, 'repo')
        self.addCleanup(setattr, lg, 'ROOT', lg.ROOT)
        lg.ROOT = repo
        obj = lg.build_list('b')
        m = obj['built']['manifest']
        self.assertEqual((m['path'], m['sha256']), ('mh_hair2/styles2.json', sha(readb(F.manifest))))
        out = os.path.join(F.tmp, 'frozen', 'no_home.json')
        lg.write_list(obj, out)
        text = readb(out).decode('utf-8')
        self.assertNotIn('/home/', text)
        self.assertNotIn(repo, text)

        def rehash(o):
            o['entries_sha256'] = lg.entries_sha256(o)

        home = '/home/someone/chargen'
        cases = {
            'the manifest path, absolute inside ROOT': lambda o: o['built']['manifest'].update(path=F.manifest),
            'the manifest path in a home folder': lambda o: o['built']['manifest'].update(
                path=home + '/mh_hair2/styles2.json'),
            'a data path in a home folder': lambda o: o['built'].update(store=home + '/store'),
            'a note': lambda o: o['built']['notes'].append(f'dl_bob: no pack file at {home}/h1_pack/x.npz'),
            'a dict key': lambda o: o['built'].update({home: 1}),
            'a path in absent (hashed)': lambda o: (o['absent'].append(home + '/late.npz'), rehash(o)),
        }
        to = os.path.join(F.tmp, 'frozen', 'home.json')
        for what, edit in cases.items():
            with self.subTest(what):
                bad = json.loads(json.dumps(obj))
                edit(bad)
                lg._deny_from(bad, '<edited>', None)                 # otherwise a valid list
                with self.assertRaises(lg.BuildError) as cm:
                    lg.write_list(bad, to)
                self.assertIn('holds a home path or a path inside the repository', str(cm.exception))
                self.assertFalse(os.path.lexists(to) or os.path.lexists(to + '.tmp'))


class TestLicensedFolders(GuardCase):
    """F2 (fix round 2): the build walks LICENSED_ROOTS and hashes every file there and every .npz member; the list
    records the listing (path, size, mtime_ns). A check lists the folders again (metadata only): a new, removed or
    changed file there makes the list stale, so every bundle is refused and the rebuild command is named. A folder
    named nersemble_data is pruned by its name and never entered."""

    def test_every_file_in_the_licensed_folders_is_listed(self):
        F = self.F
        files, _folders = self.licensed_tree()
        roots = jload(F.list)['roots']
        self.assertEqual(roots['paths'], [F.dl, F.mpi])
        self.assertEqual(roots['pruned'], [os.path.dirname(F.dl_private)])
        got = {f['path']: f for f in roots['files']}
        self.assertEqual(set(got), files)
        self.assertEqual([f['path'] for f in roots['files']], sorted(got))
        for p, f in got.items():
            st = os.stat(p)
            self.assertEqual((f['size'], f['mtime_ns'], f['sha256']), (st.st_size, st.st_mtime_ns, sha(readb(p))), p)
            self.assertEqual('members' in f, p.endswith('.npz'), p)
        self.assertEqual(got[F.dump]['members'], [
            {'name': 'meta.npy', 'size': len(SCALAR_NPY), 'sha256': sha(SCALAR_NPY), 'refused': False},
            {'name': 'strands.npy', 'size': len(F.dump_strands), 'sha256': sha(F.dump_strands), 'refused': True}])
        self.assertEqual((got[F.dl_empty]['size'], got[F.dl_empty]['sha256']), (0, sha(b'')))
        d = self.lg.load_list()
        s = d.summary()
        self.assertEqual((s['licensed_folders'], s['licensed_files'], s['pruned']), ([F.dl, F.mpi], len(files), 1))
        self.assertEqual(d.root_members, sum(m['refused'] for f in got.values() for m in f.get('members') or ()))
        self.assertEqual(d.root_members, len(F.src) + 2)            # the sources, the unnamed one and the dump
        for p in files - {F.dl_empty}:
            self.assertIn(sha(readb(p)), d.sha, p)
        self.assertNotIn(sha(b''), d.sha)
        self.assertNotIn(sha(SCALAR_NPY), d.sha)
        for f in (F.dl_code, F.dump, F.mpi_file):                # their names are no rule: only their bytes are
            self.assertNotIn(os.path.basename(f), d.names)

    def test_a_copy_of_a_licensed_file_under_a_neutral_name_is_refused_by_sha(self):
        """F2: any file in the licensed folders, named by the manifest or not (code, a dump, an MPI scan, a converted
        source no style names), and any informative member of a .npz there, is refused by sha under a neutral
        name. An empty file, an own file named like one there, and a small member shared with one there pass."""
        F = self.F
        copies = {'notes.txt': readb(F.dl_code), 'scan.bin': readb(F.mpi_file), 'dump.bin': readb(F.dump),
                  'unnamed.bin': readb(F.unnamed_conv), 'loose.npy': F.dump_strands}
        items = [(self.stage(f'copies/{n}', d), f'w/{n}') for n, d in copies.items()]
        own = {'empty.txt': b'', 'train_model.py': b'# own training code\n', 'meta.npy': SCALAR_NPY,
               'own.npz': npz([('meta.npy', SCALAR_NPY), ('a.npy', npy(rnd('own arrays', 5000)))])}
        own_items = [(self.stage(f'own/{n}', d), f'w/own/{n}') for n, d in own.items()]
        v = self.check(items + own_items)
        for _p, box in items:
            w = self.row(v, box)
            self.assertTrue(w and all(x.startswith('sha256 ') and 'in a licensed folder' in x for x in w),
                            (box, v['refused']))
        self.assertTrue(self.row(v, 'w/dump.bin!strands.npy'), v['refused'])
        self.assertTrue(self.row(v, 'w/unnamed.bin!roots.npy'), v['refused'])
        self.assertFalse(self.rows(v, 'w/own/'), v['refused'])

    def test_a_new_removed_or_changed_file_makes_the_list_stale(self):
        """F2: a file added to, removed from, renamed in or changed in a licensed folder (another size or mtime, a
        touch included), or a link or FIFO put there, makes the list out of date: every bundle is refused and the
        rebuild command is named. An empty new folder, a file in the pruned nersemble_data, and a licensed folder
        that does not exist now (a box, D: not mounted) leave it current. A rebuild and its adoption make it current
        again."""
        F, j = self.F, os.path.join
        own = self.lg.manifest_from_paths(self.own_items())
        self.assertTrue(self.lg.check_bundle(own)['ok'])
        code, ns = readb(F.dl_code), os.stat(F.dl_code).st_mtime_ns
        scan_ns = os.stat(F.mpi_file).st_mtime_ns

        def put_back():
            write(F.dl_code, code)
            os.utime(F.dl_code, ns=(ns, ns))
            os.utime(F.mpi_file, ns=(scan_ns, scan_ns))

        def gone(*paths):
            def undo():
                for p in paths:
                    if os.path.isdir(p) and not os.path.islink(p):
                        shutil.rmtree(p)
                    elif os.path.lexists(p):
                        os.remove(p)
            return undo

        new = j(F.dl, 'h1_dumps', 'dump_0002.npz')
        moved = F.dump + '.moved'
        stale = {
            'a new file': (lambda: write(new, npz([('strands.npy', npy(rnd('a new dump', 5000)))])), gone(new)),
            'a new file in a new folder': (lambda: write(j(F.mpi, 'new', 'x.obj'), b'scan'), gone(j(F.mpi, 'new'))),
            'a new empty file': (lambda: write(j(F.dl, 'notes', 'new.txt'), b''), gone(j(F.dl, 'notes', 'new.txt'))),
            'a removed file': (lambda: os.remove(F.dl_code), put_back),
            'a renamed file': (lambda: os.rename(F.dump, moved), lambda: os.rename(moved, F.dump)),
            'another size': (lambda: write(F.dl_code, code + b'# more\n'), put_back),
            'the same size, another mtime': (lambda: (write(F.dl_code, code[::-1]),
                                                      os.utime(F.dl_code, ns=(ns + 10 ** 9, ns + 10 ** 9))), put_back),
            'a touch': (lambda: os.utime(F.mpi_file, ns=(1, 10 ** 18)), put_back),
            'a symbolic link': (lambda: os.symlink(F.dl_code, j(F.dl, 'link.py')), gone(j(F.dl, 'link.py'))),
            'a link to a folder': (lambda: os.symlink(F.pack, j(F.mpi, 'pack')), gone(j(F.mpi, 'pack'))),
        }
        if hasattr(os, 'mkfifo'):
            stale['a FIFO'] = (lambda: os.mkfifo(j(F.dl, 'pipe')), gone(j(F.dl, 'pipe')))
        for label, (change, undo) in stale.items():
            with self.subTest(label), no_block():
                change()
                try:
                    v = self.lg.check_bundle(own)
                    self.assert_all_refused(v, 'rebuild the list')
                    self.assertIn(self.lg.REBUILD.format(lane='b'), v['refused'][0]['why'][0])
                    self.assertEqual(self.main(['check', '--put', F.ref_head, 'store/ref_head.npz']), 4)
                    self.assertIn('the rebuild command: python3 -I -B design/primitives/serverlib/licence_guard.py '
                                  'build --lane b --out FILE --replace', self.out)
                    self.assertEqual(self.main(['show']), 4)
                finally:
                    undo()
                self.assertTrue(self.lg.check_bundle(own)['ok'])
        private = os.path.dirname(F.dl_private)
        away = F.mpi + '_away'
        current = {
            'an empty new folder': (lambda: os.makedirs(j(F.dl, 'empty_folder')), gone(j(F.dl, 'empty_folder'))),
            'a file in the pruned folder': (lambda: write(j(private, 'subject_03.bin'), b'x'),
                                            gone(j(private, 'subject_03.bin'))),
            'a licensed folder that does not exist': (lambda: os.rename(F.mpi, away), lambda: os.rename(away, F.mpi)),
        }
        for label, (change, undo) in current.items():
            with self.subTest(label):
                change()
                try:
                    self.assertTrue(self.lg.check_bundle(own)['ok'])
                    if label == 'a licensed folder that does not exist':        # its files' shas still refuse
                        self.assert_refused_by(self.check([(self.stage('scan.bin', b'fixture MPI scan'), 'w/s.bin')]),
                                               'w/s.bin', by_sha=True)
                finally:
                    undo()
        write(new, npz([('strands.npy', npy(rnd('a new dump', 5000)))]))
        self.assert_all_refused(self.lg.check_bundle(own), 'rebuild the list')
        self.build('b', F.list, replace=True)
        self.adopt(F.list)
        self.assertTrue(self.lg.check_bundle(own)['ok'])
        v = self.check([(self.stage('late/n.bin', readb(new)), 'w/n.bin')])
        self.assert_refused_by(v, 'w/n.bin', name=False, by_sha=True)

    def test_the_walk_never_enters_a_private_folder(self):
        """F2: nersemble_data inside a licensed folder is pruned by its name: the build, --plan and the staleness
        check never list it, stat it, or open anything in it; the list records its path in pruned. A licensed
        folder that is itself (in) a private folder stops the build."""
        F = self.F
        private = os.path.dirname(F.dl_private)
        stats = []
        real = {k: getattr(os, k) for k in ('stat', 'lstat')}

        def spy(k):
            def call(p, *a, **kw):
                if not isinstance(p, int):
                    stats.append((k, os.path.abspath(os.fsdecode(p))))
                return real[k](p, *a, **kw)
            return call
        try:
            os.stat, os.lstat = spy('stat'), spy('lstat')
            with recording() as rec:
                obj = self.lg.build_list('b')
                self.lg.load_list()
                self.assertEqual(self.main(['build', '--lane', 'b', '--plan']), 0)
        finally:
            os.stat, os.lstat = real['stat'], real['lstat']
        touched = [(ev, p) for ev, p in rec + stats if p == private or p.startswith(private + os.sep)]
        self.assertFalse(touched, touched)
        self.assertTrue(any(k == 'lstat' and p.startswith(F.dl + os.sep) for k, p in stats), stats[:5])
        self.assertEqual(obj['roots']['pruned'], [private])
        self.assertNotIn(F.dl_private, {f['path'] for f in obj['roots']['files']})
        for roots in ((F.dl, private), (F.dl, os.path.join(private, 'x'))):
            self.lg.LICENSED_ROOTS = roots
            try:
                with self.assertRaises(self.lg.BuildError):
                    self.lg.build_list('b')
            finally:
                self.lg.LICENSED_ROOTS = (F.dl, F.mpi)

    def test_other_licensed_folders_make_the_list_stale(self):
        """F2: a list built for other licensed folders than LICENSED_ROOTS (one more, even an empty one; one less;
        another order) is out of date before any folder is listed."""
        F = self.F
        own = self.lg.manifest_from_paths(self.own_items())
        extra = os.path.join(self.tmp, 'licensed_c')
        os.makedirs(extra)
        for label, roots in {'one more, empty': (F.dl, F.mpi, extra), 'one less': (F.dl,),
                             'another order': (F.mpi, F.dl)}.items():
            with self.subTest(label):
                self.lg.LICENSED_ROOTS = roots
                try:
                    with recording() as rec:
                        v = self.lg.check_bundle(own)
                    self.assert_all_refused(v, 'the list was built for the licensed folders')
                    self.assertFalse([p for ev, p in rec if ev == 'os.scandir'], rec)
                finally:
                    self.lg.LICENSED_ROOTS = (F.dl, F.mpi)
        self.assertTrue(self.lg.check_bundle(own)['ok'])

    def test_the_build_fails_closed_on_the_licensed_folders(self):
        """F2: the build stops (BuildError; exit 3, no file written) on a licensed folder that is missing or not a
        folder, a link, FIFO or socket in one, a .npz there that is not a readable zip, or a file that changes while
        the folders are hashed. A .npz there that is empty, or a zip with no members, is listed as it is."""
        F, j = self.F, os.path.join
        out = j(self.tmp, 'out.json')
        away = F.mpi + '_away'
        broken = j(F.dl, 'h1_dumps', 'broken.npz')

        def swap_for_file():
            os.rename(F.mpi, away)
            write(F.mpi, b'not a folder')

        def swap_back():
            os.remove(F.mpi)
            os.rename(away, F.mpi)
        cases = {
            'a missing licensed folder': (lambda: os.rename(F.mpi, away), lambda: os.rename(away, F.mpi)),
            'a licensed folder that is a file': (swap_for_file, swap_back),
            'a symbolic link': (lambda: os.symlink(F.dl_code, j(F.dl, 'link.py')),
                                lambda: os.remove(j(F.dl, 'link.py'))),
            'a link to a folder': (lambda: os.symlink(F.pack, j(F.mpi, 'pack')), lambda: os.remove(j(F.mpi, 'pack'))),
            'a .npz that is not a zip': (lambda: write(broken, b'not a zip archive'), lambda: os.remove(broken)),
        }
        if hasattr(os, 'mkfifo'):
            cases['a FIFO'] = (lambda: os.mkfifo(j(F.mpi, 'pipe')), lambda: os.remove(j(F.mpi, 'pipe')))
        for label, (make, undo) in cases.items():
            with self.subTest(label), no_block():
                make()
                try:
                    with self.assertRaises(self.lg.BuildError):
                        self.lg.build_list('b')
                    self.assertEqual(self.main(['build', '--lane', 'b', '--out', out]), 3)
                    self.assertFalse(os.path.lexists(out))
                finally:
                    undo()
        listed = self.lg._list_file

        def changing(path, empty_ok=False):              # a file in the folders is rewritten once it is hashed
            got = listed(path, empty_ok)
            if path == F.dl_code:
                write(F.dl_code, b'# rewritten while the list was built\n')
            return got
        code = readb(F.dl_code)
        self.lg._list_file = changing
        try:
            with self.assertRaises(self.lg.BuildError) as cm:
                self.lg.build_list('b')
            self.assertIn('changed while the list was built', str(cm.exception))
        finally:
            self.lg._list_file = listed
            write(F.dl_code, code)
        write(j(F.dl, 'h1_dumps', 'empty.npz'), b'')
        write(j(F.dl, 'h1_dumps', 'no_members.npz'), zip_stored([]))
        self.assertEqual(self.main(['build', '--lane', 'b', '--out', out]), 0)
        got = {f['path']: f for f in jload(out)['roots']['files']}
        self.assertNotIn('members', got[j(F.dl, 'h1_dumps', 'empty.npz')])
        self.assertEqual(got[j(F.dl, 'h1_dumps', 'no_members.npz')]['members'], [])


# ------------------------------------------------------------------------------------------------ fix rounds 4 and 5
class TestArchiveMembers(GuardCase):
    """Fix round 4: the build lists the member files of every zip, tar and compressed tar in the licensed folders,
    known by their bytes and read in place (nothing is extracted), so a member extracted anywhere and staged under a
    neutral name is refused by sha. The member rule holds: a member under MEMBER_MIN_BYTES stays free; a zip member is
    packed as the zip stores it, a tar member not at all (a ratio of 1). Folder members are skipped. A corrupt
    archive, an encrypted member, or a link, device or other special member stops the build. Fix round 5: in the
    fixture's MPI folder (F.mpi, which patch() marks 'every' in _ROOT_MEMBER_RULE, as the guard marks D:'s) every
    member with data is refused, whatever its size or ratio; a member of a zip, tar or compressed tar is recorded by
    the sha256 hex of its name (hn), and no output holds its plain name. Fix round 6: check prints no plain member
    name of a zip, tar or compressed file either (stdout, stderr, --json): a row names one by '#N:' and its name's
    hex, a reader error gives the exception type only, a name-rule reason the rule's own pattern."""

    def put(self, rel, data, top=None):
        return write(os.path.join(top or self.F.dl, rel), data)

    def rebuild(self):
        self.build('b', self.F.list, replace=True)
        self.adopt(self.F.list)
        return jload(self.F.list)

    def members(self, lst, path):
        got = [f for f in lst['roots']['files'] if f['path'] == path]
        self.assertEqual(len(got), 1, path)
        return {m['name']: m for m in got[0].get('members', ())}

    def test_archive_members_are_listed_and_refused_by_sha(self):
        """A zip member, a tar member and a member of a gzip, bzip2 or xz-compressed tar (a .tgz among them, and one
        under a neutral name: its bytes decide), each staged elsewhere under a neutral name, is refused by sha and
        named as a member of its archive, by the sha256 hex of its name (round 5). A nested archive is a member like
        any other (refused by its own sha); its own members are not listed (one level deep: a known limit). A 7z and a
        plain .gz are hashed whole (known limits): a copy of either is refused by its own sha."""
        F = self.F
        b = {k: rnd(f'round 4 {k}', 6000) for k in ('scan', 'strands', 'tgz', 'tbz', 'txz', 'blob', 'deep')}
        dump = npz([('strands.npy', npy(b['deep']))])
        z = self.put('now/data__scans.zip', zip_bytes([('scans/subject_03/scan.obj', b['scan'])]), F.mpi)
        t = self.put('h1_dumps/dumps9.tar', tar_bytes([('dumps9/strands.bin', b['strands']),
                                                       ('dumps9/dump_0009.npz', dump)]))
        tgz = self.put('h1_upload/h1_difflocks_gz.tgz', gzip.compress(tar_bytes([('h1/a.bin', b['tgz'])])))
        tbz = self.put('h1_upload/h1.tar.bz2', bz2.compress(tar_bytes([('h1/b.bin', b['tbz'])])))
        txz = self.put('h1_upload/h1.txz', lzma.compress(tar_bytes([('h1/c.bin', b['txz'])])))
        blob = self.put('h1_upload/upload.dat', gzip.compress(tar_bytes([('h1/d.bin', b['blob'])])))
        seven = self.put('downloads/data.7z', b"7z\xbc\xaf'\x1c" + rnd('a 7z file', 5000))
        plain = self.put('notes/log.gz', gzip.compress(b'a plain gzip that holds no tar\n' * 300))
        lst = self.rebuild()
        want = {z: {'scans/subject_03/scan.obj': b['scan']},
                t: {'dumps9/strands.bin': b['strands'], 'dumps9/dump_0009.npz': dump},
                tgz: {'h1/a.bin': b['tgz']}, tbz: {'h1/b.bin': b['tbz']}, txz: {'h1/c.bin': b['txz']},
                blob: {'h1/d.bin': b['blob']}}
        for path, ms in want.items():
            self.assertEqual(self.members(lst, path), {hn(n): {'name': hn(n), 'size': len(d), 'sha256': sha(d),
                                                               'refused': True} for n, d in ms.items()}, path)
        for path in (seven, plain):
            self.assertEqual(self.members(lst, path), {}, path)
        copies = [(path, n, d) for path, ms in want.items() for n, d in ms.items()]
        items = [(self.stage(f'copies/c{i}.bin', d), f'w/c{i}.bin') for i, (_p, _n, d) in enumerate(copies)]
        whole = [(self.stage('copies/w7.bin', readb(seven)), 'w/w7.bin'),
                 (self.stage('copies/wgz.bin', readb(plain)), 'w/wgz.bin')]
        v = self.check(items + whole)
        for (path, name, _d), (_s, box) in zip(copies, items):
            w = self.row(v, box)
            self.assertTrue(w and all(x.startswith('sha256 ') and 'is on the licence list' in x for x in w),
                            (box, v['refused']))
            self.assertIn(f'member {hn(name)} of file {path} in a licensed folder', w[0])
        for _s, box in whole:
            self.assert_refused_by(v, box, name=False, by_sha=True)
        nested = items[[c[1] for c in copies].index('dumps9/dump_0009.npz')][1]
        self.assertFalse(self.row(v, f'{nested}!strands.npy'), v['refused'])

    def test_a_member_under_4096_bytes_stays_free(self):
        """Outside the MPI folder (F.dl: a licensed folder without the 'every' rule) the member rule holds on archive
        members: a member under MEMBER_MIN_BYTES is recorded, not refused, so a copy of it passes; one of 4,096 bytes
        is refused. The ratio: a zip member is packed as the zip stores it (a deflated constant is free, a stored one
        is not); a tar member is stored whole in the tar, a ratio of 1."""
        d = {'small': rnd('small zip member', 4095), 'edge': rnd('edge zip member', 4096), 'zeros': bytes(70000),
             'ones': b'\x01' * 70000, 'tsmall': rnd('small tar member', 4095), 'tedge': rnd('edge tar member', 4096),
             'twos': b'\x02' * 70000, 'gsmall': rnd('small tgz member', 100)}
        z = self.put('now/sizes.zip', zip_of([('s/small.bin', d['small'], DEFLATED),
                                              ('s/edge.bin', d['edge'], DEFLATED),
                                              ('s/zeros.bin', d['zeros'], DEFLATED),
                                              ('s/ones.bin', d['ones'], STORED)]))
        t = self.put('h1_dumps/sizes.tar', tar_of([('t/small.bin', d['tsmall']), ('t/edge.bin', d['tedge']),
                                                  ('t/twos.bin', d['twos'])]))
        g = self.put('h1_dumps/sizes.tgz', gzip.compress(tar_of([('g/small.bin', d['gsmall'])])))
        lst = self.rebuild()
        got = {n: m['refused'] for p in (z, t, g) for n, m in self.members(lst, p).items()}
        self.assertEqual(got, {hn('s/small.bin'): False, hn('s/edge.bin'): True, hn('s/zeros.bin'): False,
                               hn('s/ones.bin'): True, hn('t/small.bin'): False, hn('t/edge.bin'): True,
                               hn('t/twos.bin'): True, hn('g/small.bin'): False})
        items = {k: (self.stage(f'sizes/{k}.bin', data), f'w/{k}.bin') for k, data in d.items()}
        v = self.check(list(items.values()))
        self.assertEqual(sorted(r['path'] for r in v['refused']),
                         sorted(items[k][1] for k in ('edge', 'ones', 'tedge', 'twos')))

    def test_mpi_members_are_refused_whatever_their_size(self):
        """Round 5, ruling 1: in the MPI folder every member with data of a zip, a tar, a tgz and a .npz is refused,
        whatever its size or ratio (1 byte, 100, 4,095, a deflated constant, a scalar array, a zero mask), so a copy
        under a neutral name is refused by sha; a 0-byte member is not (it carries no data; the list never refuses the
        empty sha256). The same .npz in a folder without the rule keeps the floor and the ratio. built.member_rule
        records the rule and the folder, by its canonical path."""
        F = self.F
        d = {'one': b'\x01', 'small': rnd('small MPI member', 100), 'edge': rnd('edge MPI member', 4095),
             'zeros': bytes(70000), 'tsmall': rnd('small MPI tar member', 300),
             'gsmall': rnd('small MPI tgz member', 50), 'scalar': SCALAR_NPY, 'mask': ZERO_MASK}
        z = self.put('now/tiny.zip', zip_of([('z/one.bin', d['one'], DEFLATED), ('z/small.bin', d['small'], DEFLATED),
                                            ('z/edge.bin', d['edge'], STORED), ('z/zeros.bin', d['zeros'], DEFLATED),
                                            ('z/empty.bin', b'', STORED)]), F.mpi)
        t = self.put('now/tiny.tar', tar_of([('t/small.bin', d['tsmall']), ('t/empty.bin', b'')]), F.mpi)
        g = self.put('now/tiny.tgz', gzip.compress(tar_of([('g/small.bin', d['gsmall']), ('g/empty.bin', b'')])),
                     F.mpi)
        n = self.put('flame/tiny.npz', npz([('scalar.npy', d['scalar']), ('mask.npy', d['mask']),
                                           ('empty.npy', b'')]), F.mpi)
        n_dl = self.put('h1_dumps/tiny.npz', npz([('scalar.npy', d['scalar']), ('mask.npy', d['mask'])]))
        lst = self.rebuild()
        got = {p: {k: (m['size'], m['refused']) for k, m in self.members(lst, p).items()} for p in (z, t, g, n, n_dl)}
        self.assertEqual(got, {
            z: {hn('z/one.bin'): (1, True), hn('z/small.bin'): (100, True), hn('z/edge.bin'): (4095, True),
                hn('z/zeros.bin'): (70000, True), hn('z/empty.bin'): (0, False)},
            t: {hn('t/small.bin'): (300, True), hn('t/empty.bin'): (0, False)},
            g: {hn('g/small.bin'): (50, True), hn('g/empty.bin'): (0, False)},
            n: {'scalar.npy': (len(d['scalar']), True), 'mask.npy': (len(d['mask']), True), 'empty.npy': (0, False)},
            n_dl: {'scalar.npy': (len(d['scalar']), False), 'mask.npy': (len(d['mask']), False)}})
        rule = lst['built']['member_rule']
        self.assertEqual(rule['every_member_refused_in'], [os.path.realpath(F.mpi)])
        items = {k: (self.stage(f'tiny/{k}.bin', data), f'w/{k}.bin') for k, data in d.items()}
        items['empty'] = (self.stage('tiny/empty.bin', b''), 'w/empty.bin')
        v = self.check(list(items.values()))
        self.assertEqual(sorted(r['path'] for r in v['refused']), sorted(items[k][1] for k in d))
        for k in d:
            self.assertTrue(all(x.startswith('sha256 ') for x in self.row(v, items[k][1])), (k, v['refused']))

    def test_the_every_rule_is_decided_on_the_canonical_path(self):
        """The 'every' rule follows the folder, not how _ROOT_MEMBER_RULE spells it: named through a link to the MPI
        folder, or with '..' and a trailing '/', it refuses a small member there all the same; a folder whose name
        only starts with the MPI folder's (licensed_bb) does not hold it, so the member keeps the floor."""
        F, j = self.F, os.path.join
        z = self.put('now/one.zip', zip_of([('z/a.bin', rnd('a small MPI member', 200), DEFLATED)]), F.mpi)
        alias = j(self.tmp, 'mpi_alias')
        os.symlink(F.mpi, alias)
        cases = {'a link to the folder': (alias, True),
                 "the folder with '..' and a trailing '/'": (j(F.dl, '..', os.path.basename(F.mpi)) + '/', True),
                 'a folder whose name starts with its name': (F.mpi + 'b', False)}
        for label, (key, refused) in cases.items():
            with self.subTest(label):
                self.lg._ROOT_MEMBER_RULE = {key: 'every'}
                lst = self.rebuild()
                self.assertEqual(self.members(lst, z)[hn('z/a.bin')]['refused'], refused)

    def test_archive_member_names_are_hashed_and_never_printed(self):
        """Round 5, ruling 2: a member of a zip, tar or compressed tar, a nested .npz among them, is recorded by the
        sha256 hex of its UTF-8 name (64 hex); a .npz member by its array key. No output holds a plain member name:
        build and show on the command line (stdout and stderr), a check that refuses a member's copy (it names the
        member by its hex), and the BuildError of a symbolic link, an encrypted member, a hard link and a bad CRC
        (zipfile's own message quotes the name), raised and on the command line (exit 3)."""
        F, j = self.F, os.path.join
        mark = 'SUBJECTQX'                                   # in every plain member name: never printed
        names = {'zip': f'{mark}_180424/scans/scan.obj', 'tar': f'{mark}_180425/iphone/img.jpg',
                 'tgz': f'{mark}_180426/lmks/a.pp', 'nested': f'{mark}_180427/dump_0001.npz',
                 'dl': f'{mark}_dl/x.bin'}
        data = {k: rnd(f'round 5 name {k}', 5000) for k in names}
        data['nested'] = npz([('ARRAYKEYQX.npy', npy(rnd('a nested array', 5000)))])
        z = self.put('now/names.zip', zip_bytes([(names['zip'], data['zip'])]), F.mpi)
        t = self.put('now/names.tar', tar_bytes([(names['tar'], data['tar'])]), F.mpi)
        g = self.put('now/names.tgz', gzip.compress(tar_bytes([(names['tgz'], data['tgz']),
                                                              (names['nested'], data['nested'])])), F.mpi)
        dl = self.put('h1_dumps/names.tar', tar_bytes([(names['dl'], data['dl'])]))
        k = self.put('h1_dumps/keys.npz', npz([('ARRAYKEYQX.npy', npy(rnd('a plain array key', 5000)))]))
        os.makedirs(j(self.tmp, 'cli'))
        out = j(self.tmp, 'cli', 'list.json')
        code, text = self.cli(['build', '--lane', 'b', '--out', out])
        self.assertEqual(code, 0, text)
        self.assertNotIn(mark, text)
        self.assertRegex(text, r'members \d+ \(npz \d+, archive \d+; \d+ refused by sha\)')
        self.assertNotIn(mark, readb(out).decode('utf-8'))
        lst = jload(out)
        for path, keys in {z: ['zip'], t: ['tar'], g: ['tgz', 'nested'], dl: ['dl']}.items():
            self.assertEqual(sorted(self.members(lst, path)), sorted(hn(names[x]) for x in keys), path)
        hexed = [m['name'] for f in lst['roots']['files'] if not f['path'].endswith('.npz')
                 for m in f.get('members') or ()]
        self.assertEqual(len(hexed), 5)
        self.assertTrue(all(re.fullmatch('[0-9a-f]{64}', x) for x in hexed), hexed)
        self.assertEqual(sorted(self.members(lst, k)), ['ARRAYKEYQX.npy'])        # an array key stays as it is
        pin = pin_of(out)
        code, text = self.cli(['show', '--list', out, '--list-sha256', pin])
        self.assertEqual(code, 0, text)
        self.assertNotIn(mark, text)
        copy = self.stage('cli/neutral.bin', data['zip'])
        code, text = self.cli(['check', '--list', out, '--list-sha256', pin, '--path', copy])
        self.assertEqual(code, 4, text)
        self.assertIn(hn(names['zip']), text)
        self.assertNotIn(mark, text)
        payload = rnd('a member of a broken archive', 5000)
        stored = zip_stored([(f'{mark}/crc.bin', payload)])
        at = stored.index(payload) + 10
        cases = {
            'a symbolic link in a zip': ('link.zip', zip_of([(zinfo(f'{mark}/link', stat.S_IFLNK | 0o777), b'target',
                                                              STORED)]), f'{mark}/link'),
            'an encrypted member': ('enc.zip', zip_encrypted(zip_stored([(f'{mark}/enc.bin', b'secret ' * 900)])),
                                    f'{mark}/enc.bin'),
            'a hard link in a tar': ('hard.tar', tar_of([(f'{mark}/a.bin', payload),
                                                         (tinfo(f'{mark}/hard', tarfile.LNKTYPE, f'{mark}/a.bin'),
                                                          None)]), f'{mark}/hard'),
            'a bad CRC': ('crc.zip', stored[:at] + bytes([stored[at] ^ 1]) + stored[at + 1:], None),
        }
        for label, (name, blob, member) in cases.items():
            with self.subTest(label):
                p = write(j(F.mpi, 'broken', name), blob)
                try:
                    with self.assertRaises(self.lg.BuildError) as cm:
                        self.lg.build_list('b')
                    self.assertNotIn(mark, str(cm.exception))
                    if member:
                        self.assertIn(hn(member), str(cm.exception))
                    code, text = self.cli(['build', '--lane', 'b', '--out', j(self.tmp, 'cli', 'bad.json')])
                    self.assertEqual(code, 3, text)
                    self.assertIn(p, text)
                    self.assertNotIn(mark, text)
                finally:
                    os.remove(p)

    # ---- fix round 6: what check prints
    MARK = 'SUBJECTQX'                                      # in every plain member name of the round-6 cases
    PARTS = ('base_12_idx_3', 'c0001_s1_base_1_idx_1', 'c0002_s2_base_2_idx_2', '_famos.bin', 'notes.bin', '_scalp.ply',
             'x.bin', 'y.bin')                              # parts of the 'names' case's names that hold no MARK

    def name_cases(self):
        """The bundles of the round-6 checks (and of the batch's probes); every plain member name in them holds MARK,
        and none is printed. 'copy': a staged copy of a licensed MPI zip, once as .zip and once as .npz; its first
        entry is a folder, so its files sit at #1 to #3; the second is a .npz whose array key trips a name rule (an
        array key prints), the third's name trips one; and a copy of a licensed .npz's member that is no array key
        (its label names it by hex). 'corrupt': a zip with a bad CRC, a zip whose local header names another file
        than its directory (zipfile's messages quote both names) and a truncated tgz. 'names': an own zip whose
        members trip the name rules in their file and folder names. Builds and adopts the list; returns {case:
        [staged paths]}; self.r6 keeps the licensed zip's bytes, the .npz member's name and the own zip's names."""
        F, m = self.F, self.MARK
        keyed = npz([('smpl_KEYQX.npy', npy(rnd('round 6 array', 5000)))])
        lic = zip_of([(zinfo(f'{m}_1/', stat.S_IFDIR | 0o755), b'', STORED),
                      (f'{m}_1/scan.obj', rnd('round 6 scan', 5000), DEFLATED),
                      (f'{m}_1/keys.npz', keyed, STORED),
                      (f'{m}_1/smplx_{m}.bin', rnd('round 6 smplx', 5000), DEFLATED)])
        self.put('r6/r6.zip', lic, F.mpi)
        raw = rnd('round 6 npz member', 5000)
        self.put('r6/r6.npz', npz([('keyed_ok.npy', npy(rnd('round 6 npz key', 5000))), (f'{m}_n/raw.bin', raw)]),
                 F.mpi)
        self.rebuild()
        payload = rnd('round 6 crc', 5000)
        stored = zip_stored([(f'{m}/crc.bin', payload)])
        at = stored.index(payload) + 10
        bad_crc = stored[:at] + bytes([stored[at] ^ 1]) + stored[at + 1:]
        two = zip_stored([(f'{m}/a.bin', rnd('round 6 header', 3000))])
        i = two.index(f'{m}/a.bin'.encode())                 # the local header's name comes first
        renamed = two[:i] + f'{m}/b.bin'.encode() + two[i + len(f'{m}/b.bin'):]
        tgz = gzip.compress(tar_bytes([(f'{m}/t.bin', rnd('round 6 tgz', 5000))]))
        names = [f'{m}_a/{m}_famos.bin', f'{m}_smpl/notes.bin', f'difflocks_dataset_{m}/x.bin',
                 f'{m}/base_12_idx_3/x.bin', f'{m}/c0001_s1_base_1_idx_1_{m}.bin', f'{m}/{m}_scalp.ply',
                 f'{m}/scalp.ply', f'{m}/c0002_s2_base_2_idx_2_{m}/y.bin']
        self.r6 = {'lic': lic, 'names': names, 'npz_member': f'{m}_n/raw.bin'}
        own = zip_bytes([(n, rnd(f'round 6 own {k}', 300)) for k, n in enumerate(names)])
        return {'copy': [self.stage('r6/copy.zip', lic), self.stage('r6/copy.npz', lic), self.stage('r6/raw.bin', raw)],
                'corrupt': [self.stage('r6/crc.zip', bad_crc), self.stage('r6/renamed.zip', renamed),
                            self.stage('r6/cut.tgz', tgz[:len(tgz) // 2])],
                'names': [self.stage('r6/own.zip', own)]}

    def check_cli(self, paths):
        """check --json FILE --path ... on the command line: (exit status, stdout, stderr, the --json file's text)."""
        jp = os.path.join(self.tmp, 'r6_verdict.json')
        if os.path.exists(jp):
            os.remove(jp)
        out, err = io.StringIO(), io.StringIO()
        argv = ['check', '--json', jp] + [a for p in paths for a in ('--path', p)]
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = self.lg.main(argv)
        return code, out.getvalue(), err.getvalue(), readb(jp).decode('utf-8')

    def assert_no_plain_name(self, *texts, also=()):
        """No text holds MARK, case-folded as the name rules fold names, nor any of also."""
        for t in texts:
            for x in (self.MARK,) + tuple(also):
                self.assertNotIn(x.casefold(), t.casefold())

    def test_a_staged_copy_of_a_licensed_archive_prints_no_member_name(self):
        """Round 6 (the coordinator's ruling on round 5's finding): check prints no plain zip, tar or compressed-tar
        member name, on stdout, on stderr, in --json or in a LicenceRefusal. A staged copy of a licensed MPI zip, as
        .zip and as .npz, is refused by its own sha and its members by theirs; each member shows as '#N:' and the
        sha256 hex of its name, N its place as unzip -l lists it (a folder entry first: #1 to #3), and a --json row
        carries both as 'member'. In the .npz, a name that is no array key is hidden in its 'array' reason too. A
        .npz's array key prints as it is (it trips a name rule here), and so do the top-level names."""
        cases = self.name_cases()
        code, out, err, js = self.check_cli(cases['copy'])
        self.assertEqual(code, 4, out)
        self.assertEqual(err, '')
        self.assert_no_plain_name(out, err, js)
        m = self.MARK
        with zipfile.ZipFile(io.BytesIO(self.r6['lic'])) as z:
            listing = [i.filename for i in z.infolist()]
        scan, keys, smplx = f'{m}_1/scan.obj', f'{m}_1/keys.npz', f'{m}_1/smplx_{m}.bin'
        seg = {n: f'#{listing.index(n)}:{hn(n)}' for n in (scan, keys, smplx)}
        self.assertEqual([seg[n][:3] for n in (scan, keys, smplx)], ['#1:', '#2:', '#3:'])
        rows = {r['path']: r for r in json.loads(js)['refused']}
        want = []
        for top in ('copy.zip', 'copy.npz'):
            want += [top, f'{top}!{seg[scan]}', f'{top}!{seg[keys]}', f'{top}!{seg[keys]}!smpl_KEYQX.npy',
                     f'{top}!{seg[smplx]}']
        self.assertEqual(sorted(rows), sorted(want + ['raw.bin']))
        self.assertEqual(len(rows['raw.bin']['why']), 1, rows['raw.bin'])
        self.assertIn(f"is on the licence list (member {hn(self.r6['npz_member'])} of file ", rows['raw.bin']['why'][0])
        for top in ('copy.zip', 'copy.npz'):
            for n in (scan, keys, smplx):
                p = f'{top}!{seg[n]}'
                self.assertEqual(rows[p]['member'], {'index': listing.index(n), 'name_sha256': hn(n)})
                self.assertTrue(any(w.startswith('sha256 ') and 'is on the licence list' in w
                                    for w in rows[p]['why']), rows[p])
                self.assertIn(f'  {p}: ', out)
            for p in (top, f'{top}!{seg[keys]}!smpl_KEYQX.npy'):
                self.assertNotIn('member', rows[p])
            self.assertIn(f"  {top}!{seg[keys]}!smpl_KEYQX.npy: name holds 'smpl'", out)   # an array key prints
        self.assertIn(f"array {seg[smplx]}: name holds 'smpl'", '; '.join(rows['copy.npz']['why']))
        with self.assertRaises(self.lg.LicenceRefusal) as cm:
            self.lg.require_clean(self.lg.manifest_from_paths(cases['copy']))
        self.assert_no_plain_name(str(cm.exception), json.dumps(cm.exception.verdict))

    def test_a_corrupt_copy_prints_the_reader_error_type_only(self):
        """Round 6: a zip or tar that cannot be read is reported by the exception's type only, as zipfile's messages
        quote member names (a bad CRC; a local header that names another file than the directory); a truncated tgz
        too. Nothing on stdout, on stderr or in --json holds a plain member name."""
        cases = self.name_cases()
        code, out, err, js = self.check_cli(cases['corrupt'])
        self.assertEqual(code, 4, out)
        self.assert_no_plain_name(out, err, js)
        rows = {r['path']: r['why'] for r in json.loads(js)['refused']}
        for p in ('crc.zip', 'renamed.zip'):
            self.assertEqual(rows.get(p), ['not checked: the archive cannot be read (BadZipFile) (fail closed)'], rows)
        tgz = [w for p, why in rows.items() if p.startswith('cut.tgz') for w in why]
        self.assertTrue(tgz, rows)
        for w in tgz:
            self.assertRegex(w, r'^not checked: the archive cannot be read \(\w+\) \(fail closed\)$')
        self.assertEqual(sorted({p.split('!')[0] for p in rows}), ['crc.zip', 'cut.tgz', 'renamed.zip'])

    def test_name_rule_reasons_give_the_rule_pattern_only(self):
        """Round 6: a name-rule reason gives the rule's own pattern, never the member's own name or folder parts. An
        own zip whose members trip the name rules (a word in a file name, a word and a raw prefix in a folder name,
        the raw style-folder pattern, a source id in a file and in a folder name, a .ply word, a raw name that is
        also listed) is refused member by member, by name; no row, reason or --json text holds a plain member name
        or one of its folder parts."""
        cases = self.name_cases()
        code, out, err, js = self.check_cli(cases['names'])
        self.assertEqual(code, 4, out)
        self.assert_no_plain_name(out, err, js, also=self.PARTS)
        n = self.r6['names']
        raw_dir = 'a raw DiffLocks / MPI data folder (refused in every lane)'
        data = 'DiffLocks / MPI data (refused in every lane)'
        mesh = 'name *scalp*.ply: a scalp or SMPL mesh (refused in every lane)'
        sid = r'c\d{4}_s\d+_base_\d+_idx_\d+'
        want = [[f"name holds 'famos': {data}"],
                [f"folder holds 'smpl': {data}"],
                [f'folder difflocks_dataset*: {raw_dir}', f"folder holds 'difflocks': {data}"],
                [rf'folder base_\d+_idx_\d+: {raw_dir}'],
                [f'name holds a DiffLocks source id ({sid}; refused in every lane)'],
                [mesh],
                ['name scalp.ply: a raw DiffLocks / MPI file (refused in every lane)', mesh,
                 'name scalp.ply is on the licence list (raw MPI scalp.ply)'],
                [f'folder holds a DiffLocks source id ({sid}; refused in every lane)']]
        rows = {r['path']: r for r in json.loads(js)['refused']}
        self.assertEqual(sorted(rows), sorted(f'own.zip!#{k}:{hn(x)}' for k, x in enumerate(n)))
        for k, x in enumerate(n):
            r = rows[f'own.zip!#{k}:{hn(x)}']
            self.assertEqual(r['why'], want[k], k)
            self.assertEqual(r['member'], {'index': k, 'name_sha256': hn(x)})
            self.assertIn(f'  own.zip!#{k}:{hn(x)}: {want[k][0]}', out)

    def test_the_member_index_is_its_place_in_the_archive_listing(self):
        """Round 6: N in '#N:' is a member's 0-based place in its archive as unzip -l and tar -t list it, folders and
        links counted, at every level: a zip and a tar with folders among their files, a tgz (its tar is the gzip's
        #0) and a tar inside a zip. Each file in them is a copy of a licensed file (refused by sha); the tar's link
        is refused unchecked; the own file passes."""
        blob = rnd('round 6 index blob', 6000)
        self.put('r6/blob.bin', blob)
        self.rebuild()
        folder = stat.S_IFDIR | 0o755
        zp = zip_of([(zinfo('d/', folder), b'', STORED), ('d/one.bin', blob, DEFLATED),
                     (zinfo('d/e/', folder), b'', STORED), ('d/e/two.bin', blob, DEFLATED),
                     ('own.txt', b'own', DEFLATED)])
        tr = tar_of([(tinfo('d', tarfile.DIRTYPE), None), ('d/one.bin', blob),
                     (tinfo('d/link', tarfile.SYMTYPE, 'one.bin'), None), (tinfo('d/e', tarfile.DIRTYPE), None),
                     ('d/e/two.bin', blob)])
        nested = zip_of([('own.txt', b'own', DEFLATED), ('in/inner.tar', tr, DEFLATED)])
        v = self.check([(self.stage('idx/a.zip', zp), 'w/a.zip'), (self.stage('idx/b.tar', tr), 'w/b.tar'),
                        (self.stage('idx/c.tgz', gzip.compress(tr)), 'w/c.tgz'),
                        (self.stage('idx/n.zip', nested), 'w/n.zip')])
        with zipfile.ZipFile(io.BytesIO(zp)) as z:
            zl = [i.filename for i in z.infolist()]
        with zipfile.ZipFile(io.BytesIO(nested)) as z:
            nl = [i.filename for i in z.infolist()]
        with tarfile.open(fileobj=io.BytesIO(tr)) as t:
            tl = t.getnames()

        def at(listing, name):
            return f'#{listing.index(name)}:{hn(name)}'
        in_tar = [at(tl, x) for x in ('d/one.bin', 'd/link', 'd/e/two.bin')]
        in_zip = [at(zl, x) for x in ('d/one.bin', 'd/e/two.bin')]
        inner = at(nl, 'in/inner.tar')
        self.assertEqual([x[:3] for x in in_tar + in_zip + [inner]], ['#1:', '#2:', '#4:', '#1:', '#3:', '#1:'])
        want = ([f'w/a.zip!{x}' for x in in_zip] + [f'w/b.tar!{x}' for x in in_tar]
                + [f"w/c.tgz!#0:{hn('c.tar')}!{x}" for x in in_tar] + [f'w/n.zip!{inner}!{x}' for x in in_tar])
        self.assertEqual(sorted(r['path'] for r in v['refused']), sorted(want))
        for r in v['refused']:
            self.assertEqual(r['member']['index'], int(r['path'].rsplit('!#', 1)[1].split(':')[0]), r)
        self.assertTrue(all('link member' in w for w in self.row(v, 'w/b.tar!d/link')), v['refused'])

    def test_the_build_fails_closed_on_archives(self):
        """A corrupt archive in a licensed folder (truncated, a bad CRC, data after a tar's end, a .zip that is no
        zip), an encrypted member, or a symbolic link, hard link, device or FIFO member stops the build (BuildError
        naming the file, the member by the sha256 hex of its name, and the cause; exit 3, nothing written). Without
        them it builds again."""
        F, j = self.F, os.path.join
        out = j(self.tmp, 'out.json')
        payload = rnd('a member of a broken archive', 5000)
        tar = tar_bytes([('t/a.bin', payload)])
        tgz = gzip.compress(tar)
        stored = zip_stored([('z/a.bin', payload)])
        at = stored.index(payload) + 10
        link = tar_of([(tinfo('t/link', tarfile.SYMTYPE, 'target'), None)])
        cases = {
            'a truncated zip': ('cut.zip', zip_bytes([('z/a.bin', payload)])[:-30], 'a listed zip that cannot be read'),
            'a zip member with a bad CRC': ('crc.zip', stored[:at] + bytes([stored[at] ^ 1]) + stored[at + 1:],
                                            'a listed zip that cannot be read'),
            'a .zip that is no zip': ('fake.zip', b'not a zip archive', 'a listed zip that cannot be read'),
            'a truncated tar': ('cut.tar', tar[:1500], 'a listed tar that cannot be read'),
            'data after the end of a tar': ('tail.tar', tar + tar_member('hidden.bin', payload),
                                            'data after the end of the tar archive'),
            'a truncated tgz': ('cut.tgz', tgz[:len(tgz) // 2], 'a listed gzip-compressed tar that cannot be read'),
            'a tgz with a bad CRC': ('crc.tgz', tgz[:-8] + bytes(4) + tgz[-4:],
                                     'a listed gzip-compressed tar that cannot be read'),
            'an encrypted zip member': ('enc.zip', zip_encrypted(zip_stored([('z/secret.bin', b'secret ' * 900)])),
                                        f"member {hn('z/secret.bin')!r} is encrypted"),
            'a symbolic link in a zip': ('link.zip',
                                         zip_of([(zinfo('z/link', stat.S_IFLNK | 0o777), b'target', STORED)]),
                                         f"member {hn('z/link')!r} is a symbolic link"),
            'a FIFO in a zip': ('fifo.zip', zip_of([(zinfo('z/fifo', stat.S_IFIFO | 0o644), b'', STORED)]),
                                f"member {hn('z/fifo')!r} is a special member"),
            'a symbolic link in a tar': ('link.tar', link, f"member {hn('t/link')!r} is a symbolic link"),
            'a symbolic link in a tgz': ('link.tgz', gzip.compress(link),
                                         f"member {hn('t/link')!r} is a symbolic link"),
            'a hard link in a tar': ('hard.tar',
                                     tar_of([('t/a.bin', payload), (tinfo('t/b', tarfile.LNKTYPE, 't/a.bin'), None)]),
                                     f"member {hn('t/b')!r} is a hard link"),
            'a device in a tar': ('dev.tar', tar_of([(tinfo('t/dev', tarfile.CHRTYPE), None)]),
                                  f"member {hn('t/dev')!r} is a special member"),
            'a FIFO in a tar': ('fifo.tar', tar_of([(tinfo('t/fifo', tarfile.FIFOTYPE), None)]),
                                f"member {hn('t/fifo')!r} is a special member"),
        }
        for label, (name, data, text) in cases.items():
            with self.subTest(label):
                p = write(j(F.dl, 'broken', name), data)
                try:
                    with self.assertRaises(self.lg.BuildError) as cm:
                        self.lg.build_list('b')
                    self.assertIn(f'{p}: ', str(cm.exception))
                    self.assertIn(text, str(cm.exception))
                    self.assertEqual(self.main(['build', '--lane', 'b', '--out', out]), 3)
                    self.assertFalse(os.path.lexists(out))
                finally:
                    os.remove(p)
        self.assertEqual(self.main(['build', '--lane', 'b', '--out', out]), 0)

    def test_folder_members_are_skipped(self):
        """A folder member (a zip entry whose name ends in '/', with a folder mode or not; a tar folder, compressed
        or not) is skipped: the list holds the regular files only, and the build goes on."""
        F = self.F
        data = rnd('a member beside folders', 5000)
        z = self.put('now/folders.zip', zip_of([('scans/', b'', STORED),
                                                (zinfo('scans/s1/', stat.S_IFDIR | 0o755), b'', STORED),
                                                ('scans/s1/a.bin', data, DEFLATED)]), F.mpi)
        t = self.put('h1_dumps/folders.tar', tar_of([(tinfo('d', tarfile.DIRTYPE), None),
                                                    (tinfo('d/e', tarfile.DIRTYPE), None), ('d/e/a.bin', data)]))
        g = self.put('h1_dumps/folders.tgz', gzip.compress(tar_of([(tinfo('g', tarfile.DIRTYPE), None),
                                                                  ('g/a.bin', data)])))
        lst = self.rebuild()
        self.assertEqual(sorted(self.members(lst, z)), [hn('scans/s1/a.bin')])
        self.assertEqual(sorted(self.members(lst, t)), [hn('d/e/a.bin')])
        self.assertEqual(sorted(self.members(lst, g)), [hn('g/a.bin')])

# ------------------------------------------------------------------------------------------------ acceptance 4
class TestFailClosed(GuardCase):
    def bad_lists(self):
        F, j = self.F, os.path.join
        d = j(self.tmp, 'bad')
        os.makedirs(d)
        text = readb(F.list)
        out = {'missing': j(d, 'missing.json'), 'a folder': j(d, 'folder')}
        os.makedirs(out['a folder'])
        out['a dangling link'] = j(d, 'dangling.json')
        os.symlink(j(d, 'nowhere.json'), out['a dangling link'])
        try:                                                    # a FIFO must never block the guard
            os.mkfifo(j(d, 'fifo.json'))
            out['a FIFO'] = j(d, 'fifo.json')
        except (AttributeError, OSError):                       # no FIFOs on this file system
            pass
        for label, data in {'not UTF-8': b'\xff\xfe\x00{', 'not JSON': b'licence list',
                            'truncated': text[:len(text) // 2], 'a JSON array': b'[]', 'empty': b''}.items():
            out[label] = write(j(d, label.replace(' ', '_') + '.json'), data)

        def edited(label, edit, rehash=True):
            p = write(j(d, label.replace(' ', '_').replace(',', '').replace('.', '') + '.json'), text)
            rewrite_list(p, edit, rehash, self.lg)
            out[label] = p

        def drop(pred):
            return lambda o: o.update(entries=[e for e in o['entries'] if not pred(e)])

        def first(o, cls, ext):
            return next(e for e in o['entries'] if e['class'] == cls and e['name'].endswith(ext))

        edited('edited, hash not redone', drop(lambda e: e.get('role') == 'pack' and e.get('style') == 'dl_bob'),
               rehash=False)                                               # valid but for the hash
        edited('another format', lambda o: o.update(format='chargen_licence_list_v0'))
        edited('the v1 format', lambda o: o.update(format='chargen_licence_list_v1'))      # R5: v1 is refused
        edited('lane c', lambda o: o.update(lane='c'))
        edited('no raw_mpi', drop(lambda e: e['class'] == 'raw_mpi'))
        edited('no smplx_base', drop(lambda e: e['name'] == 'smplx_base.ply'))
        edited('lane b without grooms', drop(lambda e: e['class'] == 'difflocks_groom'))
        edited('lane b, a groom half missing', drop(lambda e: e['name'] == 'dl_bob.json'))
        edited('lane b, a style without grooms', drop(lambda e: e.get('style') == 'dl_long'))
        edited('a groom in lane a', lambda o: o.update(lane='a'))
        edited('an empty-file sha', lambda o: o['entries'][0].update(sha256=hashlib.sha256(b'').hexdigest()))
        edited('a short sha', lambda o: o['entries'][0].update(sha256='ab' * 8))
        edited('a path as name', lambda o: o['entries'][0].update(name='a/scalp.ply'))
        edited('an unknown key', lambda o: o.update(extra=1))
        edited('an unknown entry key', lambda o: o['entries'][0].update(allow=True))
        edited('no entries', lambda o: o.update(entries=[]))
        edited('a bad style', lambda o: [e.update(style='Bad Style') for e in o['entries'] if e.get('style')])
        edited('no difflocks_styles', lambda o: o.pop('difflocks_styles'))
        edited('a style dropped from difflocks_styles', lambda o: o['difflocks_styles'].pop('dl_bob'))
        edited('a bad source id', lambda o: o['difflocks_styles'].update(dl_bob='bob'))
        edited('a groom without its path', lambda o: first(o, 'difflocks_groom', '').pop('path'))
        edited('a groom with a relative path', lambda o: first(o, 'difflocks_groom', '').update(path='store/x.npz'))
        edited('a raw entry without its path', lambda o: first(o, 'raw_mpi', '').pop('path'))
        edited('an entry without mtime_ns', lambda o: o['entries'][0].pop('mtime_ns'))
        edited('an entry of size 0', lambda o: o['entries'][0].update(size=0))
        edited('a .npz entry without members', lambda o: first(o, 'difflocks_source', '.npz').pop('members'))
        edited('a .npz entry with no members', lambda o: first(o, 'difflocks_groom', '.npz').update(members=[]))
        edited('members on a .json entry', lambda o: first(o, 'difflocks_groom', '.json').update(
            members=first(o, 'difflocks_groom', '.npz')['members']))
        edited('a member without its sha', lambda o: first(o, 'difflocks_groom', '.npz')['members'][0].pop('sha256'))
        edited('a refused empty member', lambda o: first(o, 'difflocks_groom', '.npz')['members'][0].update(
            sha256=hashlib.sha256(b'').hexdigest(), refused=True))
        edited('no absent', lambda o: o.pop('absent'))
        edited('a relative absent path', lambda o: o['absent'].append('rel/x.npz'))
        edited('absent emptied, hash not redone', lambda o: o.update(absent=[]), rehash=False)
        # F2: the listing of the licensed folders (roots)

        def root_file(o, ext):
            return next(f for f in o['roots']['files'] if f['path'].endswith(ext))
        edited('the v2 format', lambda o: o.update(format='chargen_licence_list_v2'))       # v2 has no listing
        edited('no roots', lambda o: o.pop('roots'))
        edited('roots not an object', lambda o: o.update(roots=[]))
        edited('roots with an unknown key', lambda o: o['roots'].update(extra=[]))
        edited('roots without paths', lambda o: o['roots'].update(paths=[]))
        edited('a relative root path', lambda o: o['roots']['paths'].__setitem__(0, 'licensed_a'))
        edited('a pruned path outside the roots', lambda o: o['roots']['pruned'].append('/elsewhere/nersemble_data'))
        edited('a roots file outside the roots', lambda o: root_file(o, '.ply').update(path='/elsewhere/scalp.ply'))
        edited('a roots file listed twice', lambda o: o['roots']['files'].append(dict(root_file(o, '.ply'))))
        edited('a roots file without mtime_ns', lambda o: root_file(o, '.ply').pop('mtime_ns'))
        edited('a roots .npz without members', lambda o: root_file(o, '.npz').pop('members'))
        edited('roots members that are not a list', lambda o: root_file(o, '.ply').update(members={}))   # round 4
        edited('an archive member named in plain', lambda o: root_file(o, '.obj').update(members=[        # round 5
            {'name': 'scans/subject_01.obj', 'size': 5000, 'sha256': 'ab' * 32, 'refused': True}]))
        edited('the empty sha on a non-empty roots file', lambda o: root_file(o, '.ply').update(
            sha256=hashlib.sha256(b'').hexdigest()))
        edited('a roots sha edited, hash not redone', lambda o: root_file(o, '.ply').update(sha256='ab' * 32),
               rehash=False)
        edited('a roots file dropped', lambda o: o['roots']['files'].remove(root_file(o, '.obj')))   # valid, stale
        edited('roots of other folders', lambda o: o['roots']['paths'].append(j(self.tmp, 'licensed_c')))
        return out

    def test_an_unusable_list_refuses_every_bundle(self):
        """Each bad list is pinned as itself, so what refuses it is what it holds, never the pin."""
        F = self.F
        own = self.lg.manifest_from_paths(self.own_items())
        self.assertTrue(self.lg.check_bundle(own)['ok'])                   # the same bundle passes a good list
        bad = self.bad_lists()
        self.assertEqual(len(bad), 58 + ('a FIFO' in bad))
        for label, p in bad.items():
            with self.subTest(label), no_block():
                pin = pin_of(p)
                with self.assertRaises(self.lg.LicenceListError) as cm:
                    self.lg.load_list(p, expect_sha256=pin)
                self.assertNotIn('is not the pinned', str(cm.exception))
                for bundle in (own, []):
                    self.assert_all_refused(self.lg.check_bundle(bundle, list_path=p, expect_sha256=pin),
                                            'licence list')
                with self.assertRaises(self.lg.LicenceRefusal):
                    self.lg.require_clean(own, list_path=p, expect_sha256=pin)
                self.assertEqual(self.main(['check', '--list', p, '--list-sha256', pin, '--path', F.ref_head]), 4)
                self.assertEqual(self.main(['show', '--list', p, '--list-sha256', pin]), 4)
                try:                                                      # adopted: the default path and pin too
                    self.lg.LIST_PATH = p
                    self.adopt(p)
                    self.assert_all_refused(self.lg.check_bundle(own), 'licence list')
                    self.assertEqual(self.main(['check', '--put', F.ref_head, 'store/ref_head.npz']), 4)   # TS08
                finally:
                    self.lg.LIST_PATH = F.list
                    self.adopt(F.list)

    def test_the_pin_is_the_default(self):
        """R3: with no pin from the caller, the list file must be the one whose sha256 PIN_PATH holds. An edited
        list with its hash redone, a lane-a list in place of the adopted lane-b one, or a missing or malformed pin
        refuse every bundle, under TS08's `check --put LOCAL BOX_PATH` too. build never writes the pin."""
        F = self.F
        own = self.lg.manifest_from_paths(self.own_items())
        good = sha(readb(F.list))
        self.assertEqual(readb(F.pin).decode(), f'{good}  licence_list.json\n')
        self.assertTrue(self.lg.check_bundle(own)['ok'])
        self.assertEqual(self.lg.load_list().pinned_by, F.pin)
        self.assertEqual(self.main(['check', '--put', F.ref_head, '/root/mhc/in/ref_head.npz']), 0)    # TS08's form
        self.assertTrue(self.lg.check_bundle(own, expect_sha256=good)['ok'])          # the caller's pin instead
        self.assertTrue(self.lg.check_bundle(own, expect_sha256=good.upper())['ok'])
        for wrong in ('0' * 64, good[:-1] + ('0' if good[-1] != '0' else '1'), '', 'x'):
            self.assert_all_refused(self.lg.check_bundle(own, expect_sha256=wrong), 'is not the pinned')
        self.assertEqual(self.main(['check', '--list-sha256', '0' * 64, '--path', F.ref_head]), 4)
        self.assertEqual(self.main(['check', '--list-sha256', good, '--path', F.ref_head]), 0)
        original = readb(F.list)

        def put_back():
            write(F.list, original)
            self.adopt(F.list)
        # an edited list with its entries_sha256 redone: a valid list, but not the adopted file
        rewrite_list(F.list, lambda o: o.update(entries=[e for e in o['entries'] if e.get('role') != 'pack']),
                     True, self.lg)
        self.lg.load_list(F.list, expect_sha256=pin_of(F.list))
        self.assert_all_refused(self.lg.check_bundle(own), 'is not the pinned')
        self.assertEqual(self.main(['check', '--put', F.ref_head, 'store/ref_head.npz']), 4)
        put_back()
        # a lane-a list in place of the adopted lane-b one
        shutil.copyfile(self.lane_list('a'), F.list)
        self.assert_all_refused(self.lg.check_bundle(own), 'is not the pinned')
        grooms = [(os.path.join(F.store, 'dl_bob.npz'), 'store/dl_bob.npz')]
        self.assertEqual(self.main(['check', '--put', grooms[0][0], grooms[0][1]]), 4)
        put_back()
        # no pin, or one that is not a sha256sum line
        bad_pins = {'missing': None, 'empty': b'', 'not hex': b'z' * 64 + b'  licence_list.json\n',
                    'upper case': good.upper().encode() + b'  licence_list.json\n', 'short': good[:63].encode() + b'\n',
                    'two lines': (good + '  a\n' + good + '  b\n').encode(), 'a folder': 'dir', 'a FIFO': 'fifo'}
        for label, data in bad_pins.items():
            with self.subTest(label), no_block():
                if os.path.isdir(F.pin):
                    os.rmdir(F.pin)
                elif os.path.lexists(F.pin):
                    os.remove(F.pin)
                if data == 'dir':
                    os.makedirs(F.pin)
                elif data == 'fifo':
                    try:
                        os.mkfifo(F.pin)
                    except (AttributeError, OSError):
                        continue
                elif data is not None:
                    write(F.pin, data)
                with self.assertRaises(self.lg.LicenceListError):
                    self.lg.load_list()
                self.assert_all_refused(self.lg.check_bundle(own), 'pin')
                with self.assertRaises(self.lg.LicenceRefusal):
                    self.lg.require_clean(own)
                self.assertEqual(self.main(['check', '--put', F.ref_head, 'store/ref_head.npz']), 4)
                self.assertEqual(self.main(['show']), 4)
                self.assertTrue(self.lg.check_bundle(own, expect_sha256=good)['ok'])     # an explicit pin still works
        if os.path.isdir(F.pin):
            os.rmdir(F.pin)
        elif os.path.lexists(F.pin):
            os.remove(F.pin)
        for form in (f'{good}\n', f'{good}', f'{good} *licence_list.json\r\n', f'{good}  licence_list.json\n'):
            write(F.pin, form)
            self.assertTrue(self.lg.check_bundle(own)['ok'], form)
        out = os.path.join(self.tmp, 'rebuilt.json')
        before = readb(F.pin)
        with recording() as rec:
            self.assertEqual(self.main(['build', '--lane', 'b', '--out', out]), 0)
        self.assertEqual(readb(F.pin), before)
        self.assertFalse([p for ev, p in rec if p == F.pin or p.endswith('.sha256')], rec)

    def test_a_refused_list_is_reported_as_one(self):
        """R7: a refused list prints why and that nothing was checked, not '1 refused of 0 files'."""
        F = self.F
        gone = os.path.join(self.tmp, 'gone.json')
        self.assertEqual(self.main(['check', '--list', gone, '--path', F.ref_head]), 4)
        self.assertTrue(self.out.startswith('licence guard: REFUSED, list refused: '), self.out)
        self.assertIn('nothing was checked', self.out)
        self.assertNotIn('of 0 files', self.out)
        os.remove(F.pin)
        self.assertEqual(self.main(['check', '--put', F.ref_head, 'store/ref_head.npz']), 4)
        self.assertIn('list refused: no pin at', self.out)

    def test_special_and_oversized_inputs_never_block_or_pass(self):
        """The list, the hair manifest, a JSON manifest, an upload plan and its file lists are read only as regular
        files of at most MAX_TEXT bytes: a FIFO is refused at once (it never blocks) and so is a file over the cap.
        A FIFO inside a walked folder is refused and never opened."""
        F, j = self.F, os.path.join
        own = self.lg.manifest_from_paths(self.own_items())
        self.assertTrue(self.lg.check_bundle(own)['ok'])
        good = write(j(self.tmp, 'm.json'), json.dumps([{'path': 'a.bin', 'sha256': sha(b'a')}]))
        self.assertTrue(self.lg.check_bundle(self.lg.manifest_from_json(good))['ok'])

        def errors(entries):
            return [e.get('error') or '' for e in entries]

        self.addCleanup(setattr, self.lg, 'MAX_TEXT', self.lg.MAX_TEXT)
        size = len(readb(F.list))
        original = readb(F.manifest)
        write(F.manifest, original + b' ' * (size + 4096 - len(original)))       # still valid JSON, now larger
        self.lg.MAX_TEXT = size + 1024                                          # the list fits, the manifest not
        self.assert_all_refused(self.lg.check_bundle(own), 'FileTooLarge')
        self.lg.MAX_TEXT = 16
        self.assert_all_refused(self.lg.check_bundle(own), 'FileTooLarge')     # the list itself
        self.assertTrue(any('FileTooLarge' in x for x in errors(self.lg.manifest_from_json(good))))
        self.lg.MAX_TEXT = 64 << 20
        write(F.manifest, original)
        self.assertTrue(self.lg.check_bundle(own)['ok'])
        fifos = {}
        for label in ('manifest', 'tsv', 'list_txt', 'walked'):
            p = j(self.tmp, 'fifo', label, 'walked.fifo' if label == 'walked' else 'x.fifo')
            os.makedirs(os.path.dirname(p))
            try:
                os.mkfifo(p)
            except (AttributeError, OSError):
                self.skipTest('this file system has no FIFOs')
            fifos[label] = p
        with no_block():
            self.assertTrue(any('NotRegularFile' in x for x in errors(self.lg.manifest_from_json(fifos['manifest']))))
            self.assertTrue(any('NotRegularFile' in x
                                for x in errors(self.lg.manifest_from_parts_tsv(fifos['tsv']))))
            tsv = write(j(self.tmp, 'fifo', 'parts.tsv'),
                        '\t'.join(['p', 'archive', F.store, 'x', fifos['list_txt'], '1', '1']) + '\n')
            self.assertTrue(any('NotRegularFile' in x for x in errors(self.lg.manifest_from_parts_tsv(tsv))))
            with recording() as rec:
                v = self.check([(os.path.dirname(fifos['walked']), 'box/fifo')])
            self.assertTrue(any('not a regular file' in w for w in self.why(v, 'walked.fifo')), v['refused'])
            self.assertFalse([p for ev, p in rec if ev == 'open' and p == fifos['walked']], rec)
            os.remove(F.manifest)
            os.mkfifo(F.manifest)
            self.assert_all_refused(self.lg.check_bundle(own), 'out of date')
            self.assertEqual(self.main(['check', '--path', F.ref_head]), 4)
        os.remove(F.manifest)
        write(F.manifest, original)

    def test_require_clean(self):
        with self.assertRaises(self.lg.LicenceRefusal) as cm:
            self.lg.require_clean(self.lg.manifest_from_paths([os.path.join(self.F.store, 'dl_bob.npz')]))
        self.assertIn('dl_bob.npz', str(cm.exception))
        self.assertTrue(self.lg.require_clean(self.lg.manifest_from_paths(self.own_items()))['ok'])


class TestOutOfDate(GuardCase):
    def set_manifest(self, original, edit):
        m = json.loads(original)
        edit(m)
        write(self.F.manifest, json.dumps(m))

    def test_a_list_older_than_the_hair_library_refuses_every_bundle(self):
        F = self.F
        own = self.lg.manifest_from_paths(self.own_items())
        original = readb(F.manifest)
        src = lambda m, k: m['styles'][k]['params']['source']        # noqa: E731
        stale = {
            'a new DiffLocks style': lambda m: m['styles'].update(dl_new={'params': {'source': {
                'kind': 'difflocks', 'style': 'c0003_s1_base_1_idx_1'}}}),
            'a changed source id': lambda m: src(m, 'dl_bob').update(style='c0009_s9_base_9_idx_9'),
            'an own style turned DiffLocks': lambda m: src(m, 'coil_x').update(kind='difflocks',
                                                                               style='c0004_s1_base_1_idx_1'),
            'an unknown kind': lambda m: src(m, 'coil_y').update(kind='e3grow'),
            'no styles': lambda m: m.update(styles={}),
        }
        for label, edit in stale.items():
            with self.subTest(label):
                self.set_manifest(original, edit)
                for bundle in (own, []):
                    self.assert_all_refused(self.lg.check_bundle(bundle), 'out of date')
                self.assertEqual(self.main(['check', '--path', F.ref_head]), 4)
                self.assertEqual(self.main(['show']), 4)
        for label in ('missing', 'a folder', 'not JSON'):
            with self.subTest(label):
                os.remove(F.manifest)
                if label == 'a folder':
                    os.makedirs(F.manifest)
                elif label == 'not JSON':
                    write(F.manifest, b'{"styles": [')
                self.assert_all_refused(self.lg.check_bundle(own), 'out of date')
                if label == 'a folder':
                    os.rmdir(F.manifest)
                write(F.manifest, original)
        current = {
            'an own style added': lambda m: m['styles'].update(coil_z={'params': {'source': {'kind': 'coil'}}}),
            'a DiffLocks style dropped': lambda m: m['styles'].pop('dl_long'),
            'a label changed': lambda m: m['styles']['dl_bob'].update(label='renamed'),
        }
        for label, edit in current.items():
            with self.subTest(label):
                self.set_manifest(original, edit)
                self.assertTrue(self.lg.check_bundle(own)['ok'])
        write(F.manifest, original)
        newer = write(os.path.join(self.tmp, 'other', 'styles2.json'), original)
        self.set_manifest(original, stale['a new DiffLocks style'])
        os.replace(F.manifest, newer)
        write(F.manifest, original)
        self.assertTrue(self.lg.check_bundle(own)['ok'])
        self.assert_all_refused(self.lg.check_bundle(own, hair_manifest=newer), 'out of date')
        self.assertEqual(self.main(['check', '--hair-manifest', newer, '--path', F.ref_head]), 4)
        self.assertEqual(self.main(['show', '--hair-manifest', newer]), 4)

    def test_a_changed_listed_file_refuses_every_bundle(self):
        """A listed file that exists and has new bytes, of the same size or not, makes the list out of date: a
        re-baked groom, a re-packed source, a changed body_data copy. Outside the licensed folders (the store) a
        touch, a copy back of the same bytes and a missing file do not; inside them (F2) a touch and a missing file
        do, as the listing of the folders no longer matches. After a rebuild (and its adoption) the new bytes are
        refused by sha."""
        F = self.F
        own = self.lg.manifest_from_paths(self.own_items())
        listed = sorted({e['path'] for e in jload(F.list)['entries']})
        saved = {p: (readb(p), os.stat(p).st_mtime_ns) for p in listed}

        def restore():                                   # bytes and mtime as listed
            for p, (data, ns) in saved.items():
                if os.path.isdir(p):
                    os.rmdir(p)
                write(p, data)
                os.utime(p, ns=(ns, ns))

        def rewrite(p, data):                            # new bytes and an mtime that surely differs from the list's
            write(p, data)
            ns = saved[p][1] + 10 ** 9
            os.utime(p, ns=(ns, ns))

        def flipped(data):                               # the same size, one byte changed
            b = bytearray(data)
            b[len(b) // 2] ^= 1
            return bytes(b)

        bob = os.path.join(F.store, 'dl_bob.npz')
        long_npz = os.path.join(F.store, 'dl_long.npz')
        rebaked = npz(F.members['dl_bob'] + [('extra.npy', npy(rnd('re-baked dl_bob', 5000)))])
        stale = {
            'a re-baked groom of the same size': lambda: rewrite(bob, flipped(F.bytes['dl_bob.npz'])),
            'a re-baked big groom, one byte changed': lambda: rewrite(long_npz, flipped(F.bytes['dl_long.npz'])),
            'a re-baked groom of another size': lambda: rewrite(bob, rebaked),
            'a re-packed source': lambda: rewrite(F.src['pack dl_short'], npz(source_members('re-packed'))),
            'a changed second scalp copy': lambda: rewrite(os.path.join(F.body2, 'scalp.ply'), SCALP + b'x'),
            'a folder in place of a source': lambda: (os.remove(F.src['conv dl_long']),
                                                      os.makedirs(F.src['conv dl_long'])),
            'a touch of a source in a licensed folder': lambda: os.utime(F.src['full dl_short'], ns=(1, 10 ** 18)),
            'a body_data copy missing': lambda: os.remove(os.path.join(F.body1, 'smplx_base.ply')),
        }
        for label, change in stale.items():
            with self.subTest(label):
                restore()
                self.assertTrue(self.lg.check_bundle(own)['ok'])
                change()
                self.assert_all_refused(self.lg.check_bundle(own), 'rebuild the list')
                self.assertEqual(self.main(['check', '--path', F.ref_head]), 4)
        current = {
            'the same bytes written again': lambda: write(bob, F.bytes['dl_bob.npz']),
            'a touch of a groom in the store': lambda: os.utime(bob, ns=(1, 10 ** 18)),
            'a listed groom missing': lambda: os.remove(bob),
        }
        for label, change in current.items():
            with self.subTest(label):
                restore()
                change()
                self.assertTrue(self.lg.check_bundle(own)['ok'])
        restore()
        rewrite(bob, rebaked)
        self.assert_all_refused(self.lg.check_bundle(own), 'rebuild the list')
        self.build('b', F.list, replace=True)                              # rebuilt and adopted: current again
        self.assert_all_refused(self.lg.check_bundle(own), 'is not the pinned')
        self.adopt(F.list)
        self.assertTrue(self.lg.check_bundle(own)['ok'])
        v = self.check([(bob, 'store/x.bin')])
        self.assert_refused_by(v, 'store/x.bin', by_sha=True)
        self.assertTrue(self.row(v, 'store/x.bin!extra.npy'), v['refused'])          # its new array is listed now

    def test_an_optional_file_that_appears_refuses_every_bundle(self):
        """R6: the optional paths the build did not find (a source, a body_data copy) are in the hashed field
        absent; one that exists now, even as a dangling link, makes the list out of date. After a rebuild its bytes
        are listed and refused by sha."""
        F = self.F
        own = self.lg.manifest_from_paths(self.own_items())
        late = os.path.join(F.pack, SIDS['dl_long'] + '.npz')
        self.assertIn(late, jload(F.list)['absent'])
        self.assertTrue(self.lg.check_bundle(own)['ok'])
        late_bytes = npz(source_members('a late pack'))
        for label, make in {'a file': lambda: write(late, late_bytes),
                            'a dangling link': lambda: os.symlink(os.path.join(self.tmp, 'nowhere'), late)}.items():
            with self.subTest(label):
                make()
                self.assert_all_refused(self.lg.check_bundle(own), 'was absent when the list was built')
                self.assertEqual(self.main(['check', '--put', F.ref_head, 'store/ref_head.npz']), 4)
                os.remove(late)
                self.assertTrue(self.lg.check_bundle(own)['ok'])
        os.remove(os.path.join(F.body2, 'scalp.ply'))                       # a body_data copy the build did not find
        self.build('b', F.list, replace=True)
        self.adopt(F.list)
        self.assertIn(os.path.join(F.body2, 'scalp.ply'), jload(F.list)['absent'])
        self.assertTrue(self.lg.check_bundle(own)['ok'])
        write(os.path.join(F.body2, 'scalp.ply'), SCALP)
        self.assert_all_refused(self.lg.check_bundle(own), 'was absent when the list was built')
        write(late, late_bytes)                                            # rebuilt: the new pack is listed
        self.build('b', F.list, replace=True)
        self.adopt(F.list)
        self.assertTrue(self.lg.check_bundle(own)['ok'])
        v = self.check([(self.stage('late/n.bin', late_bytes), 'w/n.bin')])
        self.assert_refused_by(v, 'w/n.bin', name=False, by_sha=True)
        self.assertTrue(self.row(v, 'w/n.bin!roots.npy'), v['refused'])

    def test_a_hair_library_check_that_raises_refuses_every_bundle(self):
        """An error inside the staleness check (a stat that raises, say) refuses every bundle too."""
        own = self.lg.manifest_from_paths(self.own_items())
        self.assertTrue(self.lg.check_bundle(own)['ok'])

        def boom(deny, hair_manifest=None):
            raise OSError('simulated')
        self.addCleanup(setattr, self.lg, 'list_stale', self.lg.list_stale)
        self.lg.list_stale = boom
        self.assert_all_refused(self.lg.check_bundle(own), 'the hair library cannot be checked (OSError)')
        self.assertEqual(self.main(['check', '--path', self.F.ref_head]), 4)


# ------------------------------------------------------------------------------------------------ acceptance 5
class TestLaneA(GuardCase):
    def test_under_u3_a_only_the_list_changes(self):
        F = self.F
        la = self.lane_list('a')
        pin_a = pin_of(la)
        a, b = jload(la), jload(F.list)
        self.assertEqual(a['entries'], [e for e in b['entries'] if e['class'] != 'difflocks_groom'])
        self.assertEqual((a['difflocks_styles'], a['absent']), (b['difflocks_styles'], b['absent']))
        self.assertEqual(a['roots'], b['roots'])                         # the licensed folders, in both lanes (F2)
        grooms = [(os.path.join(F.store, f'{k}{e}'), f'store/{k}{e}') for k in SIDS for e in ('.npz', '.json')]
        groom_manifest = self.lg.manifest_from_paths(grooms)
        self.assertTrue(self.lg.check_bundle(groom_manifest, list_path=la, expect_sha256=pin_a)['ok'])
        self.assertFalse(self.lg.check_bundle(groom_manifest)['ok'])                    # lane b, the adopted list
        self.assert_all_refused(self.lg.check_bundle(groom_manifest, list_path=la), 'is not the pinned')
        raw = [(self.stage('raw/scalp.ply', SCALP), 'b/scalp.ply'),
               (self.stage('raw/smplx_base.ply', SMPLX), 'b/smplx_base.ply'),
               (self.stage('raw/m1.bin', SCALP), 'b/m1.bin'), (self.stage('raw/m2.bin', SMPLX), 'b/m2.bin'),
               (self.stage('raw/scalp_b.ply', b'other'), 'b/scalp_b.ply'),
               (self.stage('raw/full_strands.npz', npz([('a.npy', npy(b'other'))])), 'b/full_strands.npz')]
        src = [(self.stage(f"src/{label.replace(' ', '_')}/{os.path.basename(p)}", readb(p)),
                f"b/{label.replace(' ', '_')}/{os.path.basename(p)}") for label, p in F.src.items()]
        src.append((self.stage('src/renamed.bin', readb(F.src['pack dl_short'])), 'b/renamed.bin'))
        arrays = [(self.stage(f'src/arr_{i}.npy', dict(ms)['roots.npy']), f'b/arr_{i}.npy')
                  for i, ms in enumerate(F.src_members.values())]
        v = self.lg.check_bundle(self.lg.manifest_from_paths(raw + src + arrays + [F.mpi_file]), list_path=la,
                                 expect_sha256=pin_a)
        self.assertEqual(len(self.top(v)), len(raw) + len(src) + len(arrays) + 1, v['refused'])
        self.assert_refused_by(v, 'b/scalp.ply', name=True, by_sha=True)
        self.assert_refused_by(v, 'b/smplx_base.ply', name=True, by_sha=True)
        self.assert_refused_by(v, 'b/m1.bin', name=False, by_sha=True)
        self.assert_refused_by(v, 'b/m2.bin', name=False, by_sha=True)
        for _local, box in src[:-1]:
            self.assert_refused_by(v, box, name=True, by_sha=True)
        self.assert_refused_by(v, 'b/renamed.bin', name=False, by_sha=True)
        for _local, box in arrays:                                       # the sources' arrays, by member sha
            self.assert_refused_by(v, box, name=False, by_sha=True)
        self.assertEqual(v['list']['lane'], 'a')
        self.assertEqual(self.main(['check', '--list', la, '--list-sha256', pin_a, '--put', grooms[0][0],
                                    grooms[0][1]]), 0)
        self.assertEqual(self.main(['check', '--list', la, '--list-sha256', pin_a, '--put', raw[2][0], raw[2][1]]), 4)
        shutil.copyfile(la, F.list)              # adopting lane a is data only: the list and its pin
        self.adopt(F.list)
        self.assertEqual(self.main(['check', '--put', grooms[0][0], '/root/mhc/in/' + grooms[0][1]]), 0)   # TS08
        self.assertEqual(self.main(['check', '--put', raw[0][0], '/root/mhc/in/scalp.ply']), 4)

    def test_a_lane_a_list_keeps_the_raw_entries_or_refuses_everything(self):
        la = self.lane_list('a')
        rewrite_list(la, lambda o: o.update(entries=[e for e in o['entries'] if e['name'] != 'scalp.ply']),
                     True, self.lg)
        own = self.lg.manifest_from_paths(self.own_items())
        self.assert_all_refused(self.lg.check_bundle(own, list_path=la, expect_sha256=pin_of(la)), 'raw_mpi')


# ------------------------------------------------------------------------------------------------ the command line
class TestCommandLine(GuardCase):
    def test_check_build_and_show(self):
        F = self.F
        rep = os.path.join(self.tmp, 'verdict.json')
        self.assertEqual(self.main(['check', '--put', os.path.join(F.store, 'dl_short.npz'), 'store/x.npz',
                                    '--json', rep]), 4)
        self.assertFalse(jload(rep)['ok'])
        self.assertIn('REFUSED', self.out)
        self.assertEqual(self.main(['check', '--path', F.ref_head, '--put', os.path.join(F.store, 'coil_x.npz'),
                                    'store/coil_x.npz']), 0)
        self.assertIn('CLEAN', self.out)
        m = write(os.path.join(self.tmp, 'm.json'), json.dumps([{'path': 'a', 'sha256': sha(SCALP)}]))
        self.assertEqual(self.main(['check', '--manifest', m]), 4)
        with contextlib.redirect_stderr(io.StringIO()):
            for argv in (['check'], ['build', '--lane', 'b'], ['build', '--lane', 'x', '--plan'], []):
                with self.assertRaises(SystemExit) as cm:
                    self.main(argv)
                self.assertEqual(cm.exception.code, 2)
        self.assertEqual(self.main(['show']), 0)
        shown = json.loads(self.out)
        self.assertEqual((shown['difflocks_styles'], shown['pinned_by']), (3, F.pin))
        self.assertEqual(self.main(['show', '--list-sha256', '0' * 64]), 4)
        out = os.path.join(self.tmp, 'cli_list.json')
        args = ['build', '--lane', 'b', '--out', out, '--hair-manifest', F.manifest, '--store', F.store, '--body-dir',
                F.body1, '--pack-dir', '', '--converted-dir', '']
        self.assertEqual(self.main(args), 0)
        self.assertEqual({e['class'] for e in jload(out)['entries']}, {'raw_mpi', 'difflocks_groom'})
        self.assertEqual(self.main(args), 3)                                      # never over an existing file
        self.assertEqual(self.main(args + ['--replace']), 0)

    def test_check_parts_tsv_refuses_a_difflocks_style(self):
        """R4: `check --parts-tsv` checks the upload plan: a DiffLocks style part exits 4, an own one 0."""
        F = self.F
        bad = self.stage('push/bad.tsv', '\t'.join(['style:dl_bob', 'style', F.store, 'store', '-', '1', '2']) + '\n')
        ok = self.stage('push/ok.tsv', '\t'.join(['style:coil_y', 'style', F.store, 'store', '-', '1', '2']) + '\n')
        self.assertEqual(self.main(['check', '--parts-tsv', bad]), 4)
        self.assertIn('store/dl_bob.npz', self.out)
        self.assertEqual(self.main(['check', '--parts-tsv', ok]), 0)

    def test_runs_standalone_under_python_isolated_mode(self):
        """The real file, as staging scripts call it. Every file it uses is given, the pin too; nothing real is read.
        With its own LICENSED_ROOTS the fixture list (built for the fixture's folders) is out of date before any
        folder is listed (F2). As G30W's wrapper calls it (every path global set, then main()), a listed groom under a
        neutral name exits 4 and an own file 0 with the CLEAN line."""
        F = self.F
        groom = self.stage('cli/neutral.bin', F.bytes['dl_bob.npz'])
        pin = pin_of(F.list)
        base = [sys.executable, '-I', '-B', GUARD_PATH, 'check', '--list', F.list, '--list-sha256', pin,
                '--hair-manifest', F.manifest]
        r = subprocess.run(base + ['--put', F.ref_head, 'store/ref_head.npz'], capture_output=True, text=True,
                           timeout=120)
        self.assertEqual(r.returncode, 4, r.stdout + r.stderr)
        self.assertIn('the list was built for the licensed folders', r.stdout)
        self.assertIn('the rebuild command: python3 -I -B design/primitives/serverlib/licence_guard.py build --lane b',
                      r.stdout)
        shim = ('import importlib.util, json, sys\n'
                'spec = importlib.util.spec_from_file_location("licence_guard", sys.argv[1])\n'
                'lg = importlib.util.module_from_spec(spec)\n'
                'spec.loader.exec_module(lg)\n'
                'for k, v in json.loads(sys.argv[2]).items():\n'
                '    setattr(lg, k, tuple(v) if isinstance(v, list) else v)\n'
                'sys.exit(lg.main(sys.argv[3:]))\n')
        cfg = json.dumps({k: getattr(self.lg, k) for k in self.lg.PATH_GLOBALS})
        wrapped = [sys.executable, '-I', '-B', '-c', shim, GUARD_PATH, cfg, 'check']
        r = subprocess.run(wrapped + ['--put', groom, 'store/neutral.bin'], capture_output=True, text=True,
                           timeout=120)
        self.assertEqual(r.returncode, 4, r.stdout + r.stderr)
        self.assertIn('REFUSED', r.stdout)
        r = subprocess.run(wrapped + ['--put', F.ref_head, 'store/ref_head.npz'], capture_output=True, text=True,
                           timeout=120)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertTrue(r.stdout.startswith('licence guard: CLEAN, '), r.stdout)
        r = subprocess.run([sys.executable, '-I', '-B', GUARD_PATH, 'check', '--list', F.list + '.gone',
                            '--list-sha256', pin, '--put', F.ref_head, 'x'], capture_output=True, text=True,
                           timeout=120)
        self.assertEqual(r.returncode, 4, r.stdout + r.stderr)
        self.assertIn('list refused', r.stdout)


BEHAVIOUR = (TestRefusedByNameAndSha, TestFailClosed, TestOutOfDate, TestLaneA, TestManifests, TestContainers,
             TestListFromManifest, TestLicensedFolders, TestArchiveMembers, TestCommandLine)


def run_against(module, classes=BEHAVIOUR, names=None, failfast=False):
    suite = unittest.TestSuite()
    loader = unittest.TestLoader()
    for C in classes:
        sub = type(C.__name__, (C,), {'lg': module, '__module__': __name__})
        for t in loader.loadTestsFromTestCase(sub):
            if names is None or t._testMethodName in names:
                if module is not GUARD and t._testMethodName == 'test_runs_standalone_under_python_isolated_mode':
                    continue                         # it runs the real file, never a mutant
                suite.addTest(t)
    res = unittest.TestResult()
    res.failfast = failfast
    suite.run(res)
    return res


# ------------------------------------------------------------------------------------------------ isolation
class TestIsolation(unittest.TestCase):
    def test_every_path_global_is_patched(self):
        """A module-level path the tests do not patch would be read for real: every absolute path global (a str, or a
        tuple of str, starting with '/' or '~') is in PATH_GLOBALS."""
        found = []
        for k, v in vars(GUARD).items():
            if k.startswith('_') or k in NOT_PATHS or isinstance(v, types.ModuleType):
                continue
            vals = _paths_of(v) if isinstance(v, (str, tuple)) else []
            if vals and all(x.startswith(('/', '~')) for x in vals):
                found.append(k)
        self.assertEqual(sorted(found), sorted(k for k in GUARD.PATH_GLOBALS if k != 'SPOOL_DIR'))
        self.assertIn('SPOOL_DIR', GUARD.PATH_GLOBALS)
        self.assertIn('PIN_PATH', GUARD.PATH_GLOBALS)
        self.assertGreater(len(REAL_DEFAULTS), 9)

    def test_each_test_alone_touches_no_real_path(self):
        """Every behaviour test as its own suite, in a shuffled order (seed 14): all pass and the audit hook saw no
        real path. Opt-in (LG_EACH_ALONE=1), as it runs the whole behaviour suite a second time."""
        if os.environ.get('LG_EACH_ALONE') != '1':
            self.skipTest('set LG_EACH_ALONE=1 to run every behaviour test alone, shuffled')
        loader = unittest.TestLoader()
        ids = [(C, n) for C in BEHAVIOUR for n in loader.getTestCaseNames(C)]
        random.Random(14).shuffle(ids)
        bad = []
        for C, n in ids:
            res = unittest.TestResult()
            unittest.TestSuite([C(n)]).run(res)
            if res.failures or res.errors or res.testsRun != 1:
                bad.append((C.__name__, n, ((res.failures + res.errors) or [(None, '?')])[0][1][-400:]))
        self.assertEqual(bad, [])
        self.assertGreaterEqual(len(ids), 66)               # the behaviour suite of fix round 2


# ------------------------------------------------------------------------------------------------ acceptance 3
FAILS_CLOSED = 'test_an_unusable_list_refuses_every_bundle'
PIN = 'test_the_pin_is_the_default'
NPZ = 'test_npz_members_are_hashed_and_checked'
MAGICS = 'test_unopenable_magics_are_refused_under_any_name'
NAMES = 'test_copy_backup_and_invisible_name_forms'
MUTANTS = [   # id, what, old, new, the test that must fail on it; each old text occurs in the guard exactly once
    # the implementer's 25 (round 0), re-targeted where the fix round rewrote their lines
    ('skip_sha_check', 'the sha check is skipped (acceptance 3)',
     '        hit = deny.sha.get(sha)', '        hit = None',
     'test_renamed_copies_are_refused_by_sha_alone'),
    ('skip_list_names', 'the names on the list are not checked',
     '        label = deny.names.get(base)', '        label = None',
     'test_same_names_with_other_bytes_are_refused_by_name_alone'),
    ('skip_raw_names', 'the raw DiffLocks / MPI names are not checked',
     '        if base in RAW_NAMES:', '        if False:',
     'test_raw_dataset_and_mpi_names_are_refused_whatever_their_bytes'),
    ('fail_open', 'an unusable list lets bundles through (fail open)',
     '        return _refuse_all(entries, path, e)', "        deny = Deny('b', path, None, None)",
     FAILS_CLOSED),
    ('no_raw_requirement', 'a list may drop scalp.ply and smplx_base.ply',
     '    missing = [n for n in RAW_MPI_REQUIRED if n not in raw_names]', '    missing = []',
     'test_a_lane_a_list_keeps_the_raw_entries_or_refuses_everything'),
    ('entries_hash_unchecked', 'an edited list is accepted',
     '    if got != want:', '    if False:',
     FAILS_CLOSED),
    ('grooms_not_required', 'a lane-b list may leave DiffLocks styles without grooms',
     '        if set(grooms) != set(styles):', '        if False:',
     FAILS_CLOSED),
    ('pin_ignored', 'the pin is ignored',
     '    if fsha != pin:', '    if False:',
     PIN),
    ('stale_list_accepted', 'a list older than the hair library is used',
     '    if current:', '    if False:',
     'test_a_list_older_than_the_hair_library_refuses_every_bundle'),
    ('changed_file_accepted', 'a listed file with new bytes does not make the list stale',
     '    if now != sha:', '    if False:',
     'test_a_changed_listed_file_refuses_every_bundle'),
    ('listed_files_unchecked', 'the listed files are never compared with the disk',
     '    for fp, size, mtime, sha, label in deny.files:', '    for fp, size, mtime, sha, label in ():',
     'test_a_changed_listed_file_refuses_every_bundle'),
    ('metadata_trusted', 'a same-size file with another mtime is taken as unchanged (no re-hash)',
     '    if st.st_size == size and st.st_mtime_ns == mtime_ns:', '    if st.st_size == size:',
     'test_a_changed_listed_file_refuses_every_bundle'),
    ('sha_not_loaded', "the list's file shas are never loaded",
     '        d.sha.setdefault(sha, label)', '        pass',
     'test_renamed_copies_are_refused_by_sha_alone'),
    ('hash_stops_early', 'a file read from disk is hashed only as far as the head and the archive reader read it',
     "    s.drain()\n    e['sha256'] = h.hexdigest()", "    e['sha256'] = h.hexdigest()",
     'test_big_files_are_hashed_whole_on_every_path'),
    ('list_hash_one_chunk', "the list hashes only what the readers read (round 4, re-targeted to _Pass: the rest of "
     "a file and a zip's directory are counted, not hashed)",
     '            self.h.update(b)\n            self.hashed += len(b)\n', '            self.hashed += len(b)\n',
     'test_big_files_are_hashed_whole_on_every_path'),
    ('no_dot_strip', 'a trailing dot or space hides the file name',
     "        bare = base.rstrip('. ')", '        bare = base',
     'test_names_are_normalised'),
    ('private_names_read', 'a folder named in PRIVATE_NAMES is read',
     '        if part in names:', '        if False:',
     'test_private_folders_are_never_read'),
    ('skip_root_rule', 'a manifest naming a DiffLocks / MPI source is not refused',
     '        for w in _root_reasons(loc or rl, rl):', '        for w in ():',
     'test_sources_in_licensed_folders_are_refused_unread'),
    ('licensed_read', 'files in DiffLocks / MPI folders are read',
     '    lic = _inside(ab, LICENSED_ROOTS, real)', '    lic = None',
     'test_sources_in_licensed_folders_are_refused_unread'),
    ('no_case_fold', 'names are compared case-sensitively',
     "    return s.casefold().replace('\\\\', '/')", "    return s.replace('\\\\', '/')",
     'test_names_are_normalised'),
    ('no_suffix_strip', 'a .part transfer name hides the file name',
     '        for suf in TRANSFER_SUFFIXES:', '        for suf in ():',
     'test_names_are_normalised'),
    ('tar_not_opened', 'tar archives are not opened',
     "        elif kind == 'tar':\n            e['members'], spans = _tar_members(s, depth)",
     "        elif kind == 'tar':\n            pass",
     'test_archives_are_opened_and_their_members_checked'),
    ('members_unchecked', 'archive members are not checked',
     '    for j, m in enumerate(members or ()):', '    for j, m in enumerate(()):',
     'test_archives_are_opened_and_their_members_checked'),
    ('arrays_unchecked', 'npz array names are not checked',
     '    for i, a in enumerate(arrays if isinstance(arrays, list) else ()):', '    for i, a in enumerate(()):',
     'test_npz_files'),
    ('private_read', 'private folders are read',
     '        if _under(p, qq):', '        if False:',
     'test_private_folders_are_never_read'),
    # the round-1 reviewer's 7, re-targeted
    ('private_real_unchecked', 'a symbolic link into a private folder is followed and read',
     "    row['real'] = real\n    why = _private_reason(real, walk=False)\n    if why:\n"
     "        return [dict(row, error=why)]\n",
     "    row['real'] = real\n",
     'test_a_link_into_a_private_folder_is_never_opened'),
    ('walk_real_private_unchecked', 'a link to a folder that holds a private folder is walked',
     '        why = _private_reason(ab, walk=True) or _private_reason(real, walk=True)',
     '        why = _private_reason(ab, walk=True)',
     'test_a_link_to_a_folder_holding_a_private_folder_is_never_walked'),
    ('cli_parts_tsv_ignored', 'check --parts-tsv is parsed but never checked',
     '            for p in a.parts_tsv:', '            for p in ():',
     'test_check_parts_tsv_refuses_a_difflocks_style'),
    ('no_open_ext_unchecked', 'an archive this guard cannot open is refused only by its content magic',
     "    if b.endswith(NO_OPEN_EXT):\n        return 'noopen'\n", '',
     MAGICS),
    ('bz2_not_sniffed', 'a bzip2 stream under a neutral name is not opened',
     "    elif head[:3] == b'BZh'", "    elif False and head[:3] == b'BZh'",
     'test_neutral_bzip2_and_xz_copies_are_refused_by_sha'),
    ('xz_not_sniffed', 'an xz stream under a neutral name is not opened',
     "    elif head[:6] == b'\\xfd7zXZ\\x00':", '    elif False:',
     'test_neutral_bzip2_and_xz_copies_are_refused_by_sha'),
    ('rar_lz4_not_sniffed', 'rar and lz4 content under a neutral name is hashed as a plain file',
     "    b'Rar!',                        # RAR 4 and 5\n    b'\\x28\\xb5\\x2f\\xfd',            # zstd\n"
     "    b'\\x04\\x22\\x4d\\x18',            # lz4 frame\n    b'\\x02\\x21\\x4c\\x18',            # lz4 legacy\n",
     "    b'\\x28\\xb5\\x2f\\xfd',            # zstd\n",
     'test_neutral_rar_and_lz4_are_refused_as_unopenable'),
    # R1: content decides
    ('leaf_name_first', 'a LEAF_EXT name keeps a tar or zip closed (round 0)',
     '    k = _sniff(head)\n    if k is not None:\n        return k\n',
     '    if _base(name).endswith(LEAF_EXT):\n        return None\n    k = _sniff(head)\n    if k is not None:\n'
     '        return k\n',
     'test_containers_under_leaf_names_are_opened'),
    ('npz_members_not_hashed', "a .npz's members are not read (round 0: names only)",
     '    return out, ([i.filename for i in infos] if npz else None)',
     '    return ([] if npz else out), ([i.filename for i in infos] if npz else None)',
     NPZ),
    # R2: containers
    ('tar_tail_unchecked', 'what follows the end of a tar is not read',
     '    rest = s.since(end)\n', '    return out, spans\n    rest = s.since(end)\n',
     'test_data_after_the_end_of_a_tar_is_refused'),
    ('polyglot_allowed', 'a tar that also starts like a zip is read as the zip',
     "    return 'polyglot' if tar else kind", '    return kind',
     'test_tar_zip_polyglots_are_refused'),
    ('v7_not_sniffed', 'a tar without the ustar magic is a plain file',
     "    tar = head[257:262] == b'ustar' or _tar_header(head)", "    tar = head[257:262] == b'ustar'",
     'test_v7_tars_are_opened'),
    ('cpio_newc_not_sniffed', 'a newc or crc cpio archive is a plain file',
     "    b'070701', b'070702',           # cpio newc and crc\n", '',
     MAGICS),
    ('cpio_odc_not_sniffed', 'an odc cpio archive is a plain file',
     "    b'070707',                      # cpio odc\n", '',
     MAGICS),
    ('cpio_binary_not_sniffed', 'a binary cpio archive is a plain file',
     "    b'\\xc7\\x71', b'\\x71\\xc7',       # cpio binary (0x71c7 in either byte order)\n", '',
     MAGICS),
    ('ar_not_sniffed', 'an ar archive is a plain file',
     "    b'!<arch>\\n', b'!<thin>\\n',     # ar (a .deb, a static library)\n", '',
     MAGICS),
    ('compress_not_sniffed', 'a compress (.Z) stream is a plain file',
     "    b'\\x1f\\x9d',                    # compress (.Z)\n", '',
     MAGICS),
    ('lzip_not_sniffed', 'an lzip stream is a plain file',
     "    b'LZIP',                        # lzip\n", '',
     MAGICS),
    ('lzop_not_sniffed', 'an lzop stream is a plain file',
     "    b'\\x89LZO\\x00\\r\\n\\x1a\\n',       # lzop\n", '',
     MAGICS),
    ('zip_view_unchecked', 'a zip appended to another file is not looked for',
     '        view = _zip_view(*s.tail(), s.pos, f if real else None)', '        view = None',
     'test_zip_directories_at_the_end_of_other_files_are_refused'),
    ('embedded_unscanned', 'a plain file is not searched for archives tools find inside it',
     "    s.scan = kind in (None, 'zip', 'gz')", '    s.scan = False',
     'test_archives_inside_plain_files_are_refused'),
    ('compressed_tail_ignored', 'data after the last bzip2 or xz stream is skipped, as the modules do',
     '                except (OSError, EOFError, lzma.LZMAError):\n',
     "                except (OSError, EOFError, lzma.LZMAError):\n                    self.end = True\n"
     "                    return b''\n",
     'test_data_after_a_compressed_stream_is_refused'),
    ('zip_tail_unchecked', 'data after the end of a zip is not looked at',
     '        off = _zip_tail(*s.tail(), s.pos)', '        off = None',
     'test_zip_with_data_after_its_end_is_refused'),
    ('lzma_alone_not_sniffed', 'a raw .lzma stream under a neutral name is a plain file',
     "    elif _lzma_alone(head):\n        return 'xz'", "    elif False:\n        return 'xz'",
     'test_raw_lzma_streams_are_opened'),
    # R3: the pin is the default
    ('pin_default_skipped', 'without a pin from the caller the list file is not pinned (round 0)',
     '    if fsha != pin:', '    if expect_sha256 is not None and fsha != pin:',
     PIN),
    ('pin_not_read', 'PIN_PATH is never read: the file pins itself',
     '        pin, pinned_by = read_pin(), PIN_PATH', '        pin, pinned_by = fsha, PIN_PATH',
     PIN),
    # R5: list v2
    ('member_shas_not_loaded', "the list's member shas are never loaded",
     "            d.sha.setdefault(msha, f'member {shown} of {label}')", '            pass',
     NPZ),
    ('npz_members_not_required', 'a listed .npz may leave out its members',
     "        raise LicenceListError(f'{what}: a listed .npz without its members (format v3 records every member)')",
     '        return 0',
     FAILS_CLOSED),
    ('v1_accepted', 'a format v1 list is still used',
     "    if obj.get('format') != FORMAT:", "    if obj.get('format') not in (FORMAT, 'chargen_licence_list_v1'):",
     FAILS_CLOSED),
    ('member_rule_off', 'every member is refused, the scalars and constants own grooms share too',
     '    return h.hexdigest(), n, need is not None and packed >= need', '    return h.hexdigest(), n, True',
     NPZ),
    ('member_ratio_off', 'a large constant member is refused',
     '    return h.hexdigest(), n, need is not None and packed >= need',
     '    return h.hexdigest(), n, need is not None',
     NPZ),
    ('member_min_off', 'a tiny member is refused',
     '    need = size // MEMBER_MAX_RATIO if size >= MEMBER_MIN_BYTES else None', '    need = size // MEMBER_MAX_RATIO',
     NPZ),
    ('member_hash_one_chunk', 'a member is hashed only as far as its first CHUNK',
     "    for b in iter(lambda: stream.read(CHUNK), b''):", '    for b in [stream.read(CHUNK)]:',
     'test_big_files_are_hashed_whole_on_every_path'),
    # R6: absent optional paths
    ('absent_unchecked', 'an optional file that appears after the build leaves the list current',
     '    for p in deny.absent:', '    for p in ():',
     'test_an_optional_file_that_appears_refuses_every_bundle'),
    ('absent_not_recorded', 'the build records no absent paths',
     "           'absent': plan['absent'],", "           'absent': [],",
     'test_an_optional_file_that_appears_refuses_every_bundle'),
    ('absent_not_hashed', 'entries_sha256 does not cover absent',
     "HASHED = ('format', 'lane', 'difflocks_styles', 'entries', 'absent', 'roots')",
     "HASHED = ('format', 'lane', 'difflocks_styles', 'entries', 'roots')",
     FAILS_CLOSED),
    # R7: the list-refusal message
    ('list_refusal_message_old', "a refused list prints '1 refused of 0 files'",
     "    if lst.get('error') is not None:", '    if False:',
     'test_a_refused_list_is_reported_as_one'),
    # R8: name forms
    ('cf_kept', 'format characters and invisible code points stay in names',
     '    if not s.isascii():', '    if False:',
     NAMES),
    ('backup_kept', 'a backup suffix hides the name',
     '        for suf in BACKUP_SUFFIXES:', '        for suf in ():',
     NAMES),
    ('num_suffix_kept', 'a numeric .N suffix hides the name',
     "        b = _NUM_SUFFIX.sub('', b)", '        pass',
     NAMES),
    ('copy_marker_kept', "a copy marker (' (1)', ' - Copy', 'Copy of ') hides the name",
     "        b = _COPY_MARK.sub('', _COPY_PREFIX.sub('', b))", '        pass',
     NAMES),
    ('rsync_tmp_kept', "rsync's temporary .name.XXXXXX form hides the name",
     '        m = _RSYNC_TMP.fullmatch(b)', '        m = None',
     NAMES),
    ('code_exempt_any', 'x.npz.txt is exempt as code',
     "    return base.endswith(CODE_EXT) and not any(d + '.' in base for d in DATA_EXT)",
     '    return base.endswith(CODE_EXT)',
     NAMES),
    ('canon_folders_off', 'folder names are not read as the names they copy',
     '        for p in _forms(d):', '        for p in (_strip(d),):',
     NAMES),
    # fix round 2, F1: a zip's or gzip's own bytes
    ('container_bytes_unscanned', "a zip's or gzip's own bytes are not searched (round 1: plain files only)",
     "    s.scan = kind in (None, 'zip', 'gz')", '    s.scan = kind is None',
     'test_an_archive_in_a_zip_comment_is_refused'),
    ('gz_bytes_unscanned', "a gzip's own bytes (its header's extra field) are not searched",
     "    s.scan = kind in (None, 'zip', 'gz')", "    s.scan = kind in (None, 'zip')",
     'test_a_cpio_in_a_gzip_extra_field_is_refused'),
    ('container_hit_ignored', "an archive found in a zip's or gzip's own bytes is not reported",
     "    if 'error' not in e and kind in ('zip', 'gz') and s.found is not None:", '    if False:',
     'test_an_archive_in_a_gap_before_the_zip_directory_is_refused'),
    # fix round 2, F2: the licensed folders
    ('roots_listing_unchecked', 'the listing of the licensed folders is never compared with them (the asked one)',
     '    why = _roots_changed(deny)\n', '    why = None\n',
     'test_a_new_removed_or_changed_file_makes_the_list_stale'),
    ('roots_mtime_trusted', 'a file in the licensed folders with another mtime but the same size is unchanged',
     '    changed = sorted(p for p in set(files) & set(listed) if files[p] != listed[p])',
     '    changed = sorted(p for p in set(files) & set(listed) if files[p][0] != listed[p][0])',
     'test_a_new_removed_or_changed_file_makes_the_list_stale'),
    ('roots_odd_ignored', 'a link or FIFO put in a licensed folder leaves the list current',
     "    if odd:\n        return f'{odd[0][0]}", "    if False:\n        return f'{odd[0][0]}",
     'test_a_new_removed_or_changed_file_makes_the_list_stale'),
    ('roots_paths_unchecked', 'a list built for other licensed folders is used',
     '    if deny.roots != want:', '    if False:',
     'test_other_licensed_folders_make_the_list_stale'),
    ('roots_private_entered', 'the walk of the licensed folders enters nersemble_data',
     '                if _private_reason(p, walk=False):              # by name: never stat or read inside it',
     '                if False:',
     'test_the_walk_never_enters_a_private_folder'),
    ('root_shas_not_loaded', 'the shas of the files in the licensed folders are never loaded',
     '        d.sha.setdefault(fsha, label)', '        pass',
     'test_a_copy_of_a_licensed_file_under_a_neutral_name_is_refused_by_sha'),
    ('root_members_not_loaded', 'the members of the .npz files in the licensed folders are never loaded',
     '        d.root_members += _members_of(what, f, _strip(_norm(os.path.basename(fp))), label, d, root=True)',
     '        pass',
     'test_a_copy_of_a_licensed_file_under_a_neutral_name_is_refused_by_sha'),
    ('roots_not_hashed', 'entries_sha256 does not cover the listing of the licensed folders',
     "HASHED = ('format', 'lane', 'difflocks_styles', 'entries', 'absent', 'roots')",
     "HASHED = ('format', 'lane', 'difflocks_styles', 'entries', 'absent')",
     FAILS_CLOSED),
    ('roots_change_during_build_missed', 'a change in the licensed folders while the list is built is not caught',
     "    if files != {f['path']: (f['size'], f['mtime_ns']) for f in roots['files']} or odd or missing:",
     '    if False:',
     'test_the_build_fails_closed_on_the_licensed_folders'),
    ('v2_accepted', 'a format v2 list (no listing of the licensed folders) is still used',
     "    if obj.get('format') != FORMAT:", "    if obj.get('format') not in (FORMAT, 'chargen_licence_list_v2'):",
     FAILS_CLOSED),
    ('manifest_path_absolute', "the list records the manifest's absolute path (round 3: the asked mutant)",
     "                     'manifest': dict(plan['manifest'], path=_repo_rel(plan['manifest']['path'])),",
     "                     'manifest': plan['manifest'],",
     'test_the_list_holds_no_home_path'),
    ('home_paths_written', 'write_list writes a list that holds a home path or a path inside the repository',
     '    home = _home_paths(obj)\n', '    home = []\n',
     'test_the_list_holds_no_home_path'),
    # fix round 4: archive members in the licensed folders (the four asked mutants)
    ('zip_members_unlisted', 'the members of a zip in the licensed folders are not listed',
     "    if kind == 'zip':\n        return 'zip'\n", '',
     'test_archive_members_are_listed_and_refused_by_sha'),
    ('tar_members_unlisted', 'the members of a tar in the licensed folders are not listed',
     "    if kind == 'tar':\n        return 'tar'\n", '',
     'test_archive_members_are_listed_and_refused_by_sha'),
    ('tgz_skipped', 'a gzip (bzip2, xz) compressed tar in the licensed folders is hashed whole, its members unlisted',
     '    if kind in _OPENERS:\n', '    if False:\n',
     'test_archive_members_are_listed_and_refused_by_sha'),
    ('special_member_allowed', 'a link, device or other special member in an archive does not stop the build',
     "    if what:\n        raise BuildError(f'member {name!r} is {what}",
     "    if False:\n        raise BuildError(f'member {name!r} is {what}",
     'test_the_build_fails_closed_on_archives'),
    # fix round 5: MPI members whatever their size (ruling 1); hashed archive member names (ruling 2)
    ('mpi_floor_applied', 'an MPI member under MEMBER_MIN_BYTES is left free (the floor applied in the MPI folder)',
     '        return h.hexdigest(), n, n > 0\n', '        return h.hexdigest(), n, n >= MEMBER_MIN_BYTES\n',
     'test_mpi_members_are_refused_whatever_their_size'),
    ('zero_byte_refused', 'the 0-byte exception is dropped: an empty MPI member is refused',
     '        return h.hexdigest(), n, n > 0\n', '        return h.hexdigest(), n, True\n',
     'test_mpi_members_are_refused_whatever_their_size'),
    ('member_names_plain', 'archive member names are stored plain',
     "    return hashlib.sha256(name.encode('utf-8', 'surrogateescape')).hexdigest()\n", '    return name\n',
     'test_archive_member_names_are_hashed_and_never_printed'),
    ('mpi_rule_unused', "the folder's 'every' rule is never looked up (every folder keeps the floor)",
     '    members, every = None, _every_member(path)\n', '    members, every = None, False\n',
     'test_mpi_members_are_refused_whatever_their_size'),
    ('mpi_rule_not_canonical', "the 'every' rule is decided on the folder's spelling, not its canonical path",
     "    return _inside(path, tuple(r for r, rule in _ROOT_MEMBER_RULE.items() if rule == 'every')) is not None\n",
     "    return any(path.startswith(r + '/') for r, rule in _ROOT_MEMBER_RULE.items() if rule == 'every')\n",
     'test_the_every_rule_is_decided_on_the_canonical_path'),
    ('error_detail_kept', "a BuildError on an unreadable zip or tar keeps the reader's message (it quotes names)",
     "                why = f'{type(e).__name__}: {str(e)[:80]}' if npz else type(e).__name__\n",
     "                why = f'{type(e).__name__}: {str(e)[:80]}'\n",
     'test_archive_member_names_are_hashed_and_never_printed'),
    ('error_names_plain', "a tar's link or special member is named in plain in the BuildError",
     "            _odd_member(name, None if m.isreg() else 'a symbolic link' if m.issym() else 'a hard link'\n",
     "            _odd_member(m.name, None if m.isreg() else 'a symbolic link' if m.issym() else 'a hard link'\n",
     'test_archive_member_names_are_hashed_and_never_printed'),
    ('encrypted_name_plain', "an encrypted zip member is named in plain in the BuildError",
     "                    raise BuildError(f'member {name!r} is encrypted')",
     "                    raise BuildError(f'member {info.filename!r} is encrypted')",
     'test_archive_member_names_are_hashed_and_never_printed'),
    ('validator_names_unchecked', 'the validator accepts a plain name for an archive member that is not a .npz array',
     '        if not base.endswith(NPZ_EXT) and not _SHA.fullmatch(mn):\n', '        if False:\n',
     FAILS_CLOSED),
    ('member_rule_unrecorded', "built.member_rule does not record the folders of the 'every' rule",
     "_ROOT_MEMBER_RULE.items() if rule == 'every'),\n", "_ROOT_MEMBER_RULE.items() if rule == 'nothing'),\n",
     'test_entries_follow_the_manifest'),
    # fix round 6: what check prints (the row path, the reasons, reader errors, --json) and the member index
    ('row_path_plain', "check's row names a zip, tar or compressed-file member by its plain name",
     "        seg = f'#{idx}:{hexname}'\n", "        seg = f'#{idx}:{path}'\n",
     'test_a_staged_copy_of_a_licensed_archive_prints_no_member_name'),
    ('json_member_name_plain', "a --json row's 'member' also gives the member's plain name",
     "        member = {'index': idx, 'name_sha256': hexname}\n",
     "        member = {'index': idx, 'name_sha256': hexname, 'name': path}\n",
     'test_a_staged_copy_of_a_licensed_archive_prints_no_member_name'),
    ('npz_keys_hidden', "a .npz's array keys are hidden like other members' names",
     "    npz = isinstance(e.get('arrays'), list) or (isinstance(path, str) and _base(path).endswith(NPZ_EXT))\n",
     '    npz = False\n',
     'test_npz_members_are_hashed_and_checked'),
    ('npz_member_names_shown', "a .npz's members that are no array keys are shown by their plain names",
     '    return isinstance(name, str) and _ARRAY_KEY.fullmatch(name) is not None\n',
     '    return isinstance(name, str)\n',
     'test_a_staged_copy_of_a_licensed_archive_prints_no_member_name'),
    ('npz_array_reason_plain', "an 'array' reason names a .npz member that is no array key by its plain name",
     "        key = a if _array_key(a) else f'#{i}:'", "        key = a if True else f'#{i}:'",
     'test_a_staged_copy_of_a_licensed_archive_prints_no_member_name'),
    ('index_from_position', "the index is the member's place among the members given (folders not counted)",
     '        idx = idx if type(idx) is int and idx >= 0 else at\n', '        idx = at\n',
     'test_the_member_index_is_its_place_in_the_archive_listing'),
    ('zip_index_skips_folders', "a zip member's index skips the zip's folder entries",
     '    for i, info in enumerate(infos):', '    for i, info in enumerate([x for x in infos if not x.is_dir()]):',
     'test_the_member_index_is_its_place_in_the_archive_listing'),
    ('tar_index_skips_folders', "a tar member's index skips the tar's folder entries",
     '        for i, m in enumerate(tf):', '        for i, m in enumerate(x for x in tf if not x.isdir()):',
     'test_the_member_index_is_its_place_in_the_archive_listing'),
    ('reader_error_detail_kept', "an unreadable zip or tar keeps the reader's message (it quotes member names)",
     "the archive cannot be read ({type(ex).__name__})'", "the archive cannot be read ({type(ex).__name__}: {ex})'",
     'test_a_corrupt_copy_prints_the_reader_error_type_only'),
    ('reason_name_word_quoted', "the data-word reason quotes the file's own name",
     "                    add(f'name holds {w!r}: DiffLocks / MPI data (refused in every lane)')\n",
     "                    add(f'{base}: the name holds {w!r} (DiffLocks / MPI data; refused in every lane)')\n",
     'test_name_rule_reasons_give_the_rule_pattern_only'),
    ('reason_folder_word_quoted', "the data-word reason quotes the folder's own name",
     "                    add(f'folder holds {w!r}: DiffLocks / MPI data (refused in every lane)')\n",
     "                    add(f'{p}: the name holds {w!r} (DiffLocks / MPI data; refused in every lane)')\n",
     'test_name_rule_reasons_give_the_rule_pattern_only'),
    ('reason_folder_pattern_quoted', "the raw style-folder reason quotes the folder's own name",
     "                add(f'folder {RAW_DIR_RE.pattern}: a raw DiffLocks / MPI data folder (refused in "
     "every lane)')\n",
     "                add(f'folder {p}: a raw DiffLocks / MPI data folder (refused in every lane)')\n",
     'test_name_rule_reasons_give_the_rule_pattern_only'),
    ('reason_folder_prefix_quoted', "the raw folder-prefix reason quotes the folder's own name",
     "                    add(f'folder {pre}*: a raw DiffLocks / MPI data folder (refused in every lane)')\n",
     "                    add(f'folder {p}: a raw DiffLocks / MPI data folder (refused in every lane)')\n",
     'test_name_rule_reasons_give_the_rule_pattern_only'),
    ('reason_ply_quoted', "the .ply reason quotes the file's own name",
     "                add(f'name *{w}*.ply: a scalp or SMPL mesh (refused in every lane)')\n",
     "                add(f'name {base}: a scalp or SMPL mesh (refused in every lane)')\n",
     'test_name_rule_reasons_give_the_rule_pattern_only'),
    ('reason_source_id_quoted', "the source-id reason quotes the file's own name",
     "            add(f'name holds a DiffLocks source id ({SOURCE_ID_RE.pattern}; refused in every lane)')\n",
     "            add(f'{base}: holds a DiffLocks source id (refused in every lane)')\n",
     'test_name_rule_reasons_give_the_rule_pattern_only'),
    ('reason_folder_source_id_quoted', "the source-id reason quotes the folder's own name",
     "                add(f'folder holds a DiffLocks source id ({SOURCE_ID_RE.pattern}; refused in every lane)')\n",
     "                add(f'{p}: holds a DiffLocks source id (refused in every lane)')\n",
     'test_name_rule_reasons_give_the_rule_pattern_only'),
    ('npz_list_label_plain', "a sha hit's label names a listed .npz member that is no array key by its plain name",
     '            shown = mn if not base.endswith(NPZ_EXT) or _array_key(mn) else _member_name(mn)\n',
     '            shown = mn\n',
     'test_a_staged_copy_of_a_licensed_archive_prints_no_member_name'),
]
SHA_TESTS = ('test_renamed_copies_are_refused_by_sha_alone',
             'test_difflocks_style_files_are_refused_by_name_and_by_sha',
             'test_scalp_and_smplx_base_are_refused_by_name_and_by_sha',
             'test_every_listed_sha_is_refused_in_a_given_manifest',
             'test_big_files_are_hashed_whole_on_every_path',
             NPZ)


# ------------------------------------------------------------------------------------------------ a clean tree
TREE = os.path.dirname(os.path.dirname(HERE))           # the repository that holds the guard (HERE: design/primitives)


class TreeChanged(AssertionError):
    """A file that was there before a run changed or went away: the tree is not clean any more, so no later kill
    could count (the 15 Nov rule). The mutation run stops."""


def tree_state(tops):
    """{path: state} of every file, link and folder under tops, links not followed: a file's or link's type, size,
    mtime_ns and inode; a folder only as a folder (its own mtime changes whenever a test's temp folder comes and
    goes)."""
    state = {}
    for top in tops:
        for d, subs, names in os.walk(top):
            for n in subs + names:
                p = os.path.join(d, n)
                try:
                    st = os.lstat(p)
                except FileNotFoundError:
                    continue
                state[p] = ('folder',) if stat.S_ISDIR(st.st_mode) else (stat.S_IFMT(st.st_mode), st.st_size,
                                                                            st.st_mtime_ns, st.st_ino)
    return state


def clean_tree_run(tops, run):
    """run() on a clean tree (the 15 Nov rule: a kill counts only on a clean tree): every file under tops is snapshot
    first; afterwards what the run left behind is removed and returned (sorted paths), and TreeChanged is raised when
    a file that was there before changed or went away. Returns (run's result, leftovers)."""
    before = tree_state(tops)
    result = run()
    after = tree_state(tops)
    changed = sorted(p for p, s in before.items() if after.get(p) != s)
    if changed:
        raise TreeChanged(f'{len(changed)} file(s) changed or removed by the run, e.g. {changed[:3]}')
    left = sorted(set(after) - set(before))
    for p in sorted(left, key=len, reverse=True):             # the deepest first
        if os.path.isdir(p) and not os.path.islink(p):
            shutil.rmtree(p, ignore_errors=True)
        elif os.path.lexists(p):
            os.remove(p)
    return result, left


@contextlib.contextmanager
def mutation_sandbox():
    """A private temp base for the mutant runs, so every fixture of a killer test is made where nothing else writes
    (tempfile's folder, and TMPDIR for a subprocess a test starts); yields the folders clean_tree_run snapshots: the
    tree that holds the guard (TREE) and that base."""
    old, old_env, base = tempfile.tempdir, os.environ.get('TMPDIR'), tempfile.mkdtemp(prefix='lgmut-')
    tempfile.tempdir, os.environ['TMPDIR'] = base, base
    try:
        yield (TREE, base)
    finally:
        tempfile.tempdir = old
        if old_env is None:
            os.environ.pop('TMPDIR', None)
        else:
            os.environ['TMPDIR'] = old_env
        shutil.rmtree(base, ignore_errors=True)


class TestMutants(unittest.TestCase):
    """Each mutant is compiled from the guard's source with one planted change, in memory: no mutated source is ever
    written. The test named for it must fail on the mutant, and the same test passes on the unmutated source. Each run
    is a clean_tree_run (the 15 Nov rule): the tree and a private temp base are snapshot before each mutant; what a
    mutant leaves behind is removed and recorded in the report (leftovers), and a changed or removed file stops the
    whole run."""

    def setUp(self):
        self.src = readb(GUARD_PATH).decode('utf-8')

    def test_the_unmutated_source_passes_every_killer(self):
        names = {m[4] for m in MUTANTS} | set(SHA_TESTS)
        with mutation_sandbox() as tops:
            res, left = clean_tree_run(tops, lambda: run_against(load_source(self.src, 'licence_guard_base'),
                                                                 names=names))
        self.assertEqual((res.failures, res.errors, left), ([], [], []))
        self.assertEqual(res.testsRun, len(names))

    def test_a_mutant_that_skips_the_sha_check_is_killed(self):
        """Acceptance 3: with the sha check skipped, every sha test fails, the sha-only one among them."""
        old, new = MUTANTS[0][2:4]
        self.assertEqual(self.src.count(old), 1)
        mutant = load_source(self.src.replace(old, new), 'licence_guard_skip_sha_check')
        with mutation_sandbox() as tops:
            res, _left = clean_tree_run(tops, lambda: run_against(mutant, names=set(SHA_TESTS)))
        self.assertEqual(res.testsRun, len(SHA_TESTS))
        failed = {getattr(t, 'test_case', t)._testMethodName for t, _ in res.failures + res.errors}   # a subtest's
        self.assertEqual(sorted(failed), sorted(SHA_TESTS))                                          # test_case

    def test_the_harness_cleans_the_tree_between_mutants(self):
        """The 15 Nov rule: clean_tree_run removes and records what a run leaves behind (a file; a folder with a
        folder and a file in it), keeps what was there, and raises TreeChanged when a file that was there before is
        written or removed."""
        top = tempfile.mkdtemp(prefix='lgharness-')
        self.addCleanup(shutil.rmtree, top, True)
        keep = write(os.path.join(top, 'keep.txt'), b'kept')

        def leave():
            write(os.path.join(top, 'left', 'deep', 'x.bin'), b'left behind')
            write(os.path.join(top, 'y.bin'), b'left behind')
            return 'ran'
        result, left = clean_tree_run((top,), leave)
        self.assertEqual(result, 'ran')
        j = os.path.join
        self.assertEqual(left, sorted([j(top, 'left'), j(top, 'left', 'deep'), j(top, 'left', 'deep', 'x.bin'),
                                       j(top, 'y.bin')]))
        self.assertEqual(sorted(os.listdir(top)), ['keep.txt'])
        self.assertEqual(readb(keep), b'kept')
        for label, change in {'written': lambda: write(keep, b'changed'), 'removed': lambda: os.remove(keep)}.items():
            with self.subTest(label):
                write(keep, b'kept')
                with self.assertRaises(TreeChanged):
                    clean_tree_run((top,), change)

    def test_every_mutant_is_killed(self):
        survivors, table, stale, stopped = [], [], [], None
        self.assertEqual(len({m[0] for m in MUTANTS}), len(MUTANTS))
        with mutation_sandbox() as tops:
            for mid, what, old, new, killer in MUTANTS:
                if self.src.count(old) != 1:
                    stale.append(mid)
                    continue
                try:
                    res, left = clean_tree_run(tops, lambda: run_against(
                        load_source(self.src.replace(old, new), f'licence_guard_{mid}'), names={killer}))
                except TreeChanged as e:
                    stopped = f'mutant {mid}: {e}; the run stops, as no later kill could count'
                    break
                bad = res.failures + res.errors
                table.append({'mutant': mid, 'what': what, 'killer': killer, 'tests_run': res.testsRun,
                              'killed': bool(bad), 'leftovers': left})
                if res.testsRun != 1 or not bad:
                    survivors.append((mid, what, res.testsRun))
        report = os.environ.get('LG_MUTANT_REPORT')
        if report:
            with open(report, 'w', encoding='utf-8') as f:
                json.dump(table, f, indent=1)
        self.assertIsNone(stopped)
        self.assertEqual(stale, [], 'stale mutants: their text is not in the guard once')
        self.assertEqual(survivors, [])
        self.assertEqual(len(table), len(MUTANTS))


if __name__ == '__main__':
    unittest.main(verbosity=2)
