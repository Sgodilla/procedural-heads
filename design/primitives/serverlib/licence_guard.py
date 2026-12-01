"""Box-bundle licence guard: gate G30 of R2 plan v2, package TS14; the coordinator's ruling C19 (b1), 14 Nov 2026, the
coordinator's TS14 fix-round rulings R1-R8, 15 Nov 2026, and the round-2 rulings on the final check's F1-F3.
Claude-written tooling code. Python 3.12 or later, standard library only (the system python3 and the proto venv).

While the user has not answered U3, no DiffLocks style, ICP scalp.ply or smplx_base.ply goes on any rented box. C19
(b1) says "TS14's bundle guard refuses DiffLocks and SMPL-X files by name and sha in every case". F14 keeps
the MPI data (NoW, FLAME, FaMoS) on the laptop. Box staging asks this guard before it sends anything. The wiring
(bench/vastbox.py put, as `check --put LOCAL BOX_PATH`; showcase/sc_push.sh; the M1 ship step in
scene_server/tests/m1_box.py; mh_hair2/box/push2.sh and the other push scripts that call scp themselves) comes in
later packages.

    v = check_bundle(manifest)     -> {'ok', 'files', 'refused': [{'path', 'sha256', 'why': [...]}], 'list', ...}
    require_clean(manifest)        -> the same verdict, or raises LicenceRefusal

A bundle manifest is a list of entries {'path': <path on the box>, 'sha256': <64 hex>}. An entry may also carry
'local' (the laptop path it is read from), 'members' (for an archive or a zip-based file: entries of the same form)
and 'arrays' (for a numpy .npz: its array names). manifest_from_paths() and manifest_from_parts_tsv() build a manifest
from disk. They hash every file, follow symbolic links as scp does, walk folders and open every archive, nested ones
too (MAX_DEPTH layers).

CONTENT DECIDES, NEVER THE NAME. Bytes that are a gzip, bzip2, xz or lzma stream, a zip, or a tar (the ustar
magic, or a first block with a valid tar checksum: V7) are opened under any name, LEAF_EXT's model checkpoints, Blender
files and office documents included: a zip-based .pt, .keras, .task or .docx has its members hashed, and a gzip .blend
opens to its raw .blend. A .npz is a zip: it is hashed whole, every member is hashed and checked, and its array names
are checked. Bytes of a container this guard cannot open (NOOPEN_MAGIC: 7z, rar, zstd, lz4, cpio, ar, compress, lzip,
lzop, ...; a zstd-compressed .blend too) are refused under any name, and so is a polyglot whose first block is a tar
header and whose first bytes are also a zip, gzip, bzip2, xz or one of those. A zip or gzip that holds an archive in
its own bytes is refused too (F1, below). A raw .lzma stream (no magic) is tried only when nothing else fits.
Bytes that no sniff knows are a plain file, hashed whole; a name in TAR_EXT, ZIP_EXT or ONE_EXT then still has it
opened (it is refused when that fails), and a name in NO_OPEN_EXT refuses it. A tar is read to its end: anything but
zero bytes after the end of its last member (a header tarfile stops at, a second archive) refuses it, and so does
anything but zero bytes after a zip's end record and comment, or after the last bzip2 or xz stream (the bz2 and lzma
modules skip it; gzip refuses it itself). A plain file or a tar with a zip directory at its end that zip tools would
use is refused (a self-extracting zip, a polyglot), unless the whole directory lies inside one tar member, which is
checked as a file of its own. A plain file is refused when it holds a tar header at a 512-byte boundary (GNU tar skips
leading data to it), a 7-Zip or RAR signature (both tools search a file for one) or a cpio header (GNU cpio skips
leading junk). So is a zip or gzip file whose raw bytes hold one, wherever they lie (F1): its comment, a gap before
its central directory, a gzip extra, name or comment field, or stored member data. One side effect is accepted (fail
closed): a zip that stores an uncompressed tar member whose data starts on a 512-byte boundary of the zip is refused.
A tar's own bytes and a bzip2 or xz stream's are not searched: a tar's headers would match (its members are checked),
and bzip2 and xz have no field a tool reads as an archive (their data is checked once decompressed). Whatever cannot
be read gets an 'error'.

WHAT CHECK PRINTS (round 6; the coordinator's ruling on round 5's finding): no row, reason or error of a
check names a member of a zip, tar or compressed file in plain: not on stdout, in --json or in a LicenceRefusal. Such
a member shows as '#N:' and the sha256 hex of its UTF-8 name (_member_name, as the list records it), N being its
0-based place in its archive as `tar -t` and `unzip -l` list it, folders included (a compressed file's content is
#0), so it can be found locally; a --json row of one also gives both as 'member': {'index', 'name_sha256'}. A .npz's
array keys ('<key>.npy' as np.savez writes them: _array_key) are printed as they are; any other name in a .npz is
hidden the same way, in its row and in an 'array' reason, and a sha hit's label names such a member of a listed .npz
by its name's hex (the list records a .npz's names as they are). The bundle's top-level paths are printed as given. A
name-rule reason gives the rule's own pattern ('name scalp.ply', "name holds 'smpl'", 'folder difflocks_dataset*'),
never a checked path's own name or folder parts, whatever the path. A zip (a .npz too), tar or compressed file that
cannot be read is reported by the exception's type only (zipfile's and tarfile's messages quote member names). Known
limit: an 'error' text that a --manifest JSON gives is printed as given.

REFUSED (every reason is reported; one refused file refuses the bundle):
  by sha256  a file, archive member or .npz member whose sha256 is on the pinned list, under any name: the sha256 of a
             listed file or of any file in the licensed folders (THE LIST), or of a member of a .npz among them (its
             .npy arrays: unzipped, saved again with np.save or re-packed with np.savez_compressed, they are refused
             too), or of a member of a zip, tar or compressed tar there (round 4: extracted anywhere, under any name).
             A file in the licensed folders is refused whatever its size (an empty file is not). In the MPI folder
             (round 5, ruling 1: a folder _ROOT_MEMBER_RULE marks 'every', decided on the canonical path) every member
             of a .npz, zip, tar or compressed tar is refused whatever its size or ratio, except a 0-byte member (it
             carries no data; its sha256 is every empty file's). Elsewhere a member shorter than MEMBER_MIN_BYTES, or
             one packed below 1/MEMBER_MAX_RATIO of its size (a scalar, an all-true mask, a constant), is recorded
             but not refused: such bytes can equal an unrelated file's. A .npz member is packed by zlib (level 1); a
             zip member as the zip stores it (its compressed size); a tar member is stored whole in the tar (a ratio
             of 1), so only its size frees it. A known limit, accepted by the coordinator (F3): 65 small
             parting-fill members of 13 real grooms (part__pts, part__a_bary, part__a_idx, part__a_loc, part__a_tix,
             part__r_bary, part__r_tri; 82,632 bytes in all, each under 4,096) are free; the groom files that hold
             them are refused by sha and by name.
  by name    in every lane (these rules are code, so no list can admit them):
             - scalp.ply, smplx_base.ply, DiffLocks' raw strand files and the FLAME model files (RAW_NAMES);
             - a .ply whose name holds 'scalp' or 'smpl';
             - a DiffLocks source id (cNNNN_sN_base_N_idx_N) anywhere in the path;
             - the raw DiffLocks and MPI folders (RAW_DIRS, base_N_idx_N, difflocks_dataset*);
             - a name that holds 'difflocks', 'smpl' or 'famos'. A code or text file is exempt by its own name
               (CODE_EXT; repo code is named after what it handles) but not by its folders, and not when a data
               extension (DATA_EXT) comes before its code extension (x.npz.txt).
             From the list: the file name of every listed file. In lane b these include the hair library's DiffLocks
             styles, <style>.npz and <style>.json.
  by source  a 'local' path inside LICENSED_ROOTS (DiffLocks' and MPI's folders on D:), with or without its links
             resolved.
  unchecked  - an entry with no valid sha256 or with an 'error';
             - an archive, or a .npz with array names, whose members are not listed;
             - bytes this guard cannot open, a polyglot, data after the end of a tar, a zip directory or an archive
               inside a plain file, or an archive in a zip's or gzip's own bytes (see above);
             - a link or special member inside an archive.
Names are compared after Unicode NFKC, without format characters (category Cf: zero-width spaces and joiners, the BOM,
bidi controls) and the other invisible code points (variation selectors, fillers), and case-folded (D: is NTFS, so
case-insensitive). '\\' is read as '/'. Every file and folder name is matched as written less trailing transfer
suffixes (.part, .tmp, ...) and trailing dots and spaces (which Windows drops), and also as the name it copies:
less backup suffixes (.bak, .orig, .old, ..., a numeric .N, .~N~), copy markers (' (1)', ' - Copy', ' copy 2',
' (copy)', a leading 'Copy of ') and rsync's temporary '.name.XXXXXX' form.
manifest_from_paths() reads and lists nothing inside LICENSED_ROOTS or PRIVATE_DIRS, or in a folder named in
PRIVATE_NAMES, and it walks no folder that holds a private folder. A path written inside a private folder is refused
with no file system access; a symbolic link is resolved (metadata only) before its target is judged. The staleness
check lists the licensed folders at every check (names, sizes and mtimes; it opens no file there), and neither it nor
the build enters a folder named in PRIVATE_NAMES or a private folder: such a path is skipped by its name before
anything in it, or it, is touched. The list, its pin, the hair library manifest, JSON manifests and upload plans are
read only when they are regular files of at most MAX_TEXT bytes (a FIFO or a device never blocks the guard).

THE LIST (LIST_PATH; JSON, format chargen_licence_list_v3) is built, never written by hand. build_list(lane) reads the
hair library's manifest, MANIFEST (mh_hair2/styles2.json). There, params.source.kind 'difflocks' means DiffLocks-NC,
and 'coil' and 'p1' mean own. Then it reads the named paths below, and the licensed folders; it lists no other folder:
    every style        <STORE>/<style>.json. Its style, kind and source must agree with the manifest.
    DiffLocks style    difflocks_groom (lane b only): <STORE>/<style>.npz and <style>.json.
                       difflocks_source (both lanes; converted strands, never a groom): <PACK_DIR>/<source>.npz,
                       <CONVERTED_DIR>/<cNNNN>/<source>.npz and <source>_full256.npz, when present.
    raw MPI            raw_mpi: <dir>/scalp.ply and <dir>/smplx_base.ply for each of BODY_DIRS. At least one copy of
                       each must exist; every copy found is hashed.
    licensed folders   roots (both lanes; F2, the coordinator's round-2 ruling): every file in LICENSED_ROOTS (D:'s
                       DiffLocks and MPI folders), found by walking them, the files the manifest does not name too
                       (h1_dumps, persist_bench_cache, ...). Links are not followed. A folder named in PRIVATE_NAMES
                       (nersemble_data) or inside a private folder is pruned unentered; its path is recorded.
ARCHIVE MEMBERS (round 4): in the licensed folders, the members of every .npz, zip, tar and tar compressed with gzip,
bzip2 or xz (known by its bytes; by its name when the bytes are no archive) are listed: every regular file in it, read
in place with the standard library (nothing is extracted), with its name, size, sha256 and whether the member rule
refuses it. Folder members are skipped. Known limits (the coordinator's round-4 ruling): a 7z file (and any container
this guard cannot open, or a polyglot) is hashed whole; a nested archive (an archive inside a listed one) is listed by
its own sha256 only, one level deep, so its own members are not; a compressed file that holds no tar (a plain .gz, .bz2
or .xz) is hashed whole. Member names (round 5, ruling 2): a .npz member's name (its array key) is recorded as it is;
a member of a zip, tar or compressed tar, a nested archive among them, is recorded by the sha256 hex of its UTF-8 name
(_member_name), since NoW's member paths hold subject folder names and the list goes into the private repo. The guard
refuses by content sha256, so it needs no names. Nothing prints such a name in plain: a BuildError names the member
by that hex, and leaves out the reader's own message (zipfile quotes member names). built.member_rule records both
rules.
The build stops (BuildError) on an unknown kind, a sidecar that disagrees, a required file that is missing or empty,
a .npz (listed, or in the licensed folders) that is not a readable zip, an archive in the licensed folders that cannot
be read (corrupt or truncated, with data after a tar's end, or with a member whose size differs from the one its
archive records), an encrypted member, a link, device or other special member in an archive, an optional path that
exists but is not a regular file, a licensed folder that is missing or cannot be listed, a link, FIFO, socket or
device in one, or a change in them while the list is built. Every entry records the file's path, size, mtime_ns and
sha256; a .npz entry also records its members (name, size, sha256 and whether the guard refuses it). The list records
difflocks_styles, the manifest's {DiffLocks style: source id}; absent, the optional paths (sources, body_data copies)
that did not exist; and roots: the licensed folders (paths), what was pruned in them, and every regular file in them
(files: path, size, mtime_ns, sha256, an archive's members). The names of root files are not name rules (a README or
LICENSE there must not refuse an own file of that name); their bytes are refused by sha. The list's entries_sha256 is
a hash over its format, lane, difflocks_styles, entries, absent and roots. A build reads every file once (about 20 GB
in the licensed folders on D:): it is hashed as it is read, an archive's members on the way (a zip in member order,
its directory twice). The list is committed, so it holds no home path (round 3): the hair library's manifest is
recorded relative to the repository (built.manifest.path mh_hair2/styles2.json, with its sha256), the data paths are
/data/... paths, and write_list refuses (BuildError) to write a list in which any string holds '/home/' or starts
with the repository root (ROOT).

THE PIN (PIN_PATH, frozen/licence_list.json.sha256: one sha256sum line) is the sha256 of the adopted list file.
check_bundle(), require_clean(), `check` and `show` refuse every bundle when the list file is not the pinned one,
unless the caller pins it instead (expect_sha256, --list-sha256). build never writes the pin. The coordinator writes it
when it adopts a list: in frozen/, `sha256sum licence_list.json > licence_list.json.sha256`, after `show --list FILE
--list-sha256 SHA` passes. So under TS08's `check --put LOCAL BOX_PATH` an edited list with its entries_sha256 redone,
or a lane-a list in place of the adopted lane-b one, refuses every bundle.

FAIL CLOSED: the list refuses EVERY bundle, the empty one included, when it is
  - missing, unreadable, not a regular file, or not UTF-8 JSON;
  - not the pinned file: the pin at PIN_PATH is missing, unreadable or another sha256, or the caller's pin differs;
  - of another format (a v1 or v2 list included) or lane, or edited without redoing entries_sha256;
  - without both raw_mpi files, or, in lane b, without a groom pair for each DiffLocks style; or with a .npz entry
    without its members, or without the listing of the licensed folders;
  - OUT OF DATE: the hair library manifest (read at every check) cannot be read or classified, or names a DiffLocks
    style the list does not carry with that source id; or a listed file that exists now has changed: when its size
    or mtime_ns differs from the list's, it is hashed again, and a sha256 that differs makes the list out of date
    (a re-baked groom of the same size included); or a path in absent exists now; or (F2) the list was built
    for other licensed folders than LICENSED_ROOTS, or a file in them is new, removed, or has another size or
    mtime_ns than the listing (a touch included; nothing there is hashed at a check), or a link, FIFO, socket or
    device is there. A licensed folder that does not exist now, and a listed file outside them that is missing now
    (a box, D: not mounted), are not compared. An out-of-date refusal names the rebuild command (REBUILD).

U3 (a) puts DiffLocks-derived groom files on boxes, purged and the box destroyed after each run, with no raw MPI file
on a box. Under U3 (a) only data changes: `build --lane a` writes a list without the difflocks_groom entries, and the
coordinator pins it. The code stays, with its raw name rules and the raw_mpi entries every list must carry. So
scalp.ply and smplx_base.ply are still refused by name and by sha, and so are the converted DiffLocks strands, every
file in the licensed folders and their members. U3 (c) (smplx_base.ply on boxes) would need a code change and a
ruling.

    python3 -I -B serverlib/licence_guard.py check [--list L] [--list-sha256 SHA] [--hair-manifest M] [--json OUT]
            (--put LOCAL BOX_PATH | --path LOCAL | --manifest BUNDLE.json | --parts-tsv TSV) ...
        exit 0 clean, 4 refused (the reasons are printed), 2 usage; a caller uploads only on exit 0 (any other
        status, 1 for an unexpected error included, means do not upload)
    python3 -I -B serverlib/licence_guard.py build --lane b|a (--out FILE [--replace] | --plan) [--hair-manifest M]
            [--store D] [--body-dir D]... [--pack-dir D] [--converted-dir D]          ('' leaves pack or converted out)
        exit 0, 3 BuildError, 2 usage; --plan reads the JSON files, lists the licensed folders (metadata only) and
        prints what it would hash
    python3 -I -B serverlib/licence_guard.py show [--list L] [--list-sha256 SHA] [--hair-manifest M]
        exit 0, 4 the list is refused
Tests: proto/tests/test_licence_guard.py (fixtures only, with mutants).
"""
import argparse
import bz2
import collections
import gzip
import hashlib
import io
import json
import lzma
import os
import re
import stat
import struct
import sys
import tarfile
import tempfile
import unicodedata
import zipfile
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
PRIM = os.path.dirname(HERE)                          # design/primitives
ROOT = os.path.dirname(os.path.dirname(PRIM))         # the repository

# Module path globals. The tests point every one of them at their own temp dir and assert it (PATH_GLOBALS).
LIST_PATH = os.path.join(PRIM, 'frozen', 'licence_list.json')       # the adopted list; absent: every bundle refused
PIN_PATH = os.path.join(PRIM, 'frozen', 'licence_list.json.sha256')  # its sha256 (the coordinator writes it)
MANIFEST = os.path.join(ROOT, 'mh_hair2', 'styles2.json')           # the hair library (28 styles, 18 DiffLocks)
STORE = '/data/chargen_data/metahuman/hair2_work/store'             # <style>.npz + <style>.json
BODY_DIRS = ('/data/chargen_data/difflocks/converted_h0/body_data',
             '/data/chargen_data/difflocks/extracted/difflocks_dataset/body_data')
PACK_DIR = '/data/chargen_data/difflocks/h1_pack'                   # h1/pack_styles.py: <source>.npz
CONVERTED_DIR = '/data/chargen_data/difflocks/converted_h0'         # H0: <cNNNN>/<source>.npz, <source>_full256.npz
LICENSED_ROOTS = ('/data/chargen_data/difflocks', '/data/chargen_data/mpi')   # never a box source, in any lane
# The member rule of each licensed folder (round 5, ruling 1), decided on the canonical path (_every_member): 'every'
# refuses every archive member with data in it, whatever its size or ratio (MPI data never reaches a box); a folder not
# named here keeps MEMBER_MIN_BYTES and MEMBER_MAX_RATIO. Private: the tests set it on their fixture folders.
_ROOT_MEMBER_RULE = {'/data/chargen_data/mpi': 'every'}
PRIVATE_DIRS = ('/data/other_private', '~/private/other_project', '~/.config', '~/.ssh', '~/.local/state')
PRIVATE_NAMES = ('nersemble_data',)                                   # a folder of this name, wherever it is
SPOOL_DIR = None                                                      # nested zips are spooled here (None: tempfile's)
PATH_GLOBALS = ('LIST_PATH', 'PIN_PATH', 'MANIFEST', 'STORE', 'BODY_DIRS', 'PACK_DIR', 'CONVERTED_DIR',
                'LICENSED_ROOTS', 'PRIVATE_DIRS', 'SPOOL_DIR')

FORMAT = 'chargen_licence_list_v3'
LANES = ('a', 'b')
CLASSES = ('raw_mpi', 'difflocks_source', 'difflocks_groom')
LANE_CLASSES = {'b': frozenset(CLASSES), 'a': frozenset(('raw_mpi', 'difflocks_source'))}
RULINGS = {
    'b': 'C19 (b1), the coordinator, 14 Nov 2026, in force while U3 is unanswered: no DiffLocks style, ICP '
         'scalp.ply or smplx_base.ply goes on any box; F14 (13 Nov): the MPI data (NoW, FLAME, FaMoS) stays on the '
         'laptop',
    'a': 'U3 (a), only once the user has chosen it: DiffLocks-derived groom files may go on rented boxes, purged and '
         'the box destroyed after each run; no raw MPI file goes on a box (the scalp transfer is precomputed on the '
         'laptop)'}
LIST_KEYS = frozenset(('format', 'lane', 'ruling', 'difflocks_styles', 'entries', 'absent', 'roots', 'built',
                       'entries_sha256'))
HASHED = ('format', 'lane', 'difflocks_styles', 'entries', 'absent', 'roots')
ENTRY_KEYS = frozenset(('class', 'name', 'sha256', 'size', 'mtime_ns', 'path', 'style', 'source', 'role', 'members'))
MEMBER_KEYS = frozenset(('name', 'size', 'sha256', 'refused'))
ROOTS_KEYS = frozenset(('paths', 'pruned', 'files'))             # the listing of the licensed folders (F2)
ROOT_FILE_KEYS = frozenset(('path', 'size', 'mtime_ns', 'sha256', 'members'))
MEMBER_MIN_BYTES = 4096             # a shorter .npz member (a scalar, a name, a few numbers) is recorded, not refused
MEMBER_MAX_RATIO = 64               # nor one that zlib level 1 packs below 1/64 of its size (a constant, a mask)
_HOME_MARK = '/home/'               # a committed list holds no home path: write_list refuses a string holding it
REBUILD = ('the rebuild command: python3 -I -B design/primitives/serverlib/licence_guard.py build --lane {lane} --out '
           'FILE --replace; the coordinator pins FILE once show --list FILE --list-sha256 SHA passes')
KINDS = {'difflocks': 'DiffLocks-NC', 'coil': 'own (coilgen)', 'p1': 'own (P1 twists and braids)'}
RAW_MPI_REQUIRED = ('scalp.ply', 'smplx_base.ply')

# Name rules of every lane. Folder and file names are normalised first (_norm, _forms).
RAW_NAMES = frozenset((
    'scalp.ply', 'smplx_base.ply',                                            # DiffLocks body_data (SMPL-X, MPI-IS)
    'full_strands.npz', 'guide_strands.npz', 'interpolated_strands.npz',      # DiffLocks' raw strand files
    'generic_model.pkl', 'flame2023.pkl', 'flame2023_no_jaw.pkl',
    'flame_masks.pkl', 'flame_texture.npz', 'flame_static_embedding.pkl', 'flame_dynamic_embedding.npy'))   # FLAME
RAW_DIRS = frozenset(('body_data', 'generated_hairstyles', 'difflocks', 'mpi', 'now', 'now_dataset', 'now_evaluation',
                      'famos', 'smpl', 'smplx', 'smpl-x', 'smpl_x', 'flame2017', 'flame2019', 'flame2020', 'flame2023'))
RAW_DIR_PREFIXES = ('difflocks_dataset',)
RAW_DIR_RE = re.compile(r'base_\d+_idx_\d+')                 # a raw DiffLocks style folder (fullmatch)
SOURCE_ID_RE = re.compile(r'c\d{4}_s\d+_base_\d+_idx_\d+')    # a DiffLocks source id (search)
DATA_WORDS = ('difflocks', 'smpl', 'famos')
PLY_WORDS = ('scalp', 'smpl')
CODE_EXT = ('.py', '.sh', '.md', '.txt', '.rst', '.patch', '.diff', '.cfg', '.toml', '.ini', '.yml', '.yaml')
DATA_EXT = ('.npz', '.npy', '.pkl', '.pickle', '.ply', '.obj', '.fbx', '.abc', '.usd', '.usdc', '.usdz', '.bin', '.h5',
            '.hdf5', '.mat', '.pt', '.pth', '.ckpt', '.safetensors', '.json', '.tar', '.tgz', '.gz', '.zip', '.7z',
            '.xz', '.bz2', '.zst')
TRANSFER_SUFFIXES = ('.part', '.tmp', '.partial', '.incomplete', '.download', '.crdownload', '~')
BACKUP_SUFFIXES = ('.bak', '.orig', '.old', '.backup', '.save', '.sav', '.prev')
_NUM_SUFFIX = re.compile(r'(?<=.)\.(?:\d+|~\d+~?)$')        # .1, .~1~ (and .~1 once '~' is gone)
_COPY_MARK = re.compile(r'(?: - copy(?: \(\d+\))?| ?\(\d+\)| copy(?: \d+)?| \((?:copy|another copy|\d+(?:st|nd|rd|th) '
                        r'copy)\))(?=\.|$)')
_COPY_PREFIX = re.compile(r'^copy (?:\(\d+\) )?of (?=.)')
_RSYNC_TMP = re.compile(r'\.(.+)\.[a-z0-9]{6}')

# Archives
TAR_EXT = ('.tar', '.tgz', '.tar.gz', '.tbz', '.tbz2', '.tar.bz2', '.txz', '.tar.xz')
ZIP_EXT = ('.zip', '.whl', '.jar', '.egg')
NPZ_EXT = ('.npz',)                 # a zip: hashed whole, its members hashed, its array names checked
ONE_EXT = (('.tgz', 'gz', '.tar'), ('.tbz2', 'bz2', '.tar'), ('.tbz', 'bz2', '.tar'), ('.txz', 'xz', '.tar'),
           ('.gz', 'gz', ''), ('.bz2', 'bz2', ''), ('.xz', 'xz', ''), ('.lzma', 'xz', ''))
NO_OPEN_EXT = ('.7z', '.rar', '.zst', '.zstd', '.tzst', '.lz4', '.lz', '.lzo', '.z', '.cab', '.iso', '.dmg', '.cpio',
               '.deb', '.rpm', '.arj', '.a', '.ar', '.xar', '.squashfs', '.sqsh')
LEAF_EXT = ('.pt', '.pth', '.ckpt', '.safetensors', '.keras', '.task', '.blend', '.docx', '.xlsx', '.pptx', '.odt')
NOOPEN_MAGIC = (                    # containers this guard cannot open, by their first bytes (any name): refused
    b"7z\xbc\xaf'\x1c",             # 7-Zip
    b'Rar!',                        # RAR 4 and 5
    b'\x28\xb5\x2f\xfd',            # zstd
    b'\x04\x22\x4d\x18',            # lz4 frame
    b'\x02\x21\x4c\x18',            # lz4 legacy
    b'070701', b'070702',           # cpio newc and crc
    b'070707',                      # cpio odc
    b'\xc7\x71', b'\x71\xc7',       # cpio binary (0x71c7 in either byte order)
    b'!<arch>\n', b'!<thin>\n',     # ar (a .deb, a static library)
    b'\x1f\x9d',                    # compress (.Z)
    b'\x1f\x1e', b'\x1f\xa0',       # pack and LZH (gzip -d reads both)
    b'LZIP',                        # lzip
    b'\x89LZO\x00\r\n\x1a\n',       # lzop
    b'MSCF',                        # cab
    b'xar!',                        # xar
    b'\xed\xab\xee\xdb',            # rpm
    b'hsqs', b'sqsh',               # squashfs
    b'\xff\x06\x00\x00sNaPpY',      # snappy framed
)
SFX_MAGIC = (b"7z\xbc\xaf'\x1c", b'Rar!\x1a\x07')    # 7-Zip and unrar search a whole file for these
_CPIO_HEADER = re.compile(rb'07070(?:[12][0-9A-Fa-f]{104}|7[0-7]{70})')     # GNU cpio skips leading junk to one
NO_OPEN = ('bytes of an archive this guard cannot open (7z, rar, zstd, lz4, cpio, ar, ...): unpack it and stage the '
           'files')
POLYGLOT = 'bytes that are a tar and another kind of archive at once (a polyglot): unpack it and stage the files'
ZIP_VIEW = ('a zip directory at the end of a file that is not a zip at its start (a self-extracting zip or a polyglot; '
            'zip tools open it): unpack it and stage the files')
MAX_DEPTH = 6                       # archive and compression layers
SPOOL_MEM = 64 << 20
SPOOL_MAX = 2 << 30                 # a nested zip larger than this is refused
CHUNK = 1 << 20
HEAD = 512
TAIL = 1 << 17                      # the last bytes of every stream kept: zip directory and tar end checks
MAX_TEXT = 64 << 20                 # the list, the hair manifest, a JSON manifest, an upload plan or its file list
EMPTY_SHA256 = hashlib.sha256(b'').hexdigest()
_SHA = re.compile(r'[0-9a-f]{64}')
_KEY = re.compile(r'[a-z0-9][a-z0-9_]*')
_PIN = re.compile(r'([0-9a-f]{64})(?:[ \t]+\*?[^\r\n]*)?\r?\n?')
_EOCD = b'PK\x05\x06'


class LicenceListError(Exception):
    """The pinned list cannot be used, so every bundle is refused (fail closed)."""


class BuildError(Exception):
    """The list cannot be built from the hair library's manifest and the named paths as they stand."""


class NotRegularFile(OSError):
    """A file the guard reads whole (list, manifest, upload plan) that is a folder, FIFO, socket or device."""


class FileTooLarge(OSError):
    """A file the guard reads whole that is larger than MAX_TEXT."""


class LicenceRefusal(Exception):
    """require_clean(): the bundle was refused; .verdict holds check_bundle()'s verdict."""

    def __init__(self, verdict):
        self.verdict = verdict
        rows = verdict.get('refused') or []
        head = '; '.join(f"{r['path']}: {r['why'][0]}" for r in rows[:3])
        super().__init__(f'licence guard refused the bundle ({len(rows)} refused): {head}')


class Deny:
    """What one valid list refuses, on top of this module's own name rules."""

    def __init__(self, lane, path, file_sha256, entries_sha):
        self.lane, self.path, self.file_sha256, self.entries_sha256 = lane, path, file_sha256, entries_sha
        self.sha, self.names, self.counts, self.styles = {}, {}, {}, {}
        self.files = []                 # (path, size, mtime_ns, sha256, label) of every entry, for the staleness check
        self.absent = []                # optional paths that did not exist at the build (they must not appear)
        self.roots, self.pruned = [], []    # the licensed folders the list was built from; what was pruned in them
        self.root_files = {}            # path -> (size, mtime_ns) of every file in them, for the staleness check
        self.members, self.root_members, self.pinned_by = 0, 0, None     # refused .npz members: entries, folders

    def summary(self):
        return {'path': self.path, 'sha256': self.file_sha256, 'pinned_by': self.pinned_by,
                'entries_sha256': self.entries_sha256, 'lane': self.lane, 'entries': sum(self.counts.values()),
                'by_class': dict(sorted(self.counts.items())), 'difflocks_styles': len(self.styles),
                'shas': len(self.sha), 'member_shas': self.members, 'names': len(self.names),
                'absent': len(self.absent), 'licensed_folders': list(self.roots),
                'licensed_files': len(self.root_files), 'licensed_member_shas': self.root_members,
                'pruned': len(self.pruned)}


# ------------------------------------------------------------------------------------------------------------ names
def _ignorable(c):
    """A format character (Unicode category Cf) or another invisible default-ignorable code point."""
    o = ord(c)
    return (unicodedata.category(c) == 'Cf' or 0xFE00 <= o <= 0xFE0F or 0xE0100 <= o <= 0xE01EF
            or 0x180B <= o <= 0x180F or o in (0x034F, 0x115F, 0x1160, 0x17B4, 0x17B5, 0x3164, 0xFFA0))


def _norm(name):
    s = unicodedata.normalize('NFKC', str(name))
    if not s.isascii():
        s = ''.join(c for c in s if not _ignorable(c))
    return s.casefold().replace('\\', '/')


def _strip(base):
    """base without trailing transfer suffixes (.part, ...) and without the trailing dots and spaces Windows drops."""
    changed = True
    while changed:
        changed = False
        bare = base.rstrip('. ')
        if bare and bare != base:
            base, changed = bare, True
        for suf in TRANSFER_SUFFIXES:
            if base.endswith(suf) and len(base) > len(suf):
                base, changed = base[:-len(suf)], True
    return base


def _canon(base):
    """base as the name it copies: less _strip()'s suffixes, a backup suffix (.bak, ..., a numeric .N, .~N~), copy
    markers before an extension or at the end (' (1)', ' - copy', ' copy 2', ' (copy)'), a leading 'copy of ' and
    rsync's temporary '.name.xxxxxx' form, repeated until nothing changes; a name that would be left empty is kept."""
    while True:
        b = _strip(base)
        for suf in BACKUP_SUFFIXES:
            if b.endswith(suf) and len(b) > len(suf):
                b = b[:-len(suf)]
                break
        b = _NUM_SUFFIX.sub('', b)
        m = _RSYNC_TMP.fullmatch(b)
        if m:
            b = m.group(1)
        b = _COPY_MARK.sub('', _COPY_PREFIX.sub('', b))
        if b == base or not b.strip('. '):
            return base
        base = b


def _forms(part):
    """A normalised file or folder name as written (_strip) and as the name it copies (_canon); one form if equal."""
    a, b = _strip(part), _canon(part)
    return (a,) if a == b else (a, b)


def _parts(name):
    return [p for p in _norm(name).split('/') if p not in ('', '.')]


def _base(name):
    """The file name as the name it copies (normalised), for the name tests of archives and .npz files."""
    parts = _parts(name)
    return _canon(parts[-1]) if parts else ''


def _is_code(base):
    return base.endswith(CODE_EXT) and not any(d + '.' in base for d in DATA_EXT)


def _name_reasons(name, deny):
    """The name rules that name trips, each given by the rule's own pattern (round 6): a reason never quotes name's
    own parts (a member's path, a folder), only what the rule matched: a RAW_NAMES or RAW_DIRS name, a listed name,
    a word, a folder prefix, a pattern."""
    parts = _parts(name)
    why = []

    def add(w):
        if w not in why:
            why.append(w)
    for base in _forms(parts[-1]) if parts else ():
        if not base:
            continue
        if base in RAW_NAMES:                               # the rule's pattern is the name itself
            add(f'name {base}: a raw DiffLocks / MPI file (refused in every lane)')
        for w in PLY_WORDS:
            if base.endswith('.ply') and w in base:
                add(f'name *{w}*.ply: a scalp or SMPL mesh (refused in every lane)')
        if not _is_code(base):
            for w in DATA_WORDS:
                if w in base:
                    add(f'name holds {w!r}: DiffLocks / MPI data (refused in every lane)')
        if SOURCE_ID_RE.search(base):
            add(f'name holds a DiffLocks source id ({SOURCE_ID_RE.pattern}; refused in every lane)')
        label = deny.names.get(base)
        if label is not None:                               # a listed name: the rule's pattern is the name itself
            add(f'name {base} is on the licence list ({label})')
    for d in parts[:-1]:
        for p in _forms(d):
            if p in RAW_DIRS:
                add(f'folder {p}: a raw DiffLocks / MPI data folder (refused in every lane)')
            for pre in RAW_DIR_PREFIXES:
                if p.startswith(pre):
                    add(f'folder {pre}*: a raw DiffLocks / MPI data folder (refused in every lane)')
            if RAW_DIR_RE.fullmatch(p):
                add(f'folder {RAW_DIR_RE.pattern}: a raw DiffLocks / MPI data folder (refused in every lane)')
            for w in DATA_WORDS:
                if w in p:
                    add(f'folder holds {w!r}: DiffLocks / MPI data (refused in every lane)')
            if SOURCE_ID_RE.search(p):
                add(f'folder holds a DiffLocks source id ({SOURCE_ID_RE.pattern}; refused in every lane)')
    return why


def _cf(path):
    return _norm(path).rstrip('/')


def _abs_cf(path):
    return _cf(os.path.abspath(os.path.expanduser(path)))


def _real_cf(path):
    return _cf(os.path.realpath(os.path.expanduser(path)))


def _under(p, q):
    return p == q or p.startswith(q + '/')


_ROOT_FORMS = {}


def _root_forms(r):
    """The absolute and the resolved form of one configured root, case-folded; computed once per root."""
    if r not in _ROOT_FORMS:
        _ROOT_FORMS[r] = (_abs_cf(r), _real_cf(r))
    return _ROOT_FORMS[r]


def _inside(path, roots, real=None):
    """The first root that holds path: both made absolute, with and without their links resolved (real: path's resolved
    form when the caller has it), compared after case folding."""
    ps = (_abs_cf(path), _cf(real) if real else _real_cf(path))
    for r in roots:
        if any(_under(p, q) for p in ps for q in _root_forms(r)):
            return r
    return None


def _root_reasons(local, real=None):
    r = _inside(local, LICENSED_ROOTS, real)
    return [f'local source inside {r} (DiffLocks / MPI data; refused in every lane)'] if r else []


def _private_reason(path, walk):
    """Why the absolute path must not be read (or, walk, listed). No file system access: the private folders are
    compared as written, never resolved or touched."""
    p = _cf(path)
    for q in PRIVATE_DIRS:
        qq = _abs_cf(q)
        if _under(p, qq):
            return f'inside a private folder ({q}): not read'
        if walk and _under(qq, p):
            return f'the folder holds a private folder ({q}): never walked'
    names = {_norm(n) for n in PRIVATE_NAMES}
    for part in p.split('/'):
        if part in names:
            return f'inside a private folder named {part}: not read'
    return None


def _is_archive_name(name):
    return _base(name).endswith(TAR_EXT + ZIP_EXT + NPZ_EXT + NO_OPEN_EXT + tuple(e for e, _k, _r in ONE_EXT))


# ------------------------------------------------------------------------------------------------------------ the list
def _sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def _read_small(path, cap=None):
    """All bytes of a regular file of at most cap (MAX_TEXT) bytes. It opens without blocking and checks the opened
    file, so a FIFO, a socket, a device or a folder raises NotRegularFile at once; a larger file raises FileTooLarge."""
    cap = MAX_TEXT if cap is None else cap
    fd = os.open(path, os.O_RDONLY | getattr(os, 'O_NONBLOCK', 0) | getattr(os, 'O_CLOEXEC', 0))
    with os.fdopen(fd, 'rb') as f:
        if not stat.S_ISREG(os.fstat(f.fileno()).st_mode):
            raise NotRegularFile(f'{path}: not a regular file')
        data = f.read(cap + 1)
    if len(data) > cap:
        raise FileTooLarge(f'{path}: larger than {cap} bytes')
    return data


def _sha_path(path):
    """(sha256, bytes read) of one file, read in CHUNK pieces (the staleness check; the build reads with _Pass)."""
    h, n = hashlib.sha256(), 0
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(CHUNK), b''):
            h.update(b)
            n += len(b)
    return h.hexdigest(), n


def entries_sha256(obj):
    """sha256 over the list's format, lane, difflocks_styles, entries, absent and roots (canonical JSON): an edit that
    does not redo it is refused. Anyone can redo it, so the pin (PIN_PATH) is what fixes the adopted list."""
    core = {k: obj.get(k) for k in HASHED}
    return _sha_bytes(json.dumps(core, sort_keys=True, separators=(',', ':'), ensure_ascii=True).encode('ascii'))


def read_pin(path=None):
    """The sha256 the adopted list file must have: the pin file's one sha256sum line ('<64 hex>  licence_list.json').
    Missing, unreadable or malformed: LicenceListError (every bundle refused)."""
    path = PIN_PATH if path is None else path
    try:
        data = _read_small(path, 4096)
    except (OSError, ValueError, TypeError) as e:
        raise LicenceListError(f'no pin at {path} ({type(e).__name__}): the coordinator writes it when it adopts a '
                               'list (or the caller passes --list-sha256)') from None
    m = _PIN.fullmatch(data.decode('ascii', 'replace'))
    if m is None:
        raise LicenceListError(f'{path}: not a pin (one sha256sum line: 64 lowercase hex, then the file name)')
    return m.group(1)


def _members_of(what, e, base, label, d, root=False):
    """Validate the members of one listed file, load the refused ones and return how many. Every listed .npz carries
    them and no other entry does. root (a file in the licensed folders): a .npz there may be a zip with no members,
    and any other file there may carry them too (round 4: the build lists an archive's members by its bytes). The
    members of a file that is not a .npz are named by the sha256 hex of their names (round 5, ruling 2); a refused
    member's label (check prints it) names a .npz member that is no array key by its name's hex too (round 6)."""
    members = e.get('members')
    if not base.endswith(NPZ_EXT):
        if members is None:
            return 0
        if not root:
            raise LicenceListError(f'{what}: members on a file that is not a .npz')
    elif not isinstance(members, list) or not (members or root):
        raise LicenceListError(f'{what}: a listed .npz without its members (format v3 records every member)')
    if not isinstance(members, list):
        raise LicenceListError(f'{what}: members is not a list')
    n = 0
    for j, m in enumerate(members):
        if not isinstance(m, dict) or set(m) != MEMBER_KEYS:
            raise LicenceListError(f'{what} member {j}: not a member object')
        mn, msha, msize, refused = m['name'], m['sha256'], m['size'], m['refused']
        if not (isinstance(mn, str) and mn and type(msize) is int and msize >= 0 and type(refused) is bool
                and isinstance(msha, str) and _SHA.fullmatch(msha)):
            raise LicenceListError(f'{what} member {j}: needs a name, a size, a sha256 and refused (true or false)')
        if not base.endswith(NPZ_EXT) and not _SHA.fullmatch(mn):
            raise LicenceListError(f'{what} member {j}: an archive member that is not a .npz array must be named by '
                                   'the sha256 hex of its name (round 5)')
        if refused:
            if msha == EMPTY_SHA256:
                raise LicenceListError(f'{what} member {j}: the sha256 of an empty file cannot be refused')
            shown = mn if not base.endswith(NPZ_EXT) or _array_key(mn) else _member_name(mn)
            d.sha.setdefault(msha, f'member {shown} of {label}')
            n += 1
    return n


def _within(p, tops):
    """True when the absolute path p lies strictly inside one of the absolute folders tops (as written)."""
    return any(p.startswith(t.rstrip('/') + '/') for t in tops)


def _roots_of(roots, d):
    """Validate the list's listing of the licensed folders (F2) and load what it refuses: the sha256 of every
    non-empty file there, whatever its size, and the refused members of each archive (a .npz, a zip, a tar or a
    compressed tar; the member rule). Their names are not loaded (a README or LICENSE there must not refuse an own
    file of that name)."""
    if not isinstance(roots, dict) or set(roots) != ROOTS_KEYS:
        raise LicenceListError('no roots listing (format v3 records every file in the licensed folders)')
    paths, pruned, files = roots['paths'], roots['pruned'], roots['files']
    if not (isinstance(paths, list) and paths and all(isinstance(p, str) and os.path.isabs(p) for p in paths)):
        raise LicenceListError('roots.paths is not a list of the absolute licensed folders')
    if not (isinstance(pruned, list) and all(isinstance(p, str) and _within(p, paths) for p in pruned)):
        raise LicenceListError('roots.pruned is not a list of paths inside the licensed folders')
    if not isinstance(files, list):
        raise LicenceListError('roots.files is not a list')
    d.roots, d.pruned = list(paths), list(pruned)
    for i, f in enumerate(files):
        what = f'roots file {i}'
        if not isinstance(f, dict) or set(f) - ROOT_FILE_KEYS or not set(f) >= ROOT_FILE_KEYS - {'members'}:
            raise LicenceListError(f'{what} is not a file object')
        fp, fsize, fmtime, fsha = f['path'], f['size'], f['mtime_ns'], f['sha256']
        if not (isinstance(fp, str) and _within(fp, paths) and type(fsize) is int and fsize >= 0
                and type(fmtime) is int and fmtime >= 0 and isinstance(fsha, str) and _SHA.fullmatch(fsha)
                and (fsha == EMPTY_SHA256) == (fsize == 0)):
            raise LicenceListError(f'{what}: needs a path inside the licensed folders, its size, mtime_ns and sha256')
        if fp in d.root_files:
            raise LicenceListError(f'{what}: {fp[:120]} is listed twice')
        d.root_files[fp] = (fsize, fmtime)
        if fsize == 0:
            if 'members' in f:
                raise LicenceListError(f'{what}: members on an empty file')
            continue
        label = f'file {fp} in a licensed folder'
        d.root_members += _members_of(what, f, _strip(_norm(os.path.basename(fp))), label, d, root=True)
        d.sha.setdefault(fsha, label)


def _deny_from(obj, path, file_sha256):
    """Validate a list object (any doubt raises LicenceListError) and return what it refuses."""
    if not isinstance(obj, dict):
        raise LicenceListError('not a JSON object')
    extra = sorted(str(k) for k in set(obj) - LIST_KEYS)
    if extra:
        raise LicenceListError(f'unknown keys {extra}')
    if obj.get('format') != FORMAT:
        raise LicenceListError(f"format {str(obj.get('format'))[:40]!r} is not {FORMAT}")
    lane = obj.get('lane')
    if lane not in LANES:
        raise LicenceListError(f'lane {str(lane)[:10]!r} is not one of {LANES}')
    entries = obj.get('entries')
    if not isinstance(entries, list) or not entries:
        raise LicenceListError('no entries')
    got, want = entries_sha256(obj), obj.get('entries_sha256')
    if got != want:
        raise LicenceListError('entries_sha256 does not match the entries (edited or truncated)')
    styles = obj.get('difflocks_styles')
    if not isinstance(styles, dict) or not styles:
        raise LicenceListError('no difflocks_styles (the DiffLocks styles of the manifest it was built from)')
    for k, sid in styles.items():
        if not (isinstance(k, str) and _KEY.fullmatch(k) and isinstance(sid, str) and SOURCE_ID_RE.fullmatch(sid)):
            raise LicenceListError(f'difflocks_styles: {str(k)[:40]!r} -> {str(sid)[:40]!r} is not a style key and its '
                                   'DiffLocks source id')
    absent = obj.get('absent')
    if not isinstance(absent, list) or not all(isinstance(p, str) and os.path.isabs(p) for p in absent):
        raise LicenceListError('absent is not a list of absolute paths (the optional files the build did not find)')
    d = Deny(lane, path, file_sha256, got)
    d.styles = dict(styles)
    d.absent = list(absent)
    raw_names, grooms = set(), {}
    for i, e in enumerate(entries):
        if not isinstance(e, dict) or set(e) - ENTRY_KEYS:
            raise LicenceListError(f'entry {i} is not an entry object')
        cls, name, sha = e.get('class'), e.get('name'), e.get('sha256')
        if not isinstance(cls, str) or cls not in LANE_CLASSES[lane]:
            raise LicenceListError(f'entry {i}: class {str(cls)[:30]!r} does not belong in a lane-{lane} list')
        if not isinstance(name, str) or '/' in name or '\\' in name or _strip(_norm(name)) in ('', '.', '..'):
            raise LicenceListError(f'entry {i}: name {str(name)[:60]!r} is not a file name')
        if not isinstance(sha, str) or not _SHA.fullmatch(sha) or sha == EMPTY_SHA256:
            raise LicenceListError(f'entry {i}: sha256 {str(sha)[:20]!r} is not 64 lowercase hex of a non-empty file')
        fp, size, mtime = e.get('path'), e.get('size'), e.get('mtime_ns')
        if not (isinstance(fp, str) and os.path.isabs(fp) and type(size) is int and size > 0
                and type(mtime) is int and mtime >= 0):
            raise LicenceListError(f'entry {i}: needs the absolute path, size and mtime_ns of the file it was built '
                                   'from')
        base = _strip(_norm(name))
        if cls == 'raw_mpi':
            raw_names.add(base)
            label = f'raw MPI {base}'
        else:
            style, source = e.get('style'), e.get('source')
            if not isinstance(style, str) or style not in styles or source != styles[style]:
                raise LicenceListError(f'entry {i}: style {str(style)[:40]!r} with source {str(source)[:40]!r} is not '
                                       'one of difflocks_styles')
            label = f'{cls} of style {style} ({source})'
            if cls == 'difflocks_groom':
                grooms.setdefault(style, set()).add(base)
        d.members += _members_of(f'entry {i}', e, base, label, d)
        d.files.append((fp, size, mtime, sha, label))
        d.sha.setdefault(sha, label)
        for f in _forms(base):
            d.names.setdefault(f, label)
        d.counts[cls] = d.counts.get(cls, 0) + 1
    missing = [n for n in RAW_MPI_REQUIRED if n not in raw_names]
    if missing:
        raise LicenceListError(f'no raw_mpi entry for {missing} (every list keeps them)')
    if lane == 'b':
        if set(grooms) != set(styles):
            raise LicenceListError(f'lane b: DiffLocks styles without groom entries: '
                                   f'{sorted(set(styles) - set(grooms))[:4]}')
        for style, names in grooms.items():
            if names != {style + '.npz', style + '.json'}:
                raise LicenceListError(f'lane b: style {style} needs exactly its {style}.npz and {style}.json entries')
    _roots_of(obj.get('roots'), d)
    return d


def _source_of(spec):
    """(kind, source object) of one style in the manifest or a store sidecar."""
    params = spec.get('params') if isinstance(spec, dict) else None
    src = params.get('source') if isinstance(params, dict) else None
    src = src if isinstance(src, dict) else {}
    return src.get('kind'), src


def _json_named(path, what):
    try:
        data = _read_small(path)
    except (OSError, ValueError, TypeError) as e:
        raise BuildError(f'{what} {path}: cannot read ({type(e).__name__})') from None
    try:
        return json.loads(data.decode('utf-8')), _sha_bytes(data)
    except (UnicodeDecodeError, ValueError, RecursionError) as e:
        raise BuildError(f'{what} {path}: not UTF-8 JSON ({type(e).__name__})') from None


def _hair_styles(path):
    """({DiffLocks style: source id}, [own styles], manifest sha256, the styles object); raises BuildError on
    anything it cannot classify."""
    m, msha = _json_named(path, 'the hair library manifest')
    styles = m.get('styles') if isinstance(m, dict) else None
    if not isinstance(styles, dict) or not styles:
        raise BuildError(f'{path}: no styles object')
    dl, own = {}, []
    for key in sorted(styles):
        if not _KEY.fullmatch(key):
            raise BuildError(f'style key {key[:40]!r} is not a plain style name')
        kind, src = _source_of(styles[key])
        if not isinstance(kind, str) or kind not in KINDS:
            raise BuildError(f'style {key}: source kind {str(kind)[:30]!r} is not one this guard knows '
                             f'({sorted(KINDS)}), so it cannot tell whether the style is DiffLocks-derived')
        if kind != 'difflocks':
            own.append(key)
            continue
        sid = src.get('style')
        if not isinstance(sid, str) or not SOURCE_ID_RE.fullmatch(sid):
            raise BuildError(f'style {key}: source {str(sid)[:40]!r} is not a DiffLocks source id')
        dl[key] = sid
    return dl, own, msha, styles


def hair_style_kinds(path=None):
    """Public and read-only (chargen P16, additive): ({DiffLocks style: source id}, [own styles], the
    manifest's sha256) by this guard's own classification (_hair_styles) of path (default MANIFEST, read at call time);
    BuildError on a style it cannot classify."""
    dl, own, msha, _styles = _hair_styles(MANIFEST if path is None else path)
    return dict(dl), list(own), msha


def _file_changed(path, size, mtime_ns, sha):
    """Why the listed file at path is no longer the file the list hashed, or None. A missing file is not compared
    (a box, or D: not mounted). Same size and mtime_ns: unchanged. Otherwise it is hashed again, so a touch or a
    copy with the same bytes keeps the list current, and new bytes of any size make it stale."""
    try:
        st = os.stat(path)
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as e:
        return f'cannot stat {path} ({type(e).__name__})'
    if not stat.S_ISREG(st.st_mode):
        return f'{path} is not a regular file now'
    if st.st_size == size and st.st_mtime_ns == mtime_ns:
        return None
    try:
        now, _n = _sha_path(path)
    except OSError as e:
        return f'cannot read {path} ({type(e).__name__})'
    if now != sha:
        return f'{path} has changed since the list was built ({st.st_size} bytes, sha256 {now[:16]})'
    return None


def _walk_roots(roots):
    """Metadata only: (files, odd, pruned, missing) of the licensed folders. files maps the path of every regular file
    in them to (size, mtime_ns); odd lists (path, what) for a link, FIFO, socket or device there (links are never
    followed); pruned lists the paths not entered, a folder named in PRIVATE_NAMES or inside a private folder, skipped
    by name before it or anything in it is touched; missing lists the folders that do not exist."""
    files, odd, pruned, missing = {}, [], [], []
    for r in roots:
        top = os.path.abspath(os.path.expanduser(r))
        if _private_reason(top, walk=False):
            pruned.append(top)
            continue
        try:
            st = os.lstat(top)
        except FileNotFoundError:
            missing.append(top)
            continue
        if not stat.S_ISDIR(st.st_mode):
            odd.append((top, 'a licensed folder that is not a folder'))
            continue
        todo = [top]
        while todo:
            folder = todo.pop()
            with os.scandir(folder) as it:
                names = sorted(x.name for x in it)
            for n in names:
                p = os.path.join(folder, n)
                if _private_reason(p, walk=False):              # by name: never stat or read inside it
                    pruned.append(p)
                    continue
                st = os.lstat(p)
                if stat.S_ISDIR(st.st_mode):
                    todo.append(p)
                elif stat.S_ISREG(st.st_mode):
                    files[p] = (st.st_size, st.st_mtime_ns)
                else:
                    odd.append((p, 'a symbolic link' if stat.S_ISLNK(st.st_mode) else 'a FIFO, socket or device'))
    return files, odd, sorted(pruned), missing


def _roots_changed(deny):
    """Why the licensed folders no longer match the list's listing of them, or None (F2). Metadata only: the folders
    are listed again as the build walked them; a file that is new, removed, or has another size or mtime_ns (a touch
    included), or a link or special file there, makes the list stale. A folder that does not exist now (a box, D: not
    mounted) is not compared."""
    want = [os.path.abspath(os.path.expanduser(r)) for r in LICENSED_ROOTS]
    if deny.roots != want:
        return f'the list was built for the licensed folders {deny.roots}, not {want} (LICENSED_ROOTS)'
    try:
        files, odd, _pruned, missing = _walk_roots(want)
    except (OSError, ValueError) as e:
        return f'the licensed folders cannot be listed ({type(e).__name__})'
    if odd:
        return f'{odd[0][0]}: {odd[0][1]} in a licensed folder (the list holds regular files only)'
    gone = tuple(m + os.sep for m in missing)
    listed = {p: v for p, v in deny.root_files.items() if not p.startswith(gone)}
    new = sorted(set(files) - set(listed))
    removed = sorted(set(listed) - set(files))
    changed = sorted(p for p in set(files) & set(listed) if files[p] != listed[p])
    said = [f'{len(x)} {w} ({", ".join(x[:3])}{", ..." if len(x) > 3 else ""})'
            for x, w in ((new, 'new'), (removed, 'removed'), (changed, 'changed: another size or mtime')) if x]
    if said:
        return f'files in the licensed folders differ from the listing: {"; ".join(said)}'
    return None


def list_stale(deny, hair_manifest=None):
    """Why a valid list no longer fits the hair library or the files it was built from, or None when it does. Reads
    the manifest, stats every listed file (and hashes again any whose size or mtime_ns differs, _file_changed) and
    every path the build found absent (one that exists now, even as a link, makes the list stale), then lists the
    licensed folders and compares them with the list's listing (_roots_changed)."""
    path = MANIFEST if hair_manifest is None else hair_manifest
    try:
        dl = _hair_styles(path)[0]
    except BuildError as e:
        return f'the hair library manifest cannot be classified ({e})'
    new = sorted(k for k, sid in dl.items() if deny.styles.get(k) != sid)
    if new:
        return (f'the hair library manifest names {len(new)} DiffLocks style(s) the list does not carry with that '
                f'source ({", ".join(new[:4])}); rebuild the list')
    for fp, size, mtime, sha, label in deny.files:
        why = _file_changed(fp, size, mtime, sha)
        if why:
            return f'{label}: {why}; rebuild the list'
    for p in deny.absent:
        try:
            os.lstat(p)
        except (FileNotFoundError, NotADirectoryError):
            continue
        except (OSError, ValueError) as e:
            return f'cannot stat {p} ({type(e).__name__}), absent when the list was built; rebuild the list'
        return f'{p} was absent when the list was built and exists now; rebuild the list'
    why = _roots_changed(deny)
    return f'{why}; rebuild the list' if why else None


def load_list(path=None, expect_sha256=None, current=True, hair_manifest=None):
    """The adopted list, validated, pinned and (current) checked against the hair library. The pin is PIN_PATH's
    unless the caller gives one (expect_sha256). Raises LicenceListError on any doubt (callers then refuse every
    bundle)."""
    path = LIST_PATH if path is None else path
    try:
        data = _read_small(path)
    except (OSError, ValueError, TypeError) as e:
        raise LicenceListError(f'cannot read {path} ({type(e).__name__})') from None
    fsha = _sha_bytes(data)
    if expect_sha256 is None:
        pin, pinned_by = read_pin(), PIN_PATH
    else:
        pin, pinned_by = str(expect_sha256).strip().lower(), 'the caller (--list-sha256)'
    if fsha != pin:
        raise LicenceListError(f'{path}: sha256 {fsha[:16]} is not the pinned {pin[:16]} (pinned by {pinned_by})')
    try:
        obj = json.loads(data.decode('utf-8'))
    except (UnicodeDecodeError, ValueError, RecursionError) as e:
        raise LicenceListError(f'{path}: not UTF-8 JSON ({type(e).__name__})') from None
    try:
        d = _deny_from(obj, path, fsha)
    except LicenceListError as e:
        raise LicenceListError(f'{path}: {e}') from None
    except Exception as e:                      # any other doubt about the list refuses too (fail closed)
        raise LicenceListError(f'{path}: the list cannot be validated ({type(e).__name__})') from None
    d.pinned_by = pinned_by
    if current:
        try:
            stale = list_stale(d, hair_manifest)
        except Exception as e:                  # fail closed here too
            stale = f'the hair library cannot be checked ({type(e).__name__})'
        if stale:
            raise LicenceListError(f'{path}: out of date: {stale} ({REBUILD.format(lane=d.lane)})')
    return d


# ------------------------------------------------------------------------------------------------------------ the check
_SELF = {}


def _self_sha():
    if 'sha' not in _SELF:
        try:
            with open(os.path.abspath(__file__), 'rb') as f:
                _SELF['sha'] = _sha_bytes(f.read())
        except OSError:
            _SELF['sha'] = None
    return _SELF['sha']


def _entries_of(manifest):
    """(entries, problem): a manifest is a list of entry objects or {'files': [...]}."""
    if isinstance(manifest, dict) and 'files' in manifest:
        manifest = manifest['files']
    if not isinstance(manifest, (list, tuple)):
        return [], f'the manifest is not a list of entries ({type(manifest).__name__}; fail closed)'
    return list(manifest), None


def _check_entry(e, parent, deny, out, hide=False, at=0):
    """Refusal reasons for one entry and its members (appended to out); returns the number of entries checked. hide
    (round 6): e is a member of a zip, tar or compressed file that is not a .npz, the at-th of the members given; its
    row names it by '#N:' and the sha256 hex of its name, N its 'index' (manifest_from_paths: its place in its archive
    as tar -t and unzip -l list it, folders included) or else at, and also carries both as 'member' (for --json). A
    .npz's member is shown the same way unless its name is an array key (_array_key), shown as it is; a top-level
    entry keeps its path."""
    if not isinstance(e, dict):
        out.append({'path': f'{parent}!?' if parent else '?', 'sha256': None,
                    'why': [f'an entry that is not an object ({type(e).__name__}; fail closed)']})
        return 1
    path = e.get('path')
    member = None
    if parent and (hide or not _array_key(path)):
        idx = e.get('index')
        idx = idx if type(idx) is int and idx >= 0 else at
        hexname = _member_name(path) if isinstance(path, str) else '?'
        seg = f'#{idx}:{hexname}'
        member = {'index': idx, 'name_sha256': hexname}
    else:
        seg = str(path)
    shown = f'{parent}!{seg}' if parent else seg
    why = []
    if not isinstance(path, str) or not path.strip():
        why.append('an entry without a path (fail closed)')
    loc, rl = (x if isinstance(x, str) and x else None for x in (e.get('local'), e.get('real')))
    for nm in (path, loc, rl):
        if isinstance(nm, str) and nm:
            for w in _name_reasons(nm, deny):
                if w not in why:
                    why.append(w)
    if loc or rl:                               # 'real' (from manifest_from_paths) spares resolving 'local' again
        for w in _root_reasons(loc or rl, rl):
            if w not in why:
                why.append(w)
    err = e.get('error')
    if err:
        why.append(f'not checked: {err} (fail closed)')
    sha = e.get('sha256')
    sha = sha.strip().lower() if isinstance(sha, str) else None
    if sha is None or not _SHA.fullmatch(sha):
        sha = None
        if not err:
            why.append('no valid sha256: it cannot be checked by sha (fail closed)')
    else:
        hit = deny.sha.get(sha)
        if hit is not None:
            why.append(f'sha256 {sha[:16]}... is on the licence list ({hit})')
    arrays = e.get('arrays')
    if arrays is not None and not isinstance(arrays, list):
        why.append('arrays is not a list (fail closed)')
    for i, a in enumerate(arrays if isinstance(arrays, list) else ()):
        key = a if _array_key(a) else f'#{i}:' + (_member_name(a) if isinstance(a, str) else '?')
        for w in _name_reasons(str(a), deny):
            why.append(f'array {key}: {w}')
    members = e.get('members')
    if members is None:
        if not err and (arrays is not None
                        or any(isinstance(x, str) and _is_archive_name(x) for x in (path, e.get('local')))):
            why.append('an archive or .npz whose members are not listed (a .npz that is not a zip, or a manifest not '
                       'built by manifest_from_paths, which opens it; fail closed)')
    elif not isinstance(members, list):
        why.append('members is not a list (fail closed)')
        members = None
    if why:
        out.append({'path': shown, 'sha256': sha, 'why': why} if member is None else
                   {'path': shown, 'sha256': sha, 'why': why, 'member': member})
    n = 1
    npz = isinstance(e.get('arrays'), list) or (isinstance(path, str) and _base(path).endswith(NPZ_EXT))
    for j, m in enumerate(members or ()):
        n += _check_entry(m, shown, deny, out, not npz, j)
    return n


def _refuse_all(entries, path, err):
    return {'ok': False, 'files': len(entries), 'guard_sha256': _self_sha(), 'list': {'path': path, 'error': str(err)},
            'refused': [{'path': '*', 'sha256': None,
                         'why': [f'licence list: {err} (fail closed: every bundle is refused)']}]}


def check_bundle(manifest, list_path=None, expect_sha256=None, hair_manifest=None):
    """The verdict on one bundle manifest against the adopted list (see the module text). expect_sha256 pins the list
    file instead of PIN_PATH."""
    entries, problem = _entries_of(manifest)
    path = LIST_PATH if list_path is None else list_path
    try:
        deny = load_list(path, expect_sha256, hair_manifest=hair_manifest)
    except LicenceListError as e:
        return _refuse_all(entries, path, e)
    refused, n = [], 0
    if problem:
        refused.append({'path': '*', 'sha256': None, 'why': [problem]})
    for e in entries:
        n += _check_entry(e, '', deny, refused)
    return {'ok': not refused, 'files': n, 'guard_sha256': _self_sha(), 'list': deny.summary(), 'refused': refused}


def require_clean(manifest, list_path=None, expect_sha256=None, hair_manifest=None):
    """check_bundle(), raising LicenceRefusal unless the bundle is clean (for staging code)."""
    v = check_bundle(manifest, list_path, expect_sha256, hair_manifest)
    if not v['ok']:
        raise LicenceRefusal(v)
    return v


# ------------------------------------------------------------------------------------------------------------ manifests
class _TooBig(Exception):
    pass


class _Unsafe(Exception):
    """An archive that standard tools read differently from this guard (its message is the refusal)."""


class _Hashed:
    """A read-only stream over raw that feeds every byte it passes on into h; head (already hashed) comes first. It
    counts the bytes passed on (pos), keeps the last TAIL of them, and, with scan set, looks in them for an archive
    that a tool would find inside a plain file (_embedded; the first one is in found)."""

    def __init__(self, raw, h, head=b''):
        self.raw, self.h, self.head, self.done = raw, h, head, False
        self.pos, self.win, self.wlen = 0, collections.deque(), 0
        self.scan, self.carry, self.found = False, b'', None

    def readable(self):
        return True

    def _pass(self, b):
        if self.scan and self.found is None:
            data = self.carry + b
            self.found = _embedded(data, self.pos - len(self.carry))
            self.carry = data[-1024:]
        self.win.append(b)
        self.wlen += len(b)
        self.pos += len(b)
        while self.wlen - len(self.win[0]) >= TAIL:
            self.wlen -= len(self.win.popleft())

    def _more(self, n):
        b = self.raw.read(n)
        if b:
            self.h.update(b)
        return b

    def read(self, n=-1):
        if self.done:
            return b''
        if n is None or n < 0:
            parts = []
            if self.head:
                parts.append(self.head)
                self._pass(self.head)
                self.head = b''
            while True:
                b = self._more(CHUNK)
                if not b:
                    return b''.join(parts)
                self._pass(b)
                parts.append(b)
        out, self.head = self.head[:n], self.head[n:]
        if out:
            self._pass(out)
        while len(out) < n:
            b = self._more(n - len(out))
            if not b:
                break
            self._pass(b)
            out += b
        return out

    def drain(self):
        """Pass on (hash, keep, scan) the rest of raw, once."""
        if not self.done:
            if self.head:
                self._pass(self.head)
                self.head = b''
            while True:
                b = self._more(CHUNK)
                if not b:
                    break
                self._pass(b)
            self.done = True

    def since(self, off):
        """The bytes passed on from offset off up to now, or None when they are no longer kept."""
        first = self.pos - self.wlen
        if not first <= off <= self.pos:
            return None
        return b''.join(self.win)[off - first:]

    def tail(self):
        """(offset of the first kept byte, the kept bytes)."""
        return self.pos - self.wlen, b''.join(self.win)


def _read_upto(f, n):
    buf = b''
    while len(buf) < n:
        b = f.read(n - len(buf))
        if not b:
            break
        buf += b
    return buf


def _tar_header(b):
    """True when the first 512 bytes are a tar header with a valid checksum, as tarfile reads one (V7, ustar, GNU,
    pax); an all-zero block is none."""
    if len(b) < 512 or not b[:512].strip(b'\0'):
        return False
    f = b[148:156]
    try:
        if f[0] in (0o200, 0o377):
            want = int.from_bytes(f[1:], 'big') - (256 ** 7 if f[0] == 0o377 else 0)
        else:
            want = int(f.split(b'\0', 1)[0].strip() or b'0', 8)
    except ValueError:
        return False
    rest = b[:148] + b' ' * 8 + b[156:512]
    return want == sum(rest) or want == sum(x - 256 if x > 127 else x for x in rest)


def _lzma_alone(head):
    """A raw .lzma stream as xz -d takes one (liblzma's picky check): properties below 225, a dictionary of 2^n or
    2^n + 2^(n-1) bytes, an unknown or plausible size, and a range coder that starts with 0."""
    if len(head) < 14 or head[0] >= 225 or head[13] != 0:
        return False
    d = int.from_bytes(head[1:5], 'little')
    u = int.from_bytes(head[5:13], 'little')
    if d != 0xFFFFFFFF:
        r = (d - 1) & 0xFFFFFFFF
        for s in (2, 3, 4, 8, 16):
            r |= r >> s
        if (r + 1) & 0xFFFFFFFF != d:
            return False
    return u == 0xFFFFFFFFFFFFFFFF or u < 1 << 38


def _sniff(head):
    """What the first bytes are: 'gz', 'bz2', 'xz', 'zip', 'tar', 'noopen', 'polyglot' (a tar header and another
    container's magic at once), or None (no container). A raw .lzma stream has no magic, so it is tried last."""
    tar = head[257:262] == b'ustar' or _tar_header(head)
    if head[:3] == b'\x1f\x8b\x08':
        kind = 'gz'
    elif head[:3] == b'BZh' and head[3:4] in b'123456789' and head[4:10] in (b'1AY&SY', b'\x17rE8P\x90'):
        kind = 'bz2'
    elif head[:6] == b'\xfd7zXZ\x00':
        kind = 'xz'
    elif head[:4] in (b'PK\x03\x04', b'PK\x05\x06', b'PK\x07\x08'):
        kind = 'zip'
    elif head.startswith(NOOPEN_MAGIC) or (head[1:4] == b'\x2a\x4d\x18' and 0x50 <= head[0] <= 0x5f):
        kind = 'noopen'                     # (the second test: a zstd skippable frame)
    elif tar:
        return 'tar'
    elif _lzma_alone(head):
        return 'xz'
    else:
        return None
    return 'polyglot' if tar else kind


def _kind(name, head):
    """'tar', 'zip', 'gz', 'bz2', 'xz', 'noopen', 'polyglot', or None for a plain file. The bytes decide; the name
    only when they are no container this guard knows."""
    k = _sniff(head)
    if k is not None:
        return k
    b = _base(name)
    if b.endswith(NO_OPEN_EXT):
        return 'noopen'
    if b.endswith(LEAF_EXT):
        return None
    if b.endswith(TAR_EXT):
        return 'tar'
    if b.endswith(ZIP_EXT):
        return 'zip'
    for ext, kind, _r in ONE_EXT:
        if b.endswith(ext):
            return kind
    return None


def _embedded(data, base):
    """(offset, what) of an archive that a tool finds inside plain bytes (data begins at offset base), or None: a tar
    header with a valid checksum at a 512-byte boundary (GNU tar skips leading data to the next valid header), a 7-Zip
    or RAR signature (both tools search a whole file for one) or a cpio header (GNU cpio skips leading junk)."""
    i = data.find(b'ustar')
    while i >= 0:
        s = i - 257
        if s >= 0 and (base + s) % 512 == 0 and s + 512 <= len(data) and _tar_header(data[s:s + 512]):
            return base + s, 'a tar header'
        i = data.find(b'ustar', i + 1)
    for m in SFX_MAGIC:
        i = data.find(m)
        if i >= 0:
            return base + i, 'a 7-Zip or RAR signature'
    m = _CPIO_HEADER.search(data)
    if m:
        return base + m.start(), 'a cpio header'
    return None


def _four(first, kept, off, fetch):
    """The 4 bytes at offset off: from the kept bytes (they begin at offset first), else read from fetch (an open
    file), else None."""
    if off >= first:
        b = kept[off - first:off - first + 4]
        return b if len(b) == 4 else None
    if fetch is None:
        return None
    try:
        fetch.seek(off)
        return fetch.read(4)
    except (OSError, ValueError):
        return None


def _zip_tail(first, kept, total):
    """The offset of data after the end of a zip (after the last end record in the last 65,558 bytes, where zipfile
    looks, and its comment), or None when nothing but zero bytes follows. kept holds the bytes from offset first to
    total."""
    i = kept.rfind(_EOCD, max(0, total - 65558 - first))
    if i < 0 or len(kept) - i < 22:
        return None
    end = i + 22 + struct.unpack('<H', kept[i + 20:i + 22])[0]
    return first + end if kept[end:].strip(b'\0') else None


def _zip_view(first, kept, total, fetch=None):
    """(start, end) offsets of a zip that zip tools find at the end of a stream of total bytes, or None: an end of
    central directory record in the last 65,558 bytes whose central directory starts with its own signature right
    before the record (where zipfile and unzip look) or at the offset the record names (unzip's second try). kept
    holds the bytes from offset first to total; fetch (an open file) reads elsewhere. A directory right before a
    plausible record that is neither kept nor fetchable counts (fail closed). The record of an empty zip is no view."""
    lo = max(0, total - 65558 - first)
    i = kept.rfind(_EOCD, lo)
    while i >= 0:
        rec = kept[i:i + 22]
        if len(rec) == 22:
            _sig, _d1, _d2, n_here, n_all, size, off, _clen = struct.unpack('<4sHHHHIIH', rec)
            at = first + i
            if 0xFFFF in (n_here, n_all) or 0xFFFFFFFF in (size, off):          # zip64: a locator 20 bytes before
                if at >= 20 and _four(first, kept, at - 20, fetch) == b'PK\x06\x07':
                    return at - 20, at + 22
            elif n_all or size:
                sane = 0 < n_all == n_here and size >= 46 * n_all          # (each directory record is >= 46 bytes)
                for start, strict in ((at - size, False), (off, True)):
                    if 0 <= start < at:
                        sig = _four(first, kept, start, fetch)
                        if sig == b'PK\x01\x02' or (sig is None and sane and not strict):
                            return start, at + 22
        i = kept.rfind(_EOCD, lo, i)
    return None


def _inner_name(name, kind):
    s = _strip(str(name).replace('\\', '/').rsplit('/', 1)[-1])
    for ext, k, rep in ONE_EXT:
        if k == kind and s.lower().endswith(ext):
            return s[:-len(ext)] + rep
    return s


class _Decomp:
    """The data of a bzip2 or xz / lzma stream: every concatenated stream in turn, as bunzip2 and xz read them. The
    bz2 and lzma modules skip whatever follows the last stream; here anything after it but zero bytes (xz stream
    padding) raises _Unsafe. (gzip.GzipFile already refuses data after its last member.)"""

    def __init__(self, raw, kind):
        self.raw, self.kind, self.end, self.err = raw, kind, False, None
        self.d = self._new()

    def _new(self):
        return bz2.BZ2Decompressor() if self.kind == 'bz2' else lzma.LZMADecompressor(lzma.FORMAT_AUTO)

    def readable(self):
        return True

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self, n=-1):
        if n is None or n < 0:
            parts = []
            while True:
                b = self.read(CHUNK)
                if not b:
                    return b''.join(parts)
                parts.append(b)
        if self.err is not None:
            raise self.err
        while n and not self.end:
            if self.d.eof:
                rest = self.d.unused_data
                while not rest.strip(b'\0'):            # zero bytes only so far: padding, or the end
                    rest = self.raw.read(CHUNK)
                    if not rest:
                        self.end = True
                        return b''
                self.d = self._new()
                try:
                    data = self.d.decompress(rest.lstrip(b'\0'), n)
                except (OSError, EOFError, lzma.LZMAError):
                    self.err = _Unsafe(f'data after the end of the {self.kind} stream (a hidden file or archive): '
                                       'unpack it and stage the files')
                    raise self.err from None
            elif self.d.needs_input:
                raw = self.raw.read(CHUNK)
                if not raw:
                    raise EOFError(f'the {self.kind} stream ends before its end marker')
                data = self.d.decompress(raw, n)
            else:
                data = self.d.decompress(b'', n)
            if data:
                return data
        return b''


_OPENERS = {'gz': lambda s: gzip.GzipFile(fileobj=s, mode='rb'), 'bz2': lambda s: _Decomp(s, 'bz2'),
            'xz': lambda s: _Decomp(s, 'xz')}
_ARCHIVE_ERRORS = (tarfile.TarError, zipfile.BadZipFile, zipfile.LargeZipFile, EOFError, OSError, lzma.LZMAError,
                   zlib.error, struct.error, ValueError, RuntimeError, NotImplementedError, KeyError, IndexError,
                   _TooBig)              # anything else still refuses the file (manifest_from_paths' own catch)


def _tar_members(s, depth):
    """(members, data spans) of the tar stream s, read to its end. Anything but zero bytes after the end of its last
    member (a header tarfile stops at, a second archive, a gzip member after the first) raises _Unsafe."""
    out, spans = [], []
    with tarfile.open(fileobj=s, mode='r|') as tf:
        for i, m in enumerate(tf):              # i: its place as tar -t lists it, folders included (round 6)
            if m.isdir():
                continue
            if m.issym() or m.islnk():
                out.append({'path': m.name, 'index': i, 'error': f"a {'symbolic' if m.issym() else 'hard'} link "
                                                                 'member (not resolved)'})
            elif m.isreg():
                out.append(dict(_entry(tf.extractfile(m), m.name, depth + 1), index=i))
                spans.append((m.offset_data, m.offset_data + m.size))
            else:
                out.append({'path': m.name, 'index': i, 'error': 'a special member (device, fifo, ...)'})
        end = tf.offset                         # where tarfile stopped: the end of the last member
    rest = s.since(end)
    if rest is None:
        raise _Unsafe('the end of the tar archive could not be checked: unpack it and stage the files')
    while True:
        if rest.strip(b'\0'):
            raise _Unsafe('data after the end of the tar archive (a hidden member, a second archive or a header '
                          'tarfile stops at): unpack it and stage the files')
        rest = s.read(CHUNK)
        if not rest:
            return out, spans


def _zip_link(info):
    return stat.S_ISLNK((info.external_attr >> 16) & 0xFFFF)


def _zip_read(z, depth, npz):
    """(members, arrays): every member hashed and checked; a numpy .npz also gives its array (member) names."""
    infos = z.infolist()
    out = []
    for i, info in enumerate(infos):            # i: its place as unzip -l lists it, folders included (round 6)
        if info.is_dir():
            continue
        if _zip_link(info):
            out.append({'path': info.filename, 'index': i, 'error': 'a symbolic link member (not resolved)'})
        elif info.flag_bits & 0x1:
            out.append({'path': info.filename, 'index': i, 'error': 'an encrypted member (it cannot be read)'})
        else:
            with z.open(info) as m:
                out.append(dict(_entry(m, info.filename, depth + 1), index=i))
    return out, ([i.filename for i in infos] if npz else None)


def _zip_members(f, s, depth, real, npz):
    if real:                                    # a file on disk: hash all of it, then read the members from it
        s.drain()
        f.seek(0)
        with zipfile.ZipFile(f) as z:
            return _zip_read(z, depth, npz)
    with tempfile.SpooledTemporaryFile(max_size=SPOOL_MEM, dir=SPOOL_DIR) as sp:    # zipfile needs to seek
        total = 0
        while True:
            b = s.read(CHUNK)
            if not b:
                break
            total += len(b)
            if total > SPOOL_MAX:
                raise _TooBig(f'a nested zip larger than {SPOOL_MAX >> 30} GiB')
            sp.write(b)
        sp.seek(0)
        with zipfile.ZipFile(sp) as z:
            return _zip_read(z, depth, npz)


def _entry(f, name, depth, real=False):
    """One file read from the stream f: its sha256 and, for an archive, its members (recursively). The bytes decide
    how it is read (_kind); see the module text for what refuses it."""
    h = hashlib.sha256()
    head = _read_upto(f, HEAD)
    h.update(head)
    s = _Hashed(f, h, head)
    e = {'path': name}
    kind = _kind(name, head)
    s.scan = kind in (None, 'zip', 'gz')            # a plain file's bytes, and a zip's or gzip's own bytes (F1)
    spans = ()
    try:
        if kind == 'noopen':
            e['error'] = NO_OPEN
        elif kind == 'polyglot':
            e['error'] = POLYGLOT
        elif kind is not None and depth >= MAX_DEPTH:
            e['error'] = f'archives nested more than {MAX_DEPTH} deep'
        elif kind == 'tar':
            e['members'], spans = _tar_members(s, depth)
        elif kind == 'zip':
            members, arrays = _zip_members(f, s, depth, real, _base(name).endswith(NPZ_EXT))
            e['members'] = members
            if arrays is not None:
                e['arrays'] = arrays
        elif kind is not None:
            with _OPENERS[kind](s) as inner:
                e['members'] = [dict(_entry(inner, _inner_name(name, kind), depth + 1), index=0)]
    except _Unsafe as ex:
        e['error'] = str(ex)
    except _ARCHIVE_ERRORS as ex:
        e.pop('members', None)
        e.pop('arrays', None)
        e['error'] = f'the archive cannot be read ({type(ex).__name__})'     # the type only: messages quote names
    s.drain()
    e['sha256'] = h.hexdigest()
    if 'error' not in e and kind in (None, 'tar'):
        view = _zip_view(*s.tail(), s.pos, f if real else None)
        if view is not None and not any(a <= view[0] and view[1] <= b for a, b in spans):
            e['error'] = ZIP_VIEW
        elif s.found is not None:
            e['error'] = (f'{s.found[1]} at byte {s.found[0]} of a plain file (a tool finds the archive there): '
                          'unpack it and stage the files')
    elif 'error' not in e and kind == 'zip':
        off = _zip_tail(*s.tail(), s.pos)
        if off is not None:
            e['error'] = (f'data after the end of the zip archive (from byte {off}: a hidden file or archive): unpack '
                          'it and stage the files')
    if 'error' not in e and kind in ('zip', 'gz') and s.found is not None:
        e['error'] = (f"{s.found[1]} at byte {s.found[0]} of the {kind} file's own bytes (in a comment, a gap, an "
                      'extra field or stored data; a tool finds the archive there): unpack it and stage the files')
    return e


def _box_path(local, box):
    base = os.path.basename(os.path.normpath(local)) or str(local)
    if box is None or box == '':
        return base
    return box + base if box.endswith('/') else box


def _local_entries(local, box, chain, real=None):
    ab = os.path.abspath(os.path.expanduser(local))
    row = {'path': box, 'local': local}
    why = _private_reason(ab, walk=False)
    if why:
        return [dict(row, error=why)]
    if real is None:
        real = os.path.realpath(ab)
    row['real'] = real
    why = _private_reason(real, walk=False)
    if why:
        return [dict(row, error=why)]
    lic = _inside(ab, LICENSED_ROOTS, real)
    if lic:
        return [dict(row, error=f'inside the licensed folder {lic}: not read')]
    try:
        st = os.stat(real)
    except (OSError, ValueError) as ex:
        return [dict(row, error=f'cannot stat ({type(ex).__name__})')]
    if stat.S_ISDIR(st.st_mode):
        why = _private_reason(ab, walk=True) or _private_reason(real, walk=True)
        if why:
            return [dict(row, path=box + '/', error=why)]
        if real in chain:
            return [dict(row, path=box + '/', error='a folder link loop (not followed again)')]
        try:
            names = sorted(os.listdir(real))
        except OSError as ex:
            return [dict(row, path=box + '/', error=f'cannot list the folder ({type(ex).__name__})')]
        out = []
        for n in names:                         # a child of a resolved folder needs resolving only if it is a link
            child = os.path.join(real, n)
            try:
                link = stat.S_ISLNK(os.lstat(child).st_mode)
            except OSError:
                link = True
            out.extend(_local_entries(os.path.join(local, n), f'{box}/{n}', chain | {real},
                                      os.path.realpath(child) if link else child))
        return out
    if not stat.S_ISREG(st.st_mode):
        return [dict(row, error='not a regular file')]
    try:
        with open(real, 'rb') as f:
            e = _entry(f, box, 0, real=True)
    except Exception as ex:                     # fail closed: whatever cannot be read is refused
        return [dict(row, error=f'cannot read ({type(ex).__name__})')]
    e.update(local=local, real=real)
    return [e]


def manifest_from_paths(items):
    """Entries for files and folders on disk as they will ship. Each item is a laptop path (its box path is its name)
    or a (laptop path, box path) pair such as vastbox put's LOCAL and REMOTE (a REMOTE ending in '/' gets the file
    name). Every file is hashed, every archive opened, every folder walked."""
    out = []
    for item in items:
        if isinstance(item, (tuple, list)) and len(item) == 2:
            local, box = str(item[0]), (None if item[1] is None else str(item[1]))
        else:
            local, box = str(item), None
        out.extend(_local_entries(local, _box_path(local, box), frozenset()))
    return out


def manifest_from_parts_tsv(path):
    """Entries for an upload plan (push/parts.tsv of mh_trial/pilot/pilot_files.py and showcase/sc_files.py: name,
    kind, root, prefix, list, bytes, files), as sc_push.sh sends it: an archive part's <root>/<rel> lands at
    <prefix>/<rel>; a 'file' part is <root>/ref_head.npz; a 'style:<s>' part is <root>/<s>.json and <root>/<s>.npz."""
    try:
        lines = _read_small(path).decode('utf-8').splitlines()
    except (OSError, ValueError, TypeError) as e:          # UnicodeDecodeError is a ValueError
        return [{'path': str(path), 'error': f'the upload plan cannot be read ({type(e).__name__})'}]
    out = []
    for i, ln in enumerate(lines, 1):
        if not ln.strip():
            continue
        col = ln.split('\t')
        if len(col) != 7:
            out.append({'path': f'{path}:{i}', 'error': 'a parts.tsv line needs 7 tab-separated fields'})
            continue
        name, kind, root, prefix, lst = col[:5]
        if kind in ('archive', 'archive_gz'):
            try:
                rels = [r for r in _read_small(lst).decode('utf-8').splitlines() if r]
            except (OSError, ValueError, TypeError) as e:
                out.append({'path': f'{prefix}/', 'local': lst, 'error': f'part {name}: its file list cannot be read '
                                                                         f'({type(e).__name__})'})
                continue
            items = [(os.path.join(root, r), f'{prefix}/{r}') for r in rels]
        elif kind == 'file':
            items = [(os.path.join(root, 'ref_head.npz'), f'{prefix}/ref_head.npz')]
        elif kind == 'style' and name.startswith('style:') and len(name) > 6:
            s = name[6:]
            items = [(os.path.join(root, s + ext), f'{prefix}/{s}{ext}') for ext in ('.json', '.npz')]
        else:
            out.append({'path': f'{path}:{i}', 'error': f'part {name!r}: unknown kind {kind!r}'})
            continue
        out.extend(manifest_from_paths(items))
    return out


def manifest_from_json(path):
    """Entries from a JSON manifest: [{path, sha256, local?, members?, arrays?}, ...] or {'files': [...]}."""
    try:
        obj = json.loads(_read_small(path).decode('utf-8'))
    except (OSError, ValueError, TypeError, RecursionError) as e:
        return [{'path': str(path), 'error': f'the manifest cannot be read ({type(e).__name__})'}]
    entries, problem = _entries_of(obj)
    return [{'path': str(path), 'error': problem}] if problem else entries


# ------------------------------------------------------------------------------------------------------------ building
class _Pass:
    """A read-only, seekable view of an open file that hashes the file once, in order, for the build. A read that
    continues the bytes hashed so far extends the sha256; a forward jump of at most CHUNK (a member's header field, a
    gap) is read and hashed on the way; any other read (a zip's directory at its end, bytes read again) is passed on
    unhashed. finish() hashes the rest, so the sha256 always covers the whole file, and a tar, a compressed tar or a
    zip whose members are read in file order costs one read of the file (a zip's directory is read twice)."""

    def __init__(self, f):
        self.f, self.h, self.hashed, self.pos = f, hashlib.sha256(), 0, 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = self.f.seek(off, whence)
        return self.pos

    def _hash_to(self, end):
        """Hash the file from self.hashed up to end (None: its end), then go back to self.pos."""
        self.f.seek(self.hashed)
        while end is None or self.hashed < end:
            b = self.f.read(CHUNK if end is None else min(CHUNK, end - self.hashed))
            if not b:
                break
            self.h.update(b)
            self.hashed += len(b)
        self.f.seek(self.pos)

    def read(self, n=-1):
        if self.hashed < self.pos <= self.hashed + CHUNK:
            self._hash_to(self.pos)
        b = self.f.read(n)
        if self.pos <= self.hashed < self.pos + len(b):
            self.h.update(b[self.hashed - self.pos:])
            self.hashed = self.pos + len(b)
        self.pos += len(b)
        return b

    def finish(self):
        """(sha256, size) of the whole file."""
        self._hash_to(None)
        return self.h.hexdigest(), self.hashed


def _member_digest(stream, size, stored=None, every=False):
    """(sha256, bytes read, refused) of one archive member. every (a folder _ROOT_MEMBER_RULE marks 'every', the MPI
    folder; round 5): refused when it holds any byte, whatever its size or ratio; a 0-byte member never is. Otherwise
    refused: at least MEMBER_MIN_BYTES long, and not packed below 1/MEMBER_MAX_RATIO of its size: as zlib level 1 packs
    it (a .npz member; it stops packing once that is certain, so a large incompressible array costs a few chunks of
    packing), or, when stored is given, as its archive stores it (a zip member's compressed size; a tar member's own
    size, a ratio of 1)."""
    h, n = hashlib.sha256(), 0
    need = size // MEMBER_MAX_RATIO if size >= MEMBER_MIN_BYTES else None
    z, packed = (zlib.compressobj(1), 0) if stored is None and not every else (None, stored)
    for b in iter(lambda: stream.read(CHUNK), b''):
        h.update(b)
        n += len(b)
        if z is not None and need is not None and packed < need:
            packed += len(z.compress(b)) + len(z.flush(zlib.Z_SYNC_FLUSH))
    if every:
        return h.hexdigest(), n, n > 0
    return h.hexdigest(), n, need is not None and packed >= need


def _member_name(name):
    """The name the list records for a member of a zip, tar or compressed tar (a .npz's array keys are recorded as
    they are): the sha256 hex of its UTF-8 name (round 5, ruling 2). A tar name that is not UTF-8 is hashed as its
    own bytes (tarfile decodes it with surrogateescape)."""
    return hashlib.sha256(name.encode('utf-8', 'surrogateescape')).hexdigest()


_ARRAY_KEY = re.compile(r'[^/\\]+\.npy')


def _array_key(name):
    """Whether a .npz member's name is an array key as np.savez writes it ('<key>.npy', no folder part): check prints
    those as they are (round 6); any other name in a .npz is hidden like a zip member's."""
    return isinstance(name, str) and _ARRAY_KEY.fullmatch(name) is not None


def _odd_member(name, what):
    """Stop the build on an archive member that is neither a regular file nor a folder (what: what it is; None for a
    regular file): a link's target or a device is nothing the build can hash, so the list could not hold it."""
    if what:
        raise BuildError(f'member {name!r} is {what}: an archive in the licensed folders may hold regular files and '
                         'folders only (fail closed)')


def _archive_kind(p, base, path):
    """How the build reads a file's members, from its first bytes (read through p, a _Pass at the file's start; p is
    left there) and its name (base: normalised; path: for _kind): 'zip' (a .npz, or a zip by its bytes or its name),
    'tar', or 'gz', 'bz2' or 'xz' for a tar compressed with it (its bytes decompress to a tar, or its name is a
    compressed tar's). None: an empty file or any other file, hashed whole (THE LIST names the known limits)."""
    head = _read_upto(p, HEAD)
    p.seek(0)
    if not head:
        return None
    if base.endswith(NPZ_EXT):
        return 'zip'
    kind = _kind(path, head)
    if kind == 'zip':
        return 'zip'
    if kind == 'tar':
        return 'tar'
    if kind in _OPENERS:
        inner = _read_upto(_OPENERS[kind](p), HEAD)
        p.seek(0)
        if _sniff(inner) == 'tar' or _base(path).endswith(TAR_EXT):
            return kind
    return None


def _archive_members(p, kind, base, every=False):
    """The members of the archive p holds (a _Pass at its start; kind from _archive_kind), one level deep: name, size,
    sha256 and refused (the member rule; every: the folder's 'every' rule) of every regular file in it. A .npz
    member's name is its array key; any other member's is _member_name's hex, in BuildError messages too. A folder
    member is skipped; a nested archive is a file like any other (its own sha256). A zip is read in file order; a tar
    as a stream, compressed or not, to its end: what follows its last member must be zero bytes, and gzip checks its
    CRC there. BuildError: a link, device or other special member, an encrypted member, or a member whose bytes are not
    as many as its archive records; what a reader raises propagates (the caller stops the build)."""
    out = []

    def add(name, size, stream, stored):
        msha, n, refused = _member_digest(stream, size, stored, every)
        if n != size:
            raise BuildError(f'member {name!r}: {n} bytes read, its archive records {size}')
        out.append({'name': name, 'size': n, 'sha256': msha, 'refused': refused})
    if kind == 'zip':
        npz = base.endswith(NPZ_EXT)                    # a .npz member: the zlib test; another zip's: its stored size
        with zipfile.ZipFile(p) as z:
            for info in sorted(z.infolist(), key=lambda i: i.header_offset):
                if info.is_dir():
                    continue
                name = info.filename if npz else _member_name(info.filename)
                t = stat.S_IFMT(info.external_attr >> 16)
                _odd_member(name, None if t in (0, stat.S_IFREG) else 'a symbolic link'
                            if t == stat.S_IFLNK else f'a special member (mode {t:#o})')
                if info.flag_bits & 0x1:
                    raise BuildError(f'member {name!r} is encrypted')
                with z.open(info) as m:
                    add(name, info.file_size, m, None if npz else info.compress_size)
        return out
    s = _Hashed(p if kind == 'tar' else _OPENERS[kind](p), hashlib.sha256())     # keeps the last bytes tarfile read
    with tarfile.open(fileobj=s, mode='r|') as tf:
        for m in tf:
            if m.isdir():
                continue
            name = _member_name(m.name)
            _odd_member(name, None if m.isreg() else 'a symbolic link' if m.issym() else 'a hard link'
                        if m.islnk() else f'a special member (tar type {m.type!r})')
            add(name, m.size, tf.extractfile(m), m.size)
        end = tf.offset                                 # where tarfile stopped: the end of the last member
    tail = s.since(end)
    if tail is None:
        raise BuildError('the end of the tar archive could not be checked')
    while tail:
        if tail.strip(b'\0'):
            raise BuildError('data after the end of the tar archive (a hidden member or a second archive)')
        tail = s.read(CHUNK)
    return out


_LISTED = {'zip': 'zip', 'tar': 'tar', 'gz': 'gzip-compressed tar', 'bz2': 'bzip2-compressed tar',
           'xz': 'xz-compressed tar'}


def _every_member(path):
    """True when path lies in a folder whose rule is 'every' (_ROOT_MEMBER_RULE: the MPI folder), decided on the
    canonical path: the path and the folder both made absolute, and both with their links resolved, case-folded
    (_inside), so another spelling of the folder or a link to it decides the same."""
    return _inside(path, tuple(r for r, rule in _ROOT_MEMBER_RULE.items() if rule == 'every')) is not None


def _list_file(path, empty_ok=False):
    """(sha256, size, mtime_ns, members) of one file for the list, read once (_Pass): the sha256 of all of it and,
    for an archive (_archive_kind), its members (_archive_members, with the member rule of its folder: _every_member;
    else None), sorted. The file must not change while it is read. An archive that cannot be read stops the build, and
    so does an archive without members unless empty_ok (the licensed folders: an empty file, or an archive with no
    members, is listed as it is). Such a BuildError gives the reader's message for a .npz only: for another archive
    it gives the exception's type, as zipfile's messages quote member names (round 5)."""
    base = _strip(_norm(os.path.basename(path)))
    members, every = None, _every_member(path)
    try:
        before = os.stat(path)
        if not stat.S_ISREG(before.st_mode):
            raise NotRegularFile(path)
        with open(path, 'rb') as f:
            p, kind = _Pass(f), None
            try:
                kind = _archive_kind(p, base, path)
                if kind is not None:
                    members = _archive_members(p, kind, base, every)
            except BuildError as e:
                raise BuildError(f'{path}: {e}') from None
            except Exception as e:                       # noqa: BLE001 (any doubt stops the build)
                npz = base.endswith(NPZ_EXT)
                what = '.npz' if npz else _LISTED.get(kind, 'compressed file')
                why = f'{type(e).__name__}: {str(e)[:80]}' if npz else type(e).__name__
                raise BuildError(f'{path}: a listed {what} that cannot be read ({why})') from None
            sha, n = p.finish()
        after = os.stat(path)
    except OSError as e:
        raise BuildError(f'{path}: cannot read ({type(e).__name__})') from None
    if n == 0 and not empty_ok:
        raise BuildError(f'{path}: an empty file cannot be listed')
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns) or n != after.st_size:
        raise BuildError(f'{path}: changed while it was hashed')
    if members == [] and not empty_ok:
        raise BuildError(f'{path}: a listed .npz without members')
    if members is not None:
        members.sort(key=lambda m: (m['name'], m['sha256']))
    return sha, n, after.st_mtime_ns, members


def _walk_for_build(paths):
    try:
        return _walk_roots(paths)
    except (OSError, ValueError) as e:
        raise BuildError(f'the licensed folders cannot be listed ({type(e).__name__}: {e})') from None


def _list_roots(roots, progress=None):
    """(roots, memo): the listing of the licensed folders for the list (F2), and {path: (sha256, size, mtime_ns,
    members)} of every file in it. Every regular file there is hashed, an archive with its members; a folder named in
    PRIVATE_NAMES or inside a private folder is pruned unentered. BuildError: a missing folder, one inside a private
    folder, a link or special file in one, or a file that changes while it is read. progress(i, n, bytes done, bytes
    in all, path) is called after each file."""
    paths = [os.path.abspath(os.path.expanduser(r)) for r in roots]
    files, odd, pruned, missing = _walk_for_build(paths)
    if missing:
        raise BuildError(f'licensed folder {missing[0]} does not exist: the list must cover every licensed folder')
    inside = [p for p in pruned if p in paths]
    if inside:
        raise BuildError(f'licensed folder {inside[0]} is (in) a private folder: it cannot be listed')
    if odd:
        raise BuildError(f'{odd[0][0]}: {odd[0][1]} in a licensed folder; the list holds regular files only (remove '
                         'it, or put the file itself there)')
    out, memo, done, total = [], {}, 0, sum(size for size, _m in files.values())
    for i, p in enumerate(sorted(files)):
        sha, size, mtime, members = memo[p] = _list_file(p, empty_ok=True)
        f = {'path': p, 'size': size, 'mtime_ns': mtime, 'sha256': sha}
        if members is not None:
            f['members'] = members
        out.append(f)
        done += size
        if progress is not None:
            progress(i + 1, len(files), done, total, p)
    return {'paths': paths, 'pruned': pruned, 'files': out}, memo


def plan_list(manifest=None, store=None, body_dirs=None, pack_dir=None, converted_dir=None):
    """The named paths build_list() hashes, from the hair library's manifest. Reads only the manifest and the store
    sidecars (<style>.json) and stats the other named paths; lists no folder. '' for pack_dir or converted_dir leaves
    that source out. absent: the optional paths (sources, body_data copies) that do not exist."""
    manifest = MANIFEST if manifest is None else manifest
    store = STORE if store is None else store
    body_dirs = tuple(BODY_DIRS if body_dirs is None else body_dirs)
    pack_dir = PACK_DIR if pack_dir is None else pack_dir
    converted_dir = CONVERTED_DIR if converted_dir is None else converted_dir
    dl, own, msha, styles = _hair_styles(manifest)
    plan = {'manifest': {'path': manifest, 'sha256': msha, 'styles': len(styles), 'difflocks': len(dl),
                         'own': len(own)},
            'store': store, 'body_dirs': list(body_dirs), 'pack_dir': pack_dir or None,
            'converted_dir': converted_dir or None, 'difflocks': [], 'own': own, 'raw': [], 'notes': [], 'absent': []}
    for key in sorted(styles):
        kind = _source_of(styles[key])[0]
        side_path = os.path.join(store, key + '.json')
        side = _json_named(side_path, f'style {key}: the store sidecar')[0]
        side = side if isinstance(side, dict) else {}
        skind, ssrc = _source_of(side)
        if side.get('style') != key or side.get('kind') != kind or skind != kind:
            raise BuildError(f"style {key}: its store sidecar says style {str(side.get('style'))[:40]!r}, kind "
                             f"{str(side.get('kind'))[:30]!r} / {str(skind)[:30]!r}; the manifest says {kind!r}")
        if key not in dl:
            continue
        sid = dl[key]
        if ssrc.get('style') != sid:
            raise BuildError(f"style {key}: the manifest names source {sid}, its sidecar "
                             f"{str(ssrc.get('style'))[:40]!r}")
        files = [('difflocks_groom', 'store_npz', os.path.join(store, key + '.npz'), True),
                 ('difflocks_groom', 'store_json', side_path, True)]
        if pack_dir:
            files.append(('difflocks_source', 'pack', os.path.join(pack_dir, sid + '.npz'), False))
        if converted_dir:
            chunk = os.path.join(converted_dir, sid.split('_', 1)[0])
            files += [('difflocks_source', 'converted', os.path.join(chunk, sid + '.npz'), False),
                      ('difflocks_source', 'converted_full256', os.path.join(chunk, sid + '_full256.npz'), False)]
        rows = []
        for cls, role, p, required in files:
            try:
                st = os.stat(p)
            except (OSError, ValueError):
                st = None
            if st is not None and stat.S_ISREG(st.st_mode):
                if required and st.st_size == 0:             # in every lane, though lane a does not hash grooms
                    raise BuildError(f'style {key}: its {role} file {p} is empty')
                rows.append({'class': cls, 'role': role, 'path': p, 'size': st.st_size})
            elif required:
                raise BuildError(f'style {key}: its {role} file {p} is missing')
            elif os.path.lexists(p):
                raise BuildError(f'style {key}: its {role} path {p} exists but is not a regular file')
            else:
                plan['notes'].append(f'{key}: no {role} file at {p}')
                plan['absent'].append(p)
        nb = side.get('bytes')
        if isinstance(nb, int) and nb != rows[0]['size']:
            plan['notes'].append(f"{key}: the sidecar records {nb} bytes, the store npz has {rows[0]['size']}")
        plan['difflocks'].append({'style': key, 'source': sid, 'files': rows})
    for name in RAW_MPI_REQUIRED:
        hit = []
        for d in body_dirs:
            p = os.path.join(d, name)
            if os.path.isfile(p):
                hit.append({'name': name, 'path': p})
            elif os.path.lexists(p):
                raise BuildError(f'raw MPI path {p} exists but is not a regular file')
            else:
                plan['absent'].append(p)
        if not hit:
            raise BuildError(f'raw MPI file {name}: not at any named body_data path {list(body_dirs)}')
        plan['raw'] += hit
    plan['absent'] = sorted(set(plan['absent']))
    return plan


def build_list(lane='b', manifest=None, store=None, body_dirs=None, pack_dir=None, converted_dir=None, progress=None):
    """The list for one lane from plan_list()'s named paths, each hashed (a .npz with its members), and the listing of
    the licensed folders (_list_roots; every file there hashed, F2). Lane b: raw_mpi, difflocks_source and
    difflocks_groom; lane a (U3 (a)): raw_mpi and difflocks_source only; the listing in both. A named file inside the
    licensed folders is hashed once. The folders are listed again at the end: a change while the build ran stops it."""
    if lane not in LANES:
        raise BuildError(f'lane {lane!r} is not one of {LANES}')
    plan = plan_list(manifest, store, body_dirs, pack_dir, converted_dir)
    if not plan['difflocks']:
        raise BuildError('the manifest names no DiffLocks style, so the list would refuse no style')
    roots, memo = _list_roots(LICENSED_ROOTS, progress)

    def entry(e, path):
        got = memo.get(os.path.abspath(path))
        sha, size, mtime, members = _list_file(path) if got is None else got
        if size == 0:
            raise BuildError(f'{path}: an empty file cannot be listed')
        if members == []:
            raise BuildError(f'{path}: a listed .npz without members')
        e.update(sha256=sha, size=size, mtime_ns=mtime, path=path)
        if members is not None:
            e['members'] = members
        return e
    entries = [entry({'class': 'raw_mpi', 'name': r['name']}, r['path']) for r in plan['raw']]   # every copy found
    for s in plan['difflocks']:
        for f in s['files']:
            if f['class'] in LANE_CLASSES[lane]:
                entries.append(entry({'class': f['class'], 'role': f['role'], 'style': s['style'],
                                      'source': s['source'], 'name': os.path.basename(f['path'])}, f['path']))
    order = {c: i for i, c in enumerate(CLASSES)}
    entries.sort(key=lambda e: (order[e['class']], e.get('style', ''), e.get('role', ''), e['name'], e['path']))
    files, odd, _pruned, missing = _walk_for_build(roots['paths'])
    if files != {f['path']: (f['size'], f['mtime_ns']) for f in roots['files']} or odd or missing:
        raise BuildError('the licensed folders changed while the list was built (a file added, removed or written): '
                         'build it again')
    obj = {'format': FORMAT, 'lane': lane, 'ruling': RULINGS[lane],
           'difflocks_styles': {s['style']: s['source'] for s in plan['difflocks']}, 'entries': entries,
           'absent': plan['absent'], 'roots': roots,
           'built': {'by': 'design/primitives/serverlib/licence_guard.py build_list', 'guard_sha256': _self_sha(),
                     'manifest': dict(plan['manifest'], path=_repo_rel(plan['manifest']['path'])),
                     'store': plan['store'], 'body_dirs': plan['body_dirs'],
                     'pack_dir': plan['pack_dir'], 'converted_dir': plan['converted_dir'], 'own_styles': plan['own'],
                     'member_rule': {'min_bytes': MEMBER_MIN_BYTES, 'max_ratio': MEMBER_MAX_RATIO,
                                     'zlib': zlib.ZLIB_RUNTIME_VERSION,
                                     'packed': 'npz: zlib level 1; zip: its stored size; tar: its size (ratio 1)',
                                     'every_member_refused_in': sorted(os.path.realpath(r) for r, rule in
                                                                       _ROOT_MEMBER_RULE.items() if rule == 'every'),
                                     'every_member': 'refused whatever its size or ratio, except a 0-byte member',
                                     'names': 'npz: the array key; zip, tar, compressed tar: sha256 hex of the '
                                              'UTF-8 name'},
                     'notes': plan['notes']}}
    obj['entries_sha256'] = entries_sha256(obj)
    try:
        _deny_from(obj, '<built>', None)             # the guard must accept what the builder wrote
    except LicenceListError as e:
        raise BuildError(f'the guard would refuse the built list: {e}') from None
    return obj


def _repo_rel(path):
    """A path as the committed list records it: relative to the repository (ROOT) when it lies inside it (the hair
    library's manifest: mh_hair2/styles2.json), else absolute (a /data/... data path; a home path elsewhere is then
    refused by write_list, _home_paths)."""
    p, root = os.path.abspath(path), os.path.abspath(ROOT)
    return os.path.relpath(p, root) if p.startswith(root.rstrip(os.sep) + os.sep) else p


def _home_paths(obj):
    """Every string in a list object, dict keys included, that holds _HOME_MARK ('/home/') or starts with the
    repository root (ROOT): a committed list must hold none (round 3)."""
    root, found, todo = os.path.abspath(ROOT), [], [obj]
    while todo:
        x = todo.pop()
        if isinstance(x, dict):
            todo.extend(x)
            todo.extend(x.values())
        elif isinstance(x, (list, tuple)):
            todo.extend(x)
        elif isinstance(x, str) and (_HOME_MARK in x or x.startswith(root)):
            found.append(x)
    return sorted(set(found))


def write_list(obj, out, replace=False):
    """Write a built list (validated first); never over an existing file unless replace, never into the data
    folders it was built from, and never when a string in it holds a home path or a path inside the repository
    (_home_paths: the list is committed). Returns the file's sha256. It never writes the pin (PIN_PATH)."""
    try:
        _deny_from(obj, out, None)
    except LicenceListError as e:
        raise BuildError(f'refusing to write a list the guard would refuse: {e}') from None
    home = _home_paths(obj)
    if home:
        raise BuildError('refusing to write a list that holds a home path or a path inside the repository: '
                         f'{len(home)} string(s), e.g. {home[0][:160]!r}; a committed list records /data/... and '
                         'repo-relative paths only (build it from the repository, with data folders on D:)')
    data_dirs = (STORE, PACK_DIR, CONVERTED_DIR) + tuple(BODY_DIRS) + tuple(LICENSED_ROOTS)
    if _inside(out, [d for d in data_dirs if d]):
        raise BuildError(f'{out}: refusing to write the list into a data folder')
    if os.path.lexists(out) and not replace:
        raise BuildError(f'{out} exists (replace=True / --replace overwrites it)')
    data = (json.dumps(obj, indent=1, sort_keys=True) + '\n').encode('utf-8')
    tmp = out + '.tmp'
    if os.path.lexists(tmp):                         # a crashed write's leftover (a link is removed, not followed)
        os.unlink(tmp)
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, 'O_CLOEXEC', 0), 0o644)
    try:
        with os.fdopen(fd, 'wb') as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, out)
    except BaseException:
        if os.path.lexists(tmp):
            os.unlink(tmp)
        raise
    return _sha_bytes(data)


# ------------------------------------------------------------------------------------------------------------ command
def _say(s):
    print(str(s).encode('utf-8', 'backslashreplace').decode('utf-8'))        # archive names may hold lone surrogates


def _print_verdict(v, limit=40):
    lst = v.get('list') or {}
    if lst.get('error') is not None:
        _say(f"licence guard: REFUSED, list refused: {lst['error']}; nothing was checked (fail closed: every bundle is "
             'refused)')
        return
    where = f"list {lst.get('path')} sha256 {str(lst.get('sha256'))[:16]} lane {lst.get('lane')}"
    if v['ok']:
        _say(f"licence guard: CLEAN, {v['files']} files ({where})")
        return
    _say(f"licence guard: REFUSED, {len(v['refused'])} refused of {v['files']} files ({where})")
    for r in v['refused'][:limit]:
        _say(f"  {r['path']}: " + '; '.join(r['why']))
    if len(v['refused']) > limit:
        _say(f"  ... and {len(v['refused']) - limit} more")


def main(argv=None):
    ap = argparse.ArgumentParser(prog='licence_guard.py', description='Box-bundle licence guard (G30; C19 (b1)).')
    sub = ap.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('check', help='refuse a bundle that carries DiffLocks or SMPL-X files')
    c.add_argument('--list', help='the list (default: LIST_PATH)')
    c.add_argument('--list-sha256', help="pin the list file to this sha256 instead of PIN_PATH's")
    c.add_argument('--hair-manifest', help='the hair library manifest the list must cover (default: MANIFEST)')
    c.add_argument('--put', nargs=2, action='append', default=[], metavar=('LOCAL', 'BOX_PATH'),
                   help='a file or folder and its path on the box (repeatable)')
    c.add_argument('--path', action='append', default=[], help='a file or folder (repeatable)')
    c.add_argument('--manifest', action='append', default=[], help='a JSON bundle manifest (repeatable)')
    c.add_argument('--parts-tsv', action='append', default=[], help="an upload plan's push/parts.tsv (repeatable)")
    c.add_argument('--json', help='also write the verdict here')
    b = sub.add_parser('build', help="build the list from the hair library's manifest and the licensed folders")
    b.add_argument('--lane', choices=LANES, required=True)
    b.add_argument('--out', help='the list file (never over an existing file unless --replace)')
    b.add_argument('--plan', action='store_true', help='print the named paths and a summary of the licensed folders '
                                                       '(reads the JSON files and lists the folders; hashes nothing)')
    b.add_argument('--replace', action='store_true')
    b.add_argument('--hair-manifest')
    b.add_argument('--store')
    b.add_argument('--body-dir', action='append')
    b.add_argument('--pack-dir', help="'' leaves the packed sources out")
    b.add_argument('--converted-dir', help="'' leaves the converted sources out")
    s = sub.add_parser('show', help='validate a list and print what it refuses')
    s.add_argument('--list')
    s.add_argument('--list-sha256')
    s.add_argument('--hair-manifest')
    a = ap.parse_args(argv)
    if a.cmd == 'check':
        if not (a.put or a.path or a.manifest or a.parts_tsv):
            ap.error('check: name at least one --put, --path, --manifest or --parts-tsv')
        try:
            load_list(a.list, a.list_sha256, hair_manifest=a.hair_manifest)     # fail fast, before anything is hashed
        except LicenceListError as e:
            v = _refuse_all([], LIST_PATH if a.list is None else a.list, e)
        else:
            entries = manifest_from_paths([tuple(p) for p in a.put] + list(a.path))
            for p in a.manifest:
                entries += manifest_from_json(p)
            for p in a.parts_tsv:
                entries += manifest_from_parts_tsv(p)
            v = check_bundle(entries, a.list, a.list_sha256, a.hair_manifest)
        if a.json:
            with open(a.json, 'w', encoding='utf-8') as f:
                json.dump(v, f, indent=1)
        _print_verdict(v)
        return 0 if v['ok'] else 4
    if a.cmd == 'build':
        if bool(a.plan) == bool(a.out):
            ap.error('build: give exactly one of --out FILE and --plan')
        named = {'manifest': a.hair_manifest, 'store': a.store, 'body_dirs': a.body_dir, 'pack_dir': a.pack_dir,
                 'converted_dir': a.converted_dir}
        mark = [0]

        def progress(i, n, done, total, _path):     # a line per GiB hashed, and the last one (folders over 1 GiB)
            if total >= 1 << 30 and (done >= mark[0] or i == n):
                print(f'licence guard build: the licensed folders, {i} of {n} files, {done >> 20} of {total >> 20} MiB '
                      'hashed', file=sys.stderr, flush=True)
                mark[0] = done + (1 << 30)
        try:
            if a.plan:
                plan = plan_list(**named)
                files, odd, pruned, missing = _walk_roots(LICENSED_ROOTS)
                plan['roots'] = {'paths': [os.path.abspath(os.path.expanduser(r)) for r in LICENSED_ROOTS],
                                 'files': len(files), 'bytes': sum(size for size, _m in files.values()),
                                 'pruned': pruned, 'missing': missing, 'links_or_special': [p for p, _w in odd]}
                print(json.dumps(plan, indent=1))
                return 0
            obj = build_list(a.lane, progress=progress, **named)
            sha = write_list(obj, a.out, a.replace)
        except (BuildError, OSError) as e:
            print(f'licence guard build: {e}')
            return 3
        counts = {}
        for e in obj['entries']:
            counts[e['class']] = counts.get(e['class'], 0) + 1
        mem = [m for e in obj['entries'] for m in e.get('members') or ()]
        rf = obj['roots']['files']
        rmem = [m for f in rf for m in f.get('members') or ()]
        rnpz = sum(len(f.get('members') or ()) for f in rf
                   if _strip(_norm(os.path.basename(f['path']))).endswith(NPZ_EXT))
        print(f"licence guard build: lane {a.lane}, {len(obj['difflocks_styles'])} DiffLocks styles, entries {counts}, "
              f"npz members {len(mem)} ({sum(m['refused'] for m in mem)} refused by sha), absent {len(obj['absent'])}; "
              f"licensed folders: {len(rf)} files, {sum(f['size'] for f in rf)} bytes, members {len(rmem)} (npz "
              f"{rnpz}, archive {len(rmem) - rnpz}; {sum(m['refused'] for m in rmem)} refused by sha), pruned "
              f"{len(obj['roots']['pruned'])} "
              f"-> {a.out} sha256 {sha} entries_sha256 {obj['entries_sha256']} (not adopted until the coordinator "
              f"writes its sha256 to the pin, {PIN_PATH})")
        return 0
    try:
        d = load_list(a.list, a.list_sha256, hair_manifest=a.hair_manifest)
    except LicenceListError as e:
        print(f'licence guard: list refused: {e} (fail closed: every bundle is refused)')
        return 4
    print(json.dumps(d.summary(), indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
