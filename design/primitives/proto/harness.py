"""Prototype harness tools other than python(code) (SPEC D1): bash, the file tools of the file-based form (read,
write, edit) and the tool-call fallback (one XML tool call per primitive).

bash here is an EMULATOR of the few commands the trajectories use, not a shell: `python FILE [args]` (a script run in
a fresh isolated process, one server transaction; a script that calls any primitive defines the whole character and
must start with face.start_from), `grep [-h] [-n] [-i] PATTERN FILES`, `cat FILE`, `ls [DIR]`, joined by `&&`. grep,
cat and ls also run in isolated processes, so paths are checked by the sandbox, not by string tests. /work is the
episode's real work directory; /lib/chargen is the episode's copy of the library. read/write/edit run here and
open every path beneath /work (or /lib/chargen for reads) with openat2, no symlink on any component (P22 audit A1);
images a script shows are saved
to /work/out/<id>.png, and read() of any PNG returns it stripped of metadata. Every result is escaped and trimmed.
There is no shell (the coordinator's ruling on rules review 2 R4): the agent writes Python cells against the
chargen library (CodeAct) only, and fork and exec stay denied. This emulator remains for the prototype's file-form
and XML-form comparison only.

The agent processes these tools start pass the box self-test first (sandbox.py). A harness is a rented box, with the
one-episode lock, unless CHARGEN_LAPTOP is exactly "1" (S66, fail closed; the test runner and the laptop entry points
set it); on a box the self-test fails unless agent processes run under another uid than the harness (root with the
uid drop) or the lock is on. Run `python -I -B proto/sandbox.py --self-test --box` in the box start script; exit
status 1 means no episode may start.
"""
import ctypes
import errno
import json
import os
import posixpath
import shlex
import stat
import struct
from collections.abc import Mapping

import pngstrip
import sandbox
import textguard
from kernel import result_text, trim  # noqa: F401  (trim kept for old imports)

MAX_WRITE, MAX_READ = 256 * 1024, 1 << 20

# P22 audit A1 (must): every file the tools open under /work or /lib is opened with openat2 beneath the base
# folder, with no symlink, magic link or mount crossing on any component, and must be a regular file of an allowed
# owner (a write also refuses a file with a second hard link). A symlink planted in /work (a keeper of uid E_i can
# make one; agents cannot) never sends T_a outside the episode.
_libc = ctypes.CDLL(None, use_errno=True)
_libc.syscall.restype = ctypes.c_long
NR_OPENAT2 = 437
RESOLVE_NO_XDEV, RESOLVE_NO_MAGICLINKS, RESOLVE_NO_SYMLINKS, RESOLVE_BENEATH = 0x01, 0x02, 0x04, 0x08
RESOLVE = RESOLVE_BENEATH | RESOLVE_NO_SYMLINKS | RESOLVE_NO_MAGICLINKS | RESOLVE_NO_XDEV


def openat2(dirfd, rel, flags, mode=0):
    """openat2(2) of rel beneath dirfd with RESOLVE (close-on-exec). Raises OSError."""
    how = ctypes.create_string_buffer(struct.pack('<QQQ', flags | os.O_CLOEXEC, mode, RESOLVE), 24)
    fd = _libc.syscall(NR_OPENAT2, ctypes.c_int(dirfd), ctypes.c_char_p(os.fsencode(rel)), how, ctypes.c_size_t(24))
    if fd < 0:
        e = ctypes.get_errno()
        raise OSError(e, os.strerror(e), rel)
    return int(fd)


def _safe(text):
    return textguard.safe(text, 4000, 80)


class _FsView(Mapping):
    """Read-only {'/work/<path>': text} view of the work directory (for reports and tests)."""

    def __init__(self, ws):
        self.ws = ws

    def __getitem__(self, vpath):
        try:
            fd = self.ws._open(vpath, os.O_RDONLY)
        except OSError:
            raise KeyError(vpath) from None
        with os.fdopen(fd, errors='replace') as f:
            return f.read()

    def __iter__(self):
        base = self.ws.work
        for dp, _, fs in os.walk(base):
            for f in fs:
                yield '/work/' + os.path.relpath(os.path.join(dp, f), base)

    def __len__(self):
        return sum(1 for _ in self)


class Workspace:
    """The file form's tools over the episode's /work."""

    def __init__(self, server, library=None, timeout=60.0, bwrap=None):
        self.server, self.timeout = server, timeout
        self.bwrap = bool(os.environ.get('CHARGEN_BWRAP')) if bwrap is None else bool(bwrap)
        d = server.dirs()
        self.work = os.path.realpath(d['work'])
        self.lib = os.path.realpath(d['lib'])
        self.saved = {}                   # '/work/out/<id>.png' -> image dict
        self.transcript = []

    @property
    def fs(self):
        return _FsView(self)

    @staticmethod
    def norm(path):
        path = str(path)
        return path if path.startswith('/') else '/work/' + path

    def _where(self, vpath, write=False):
        """(base folder, relative path) of a file under /work (or, to read, /lib); None if the path leaves them or
        names the folder itself."""
        vpath = posixpath.normpath(self.norm(vpath))
        for top, base, ok in (('/work', self.work, True), ('/lib', self.lib, not write)):
            if ok and vpath.startswith(top + '/'):
                return base, vpath[len(top) + 1:]
        return None

    def _owners(self):
        """Owners a file the tools open may have: this process, and the agent's uid (S33: the slot's E_i; a root
        harness: 65534)."""
        out = {os.geteuid()}
        uid = getattr(getattr(self.server, 'slot_session', None), 'uid', None)
        if type(uid) is int:
            out.add(uid)
        if os.geteuid() == 0:
            out.add(65534)
        return out

    def _open(self, vpath, flags, mode=0, write=False, mkdirs=False):
        """An fd for a /work (or /lib) file, opened beneath its base with openat2 (RESOLVE: no symlink on any
        component), that is a regular file of an allowed owner (and, to write, has one link). mkdirs makes missing
        folders one component at a time, each opened the same way. Raises OSError (FileNotFoundError if missing)."""
        w = self._where(vpath, write)
        if w is None:
            raise PermissionError(errno.EACCES, 'outside the episode', str(vpath))
        base, rel = w
        dfd = os.open(base, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
        try:
            if mkdirs:
                *parents, rel = rel.split('/')
                for name in parents:
                    try:
                        nfd = openat2(dfd, name, os.O_RDONLY | os.O_DIRECTORY)
                    except FileNotFoundError:
                        os.mkdir(name, 0o777, dir_fd=dfd)
                        nfd = openat2(dfd, name, os.O_RDONLY | os.O_DIRECTORY)
                    os.close(dfd)
                    dfd = nfd
            fd = openat2(dfd, rel, flags, mode)
        finally:
            os.close(dfd)
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_uid not in self._owners() or (write and st.st_nlink != 1):
            os.close(fd)
            raise PermissionError(errno.EACCES, 'not a regular file of this episode', str(vpath))
        return fd

    def _size(self, vpath):
        """The size of a /work file, 0 if it does not exist yet."""
        try:
            fd = self._open(vpath, os.O_RDONLY, write=True)
        except FileNotFoundError:
            return 0
        try:
            return os.fstat(fd).st_size
        finally:
            os.close(fd)

    def _out(self, text, images=()):
        text = _safe(text)
        return {'text': text, 'images': list(images)}

    # ---------------------------------------------------------------------------------------------- file tools
    def write(self, path, content):
        p = self.norm(path)
        if self._where(p, write=True) is None:
            return self._out(f'error: {p} is outside /work (write under /work)')
        if not isinstance(content, str) or len(content) > MAX_WRITE:
            return self._out(f'error: content is text of at most {MAX_WRITE} characters')
        try:
            old_size = self._size(p)                   # the agent's quota applies here too
        except OSError as e:
            return self._out(f'error: cannot write {p} ({e.strerror or type(e).__name__})')
        if sandbox.work_size(self.work, strict=sandbox.S33) - old_size + \
                len(content.encode('utf-8', 'surrogatepass')) > sandbox.WORK_QUOTA:
            return self._out(f'error: /work would go over its quota ({sandbox.WORK_QUOTA >> 20} MiB or '
                             f'{sandbox.MAX_ENTRIES} entries); delete files first')
        try:
            fd = self._open(p, os.O_WRONLY | os.O_CREAT, 0o644, write=True, mkdirs=True)
        except OSError as e:
            return self._out(f'error: cannot write {p} ({e.strerror or type(e).__name__})')
        os.ftruncate(fd, 0)
        with os.fdopen(fd, 'w') as f:
            f.write(content)
        self.saved.pop(p, None)
        n = content.count('\n') + (0 if content.endswith('\n') else 1)
        return self._out(f'wrote {p} ({n} lines)')

    def _read_text(self, vpath, write=False):
        fd = self._open(vpath, os.O_RDONLY, write=write)
        with os.fdopen(fd, 'rb') as f:
            return f.read(MAX_READ).decode('utf-8', 'replace')

    def edit(self, path, old, new):
        p = self.norm(path)
        try:
            src = self._read_text(p, write=True)
        except OSError:
            return self._out(f'error: no file {p}')
        n = src.count(old) if isinstance(old, str) and old else 0
        if n != 1:
            return self._out(f'error: the old text occurs {n} times in {p}; it must occur exactly once')
        return self.write(p, src.replace(old, new if isinstance(new, str) else ''))

    def read(self, path):
        p = self.norm(path)
        try:
            fd = self._open(p, os.O_RDONLY)
        except OSError:
            return self._out(f'error: no file {p}')
        with os.fdopen(fd, 'rb') as f:
            if p in self.saved:
                img = self.saved[p]
                return self._out(f'{p} ({img["size"][0]}x{img["size"][1]})', [img])
            if p.lower().endswith('.png'):
                try:
                    clean = pngstrip.strip(f.read(pngstrip.MAX_BYTES + 1))
                    w, h = int.from_bytes(clean[16:20], 'big'), int.from_bytes(clean[20:24], 'big')
                except (ValueError, OSError):
                    return self._out(f'error: {p} is not a readable PNG')
                return self._out(f'{p} ({w}x{h})', [{'image_id': os.path.basename(p), 'view': 'file',
                                                     'size': [w, h], 'stripped_bytes': len(clean)}])
            v = f.read(MAX_READ).decode('utf-8', 'replace')
        return self._out('\n'.join(f'{i:5d}\t{x}' for i, x in enumerate(v.split('\n'), 1)))

    # ---------------------------------------------------------------------------------------------- bash emulator
    def bash(self, cmd):
        outs = []
        if self.server.closed:
            return self._out('the episode is over (submitted)')
        try:
            parts = [shlex.split(part.strip()) for part in str(cmd).split('&&')]
        except ValueError as e:
            return self._out(f'bash: {e}')
        for argv in parts:
            text, ok = self._one(argv)
            if text:
                outs.append(text)
            if not ok:
                break
        out = self._out('\n'.join(outs))
        self.transcript.append({'code': str(cmd), 'result': out['text']})
        return out

    def _one(self, argv):
        if not argv:
            return '', True
        if argv[0] == 'python':
            return self._python(argv[1:])
        if argv[0] in ('grep', 'cat', 'ls'):
            return sandbox.run_util(self.server, argv, timeout=min(self.timeout, 10.0), bwrap=self.bwrap)
        return f'{argv[0]}: not available in this emulator', False

    def _python(self, args):
        if not args:
            return 'python: give a file', False
        p = self.norm(args[0])
        try:
            src = self._read_text(p, write=True)
        except OSError:
            return f'python: can\'t open file {p}', False
        r = sandbox.run_script(self.server, src, p, os.path.basename(p), argv=args[1:], timeout=self.timeout,
                               bwrap=self.bwrap)
        saved = []
        for i in r['end']['shown']:
            img = self.server.images.get(i)
            if not img or not img.get('path'):
                continue
            vp = f'/work/out/{i}.png'
            try:
                fd = self._open(vp, os.O_WRONLY | os.O_CREAT, 0o644, write=True, mkdirs=True)
            except OSError:
                continue
            os.ftruncate(fd, 0)
            with open(img['path'], 'rb') as f, os.fdopen(fd, 'wb') as g:
                g.write(f.read())
            self.saved[vp] = self.server._pub(img)
            saved.append(f'out/{i}.png')
        if saved:
            r['end']['notes'].append('[saved ' + ' '.join(saved) + ']')
        return result_text(r), r['ok']


class XmlTools:
    """The tool-call fallback: every primitive, measure, skill (skill.<name>) and doc.* call is one tool call. No
    agent code runs here: arguments are values only, and skills are the shipped library's code."""

    def __init__(self, server, library, bwrap=None):
        self.server, self.library = server, library
        self.client = library._connect(server)
        import chargen.skills as skills
        self.skills = skills
        self.ws = Workspace(server, library, bwrap=bwrap)           # for docs("skills")

    def _begin(self, label, args=None):
        # the tool call is the cell's source: an exact repeat of the previous call gets the S19 note (adjust_* and
        # add_light add again), as a repeated python cell does
        src = None
        if args is not None:
            try:
                src = json.dumps({'call': label, 'args': args}, sort_keys=True, default=repr)
            except (TypeError, ValueError):
                src = None
        self.server.begin(label, client=self.client.token, source=src)

    def call(self, name, args):
        s = self.server
        if s.closed:
            return {'text': 'the episode is over (submitted)', 'images': []}
        if not isinstance(args, dict):
            return {'text': 'error: arguments are an object of named values', 'images': []}
        if name == 'render':
            self._begin('render')
            r = self.client.handle('render', args)
            res = s.end('error' not in r)
            if 'error' in r:
                return {'text': _safe('error: ' + r['error']), 'images': []}
            tier = args.get('tier', 'P1')
            text = '; '.join(f"{d['image_id']} {d['view']}" for d in r['ok']) + f'; tier {tier}; ' + \
                res['status'].strip('[]')
            return {'text': _safe(text), 'images': [s._pub(s.images[d['image_id']]) for d in r['ok']
                                                    if d['image_id'] in s.images]}
        if name == 'docs':
            if args.get('name') == 'skills':
                return {'text': self.ws.bash('grep -h "^def " /lib/chargen/skills/*.py')['text'], 'images': []}
            return {'text': 'docs: see help()', 'images': []}
        if name.startswith('skill.'):
            fn = getattr(self.skills, name[6:], None) if name[6:] in getattr(self.skills, '__all__', ()) else None
            if fn is None:
                return {'text': _safe(f'error: no skill {name[6:64]}'), 'images': []}
            try:
                for k, v in args.items():
                    s._pixel_rule(name, k, v)
            except Exception as e:
                return {'text': _safe(f'error: {e}'), 'images': []}
            self._begin(name, args)
            try:
                fn(**args)
                ok, err = True, ''
            except BaseException as e:            # nothing escapes the transaction
                ok, err = False, f'error: {textguard.clip(str(e), 600)}'
            res = s.end(ok)
            return {'text': _safe('\n'.join(([err] if err else []) + res['notes'] + [res['status']])), 'images': []}
        self._begin(name, args)
        r = self.client.handle(name, args)
        res = s.end('error' not in r)
        if 'error' in r:
            return {'text': _safe('error: ' + r['error']), 'images': []}
        v = r['ok']
        head = v['text'] if isinstance(v, dict) and 'text' in v else ('ok' if v is None else str(v))
        return {'text': _safe('\n'.join([head] + res['notes'])), 'images': []}
