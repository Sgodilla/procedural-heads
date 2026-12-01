"""Prototype of the agent's persistent Python session (SPEC D1, D9): the `python(code)` tool.

One namespace that persists across cells, with `cg` (chargen) and `np` (numpy) imported. It lives in an isolated
child process (proto/sandbox.py): never in the server's process, no environment, no network, no threads or
processes, read-only library and task, writable /work only. Every cell is a server transaction: a cell that fails in
any way (an exception of any kind, SystemExit, a timeout, a killed process) changes nothing in the character. If the
process had to be stopped, the next cell starts a fresh one (variables are gone; the character is intact).

Output = what the cell printed, the server's notes, a trimmed traceback (frames of the agent's own code only, plus
the clipped message) and one status line; the WHOLE result is escaped (no control tokens) and trimmed to 4,000
characters / 80 lines. images = those the cell passed to cg.show().
"""
import os

import sandbox
import textguard

MAX_CHARS, MAX_LINES = 4000, 80
PREAMBLE = 'import chargen as cg\nimport numpy as np\n'
RESTARTED = 'the python session restarted: variables are gone; the character is intact'


def trim(text, max_chars=MAX_CHARS, max_lines=MAX_LINES):
    return textguard.trim(text, max_chars, max_lines)


def result_text(r):
    """One tool result from a sandbox run: output, notes, error, status; escaped and trimmed as a whole."""
    end = r['end']
    parts = [r['out'].rstrip('\n')] if r['out'].strip() else []
    parts += end['notes'] + ([r['err']] if r['err'] else []) + [end['status']]
    return textguard.safe('\n'.join(parts), MAX_CHARS, MAX_LINES)


def run_source(server, source, filename, label, g=None, script=False, argv=(), timeout=60.0):
    """Run source once in a fresh isolated process as one transaction (compatibility helper for probes).
    Returns (stdout, error text, server end result). g is ignored: the agent's namespace never lives here."""
    if script:
        r = sandbox.run_script(server, source, filename, label, argv=argv, timeout=timeout)
    else:
        c = sandbox.Child(server, 'kernel', timeout=timeout)
        try:
            r = c.run(source, filename, label, source=source)
        finally:
            c.kill()
    return r['out'], r['err'], r['end']


class Kernel:
    def __init__(self, server, library=None, timeout=60.0, bwrap=None, limits=None):
        self.server, self.timeout, self.limits = server, timeout, limits
        self.bwrap = bool(os.environ.get('CHARGEN_BWRAP')) if bwrap is None else bool(bwrap)
        self.n, self.child, self.restarts = 0, None, 0
        self.transcript = []               # [{'code', 'result'}] for textguard.scan_transcript
        server.add_closer(self.close)

    def _ensure(self):
        if self.child is None or not self.child.alive():
            restarted = self.child is not None
            self.child = sandbox.Child(self.server, 'kernel', timeout=self.timeout, bwrap=self.bwrap,
                                       limits=self.limits)
            self.restarts += restarted
        return self.child

    def run(self, code):
        self.n += 1
        if self.server.closed:
            return {'text': 'the episode is over (submitted)', 'images': [], 'ok': False}
        if not isinstance(code, str):
            return {'text': 'python: code is text', 'images': [], 'ok': False}
        r = self._ensure().run(code, f'<cell {self.n}>', f'cell {self.n}', source=code)
        if r['abnormal']:
            r['end']['notes'].append(RESTARTED)
            self.child = None
        text = result_text(r)
        imgs = [self.server._pub(self.server.images[i]) for i in r['end']['shown'] if i in self.server.images]
        self.transcript.append({'code': code, 'result': text})
        return {'text': text, 'images': imgs, 'ok': r['ok']}

    def close(self):
        if self.child is not None:
            self.child.kill()
            self.child = None
