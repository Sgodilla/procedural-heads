"""R3a small-task starts at generation time (P26a part 3, coordinator rulings 1 and 5 of 16 Nov).

small_start_authority(start, gates)  the R3aFaceAuthority an episode on that start uses: its registry is the start's
                                     one person face (r3a_target.small_start's registry_entry), gated like an agent's
                                     authority (gates {'person': r3a_gate.Gate}); screening=True only for tests and
                                     smokes. The face is read, admitted and gate-checked when the authority is built.
                                     authority.guard() is the shared label-free guard (placed_guard).
precheck_adjust(authority, start, adjusts)
                                     the server's verdict on a planned list of face.adjust_<f>(delta_mm) calls on that
                                     start, call by call, as an episode's server would give it:
  arguments   only api.json's delta_mm (an unknown argument refuses, the first in the call's order, with the server's
              nearest-name hint; a missing one refuses); the value through the proto DSL's own check_value (a number,
              clamped to the per-call range with a note; NaN or a non-number refuses)
  face ops    at most the proto server's MAX_FACE_OPS edits since the start (more refuse)
  the sum     clamped as the proto server clamps it (server.py _prim): d' = min(max(d, -R - sum), R - sum), R the
              range bound, with a note
  control     the authority's check_call (BlenderBackend.on_prim, part 3 review M1): a feature whose control is not
              built on the real server refuses (code 'control', the server's text), at any delta, zero included;
              the server asks after the clamp, whether or not the document changed
  zero        d' == 0 changes nothing (scene_doc: no op, no evaluation)
  the face    after each call that changes the sum, FaceAuthority.evaluate of the canonical face part
              {load: the start's face ref, start: None, fit: None, mix: {}, sum: the non-zero sums in FACE_ADJUST
              order} (backend.FaceAuthority.canonical's form for a loaded face); a refusal is the server's own text
              (BlenderBackend.update_face's mapping): PlacedFaceRefusal as is, FaceGeometryError and FaceLibraryError
              as 'face: <e>; the call changed nothing', ValueError/FileNotFoundError/LinAlgError as the server's
              fixed text, its 'ref' the precheck's own detail count (d1: the first refusal stops the plan; the
              server's ref numbers its episode's details log, and the exception's words are kept by neither reply)
  returns     {ok, call (the refused call's index or None), code ('' | r3a_reach.refused_by's codes | 'geometry' |
              'anchor' | 'library' | 'error' | 'args' | 'max_ops' | 'control'), text, sums, notes, rest_key
              (FaceEval.key of the last face evaluated: the sha256 of its float32 rest), n_evaluated}
              The first refused call stops the plan (ok False); the sums are those before it. The notes are the
              server's clamp notes, the refused call's included (the server drops a refused call's notes).
The texts are the server's (server.py _prim, BlenderBackend.update_face and check_call), so the verdicts and the
texts agree with a real generator server's call by call (the slot3 cross-check).
Nothing here opens a label file; the start's face is the only face file read. The slot3 cross-check of a few
plans against a real generator server is runner/tests/m4_r3a_small_blender_test.py (opt-in).

Run in a process that imports scene_server/backend (scene_server on sys.path): one BLAS thread, set here before
numpy loads (as r3a_reach).
"""
import os
import sys

BLAS1 = {'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'}
for _k, _v in BLAS1.items():           # one BLAS thread before numpy loads (backend pins it)
    os.environ[_k] = _v

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SCENE = os.path.join(ROOT, 'scene_server')
ADJUST = 'face.adjust_'
EVAL_ERROR = 'the face could not be evaluated ({}, ref d1); the call changed nothing'      # update_face's text


class SmallStartError(RuntimeError):
    """A start or a plan this module cannot take (not a refusal of the plan)."""


def _imports():
    if SCENE not in sys.path:
        sys.path.insert(0, SCENE)
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    import backend as B
    import server as S                             # proto/server.py, on the path through backend
    import dsl                                     # design/primitives/dsl.py, on the path through server
    import scene_doc as SD
    import runner.r3a_faces as F
    import runner.r3a_reach as RE
    return B, F, SD, S, dsl, RE


def _start_ref(start):
    if not isinstance(start, dict) or not isinstance(start.get('face'), dict):
        raise SmallStartError('the start is not r3a_target.small_start\'s result')
    face = start['face']
    if set(face) != {'library', 'id', 'sha256'}:
        raise SmallStartError('the start\'s face is not a {library, id, sha256} ref')
    return dict(face)


def small_start_authority(start, gates=None, screening=False):
    """The R3aFaceAuthority of a small start (module docstring): its registry is the start's registry_entry only."""
    _B, F, *_ = _imports()
    face = _start_ref(start)
    entry = start.get('registry_entry')
    if not isinstance(entry, dict) or set(entry) != {face['id']} or entry[face['id']].get('sha256') != face['sha256']:
        raise SmallStartError('the start\'s registry entry is not its face at its sha256')
    fa = F.authority_class()(dict(entry), gates=gates, screening=screening)
    fa.load(face['library'], face['id'], sha256=face['sha256'])
    return fa


def precheck_adjust(authority, start, adjusts):
    """The server's verdict on planned face.adjust calls on a small start (module docstring)."""
    B, F, SD, S, dsl, RE = _imports()
    import numpy as np
    FL = B.FL
    ref = _start_ref(start)
    authority.face_of(ref)                          # the authority serves this start's face (or refuses)
    if not isinstance(adjusts, (list, tuple)):
        raise SmallStartError('the plan is a list of {name, args} calls')
    sums, notes, n_ops, n_eval, key = {}, [], 0, 0, None

    def result(ok, i=None, code='', text=None):
        return {'ok': ok, 'call': i, 'code': code, 'text': text,
                'sums': {n: sums[n] for n in SD.FACE_ADJUST if sums.get(n)}, 'notes': list(notes),
                'rest_key': key, 'n_evaluated': n_eval}

    for i, c in enumerate(adjusts):
        if not (isinstance(c, dict) and set(c) == {'name', 'args'} and isinstance(c['args'], dict)):
            raise SmallStartError(f'call {i} is not {{name, args}}')
        name, kw = c['name'], dict(c['args'])
        if name not in SD.FACE_ADJUST:
            raise SmallStartError(f'call {i}: {str(name)[:40]!r} is not a face.adjust_<feature> primitive')
        A = SD.LANG.prims[name]
        bad = [k for k in kw if k not in A]                    # the server's order: the call's own
        if bad:
            return result(False, i, 'args', f'{name} has no argument {bad[0]}; it takes {", ".join(A)}'
                                            f'{S.nearest(bad[0], list(A), 1)}')
        if 'delta_mm' not in kw:
            return result(False, i, 'args', f'{name} needs delta_mm')
        try:
            d, msg = dsl.check_value(A['delta_mm'], kw['delta_mm'], name)
        except dsl.DSLError as e:
            return result(False, i, 'args', str(e))
        if msg:
            notes.append(f'{name}: {msg}')
        if n_ops >= S.MAX_FACE_OPS:
            return result(False, i, 'max_ops', f'{name}: the face holds {S.MAX_FACE_OPS} edits since its start, '
                                               f'the most a character file keeps; restore a checkpoint, undo, or '
                                               f'start_from again')
        R = A['delta_mm']['range'][1]
        off = sums.get(name, 0.0)
        d2 = min(max(d, -R - off), R - off)
        if d2 != d:
            notes.append(f'{name}: delta_mm {d:g} clamped to {d2:g}: the summed edit of this feature since the '
                         f'start or fit stays within +-{R:g} mm')
        try:
            authority.check_call(name, dict(kw, delta_mm=d2))    # on_prim: the control must be built (M1)
        except S.Refused as e:
            return result(False, i, 'control', str(e))
        if d2 == 0:
            continue                                # scene_doc: no change, no face op, no evaluation
        trial = dict(sums, **{name: off + d2})
        fs = {'load': dict(ref), 'start': None, 'fit': None, 'mix': {},
              'sum': {n: trial[n] for n in SD.FACE_ADJUST if trial.get(n)}}
        n_eval += 1
        try:
            ev = authority.evaluate(fs)
        except B.PlacedFaceRefusal as e:
            return result(False, i, RE.refused_by(str(e)), str(e))
        except B.FaceGeometryError as e:
            return result(False, i, 'geometry', f'face: {e}; the call changed nothing')
        except FL.FaceLibraryError as e:
            return result(False, i, 'anchor' if 'anchor patch' in str(e) else 'library',
                          f'face: {e}; the call changed nothing')
        except (ValueError, FileNotFoundError, np.linalg.LinAlgError) as e:
            return result(False, i, 'error', EVAL_ERROR.format(type(e).__name__))
        sums, n_ops = trial, n_ops + 1
        key = ev.key if ev is not None else None
    return result(True)
