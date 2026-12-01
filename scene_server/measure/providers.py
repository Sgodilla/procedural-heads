"""Authority-side providers of the measures' trusted inputs (client.PROVIDERS is this table).

A provider is fn(server, backend, images, kw) -> JSON-able, run by MeasureClient.measure on the authority (lfm3-probe
Python) before the request goes to the service. images: {role: [the client's image dicts: id, kind, tier, view,
version, size, shot, path, sha256]}; the full proto records stay in server.images. A provider reads documents and the
face authority only, never a target, a reference's record values or the episode's secrets. Its refusal
(rules.AgentRefusal) is agent text and passes the client's no-leak scan; any other exception is a defect.

  f_current   compare_shape: the 13 observed features (mm; fit_measured.OBSERVED order, which equals frozen
              shape.OBSERVED: a test pins it) of the renders' face, from the renders' own document state (the render
              record's 'state') through backend.face: canonical -> evaluate -> fitter().observe_placed. A function of
              the document only (ruling Q1 of 09:11: printed as current_mm). The renders of one call show one
              document version (the proto server refuses others; this refuses them again). A reference id given
              as a render is a fixed refusal. Each render's record must carry the face part key of the face
              evaluated here (face_key: the worker's cache key of backend.specs()'s face spec, which names the rest
              sha256 and the face's source): a face re-loaded after the render (generator mode) is a defect, never
              a number for another face.
  fit_ok      compare_shape: True when face.fit_measured would be served on the renders' face, so the body prints
              'fit_args' only then (registry: an optional row). False when the renders' document
              has no face_start (the proto server refuses a fit there: every loaded face, R3a's included) or when
              backend.face.fit_refusal names the face (a loaded placed face, a face outside identity_v1). The same render
              checks as f_current; it reads no target.
"""
import types

from . import rules
from . import shape as S

TEXT_STATES = ('compare_shape: the renders show different states; render the views again in one render() call and '
               'compare those')
TEXT_NO_FACE = 'compare_shape: the renders show no face yet; start or load a face, render it and compare again'
TEXT_RENDER_IDS = ('compare_shape: renders take render ids (r1 ...); {iid} is a reference, so give it in refs and its '
                   'match render in renders')


def _doc_of(state):
    """A document-like view of a render record's state (proto Server._state: face_start, face_fit, face_mix,
    face_delta = the summed face deltas) for FaceAuthority.canonical, which reads face_start, face_fit, face_mix and
    face_sum."""
    if not isinstance(state, dict) or not all(k in state for k in ('face_start', 'face_fit', 'face_mix',
                                                                    'face_delta')):
        raise RuntimeError('the render record carries no document state')
    return types.SimpleNamespace(face_start=state['face_start'], face_fit=state['face_fit'],
                                 face_mix=state['face_mix'] or {}, face_sum=state['face_delta'] or {},
                                 face_shape=state.get('face_shape'))


def face_key(backend, ev):
    """The face part key a render of this evaluated face carries (shot record 'face_key'): cache.with_keys of
    backend.specs()'s face spec (m2_shape_test.RealAuthority pins the two equal on the real backend)."""
    import cache as PC                                        # scene_server/cache.py (the authority's sys.path)
    spec = {'template': (getattr(backend, 'template', None) or {}).get('id', 'template'), 'rest_sha256': ev.key,
            'source': dict(ev.source) if ev.source else None}
    return dict(PC.with_keys({'face': spec}))['face']['key']


def _render_record(server, images):
    """(the request's render dicts, the first render's full record), after the checks every provider makes."""
    rens = images.get('renders') or []
    for i in rens:
        if i.get('kind') == 'reference':
            raise rules.AgentRefusal(TEXT_RENDER_IDS.format(iid=i.get('id')))
    if not rens or len({i.get('version') for i in rens}) != 1:
        raise rules.AgentRefusal(TEXT_STATES)
    rec = server.images.get(rens[0]['id'])
    if not isinstance(rec, dict) or rec.get('kind') != 'render' or rec.get('version') != rens[0].get('version'):
        raise RuntimeError('the render record differs from the request')
    return rens, rec


def f_current(server, backend, images, kw):
    rens, rec = _render_record(server, images)
    face = backend.face
    ev = face.evaluate(face.canonical(_doc_of(rec.get('state')), backend.gen))
    if ev is None:
        raise rules.AgentRefusal(TEXT_NO_FACE)
    want = face_key(backend, ev)
    for i in rens:
        r = server.images.get(i.get('id'))
        shot = r.get('shot') if isinstance(r, dict) else None
        if not isinstance(shot, dict) or shot.get('face_key') != want:
            raise RuntimeError('a render record does not carry the face part key of the face evaluated now')
    y = face.fitter().observe_placed(ev.W, ev.t_place)       # fit_measured.OBSERVED order == frozen shape.OBSERVED
    if len(y) != len(S.OBSERVED):
        raise RuntimeError(f'observe_placed gave {len(y)} values for {len(S.OBSERVED)} features')
    return {f: float(y[i]) for i, f in enumerate(S.OBSERVED)}


def fit_ok(server, backend, images, kw):
    _, rec = _render_record(server, images)
    doc = _doc_of(rec.get('state'))
    if doc.face_start is None:                               # the proto server's start-first refusal
        return False
    face = backend.face
    return face.fit_refusal(face.canonical(doc, backend.gen)) is None


def pose_signal(server, backend, images, kw):
    """compare_shape (Round A): True where expressions are built: a reference photo may then show one, and the
    body reads the photo's own pose signal (expr_signal). False elsewhere: the body is as it was."""
    return 'expr' in getattr(backend, 'built', ())


PROVIDERS = {'f_current': f_current, 'fit_ok': fit_ok, 'pose_signal': pose_signal}
