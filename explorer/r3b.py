"""Sets of people for the explorer (R3b, 21-22 Nov 2026, and every set made the same way after it), person by person.

R3a's reader (data.Store) walks a dataset-mode run: plan, journal, staged people. The sets with hair were made
another way (rented boxes, one job folder per batch, then one training export), so they have their own reader. A set
is: job-output folders + reference photos + draw tables + its adult pass list, and optionally a training export and a
trained model's results. Sets are added in the config file; a set whose folders are still empty or missing shows as
empty and fills in when the files land (the folders are looked at again every CHECK_S seconds). Standard library only.

  Sets(cfg)                  every set of the config by key; .listing(), .flag(key, body), .thumb_jobs()
  SetStore.wall()            every shown person as one row (what varies, the pictures of the wall), the facet
                             labels, the task kinds, and the evidence behind "what is fixed or weak"
  SetStore.person(pid)       one person: reference photos, drawn values, the full build and the short task step by
                             step (code, reply, pictures, what is trained on), the trained model's answers when held out
  SetStore.trace(recid)      one example as the model reads it, and as one raw training text
  SetStore.model()           the trained model on the held-out people: the metrics file, every held-out turn (exact
                             or not), the live probe cases and the live full builds
  SetStore.image / .thumb    one picture by its key (a sha256 of a job picture, ref.<person>.<n>, live.<name>)
  SetStore.thumb_jobs()      the small copies not made yet (explorer/thumbs.py makes them)
  Flags                      the owner's review flags of a set ("defect" + a note on a person or a picture): the one
                             thing this app writes besides its cache; a JSON file per set under flags_root

THE RULES THIS FILE KEEPS
  Adults only   a person is indexed only when their id is in the block's pass list (the adult check). The filter runs
                on the id before a folder of that person is opened, a record of theirs is kept or a picture is given
                a key: nothing of a person who is not on a list can be listed, thumbnailed, counted or served.
                The owner ended the adult check on 23 Nov 2026: a set made after it has no pass list. Such a set
                is shown as its export has it (kept_only) and its people are the people its export names.
  Places        environment (HDRI) ids never leave the server: every answer passes SetStore._out, which replaces them
                with 'place_NNN' (the Places class below) and removes absolute paths.
  No labels     no person label (age or other) is read. The one age signal is the wrinkle level of a person's skin texture
                (Epic's texture attribute file); the labels file beside it is never opened.
  Local only    pictures are served from where they are; small copies go to cache_root, flags to flags_root.

Config (load_config): top-level cache_root, flags_root, skin_attributes (Epic's texture attribute file), old_name and
  old_note (how the page labels the config's older 'datasets', served at /r3a) and
  sets: [{key, name, note?, export_root? (train.jsonl, val.jsonl, system_r3a_code.txt, export_stats.json),
          system_file?, gen_root? (metrics_v2.json, gen_tuned.s*.jsonl, gen_base.s*.jsonl),
          live_root? (probe2_report.json, full_builds_compare.json, out_full*/), kept_only?,
          blocks: [{key, jobs: [job roots], draw?: draw-table folder, refs?: reference photos, pass: pass list,
                    export?: the block's export folder, keep?: [adult-read files of its examples]}]}]

A FINISHED SET SHOWN AS ITS EXPORT (kept_only: true; the 2,000-person run of 22 Nov)
  Kept only     an example exists for the page only when its (run, task id) is a row of its block's export
                (<export>/train.jsonl, val.jsonl): what the adult read or any other export rule dropped is never
                indexed, so it cannot be listed, counted, thumbnailed or reached by a URL. A person is shown only
                with a kept example AND their id on the block's pass list.
  Pictures      the pictures of an example are the ones its export row names, served from <export>/images/. A full
                build's check shot is served only when the adult read passed exactly that picture. A picture the
                adult read failed in any example is never given a key, whoever else names it (keep files).
  Dropped       the page gets the export's own counts by reason (final_stats.json): numbers, no pictures.
"""
import hashlib
import importlib.util
import json
import math
import os
import re
import threading
import time

from . import data as D
from . import views as V

VERSION = 'explorer_set_index/17'
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PID_RE = re.compile(r'^dev\d{5}$')
REF_FILE_RE = re.compile(r'^ref([1-9])\.png$')
SHA_RE = re.compile(r'^[0-9a-f]{64}$')
KEY_RE = re.compile(r'^(?:[0-9a-f]{64}|ref\.dev\d{5}\.[1-9]|live\.[A-Za-z0-9_]{1,80})$')
RECID_RE = re.compile(r'^[a-z][a-z0-9_]{1,11}\.\d{1,2}\.[a-z][a-z0-9]{1,11}\.[A-Za-z0-9_]{1,96}$')
BATCH_RE = re.compile(r'^(?:[a-z]\d{1,4}){1,2}$')      # b01, r3, p01b09 (part and batch of a large run)
TASK_RE = re.compile(r'^[A-Za-z0-9_]{1,96}$')
THUMB_W = {'s': 150, 'm': 360}
# the page's blocks: the train block of the draw is split by the export (train.jsonl / val.jsonl)
BLOCKS = [('train', 'Training', 'In train.jsonl: the model learned from these people.'),
          ('heldout', 'Held out', 'In val.jsonl: drawn with the training people, never trained on. The trained '
                                  "model's answers are shown next to the script's."),
          ('eval', 'Eval', 'A separate block of people: full builds made by the script, kept for later scoring.'),
          ('test', 'Test', 'Two separate blocks of people: full builds for one, short tasks for the other.'),
          ('test_full', 'Test: full builds', 'A separate block of people, never trained on: one full build each.'),
          ('test_small', 'Test: short tasks', 'A separate block of people, never trained on: short tasks only.'),
          ('dev', 'Dev', 'A small block for trying things out: a full build and a short task each.')]
BLOCK_OF = {'eval': 'eval', 'test_full': 'test', 'test_small': 'test', 'dev': 'dev'}
# a set that shows only what its export kept (kept_only) names its two test blocks apart
BLOCK_OF_KEPT = {'eval': 'eval', 'test_full': 'test_full', 'test_small': 'test_small', 'dev': 'dev'}
# (family key, label, what the instruction asks for)
KINDS = [
    ('full_episode', 'Full build', 'Photos of a person in, a matching head out: camera, light, skin, face, hair, eyes.'),
    ('face_delta', 'Face edit', 'Move one face feature by a number of millimetres.'),
    ('hair_edit', 'Hair edit', 'Change the hair style or its colour.'),
    ('iris_edit', 'Iris edit', 'Change one of the three iris colour values.'),
    ('eyes_edit', 'Eye-white edit', 'Brighten or darken the whites of the eyes.'),
    ('skin_edit', 'Skin edit', 'Change tone, texture, shine, pore depth or redness.'),
    ('camera_edit', 'Camera edit', 'Change the view, the lens, the framing or the white balance.'),
    ('env_edit', 'Light edit', 'Add a light or change the surroundings.'),
    ('expr_set', 'Set an expression', 'Put an expression on a face at rest: a smile, a grin, a laugh, surprise.'),
    ('expr_change', 'Change an expression', 'Change the look of the face: more or less of its expression, where the eyes look, '
                                             'or back to a face at rest.'),
    ('multi_edit', 'Two or three edits at once', 'Two or three unrelated changes asked for in one sentence.'),
    ('partial_update', 'Change one value, keep the rest', 'One argument of a call changes; the others must stay.'),
    ('lookup', 'Look a name up first', 'The request names a thing in plain words; the code must search, then use what it found.'),
    ('cannot_do', 'Say it cannot be done', 'The request has no call (glasses, makeup ...): say so, change nothing, submit.'),
    ('plain_words', 'Plain words', 'A request in everyday words that match no call name: find the right call and use it.'),
    ('relative_change', 'A bit more, a bit less', 'A relative request ("a bit greyer"): read the value, then set it one step up or down.'),
    ('colour_word', 'A colour by name', 'A colour name sets every value of its row (hair or eyes).'),
    ('style_and_colour', 'Style and colour together', 'A hair style and a colour, or hair colour and eye colour, in one request.'),
    ('mixed_part', 'Partly possible', 'One or two possible parts and one impossible: do the possible ones and name the rest.'),
    ('not_found', 'Nothing found', 'The look-up finds nothing: try a nearer word, or say that nothing like it exists.'),
    ('recovery:undo_replace', 'Undo, then redo', 'The last edit was wrong: take it back and do the right one.'),
    ('recovery:undo_replace_keep', 'Undo one, keep the other', 'Two edits were made; one was wrong and is replaced.'),
    ('recovery:fix_lookup', 'Fix a wrong name', 'A call failed on a name that does not exist: look it up and try again.'),
    ('recovery:fix_traceback', 'Fix a crash', 'The last cell crashed: read the error and write it correctly.'),
]
KIND_BY = {k[0]: k for k in KINDS}
# A look-and-fix build can carry faults planted on purpose (oracle_r2 r3b.14): one call of a stage's cell is written
# wrong, the stage's picture shows it, and the next cell says in one sentence what does not match and puts it right.
# The job's outcomes file names them. (stage, kind) -> what was wrong, in plain words.
FAULT_WORDS = {'light_strength': 'the strength of the light', 'light_side': 'the side the light comes from',
               'yaw': 'the turn of the view', 'framing': 'how much of the frame the head fills',
               'offset': 'where the head sits in the frame',
               'feature': 'one face feature', 'hair_style': 'the hair style', 'hair_missing': 'the hair (left out)',
               'iris': 'the iris colour', 'hair_grey': 'the grey share of the hair', 'hair_colour': 'the hair colour',
               'tone': 'the planted skin tone', 'lighter_share': 'the skin tone fine-tune',
               'hair_present': 'hair on a head that has none', 'texture': 'the skin texture set',
               'expr_name': 'the expression', 'expr_strength': 'how strong the expression is'}
# why an export left an example out (final_stats.json 'dropped'), in plain words; shown as numbers only
DROP_WORDS = {
    'dropped_adult_read': 'The end picture of the example did not pass the adult read',
    'dropped_adult_unread': 'No adult read of the example exists',
    'full_dropped_measure_or_cell': 'Full build: a measure did not answer, a cell failed or the end colour was off',
    'full_dropped_final_cheek_gap': 'of these: the cheek colour at the end was too far from the photo',
    'full_dropped_failed_cell': 'of these: a cell failed',
    'full_dropped_not_measured.compare_colour': 'of these: a colour measure did not answer',
    'full_dropped_not_measured.compare_shape': 'of these: the face measure did not answer',
    'full_dropped_not_measured.camera_pose': 'of these: the camera measure did not answer',
    'full_dropped_no_cheek_reading': 'of these: no cheek colour reading at all',
    'full_dropped_texture_not_drawn': 'of these: the skin look-up did not list the drawn texture',
    'full_dropped_place_light_differs': "of these: no place was noted, and the light of the place the build chose is unlike the photo's",
    'full_dropped_other_place_kind': 'of these: no place was noted, and the build ended in a place of another kind',
    'full_dropped_tone_not_set_back': 'of these: a planted skin tone class was never set back',
    'full_dropped_no_face_in_end_picture': 'of these: no face was found in the end picture',
    'full_dropped_invisible_fault': 'Full build: a planted fault that its pictures do not show clearly',
    'short_dropped_failed_cell': 'Short task: a cell failed'}
FAULT_STAGES = {'shot': 'Camera or light', 'looks': 'Hair or eyes', 'skin': 'Skin', 'face': 'Face',
                'tone': 'Planted skin tone', 'expr': 'Expression'}
# a kept full build that is shown but marked "not trained on" (the 22 Nov finding): {key: words}
OUT_WORDS = {'place_other': 'built in another place of the same kind (the instruction did not name the place)'}
_SET_HDRI = re.compile(r'''set_hdri\(\s*hdri_id\s*=\s*["']([^"'\n]+)["']''')
# a full build the export did not keep, shown marked in a Round A set (see SetStore._why_dropped): {key: (short words,
# a sentence)}. The keys are the export's own (tools/r3b/export/export_r3b.py, stats 'full_dropped_<key>').
DROPPED_WHY = {
    'place_light_differs': ('place light differs', "No place was noted in the task. The light of the place the build chose "
                            "is unlike the photo's at the end (the light measure on the build's last own picture against "
                            'photo 1), so the export left the build out.'),
    'final_cheek_gap': ('final cheek gap', 'The last cheek colour reading of the build is too far from the photo '
                        '(a colour difference over %s), so the export left the build out.'),
    'failed_cell': ('a cell failed', 'A cell of the build failed, so the export left the build out.'),
    'tone_not_set_back': ('planted tone not set back', 'A skin tone class planted wrong on purpose is never set back, so '
                          'the export left the build out.'),
    'invisible_fault': ('invisible planted fault', 'A fault planted on purpose does not show clearly in its pictures (the '
                        'wrong picture and the picture after the fix look alike), so the export left the build out: a '
                        'sentence about a difference nobody can see must not be trained on.'),
    'other': ('not kept', 'The export did not keep this build. Its reason is not one this page can work out from the job '
              'folder.')}
FINAL_GAP_MAX = 3.0          # the export's own bar (export_r3b.FINAL_GAP_MAX): the last cheek reading, CIEDE2000
IRIS_WORDS = {'dark_brown': 'Dark brown', 'brown': 'Brown', 'hazel': 'Hazel', 'amber': 'Amber', 'green': 'Green',
              'blue': 'Blue', 'grey': 'Grey', 'blue_grey': 'Blue-grey'}
HAIR_COLOUR_WORDS = {'black': 'Black', 'dark_brown': 'Dark brown', 'brown': 'Brown', 'light_brown': 'Light brown',
                     'blond': 'Blond', 'red': 'Red'}
SHAPE_ROW = re.compile(r'^([a-z_]+): (-?[\d.]+) (-?[\d.]+) (-?[\d.]+) [a-z_]+\s*$', re.M)
DE_ROW = re.compile(r'^compare_colour \S+ vs \S+: de2000=(-?[\d.]+)', re.M)
API_ROW = re.compile(r'^cg\.([a-z]+\.[a-z_]+)\(', re.M)
NO_CALL_ROW = re.compile(r'has no call here \(([^)]*)\)')
IM_END = '<|im_end|>'


def _mod(name, rel):
    """A plain-Python module of the repository, loaded by path (tables only: hair colours, iris presets)."""
    try:
        spec = importlib.util.spec_from_file_location(f'_explorer_r3b_{name}', os.path.join(ROOT, rel))
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        return m
    except Exception:                             # noqa: BLE001 - the page then shows values without class names
        return None


def _f(x):
    return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) else None


def _r(x, d=4):
    v = _f(x)
    return round(v, d) if v is not None else None


def _jsonl(path):
    if D.denied(path):
        return []
    try:
        with open(path, 'rb') as f:
            raw = f.read() if os.fstat(f.fileno()).st_size <= D.MAX_BYTES else b''
    except OSError:
        return []
    return D._lines(raw)


def _jsonl_at(path):
    """(byte offset, row) of every JSON line of a file: a row can be read again alone from its offset."""
    try:
        with open(path, 'rb') as f:
            while True:
                off = f.tell()
                line = f.readline(256 << 20)
                if not line:
                    return
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if isinstance(r, dict):
                    yield off, r
    except OSError:
        return


def _row_at(path, off):
    """The JSON line that starts at a byte offset of a file, or None."""
    try:
        with open(path, 'rb') as f:
            f.seek(off)
            r = json.loads(f.readline(256 << 20))
        return r if isinstance(r, dict) else None
    except (OSError, ValueError, TypeError):
        return None


def _json(path):
    if D.denied(path):
        return None
    try:
        with open(path, 'rb') as f:
            v = json.loads(f.read()) if os.fstat(f.fileno()).st_size <= D.MAX_BYTES else None
    except (OSError, ValueError):
        return None
    return v


def _ls(path):
    return D._listdir(path)


SET_KEY_RE = re.compile(r'^[a-z][a-z0-9_]{1,23}$')


def load_config(path):
    """The people sets of the config file: {'sets': [..], 'cache_root', 'flags_root'}; None when it names none.
    'sets' is a list of {key, name, note?, export_root?, system_file?, gen_root?, live_root?, kept_only?, format?,
    blocks: [{key, jobs, draw?, refs?, pass?, export?, keep?}]}; the older single 'r3b' object is read as one set.
    "format": "round_a" reads the set as Round A builds (see ra_read); such a set has no pass list and is shown as
    its export has it ("kept_only": true, an 'export' folder per block); the full builds of its job folders that
    the export left out are shown too, marked "dropped" with the export's reason, and count as no example.
    Paths expand '~' and are checked.
    'old_name' and 'old_note' label the config's 'datasets' (the older kind of set, served at /r3a) as old."""
    with open(path, 'rb') as f:
        cfg = json.loads(f.read())
    if not isinstance(cfg, dict):
        return None
    sets = cfg.get('sets') if isinstance(cfg.get('sets'), list) else \
        [dict(cfg['r3b'], key=cfg['r3b'].get('key') or 'r3b')] if isinstance(cfg.get('r3b'), dict) else []
    if not sets:
        return None

    def p(v):
        if not isinstance(v, str) or not v:
            return None
        v = os.path.abspath(os.path.expanduser(v))
        if D.denied(v):
            raise ValueError('the config names an off-limits path')
        return v
    out = {'sets': [], 'cache_root': p(cfg.get('cache_root')), 'flags_root': p(cfg.get('flags_root')),
           'old_name': str(cfg.get('old_name') or 'Older set')[:40], 'old_note': str(cfg.get('old_note') or '')[:300]}
    shared = p(cfg.get('skin_attributes'))
    for r in sets:
        if not isinstance(r, dict) or not SET_KEY_RE.match(str(r.get('key'))) or \
                any(x['key'] == r['key'] for x in out['sets']):
            raise ValueError('every set needs its own key (lower case letters, digits, _)')
        one = {'key': r['key'], 'name': str(r.get('name') or r['key'])[:60], 'note': str(r.get('note') or '')[:600],
               'export_root': p(r.get('export_root')), 'system_file': p(r.get('system_file')),
               'gen_root': p(r.get('gen_root')), 'live_root': p(r.get('live_root')),
               'skin_attributes': p(r.get('skin_attributes')) or shared, 'cache_root': out['cache_root'], 'blocks': [],
               'kept_only': r.get('kept_only') is True,
               # 'round_a': builds from references that look like real photos; see ra_read
               'format': 'round_a' if r.get('format') == 'round_a' else None}
        for b in r.get('blocks') or []:
            if not isinstance(b, dict) or not re.match(r'^[a-z][a-z0-9_]{1,11}$', str(b.get('key'))):
                raise ValueError('a block needs a key')
            one['blocks'].append({'key': b['key'], 'jobs': [p(x) for x in b.get('jobs') or [] if p(x)],
                                  'draw': p(b.get('draw')), 'refs': p(b.get('refs')), 'pass': p(b.get('pass')),
                                  # more folders with reference photos of this block's people (<folder>/<person>/ or
                                  # <folder>/<part>/<person>/); the first folder that has a person wins
                                  'refs_more': [p(x) for x in b.get('refs_more') or [] if p(x)],
                                  'export': p(b.get('export')),
                                  'keep': [p(x) for x in b.get('keep') or [] if p(x)]})
        # a pass list is the adult check of the sets up to 22 Nov. The owner retired that check on 23 Nov: a set made
        # after it has none, and is then shown as its export has it (so it needs the export: kept_only)
        if not one['blocks'] or any(not b['pass'] for b in one['blocks']) and not one['kept_only']:
            raise ValueError(f'set {one["key"]!r} needs blocks, each with a pass list or (kept_only) an export')
        if one['kept_only'] and any(not b['export'] for b in one['blocks']):
            raise ValueError(f'set {one["key"]!r} shows kept examples only: every block needs its export folder')
        out['sets'].append(one)
    return out


def pass_list(path):
    """The ids of a pass-list file (one per line). A missing or unreadable list is an empty one: nobody is shown."""
    try:
        with open(path, 'r', encoding='utf-8') as f:
            return {ln.strip() for ln in f.read(1 << 22).split('\n') if PID_RE.match(ln.strip())}
    except OSError:
        return set()


def srgb(lin):
    """'#rrggbb' of a linear RGB triple."""
    out = []
    for v in lin:
        v = min(max(float(v), 0.0), 1.0)
        v = 12.92 * v if v <= 0.0031308 else 1.055 * v ** (1 / 2.4) - 0.055
        out.append(max(0, min(255, round(v * 255))))
    return '#%02x%02x%02x' % tuple(out)


def norm_pred(s):
    """A generated answer as compared with the script's: the end-of-turn token and outer white space removed."""
    return str(s or '').replace(IM_END, '').strip()


def code_of(answer):
    """(tool, code, text) of an answer in the chat template's form."""
    s = norm_pred(answer)
    m = re.search(r'<function=(\w+)>', s)
    c = re.search(r'<parameter=code>\n?(.*?)\n?</parameter>', s, re.S)
    text = s.split('<tool_call>')[0].strip()
    return (m.group(1) if m else None), (c.group(1) if c else ''), text


def template_of(turn):
    """An assistant turn of the export in the chat template's form (the same form the gold answers of the model run
    have; SetStore checks this against them)."""
    out = []
    c = turn.get('content')
    if isinstance(c, str) and c.strip():
        out.append(c.strip())
    for call in turn.get('calls') or ():
        body = f'<function={call.get("name")}>\n'
        for k, v in (call.get('args') or {}).items():
            body += f'<parameter={k}>\n{v}\n</parameter>\n'
        out.append(f'<tool_call>\n{body}</function>\n</tool_call>')
    return '\n'.join(out)


ENV_ID_RE = re.compile(r'^[a-z0-9][a-z0-9_-]{2,95}$')
ENV_STOP = ('none', 'null', 'true', 'false', 'hdri')
_PLACE_TOKEN = re.compile(r'(?:place_(?:\d{3,}|other)|not_a_place)\Z')
# the catalogue's own refusal of a word a cell passed as an id (quotes may be escaped: the text can be a repr)
_REJECTED = re.compile(r'''hdri_id=\\?['"]([^'"\\\n]+)\\?['"] is not in the catalogue''')
# the capture notes of a look-and-fix task name the place without quotes: "hdri_id <id>, rotation_deg 96.8"
_ARG_BARE = re.compile(r'(\bhdri_id +)([A-Za-z0-9][A-Za-z0-9_-]*)')
# ... and its other two layouts say "place: <id>, turned 96.8" and "The place is <id>, turned by 96.8"
_NOTE_PLACE = re.compile(r'(\bplace: |\b[Tt]he place is )([A-Za-z0-9][A-Za-z0-9_-]*)(?=, turned )')
_ARG_ESC = re.compile(r'''(hdri(?:_id)?\s*[=:]\s*\\["'])([^"'\\\n]+)(?=\\["'])''')
_NEAREST = re.compile(r'(\(nearest: )([^)\n]*)(\))')
# 26 Nov: a trace (the Live page's samples) marks each line of the tool's reply with '  > ', so a listing line there
# does not start the line and views._ENV_LISTING missed it: a plain-word id at the head of such a line was shown
_TRACE_LISTING = re.compile(r'^([ \t]*>[ \t]*)([^\s:>]+)(?=: (?:[^\n]*\(env\.set_hdri\)|[A-Za-z_ ]*\bHDRI\b))', re.M)
_HDRI_WORD = re.compile(r"(\bHDRI (?:id )?(?:is )?(?:still )?['\"]?)([a-z0-9][a-z0-9_-]*)")
_CAME_FROM = re.compile(r"(['\"])([a-z0-9][a-z0-9_-]{2,95})\1(?= came from)")


class Places:
    """Environment (HDRI) ids are never shown: each known id gets an ordinal in sorted order ('place 12', in text
    'place_012'), an unknown one 'place_other'. The same job as views.EnvNames, plus two things the new set needs:
      - some ids are plain words (a room, a landscape). Those are replaced only where an id stands (an hdri_id
        argument, a listing line, a quoted name or a name after "HDRI" in a text about HDRIs), so the same word in
        an instruction or a class name stays readable. Ids with a digit, '_' or '-' are replaced everywhere,
        except an id that is also the name of a kind of lamp (the tool's own word, 'street_lamp'): that one is
        handled as a plain word, or every "add a street_lamp light" would read "add a place_250 light".
      - an error's "(nearest: a, b, c)" list names catalogue ids no call ever used: in a line about an HDRI every
        item is replaced, known or not (fail closed).
      - a word a cell passed as an id and the catalogue refused ("hdri_id='kitchen' is not in the catalogue") is not
        a place: it gets no number (a number would show code nobody wrote). It reads 'not_a_place' wherever an id
        stands, so the failure stays visible and nothing is shown that could be an id."""

    def __init__(self, ids=(), rejected=()):
        self.rejected = {i for i in rejected if isinstance(i, str)}
        ids = [i for i in ids if i not in self.rejected]
        self.ids = sorted({i for i in ids if isinstance(i, str) and ENV_ID_RE.match(i) and i not in ENV_STOP
                           and not _PLACE_TOKEN.match(i)})
        self.ix = {i: k + 1 for k, i in enumerate(self.ids)}
        word = lambda i: i in V.LIGHT_KINDS or not re.search(r'[_\d-]', i)
        both = set(self.ids) | {i for i in self.rejected if ENV_ID_RE.match(i)}      # both kinds are always hidden
        multi = sorted((i for i in both if not word(i)), key=len, reverse=True)
        plain = sorted((i for i in both if word(i)), key=len, reverse=True)
        self._multi = re.compile(r'(?<![A-Za-z0-9_-])(?:' + '|'.join(map(re.escape, multi)) + r')(?![A-Za-z0-9_-])') \
            if multi else None
        self._plain = re.compile(r'(?<!query=)(?<!kind=)(["\'])(' + '|'.join(map(re.escape, plain)) + r')\1') if plain else None

    def ordinal(self, env_id):
        return self.ix.get(env_id)

    def name(self, env_id):
        k = self.ix.get(env_id)
        return f'place {k}' if k else 'a place'

    def token(self, env_id):
        if _PLACE_TOKEN.match(str(env_id)):
            return env_id
        if env_id in self.rejected:
            return 'not_a_place'
        k = self.ix.get(env_id)
        return f'place_{k:03d}' if k else 'place_other'

    def _nearest(self, m):
        return m.group(1) + ', '.join(self.token(x.strip()) for x in m.group(2).split(',') if x.strip()) + m.group(3)

    def _word(self, m):
        w = m.group(2)
        return m.group(1) + (self.token(w) if w in self.ix or w in self.rejected or re.search(r'[_\d]', w) else w)

    def mask(self, text):
        if not isinstance(text, str):
            return ''
        if self._multi is not None:
            text = self._multi.sub(lambda m: self.token(m.group(0)), text)
        if ', turned ' in text:
            text = _NOTE_PLACE.sub(lambda m: m.group(1) + self.token(m.group(2)), text)
        if 'hdri' in text or 'HDRI' in text:
            for rx in V._ENV_LISTING:
                text = rx.sub(lambda m: self.token(m.group(1)), text)
            text = _TRACE_LISTING.sub(lambda m: m.group(1) + self.token(m.group(2)), text)
            text = V._ENV_ARG.sub(lambda m: m.group(1) + self.token(m.group(2)), text)
            text = _ARG_ESC.sub(lambda m: m.group(1) + self.token(m.group(2)), text)
            text = _ARG_BARE.sub(lambda m: m.group(1) + self.token(m.group(2)), text)
            text = '\n'.join(_NEAREST.sub(self._nearest, ln) if 'hdri' in ln.lower() else ln for ln in text.split('\n'))
            text = _HDRI_WORD.sub(self._word, text)
            text = _CAME_FROM.sub(lambda m: m.group(1) + self.token(m.group(2)) + m.group(1), text)
            if self._plain is not None:
                text = self._plain.sub(lambda m: m.group(1) + self.token(m.group(2)) + m.group(1), text)
        return text

    @staticmethod
    def ids_in(text):
        """The ids a text names in an id position (to give them a number): hdri_id arguments, listing lines and the
        items of an HDRI error's nearest list. A word the catalogue refused comes back with a '!' in front."""
        if not isinstance(text, str) or ('hdri' not in text and 'HDRI' not in text):
            return []
        out = V.env_ids_in_text(text) + ['!' + x for x in _REJECTED.findall(text)]
        for ln in text.split('\n'):
            if 'hdri' in ln.lower():
                for m in _NEAREST.finditer(ln):
                    out += [x.strip() for x in m.group(2).split(',')]
        return out


class Looks:
    """The class names of the drawn values, from the project's own tables (scene_server/prim/hair.py, mh_look/
    mh_eyes.py, mh_hair2/styles2.json) and Epic's texture attribute file."""

    def __init__(self, skin_attributes=None):
        self.hair = _mod('hair', os.path.join('scene_server', 'prim', 'hair.py'))
        self.eyes = _mod('mh_eyes', os.path.join('mh_look', 'mh_eyes.py'))
        st = _json(os.path.join(ROOT, 'mh_hair2', 'styles2.json')) or {}
        self.styles = st.get('styles') if isinstance(st.get('styles'), dict) else {}
        self.plain = dict(getattr(self.hair, 'PLAIN', {}) or {})
        self.colours = dict(getattr(self.hair, 'COLOURS', {}) or {})
        self.presets = dict(getattr(self.eyes, 'IRIS_PRESETS', {}) or {})
        self.levels, self.level_names = {}, {}
        att = (_json(skin_attributes) or {}).get('attributes') if skin_attributes else None
        for key, field in (('Face Wrinkles', 'wrinkles'), ('Face Stubble', 'stubble'), ('Face Marks', 'marks')):
            a = att.get(key) if isinstance(att, dict) else None
            if isinstance(a, dict) and isinstance(a.get('names'), list) and isinstance(a.get('values'), list):
                self.level_names[field] = [str(n) for n in a['names']]
                self.levels[field] = [a['names'][v] if isinstance(v, int) and 0 <= v < len(a['names']) else None
                                      for v in a['values']]

    def style(self, name):
        row = self.styles.get(name) or {}
        kind = ((row.get('params') or {}).get('source') or {}).get('kind')
        return {'family': row.get('group'), 'length': row.get('length'), 'plain': self.plain.get(name),
                'source': 'DiffLocks' if kind == 'difflocks' else 'own' if kind else None}

    def hair_colour(self, melanin, redness):
        m, r = _f(melanin), _f(redness)
        if m is None or r is None or not self.colours:
            return None
        best, gap = None, None
        for name, (mr, rr) in self.colours.items():
            g = max(mr[0] - m, m - mr[1], 0.0) + max(rr[0] - r, r - rr[1], 0.0)
            if gap is None or g < gap:
                best, gap = name, g
        return best

    def iris(self, melanin, pheo, strength, power):
        """(class name, '#rrggbb') of an iris: the class whose fixed pair (pheomelanin share, scatter power) it has,
        and the colour of the project's own iris model for these four values."""
        m, p, s, w = _f(melanin), _f(pheo), _f(strength), _f(power)
        cat = None
        if p is not None and w is not None:
            for name, row in self.presets.items():
                if abs(row.get('pheo_share', -9) - p) < 1e-6 and abs(row.get('scatter_power', -9) - w) < 1e-6:
                    cat = name
                    break
        rgb = None
        if None not in (m, p, s, w) and hasattr(self.eyes, 'iris_rgb'):
            try:
                rgb = srgb(self.eyes.iris_rgb(m, p, s, w))
            except Exception:                     # noqa: BLE001
                rgb = None
        return cat, rgb

    def level(self, field, index):
        v = self.levels.get(field) or []
        return v[index] if isinstance(index, int) and 0 <= index < len(v) else None


def final_calls(server_calls, turns=None):
    """{call name (+ ':region' for redness): args} of the last state-setting call of each kind; hair is the last of
    grow_style / remove. turns: only calls of these turn numbers."""
    out, hair = {}, 'unset'
    for c in server_calls or ():
        if not isinstance(c, dict) or not isinstance(c.get('name'), str) or (turns is not None and c.get('turn') not in turns):
            continue
        n, a = c['name'], c.get('args') if isinstance(c.get('args'), dict) else {}
        if n == 'hair.grow_style':
            hair = a
        elif n == 'hair.remove':
            hair = None
        elif n == 'skin.set_redness':
            out[f'{n}:{a.get("region")}'] = a
        elif n.split('.')[0] in ('skin', 'eyes', 'hair', 'camera') and '.set_' in n:
            out[n] = a
    out['hair'] = hair
    return out


# ---------------------------------------------------------------------------------------- Round A
# A Round A build is made from references that look like real photos: up to three, the main one off-centre, rolled,
# turned or with an expression, and its task may leave capture facts out ("not noted"). Two sources say what such a
# build did: the job's outcomes file (the script's own note 'reactive': unknown, place_mode, place_light ...) and
# the cells' replies (which measure refused, in the tool's own words). A set is read this way when its config says
# "format": "round_a"; nothing here names one set.
RA_PHASES = {
    'look': 'First look: measure photo 1, look up the skin and the place',
    'look_place': 'Place look-up: another page of the list',
    'shot': 'Camera, place and light, then the first own view',
    'place_turn': 'Place fit: turn the place',
    'place_next': 'Place fit: try another place',
    'fault_fix': 'The fix of the planted fault',
    'looks': 'Hair and eyes',
    'skin': 'Skin',
    'face_read': 'Face read from the photo: the main photo',
    'face_read2': 'Face read from the photo: a later photo',
    'face_set': 'Face read from the photo: the controls it gave are set',
    'face_measure': 'Shape compare with the main photo',
    'face_measure2': 'Shape compare with another photo',
    'face_seen': 'Face shape, set from the photos',
    'face_edit': 'Measured face edits, then the colour compare',
    'fix': 'Skin colour fix',
    'expr': 'Expression',
    'last_look': "Last look: the finished head in the build's own scene"}
# (the measure, words of its refusal, key, plain words)
RA_REFUSALS = (
    ('light', 'does not fit one key light', 'light_no_key', 'Light: the shading of the face does not fit one key light',
     'Light: no single key light'),
    ('light', 'little direct light', 'light_flat', 'Light: little direct light reaches the face', 'Light: little direct light'),
    ('compare_colour', 'was not noted', 'colour_light_unknown', "Colour compare: the photo's light was not noted",
     "Colour: photo's light not noted"),
    ('compare_shape', 'not a front view', 'shape_not_front', 'Shape compare: the photo is not a front view',
     'Shape: not a front view'),
    # Round B: the face read-out (measure.face_points) reads a front photo with the face at rest
    ('face_points', 'is not a front view', 'face_not_front', 'Face read: the photo is not a front view',
     'Face read: not a front view'),
    ('face_points', 'is not at rest', 'face_not_rest', 'Face read: the face in the photo is not at rest',
     'Face read: face not at rest'),
    ('face_points', 'no face was found', 'face_not_found', 'Face read: no face was found reliably in the photo',
     'Face read: no face found'),
    ('compare_colour', 'too few hair pixels', 'colour_no_hair', 'Colour compare: too few hair pixels to read',
     'Colour: too few hair pixels'))
RA_NO_ROW = ('shape_mouth', 'Shape compare: the mouth or the lids in the photo are not at rest', 'Shape: mouth or lids not at rest')
EXPR_WORDS = {'smile': 'closed smile', 'smile_teeth': 'smile showing teeth', 'neutral': 'at rest'}
_NOT_MEASURED = re.compile(r'^not_measured (\w+)\n([^\n]*)', re.M)
_NO_ROW = re.compile(r'^not measured on this reference \(([^)\n]*)\): ([^;\n]*)', re.M)
_FIND_PLACE = re.compile(r'cg\.find\(kind="hdri", query="([^"\n]*)"(?:, page=(\d+))?\)')
_PLACE_ROW = re.compile(r'^\S+: [^\n]* HDRI(?: \(env\.set_hdri\))?\s*$', re.M)
_PLACE_MORE = re.compile(r'^\.\.\.: (\d+) more', re.M)
_EXPR_CALL = re.compile(r'^cg\.expr\.(\w+)\(([^)\n]*)\)', re.M)
_SHAPE_ON = re.compile(r'compare_shape\(refs=\["ref(\d)"\]')
_READ_ON = re.compile(r'cg\.measure\.face_points\(image="ref(\d)"\)')
_READ_ROWS = re.compile(r'^face_points ref(\d): [^\n]*\n((?:[a-z_]+: -?[\d.]+ -?[\d.]+\n?)+)', re.M)
_READ_SET = re.compile(r'^cg\.face\.adjust_(\w+)\(delta_mm=fp\d*\["', re.M)
_LIGHT_ROW = re.compile(r'^light (\S+): key_az_deg=(-?[\d.]+|None) [^\n]*?key_side=(\w+)', re.M)


def expr_name(name):
    """An expression's name in plain words ('smile_teeth' -> 'smile showing teeth', 'jaw_8mm' -> 'jaw open 8 mm')."""
    name = str(name or '')
    m = re.match(r'^jaw_(\d+(?:\.\d+)?)mm$', name)
    return f'jaw open {m.group(1)} mm' if m else EXPR_WORDS.get(name) or name.replace('_', ' ')


def expr_words(shot):
    """The expression a drawn photo carries, or None for a face at rest: {name, words, strength}."""
    name = shot.get('expression') if isinstance(shot, dict) else None
    if not isinstance(name, str) or name in ('', 'neutral'):
        return None
    k = None
    for c in ((shot.get('expr') or {}).get('calls') or []) if isinstance(shot.get('expr'), dict) else []:
        if isinstance(c, list) and len(c) == 2 and isinstance(c[1], dict) and isinstance(c[1].get('intensity'), (int, float)):
            k = _r(c[1]['intensity'], 2)
    return {'name': name, 'words': expr_name(name), 'strength': k}


def ra_phase(code, say, prev):
    """What a cell of a Round A build is for, from its own code (used when the job left no trace file)."""
    if 'cg.measure.camera_pose(image="ref' in code:
        return 'look'
    if say and 'set_hdri(' in code and ('another side' in say or say.startswith('The light here is')):
        return 'place_turn' if 'another side' in say else 'place_next'
    if say:
        return 'fault_fix'
    if _FIND_PLACE.search(code):
        return 'look_place'
    if 'cg.expr.' in code:
        return 'expr'
    if 'cg.camera.set_view(' in code and 'cg.render(' in code:
        return 'shot'
    if re.match(r'\w+ = cg\.render\(views=\["front"\]', code) and prev not in (None, 'look', 'look_place'):
        return 'last_look'
    if 'cg.hair.' in code or 'cg.eyes.' in code:
        return 'looks'
    if 'cg.skin.set_texture(' in code:
        return 'skin'
    if _READ_ON.search(code):
        return 'face_read' if prev not in ('face_read', 'face_read2') else 'face_read2'
    if _READ_SET.search(code):
        return 'face_set'
    if 'compare_shape(' in code:
        return 'face_measure2' if prev in ('face_measure', 'face_measure2') else 'face_measure'
    if 'cg.face.' in code:
        return 'face_edit' if 'target_mm' in code or 'compare_colour(' in code else 'face_seen'
    if 'compare_colour(' in code:
        return 'fix' if 'cg.skin.' in code else 'face_edit'
    if re.match(r'\w+ = cg\.render\(views=\["match:', code) and prev in ('face_measure', 'face_measure2', 'face_seen'):
        return 'face_edit'                   # the look after the face steps, where no colour can be compared
    return None


def ra_phases(trace, cells):
    """The phase of each cell: the job's trace file names it (one line per cell the script wrote, matched by the
    cell's code, in order); a cell the trace does not have is read from its own code."""
    out, k, tr = [], 0, [x for x in trace or [] if isinstance(x, dict) and isinstance(x.get('code'), str)]
    for c in cells:
        hit = next((j for j in range(k, len(tr)) if tr[j]['code'].strip() == c['code'].strip()), None)
        ph = str(tr[hit].get('phase')) if hit is not None else None
        if hit is not None:
            k = hit + 1
        out.append(ph if ph in RA_PHASES else ra_phase(c['code'], c.get('say'), out[-1] if out else None))
    return out


def ra_read(reactive, cells, pics, phases):
    """What a Round A build was given and what it did: {unknown: the capture facts its task left out, place: how the
    task gave the place ('given', 'words': a kind and a cue word, 'kind': not noted, 'studio': built lights, no
    place), place_light / place_tries / place_turns: the place fit, shape: the photo the face rows were measured on,
    cells: per cell {phase, label, refused: [...], lookup, expr, read, light}, own_last: the last picture in the
    build's own scene}. Round B: pitch ('read' from the photo, 'default': the pose measure gave none), key_by (the
    one lamp of a build without light notes: 'azimuth', 'side': the measure gave a side only, None: no lamp),
    readout (the photo the face read-out's edits came from: 'ref1'.., 'none': no photo could be read, None: a build
    without the read-out), reads: the read-out's answers [{cell, photo, rows: [[control, edit_mm, se_mm]]}],
    expr_end: the expression standing in the last own picture. A refusal is {cell, measure, on: the photo's number
    or 0 for the build's own picture, key, why, rows,
    said: the tool's own words, next: what the script did about it}."""
    ra = reactive if isinstance(reactive, dict) else {}
    known = isinstance(ra.get('unknown'), list)
    mode = ra.get('place_mode') if ra.get('place_mode') in ('given', 'words', 'kind') else None
    if mode == 'given' and not any('set_hdri(' in c['code'] for c in cells):
        mode = 'studio'
    out_cells, refused, exprs, lookups, reads = [], [], [], [], []
    for i, c in enumerate(cells):
        code, reply, later = c['code'], c.get('reply') or '', cells[i + 1:]
        mine = []

        def read_next():
            j = next((k for k, x in enumerate(later) if _READ_ON.search(x['code'])), None)
            if j is not None:
                return f'Cell {i + j + 2} asks photo {_READ_ON.search(later[j]["code"]).group(1)} instead.'
            return 'No other photo is left to ask: no face control is set from a photo, and the head keeps the start ' \
                   "head's values for them."

        def shape_next(on, rows):
            j = next((k for k, x in enumerate(later) if (_SHAPE_ON.search(x['code']) or [None, on])[1] != on
                      and SHAPE_ROW.search(x.get('reply') or '')), None)
            if j is not None:
                return f'Cell {i + j + 2} measures {"these rows" if rows else "the face"} on photo ' \
                       f'{_SHAPE_ON.search(later[j]["code"]).group(1)} instead.'
            return 'No other photo can give these rows, so they are not edited: the build keeps their start values.'
        for var, said in _NOT_MEASURED.findall(reply):
            measure = said.split(':', 1)[0].strip() if ':' in said else 'measure'
            hit = next((x for x in RA_REFUSALS if x[0] == measure and x[1] in said), None)
            m = re.search(r'\bref(\d)\b', said) or re.search(r'\b%s = cg\.measure\.\w+\([^)\n]*ref(\d)' % re.escape(var), code)
            on = int(m.group(1)) if m else 0
            used = any(f'{var}[' in x['code'] for x in later)
            if measure == 'light':
                nxt = ('The script takes it as a reading: no single key light ' + ('in the photo.' if on else 'in its own scene here.')
                       if mode == 'kind' else 'The script goes on without a light reading' + (' of the photo.' if on else ' of its own picture.'))
                nxt += '' if used else ' No later cell uses a number from this measure.'
            elif measure == 'compare_colour':
                again = any('compare_colour(' in x['code'] for x in later)
                nxt = 'A later cell asks again.' if again else \
                    'The script does not ask again and writes no colour fix: the skin stays as set, with no cheek colour reading.'
            elif measure == 'compare_shape':
                nxt = shape_next(str(on), False)
            elif measure == 'face_points':
                nxt = read_next()
            else:
                nxt = 'A later cell uses the reading.' if used else 'No later cell uses a number from this measure.'
            mine.append({'cell': i + 1, 'measure': measure, 'on': on, 'key': hit[2] if hit else measure + '_other',
                         'why': hit[3] if hit else V.words(measure) + ': refused',
                         'short': hit[4] if hit else V.words(measure) + ': refused', 'rows': [], 'said': said[:400], 'next': nxt})
        for why, rows in _NO_ROW.findall(reply):
            m = _SHAPE_ON.search(code)
            rows = [x.strip() for x in rows.split(',') if x.strip()]
            mine.append({'cell': i + 1, 'measure': 'compare_shape', 'on': int(m.group(1)) if m else 1, 'key': RA_NO_ROW[0],
                         'why': RA_NO_ROW[1], 'short': RA_NO_ROW[2], 'rows': rows, 'said': f'not measured on this reference ({why})'[:400],
                         'next': shape_next(m.group(1) if m else '1', True)})
        look = None
        m = _FIND_PLACE.search(code)
        if m:
            more = _PLACE_MORE.search(reply)
            look = {'cell': i + 1, 'query': m.group(1), 'page': int(m.group(2) or 1), 'listed': len(_PLACE_ROW.findall(reply)),
                    'more': int(more.group(1)) if more else 0}
            lookups.append(look)
        ex = [{'cell': i + 1, 'call': n, 'args': a} for n, a in _EXPR_CALL.findall(code)]
        exprs += ex
        refused += mine
        ph = phases[i] if i < len(phases) else None
        # Round B: the read-out's answer (one row per face control: its edit from the start head and its error),
        # the cell that sets those rows, and a light reading that gives a side alone
        read = None
        m = _READ_ROWS.search(reply)
        if m:
            read = {'cell': i + 1, 'photo': int(m.group(1)),
                    'rows': [[a.rstrip(':'), _r(float(b), 2), _r(float(c2), 2)] for a, b, c2 in
                             (ln.split() for ln in m.group(2).strip().split('\n'))]}
            reads.append(read)
        n_set = len(_READ_SET.findall(code))
        lights = [{'on': int(w[3:]) if re.match(r'ref\d$', w) else 0, 'az': None if az == 'None' else _r(float(az), 1),
                   'side': side} for w, az, side in _LIGHT_ROW.findall(reply)]
        label = RA_PHASES.get(ph)
        if ph == 'face_edit' and 'cg.face.' not in code:      # nothing to step: the cell is the look after the face
            label = 'Colour compare of the cheeks' if 'compare_colour(' in code else 'A look after the face steps'
        out_cells.append({'phase': ph, 'label': label, 'refused': mine, 'lookup': look, 'expr': ex, 'read': read,
                          'set_from_read': n_set, 'light': lights})
    own = [x['key'] for x in pics if not str(x.get('view')).startswith('match:')]
    own_cell = next((i + 1 for i in range(len(cells) - 1, -1, -1) if own and own[-1] in cells[i]['pics']), None)
    end = [x for x in exprs if own_cell and x['cell'] <= own_cell]
    num = lambda k: ra[k] if isinstance(ra.get(k), int) and not isinstance(ra.get(k), bool) else 0
    word = lambda k, ok: ra[k] if ra.get(k) in ok else None
    key_by = word('key_light_by', ('azimuth', 'side'))
    if 'key_light_by' not in ra and any(re.search(r'add_light\([^)\n]*l1\["key_az_deg"\]', c['code']) for c in cells):
        key_by = 'azimuth'                    # a build of before Round B: its note does not say, its code does
    return {'unknown': [x for x in ra['unknown'] if isinstance(x, str)] if known else None, 'place': mode,
            'pitch': word('pitch', ('read', 'default')), 'key_by': key_by,
            'key_light': ra.get('key_light') if isinstance(ra.get('key_light'), bool) else None,
            'readout': str(ra['readout']) if isinstance(ra.get('readout'), str) else None, 'readout_rows': num('readout_rows'),
            'reads': reads, 'read_asked': [int(x) for c in cells for x in _READ_ON.findall(c['code'])],
            'expr_end': dict(end[-1]) if end else None, 'own_cell': own_cell,
            'place_light': ra.get('place_light') if isinstance(ra.get('place_light'), str) else None,
            'place_tries': num('place_tries'), 'place_turns': num('place_turns'),
            'shape': str(ra['shape']) if ra.get('shape') else None,
            'unmeasured': [str(x) for x in ra.get('face_unmeasured') or []], 'colour_refused': bool(ra.get('colour_refused')),
            'cells': out_cells, 'refused': refused, 'expr': exprs, 'lookups': lookups,
            'own_last': own[-1] if own else None, 'n_own': len(own), 'n_match': len(pics) - len(own)}


CHECK_S = 20.0                     # how often a set's folders are looked at again (a rehearsal set grows)


class SetStore:
    """One set of people (see the module docstring)."""

    def __init__(self, cfg, envs_extra=()):
        self.cfg = cfg
        self.key = cfg['key']
        self.cache_root = cfg.get('cache_root')
        self._lock = threading.RLock()
        self._ix = None
        self._checked = 0.0
        self._wall = self._model = None
        self._tp = {}
        self._recs = {}
        self._outcomes = {}
        self._thumbs_done = False
        self._envs_extra = list(envs_extra)

    # ------------------------------------------------------------------------------------------------ the index
    def _record_files(self, b):
        """[(job root number, batch, run folder, records.jsonl)] of a block: <jobs>/<batch>/<run>/records.jsonl, or
        <jobs>/<run>/records.jsonl when the job root has no batch level."""
        out = []
        for ji, jroot in enumerate(b['jobs']):
            for k, batch in enumerate(_ls(jroot)):
                if not re.match(r'^[A-Za-z0-9][A-Za-z0-9._-]{0,80}$', batch) or batch == 'job':
                    continue
                if os.path.isfile(os.path.join(jroot, batch, 'records.jsonl')):
                    out.append((ji, f'r{k}', batch, os.path.join(jroot, batch, 'records.jsonl')))
                    continue
                if not BATCH_RE.match(batch):
                    continue
                for run in _ls(os.path.join(jroot, batch)):
                    rpath = os.path.join(jroot, batch, run, 'records.jsonl')
                    if run != 'job' and os.path.isfile(rpath):
                        out.append((ji, batch, run, rpath))
        return out

    def _sig(self):
        c = self.cfg
        parts = [VERSION, json.dumps(c, sort_keys=True)]
        files = [c.get('skin_attributes') or '', c.get('system_file') or '']
        if c.get('export_root'):
            files += [os.path.join(c['export_root'], n) for n in ('train.jsonl', 'val.jsonl', 'system_r3a_code.txt')]
        for root, names in ((c.get('gen_root'), ('metrics_v2.json', 'gen_tuned.s0.jsonl')),
                            (c.get('live_root'), ('probe2_report.json', 'full_builds_compare.json'))):
            files += [os.path.join(root, n) for n in names] if root else []
        for b in c['blocks']:
            if c.get('kept_only'):                # a finished set: its export says what it holds (hundreds of job
                files += [b['pass'] or '', os.path.join(b['draw'], 'face_fit.json') if b['draw'] else ''] + b['keep'] + \
                    [os.path.join(b['export'], n) for n in ('train.jsonl', 'val.jsonl', 'final_stats.json', 'seen_face_gap.json')] + \
                    b['refs_more']
                continue                          # folders are not looked at again every few seconds)
            files += [b['pass'], b['draw'] or '', os.path.join(b['draw'], 'face_fit.json') if b['draw'] else '',
                      b['refs'] or ''] + b['jobs']
            files += [os.path.join(b['refs'], part) for part in _ls(b['refs'])] if b['refs'] else []
            files += [x[3] for x in self._record_files(b)]
        for p in files:
            parts.append(f'{p}:{D._sig(p)}' if p else '')
        return hashlib.sha256('|'.join(parts).encode()).hexdigest()

    def index(self):
        with self._lock:
            now = time.time()
            if self._ix is None or now - self._checked > CHECK_S:
                sig = self._sig()
                if self._ix is None or self._ix.get('sig') != sig:
                    self._ix = self._load_or_build(sig)
                    self._wall = self._model = None
                    self._recs.clear()
                    self._tp.clear()
                    self._thumbs_done = False
                self._checked = time.time()
            return self._ix

    def _load_or_build(self, sig):
        cache = os.path.join(self.cache_root, f'set_index_{self.key}.json') if self.cache_root else None
        if cache:
            got = _json(cache)
            if isinstance(got, dict) and got.get('sig') == sig:
                return self._finish(got)
        ix = self._build()
        ix['sig'] = sig
        if cache:
            try:
                os.makedirs(self.cache_root, exist_ok=True)
                tmp = f'{cache}.tmp{os.getpid()}'
                with open(tmp, 'w') as f:
                    json.dump(ix, f, separators=(',', ':'))
                os.replace(tmp, cache)
            except OSError:
                pass
        return self._finish(ix)

    def _finish(self, ix):
        ix['envs_obj'] = Places(list(ix.get('envs') or []) + self._envs_extra, ix.get('envs_rejected') or ())
        return ix

    def _build(self):
        c = self.cfg
        self._outcomes = {}
        looks = Looks(c.get('skin_attributes'))
        export, split_of = {}, {}
        kept = bool(c.get('kept_only'))
        exp_files = []                                    # kept_only: the export files; a row is (file, offset)
        for split, name in (('train', 'train.jsonl'), ('heldout', 'val.jsonl')) if c.get('export_root') else ():
            for r in _jsonl(os.path.join(c['export_root'], name)):
                if isinstance(r.get('id'), str) and isinstance(r.get('person_id'), str):
                    export[(str(r.get('run')), r['id'])] = (split, r)
                    split_of[r['person_id']] = split
        for b in c['blocks'] if kept else ():
            for name in ('train.jsonl', 'val.jsonl'):
                path = os.path.join(b['export'], name)
                if path in exp_files or not os.path.isfile(path):
                    continue
                # val.jsonl beside a train.jsonl holds the held-out people; alone it is the block's own file
                split = 'train' if name == 'train.jsonl' else \
                    'heldout' if os.path.isfile(os.path.join(b['export'], 'train.jsonl')) else None
                exp_files.append(path)
                for off, r in _jsonl_at(path):
                    if isinstance(r.get('id'), str) and isinstance(r.get('person_id'), str):
                        # a task id used by two runs is written 'id@run' by the export
                        export[(str(r.get('run')), r['id'].split('@')[0])] = (split, len(exp_files) - 1, off, r['person_id'])
                        if split:
                            split_of[r['person_id']] = split
        people, recs, images, env_ids = {}, {}, {}, []
        evidence = {'topology': set(), 'presets_pool': set(), 'expressions': set(), 'scope_out': [], 'tones': set(),
                    'n_index': set(), 'used_calls': set(), 'built': set(), 'styles_used': set(), 'pool_n': set(),
                    'mesh_levels': set(), 'system_sha': set(), 'lock_fail': set(), 'fail_pics_hidden': set()}
        cam = _mod('r3a_target', os.path.join('runner', 'r3a_target.py'))
        bad_pics, verdicts = set(), {}                    # kept_only: what the adult read of the examples said
        for b in c['blocks'] if kept else ():
            for kf in b['keep']:
                for k, v in ((_json(kf) or {}).get('examples') or {}).items():
                    if isinstance(v, dict):
                        verdicts[str(k)] = (v.get('verdict'), v.get('picture'))
                        if v.get('verdict') == 'FAIL' and SHA_RE.match(str(v.get('picture'))):
                            bad_pics.add(v['picture'])
        for bi, b in enumerate(c['blocks']):
            # the adult check of a set that has one: nobody else exists for this file
            allowed = pass_list(b['pass']) if b['pass'] else None
            files = self._record_files(b)
            if kept:                                      # ... and of them, only people with a kept example
                runs = {x[2] for x in files}
                named = {v[3] for (run, _t), v in export.items() if run in runs and PID_RE.match(str(v[3]))}
                if c.get('format') == 'round_a' and allowed is None and b['draw']:
                    # ... and, in a set that shows dropped builds, the people of the block's draw: a person whose only
                    # example the export dropped is shown too (marked); one with no record at all never appears
                    named |= {n for n in _ls(b['draw']) if PID_RE.match(n)}
                allowed = named if allowed is None else allowed & named
            # reference photos: <refs>/<part>/<person>/refN.png
            ref_dirs = {}
            for root in ([b['refs']] if b['refs'] else []) + b['refs_more']:
                for part in _ls(root):
                    if part in allowed:                   # <refs>/<person>/ (no part level)
                        ref_dirs.setdefault(part, os.path.join(root, part))
                        continue
                    if PID_RE.match(part):
                        continue                          # a person who is not on the list: never opened
                    for pid in _ls(os.path.join(root, part)):
                        if pid in allowed:
                            ref_dirs.setdefault(pid, os.path.join(root, part, pid))
            # the gap to the true head on the seen face, per person, as the build agent measured it (a table beside
            # the export: {schema: 'seen-face-gap/1', points, unit: 'mm', people: {id: {start_front, built_front,
            # start_3d, built_3d, face_edits, task_id}}})
            sg = _json(os.path.join(b['export'], 'seen_face_gap.json')) if b['export'] else None
            sg = sg if isinstance(sg, dict) and sg.get('schema') == 'seen-face-gap/1' and sg.get('unit', 'mm') == 'mm' \
                and isinstance(sg.get('people'), dict) else {}
            fit = (_json(os.path.join(b['draw'], 'face_fit.json')) or {}).get('people') if b['draw'] else None
            fit = fit if isinstance(fit, dict) else {}
            if kept:                                      # the job folders are read one at a time, further down
                drawn, loaded, in_recs = (set(allowed) if b['draw'] else set()), None, set(allowed)
            else:
                drawn = {n for n in _ls(b['draw']) if n in allowed} if b['draw'] else set()
                loaded = [(ji, batch, run, rpath, _jsonl(rpath)) for ji, batch, run, rpath in files]
                in_recs = {(r.get('meta') or {}).get('person_id') for x in loaded for r in x[4]
                           if isinstance(r.get('meta'), dict)} & allowed
            # a block's people: on its pass list AND with something of theirs in this block's folders
            for pid in sorted(in_recs if kept else set(ref_dirs) | drawn | in_recs):
                if pid in people:
                    continue                              # a person belongs to the first block that has them
                tgt = _json(os.path.join(b['draw'], pid, 'target.json')) if pid in drawn else None
                st = _json(os.path.join(b['draw'], pid, 'state.json')) if pid in drawn else None
                own = BLOCK_OF_KEPT.get(b['key']) if kept else BLOCK_OF.get(b['key'])
                p = {'id': pid, 'draw_block': b['key'], 'refs': [], 'recs': [],
                     'block': split_of.get(pid) or own or ('train' if b['key'].startswith('trn') else b['key'])}
                try:                                      # which camera draw the photos took (the draw code's rule)
                    # (a Round A photo is drawn by another rule: its own numbers are shown instead)
                    p['cam'] = cam.cam_draw((tgt or {}).get('seed'), pid) \
                        if cam and isinstance(tgt, dict) and c.get('format') != 'round_a' else None
                except Exception:                         # noqa: BLE001 - then the page does not say
                    p['cam'] = None
                for name in _ls(ref_dirs[pid]) if pid in ref_dirs else []:
                    m = REF_FILE_RE.match(name)
                    if m:
                        key = f'ref.{pid}.{m.group(1)}'
                        images[key] = os.path.join(ref_dirs[pid], name)
                        p['refs'].append({'key': key, 'name': f'ref{m.group(1)}'})
                self._drawn(p, tgt if isinstance(tgt, dict) else {}, st if isinstance(st, dict) else {},
                            fit.get(pid) if isinstance(fit.get(pid), dict) else {}, looks, env_ids, evidence)
                p['seen'] = _seen_gap((sg.get('people') or {}).get(pid), sg.get('points'))
                people[pid] = p
            # the job folders: records.jsonl + images/ of every batch
            for ji, batch, run, rpath, rows in loaded if loaded is not None else \
                    ((ji, batch, run, rpath, None) for ji, batch, run, rpath in files):
                for line, r in enumerate(_jsonl(rpath) if rows is None else rows):
                    meta = r.get('meta') if isinstance(r.get('meta'), dict) else {}
                    pid = meta.get('person_id')
                    if pid not in allowed or pid not in people:              # adults only, before anything else
                        continue
                    task = str((meta.get('runner') or {}).get('task_id') or '')
                    if not TASK_RE.match(task):
                        continue
                    exp, lock = export.get((run, task)), None
                    if kept and exp is None and c.get('format') == 'round_a' and people[pid]['draw_block'] == b['key'] \
                            and (r.get('task') or {}).get('kind') == 'full':
                        # a full build the export dropped: shown from the job folder, marked "dropped" with the
                        # export's reason, and counted nowhere as an example (the owner sees what a rule throws out)
                        self._record(people[pid], r, f'{b["key"]}.{ji}.{batch}.{task}', rpath, line, run,
                                     None, recs, images, env_ids, evidence, looks, None, dropped=True)
                        continue
                    if kept:                              # only what the export kept, and exactly that row
                        if exp is None or exp[3] != pid or people[pid]['draw_block'] != b['key']:
                            continue
                        v = verdicts.get(f'{run}|{task}') or (None, None)
                        if v[0] == 'FAIL':                # second lock: the adult read's own file says no
                            evidence['lock_fail'].add(f'{run}|{task}')
                            continue
                        row = _row_at(exp_files[exp[1]], exp[2])
                        if not row or row.get('person_id') != pid or str(row.get('run')) != run:
                            continue
                        lock = {'img_dir': os.path.join(os.path.dirname(exp_files[exp[1]]), 'images'), 'bad': bad_pics,
                                'read': v, 'at': [exp[1], exp[2]]}
                        exp = (exp[0] or people[pid]['block'], row)
                    self._record(people[pid], r, f'{b["key"]}.{ji}.{batch}.{task}', rpath, line, run,
                                 exp, recs, images, env_ids, evidence, looks, lock)
        people = {pid: p for pid, p in people.items() if p['recs'] or (p['refs'] and not kept)}   # nothing landed: not shown
        for p in people.values():
            self._settle(p, recs, looks)
        system = ''
        sysfile = c.get('system_file') or (os.path.join(c['export_root'], 'system_r3a_code.txt') if c.get('export_root') else None)
        try:
            with open(sysfile, 'r', encoding='utf-8') as f:
                system = f.read(1 << 20)
        except (OSError, TypeError):
            pass
        if system and evidence['system_sha'] and \
                hashlib.sha256(system.encode('utf-8')).hexdigest() not in evidence['system_sha']:
            system = ''                                   # not the text these examples were written against
        env_ids += Places.ids_in(system)
        model = self._model_build(people, recs, images, env_ids, export)
        ev = {k: sorted(str(x) for x in v) if isinstance(v, set) else v for k, v in evidence.items()}
        ev['api_calls'] = sorted(set(API_ROW.findall(system)))
        m = NO_CALL_ROW.search(system)
        ev['no_call'] = [x.strip() for x in m.group(1).split(',')] if m else []
        ev['level_names'] = looks.level_names
        ev['n_styles'] = len([s for s in looks.styles if s not in getattr(looks.hair, 'DROPPED', ())])
        ev['style_table'] = {k: looks.style(k) for k in looks.styles}
        ev['stats'] = (_json(os.path.join(c['export_root'], 'export_stats.json')) or {}) if c.get('export_root') else {}
        ev['lock_fail'], ev['fail_pics_hidden'] = len(evidence['lock_fail']), len(evidence['fail_pics_hidden'])
        ev['kept_only'], ev['dropped'] = kept, []
        seen = set()
        for b in c['blocks'] if kept else ():            # the export's own counts: read, kept, dropped by reason
            fs = _json(os.path.join(b['export'], 'final_stats.json'))
            if b['export'] in seen or not isinstance(fs, dict):
                continue
            seen.add(b['export'])
            num = lambda d: {str(k): v for k, v in (d or {}).items() if isinstance(v, int)} if isinstance(d, dict) else {}
            ev['dropped'].append({
                'part': str(fs.get('split') or os.path.basename(b['export'])), 'read': num(fs.get('read')),
                'kept': num(fs.get('kept')), 'people': fs.get('people') if isinstance(fs.get('people'), int) else None,
                'dropped': num(fs.get('dropped')), 'made': num(fs.get('box_outcomes_by_kind')),
                'not_written': sum(num(fs.get('box_not_written_reasons')).values()),
                'adult_read': num(fs.get('adult_read')), 'pictures': fs.get('images') if isinstance(fs.get('images'), int) else None,
                'planted': num(fs.get('planted'))})
        ev['drop_words'] = DROP_WORDS
        # MetaHuman's own names of the preset heads never leave the server: a number each, in name order
        heads = {n: k + 1 for k, n in enumerate(sorted(set(ev.get('presets_pool') or []) | {
            b[0] for p in people.values() for b in p['face']['bases']} | {
            p['face']['nearest'] for p in people.values() if p['face']['nearest']}))}
        for p in people.values():
            p['face']['bases'] = [[heads[b[0]], b[1]] for b in p['face']['bases']]
            p['face']['nearest'] = heads.get(p['face']['nearest'])
        ev['presets_pool'] = len(ev.get('presets_pool') or [])
        # a refused word is no place, unless a person of the set was really given it
        drawn = {p.get('_hdri') for p in people.values()}
        refused = {i[1:] for i in env_ids if i and i.startswith('!')} - drawn
        return {'people': people, 'recs': recs, 'images': images, 'envs_rejected': sorted(refused),
                'envs': sorted(set(i for i in env_ids if i and not i.startswith('!')) - refused),
                'system': system, 'model': model, 'evidence': ev, 'built_at': time.time(), 'exp_files': exp_files}

    @staticmethod
    def _drawn(p, tgt, st, fit, looks, env_ids, ev):
        """The drawn values of a person, from their draw-table files (target.json, state.json) and face_fit.json."""
        skin = {}
        for c in ((tgt.get('skin') or {}).get('calls')) or []:
            if isinstance(c, list) and len(c) == 2 and isinstance(c[1], dict):
                skin[c[0] + (':' + str(c[1].get('region')) if c[0] == 'skin.set_redness' else '')] = c[1]
        index = (skin.get('skin.set_texture') or {}).get('index')
        off = skin.get('skin.set_tone_offset') or {}
        red = {k.split(':')[1]: _r(v.get('share')) for k, v in skin.items() if k.startswith('skin.set_redness:')}
        p['skin'] = {'index': index if isinstance(index, int) else None, 'tone': (skin.get('skin.set_tone') or {}).get('tone'),
                     'lighter': _r(off.get('lighter_share')), 'warmer': _r(off.get('warmer_share')),
                     'oiliness': _r((skin.get('skin.set_oiliness') or {}).get('share')),
                     'detail': _r((skin.get('skin.set_detail') or {}).get('strength')), 'redness': red,
                     'wrinkles': looks.level('wrinkles', index), 'stubble': looks.level('stubble', index),
                     'marks': looks.level('marks', index)}
        sd = (tgt.get('skin') or {}).get('start_draw') or {}
        if isinstance(sd.get('n_index'), int):
            ev['n_index'].add(sd['n_index'])
        for t in sd.get('tones') or []:
            ev['tones'].add(t)
        eyes = {c[0]: c[1] for c in ((tgt.get('eyes') or {}).get('calls')) or [] if isinstance(c, list) and len(c) == 2}
        p['sclera'] = _r((eyes.get('eyes.set_sclera_brightness') or {}).get('gain'))
        env = tgt.get('env') or {}
        rec = env.get('record') or {}
        why = rec.get('why') or {}
        meta = why.get('hdri_meta') or {}
        lights, wb = [], None
        for c in rec.get('calls') or []:
            a = c.get('args') or {} if isinstance(c, dict) else {}
            if isinstance(c, dict) and c.get('tool') == 'env.light':
                lights.append({'kind': a.get('kind'), 'power_w': _r(a.get('power_w'), 1), 'colour_k': _r(a.get('colour_k'), 0),
                               'azimuth': _r(a.get('azimuth_deg'), 1), 'elevation': _r(a.get('elevation_deg'), 1)})
            elif isinstance(c, dict) and c.get('tool') == 'camera.white_balance':
                wb = _r(a.get('kelvin'), 0)
            elif isinstance(c, dict) and c.get('tool') == 'env.hdri':
                p['_hdri'] = a.get('hdri_id')
                p['hdri_turn'] = _r(a.get('rotation_deg'), 1)
                p['hdri_strength'] = _r(a.get('strength'), 3)
        for k in ('hdri_id',):
            if isinstance(rec.get(k), str):
                env_ids.append(rec[k])
                p['_hdri'] = rec[k]
        if isinstance((why.get('redraw') or {}).get('missing_hdri'), str):
            env_ids.append(why['redraw']['missing_hdri'])
        p['light'] = {'cls': env.get('class') if isinstance(env.get('class'), str) else None,
                      'source': env.get('source') if isinstance(env.get('source'), str) else None,
                      'lights': lights, 'wb_k': wb, 'indoor': meta.get('environment'), 'time': meta.get('time_of_day'),
                      'contrast': meta.get('contrast'), 'eps_ev': _r(why.get('eps_ev'), 2)}
        shots = []
        for sh, ang in zip(tgt.get('shots') or [], V.angles_of(tgt)):
            sl = sh.get('slots') or {}
            v, fr = sl.get('camera.set_view') or {}, sl.get('camera.set_framing') or {}
            shots.append({'ref': sh.get('ref'), 'angle': ang.get('key'), 'yaw': _r(v.get('yaw_deg'), 1),
                          'pitch': _r(v.get('pitch_deg'), 1), 'focal': _r((sl.get('camera.set_lens') or {}).get('focal_mm'), 0),
                          'frac': _r(fr.get('face_frac'), 2), 'fstop': _r((sl.get('camera.set_aperture') or {}).get('fstop'), 1),
                          'roll': _r(v.get('roll_deg'), 1), 'face_y': _r(fr.get('face_y'), 2),
                          'offset_x': _r(fr.get('offset_x'), 2), 'expr': expr_words(sh)})
            if isinstance(sh.get('expression'), str):
                ev['expressions'].add(sh['expression'])
        p['shots'] = shots
        base = st.get('base') or {}
        offs = st.get('offset') or {}
        names, ws = base.get('presets') or [], base.get('weights') or []
        mixes = st.get('patch_mixes') or {}
        p['face'] = {'bases': sorted(([str(n), _r(w, 3)] for n, w in zip(names, ws)), key=lambda x: -(x[1] or 0)),
                     'nearest': st.get('nearest_preset') if isinstance(st.get('nearest_preset'), str) else None,
                     'nearest_d': _r(st.get('nearest_preset_in_preset_distances'), 3),
                     'offset_mm': _r(offs.get('max_abs_offset_mm'), 2), 'level': st.get('level'),
                     'regions_own': len([1 for v in mixes.values() if isinstance(v, dict)]),
                     'regions': len(mixes) or None,
                     'place_mm': _r((st.get('placement') or {}).get('max_abs_delta_mm'), 2),
                     'fit_start': _r((fit.get('start_gap_mm') or {}).get('mean'), 2),
                     'fit_end': _r((fit.get('end_gap_mm') or {}).get('mean'), 2),
                     'fit_end_max': _r((fit.get('end_gap_mm') or {}).get('max'), 2),
                     'fit_moves': len(fit.get('deltas_mm') or []) or None}
        for n in offs.get('basis_presets') or []:
            ev['presets_pool'].add(str(n))
        if isinstance((st.get('pool') or {}).get('n_presets'), int):
            ev['pool_n'].add(st['pool']['n_presets'])
        topo = ((tgt.get('inputs') or {}).get('mesh_guard') or {}).get('topology')
        if isinstance(topo, str):
            ev['topology'].add(topo)
        if isinstance(st.get('level'), str):
            ev['mesh_levels'].add(st['level'])
        if not ev['scope_out'] and isinstance((tgt.get('scope') or {}).get('out'), list):
            ev['scope_out'] = [str(x) for x in tgt['scope']['out']]

    def _phase_file(self, rpath):
        """The lines of the trace file a laptop job writes beside its batch folder (<jobs>/<batch>.trace.jsonl:
        one line per cell with its phase and code), or []."""
        f = os.path.dirname(os.path.dirname(rpath)) + '.trace.jsonl'
        got = self._outcomes.get(f)
        if got is None:
            got = self._outcomes[f] = _jsonl(f) if os.path.isfile(f) else []
        return got

    def _oracle(self, rpath, task_id):
        """What the job's own outcomes file says of a task's script (planted faults, the skin tone slip), or {}.
        The file sits beside the run folder: <job folder>/job/outcomes.jsonl."""
        f = os.path.join(os.path.dirname(os.path.dirname(rpath)), 'job', 'outcomes.jsonl')
        got = self._outcomes.get(f)
        if got is None:
            got = {}
            for o in _jsonl(f) if os.path.isfile(f) else ():
                if isinstance(o, dict) and isinstance(o.get('oracle'), dict) and o.get('outcome') == 'written':
                    got[str(o.get('task_id'))] = o['oracle']
            self._outcomes[f] = got
        return got.get(str(task_id)) or {}

    @staticmethod
    def _planted(oracle, cells):
        """The faults a build shows and fixes, each as {type, stage, what, wrong_cell, fix_cell (numbers as the page
        counts cells, from 1), wrong_pic, fixed_pic, say}. cells: per python cell {pics, say, code}."""
        out = []

        def pair(first, fix):
            if not (isinstance(first, int) and isinstance(fix, int) and 0 <= first < fix < len(cells)):
                return None, None
            before = [k for c in cells[first:fix] for k in c['pics']]
            return (before[-1] if before else None), (cells[fix]['pics'][-1] if cells[fix]['pics'] else None)
        for f in oracle.get('faults') or []:
            if not isinstance(f, dict):
                continue
            first, fix = min(f.get('cells') or [-1]), f.get('fix_cell')
            wrong, fixed = pair(first, fix)
            if wrong and fixed:
                out.append({'type': 'fault', 'stage': str(f.get('stage')), 'kind': str(f.get('kind')),
                            'what': FAULT_WORDS.get(str(f.get('kind')), V.words(str(f.get('kind')))),
                            'wrong_cell': first + 1, 'fix_cell': fix + 1, 'wrong_pic': wrong, 'fixed_pic': fixed,
                            'say': cells[fix]['say']})
        sl = oracle.get('slip')
        if isinstance(sl, dict) and isinstance(sl.get('cell'), int) and isinstance(sl.get('call'), str) \
                and 0 <= sl['cell'] < len(cells):
            # 'fixed': false is a planted value the build never sets back: it counts, and is shown as not put right
            fix = next((k for k in range(sl['cell'] + 1, len(cells)) if 'cg.' + sl['call'] + '(' in cells[k]['code']), None) \
                if sl.get('fixed') else None
            wrong, fixed = pair(sl['cell'], fix)
            if fix is None:                     # the wrong value is never set again: the build ends with it
                later = [k for c in cells[sl['cell']:] for k in c['pics']]
                wrong, fixed = (later[0], later[-1]) if len(later) > 1 else (None, None)
            if wrong and fixed:
                gaps = (oracle.get('reactive') or {}).get('skin_gaps') or []
                out.append({'type': 'slip', 'stage': 'tone', 'kind': str(sl.get('arg')),
                            'what': FAULT_WORDS.get(str(sl.get('arg')), 'one skin value'),
                            'wrong_cell': sl['cell'] + 1, 'fix_cell': None if fix is None else fix + 1,
                            'wrong_pic': wrong, 'fixed_pic': fixed, 'unfixed': fix is None,
                            'say': None, 'wrong_value': sl.get('wrong') if sl.get('arg') == 'tone' else _r(sl.get('wrong')),
                            'gaps': [_r(g, 2) for g in gaps if isinstance(g, (int, float))]})
        return sorted(out, key=lambda x: x['wrong_cell'])

    @staticmethod
    def _why_dropped(orc, turns, cheek):
        """Why the export left a full build out, by the export's own rules where the job folder gives the facts
        (export_r3b.py: the reasons of its 'why' set first, then a planted fault that cannot be seen). The picture
        rule itself (fault visibility) is not run again here: a dropped build with a planted fault and none of the
        other reasons is one of those."""
        ra = orc.get('reactive') if isinstance(orc.get('reactive'), dict) else {}
        why = []
        if ra.get('place_mode') == 'kind' and str(ra.get('place_light')) not in ('agree', 'unread'):
            why.append('place_light_differs')
        if cheek is not None and cheek > FINAL_GAP_MAX:
            why.append('final_cheek_gap')
        if any((c.get('result') or {}).get('ok') is not True for t in turns if t.get('role') != 'user'
               for c in t.get('calls') or []):
            why.append('failed_cell')
        sl = orc.get('slip')
        if isinstance(sl, dict) and sl.get('arg') == 'tone' and not sl.get('fixed'):
            why.append('tone_not_set_back')
        return why or (['invisible_fault'] if orc.get('faults') else ['other'])

    def _record(self, p, r, recid, rpath, line, run, exp, recs, images, env_ids, ev, looks, lock=None, dropped=False):
        """One example into the index. lock (a kept-only set): the example is shown as its export row has it:
        the row's turns and pictures (from the export's images folder), never a picture the adult read failed.
        dropped: a full build the export left out, read from its job record (row['dropped']: the reasons)."""
        task = r.get('task') if isinstance(r.get('task'), dict) else {}
        runner = (r.get('meta') or {}).get('runner') or {}
        if isinstance((task.get('system') or {}).get('sha256'), str):
            ev['system_sha'].add(task['system']['sha256'])
        fam = str(task.get('family') or '')
        if task.get('recovery'):
            fam = f'recovery:{task["recovery"]}'
        job_dir = os.path.join(os.path.dirname(rpath), 'images')
        img_dir = lock['img_dir'] if lock else job_dir
        turns = (exp[1].get('turns') if lock else r.get('turns')) or []

        def reg(sha):
            if lock and sha in lock['bad']:
                ev['fail_pics_hidden'].add(sha)
                return False
            images.setdefault(sha, os.path.join(img_dir, sha + '.jpg'))
            return True
        pics, cells = [], []
        for t in turns:
            c = t.get('content')
            for it in c if isinstance(c, list) else []:
                if isinstance(it, dict) and it.get('type') == 'image' and SHA_RE.match(str(it.get('sha256'))):
                    reg(it['sha256'])
            said = c if isinstance(c, str) else ' '.join(str(it.get('text') or '') for it in c or []
                                                         if isinstance(it, dict) and it.get('type') == 'text')
            for call in t.get('calls') or []:
                res = call.get('result') or {}
                code = (call.get('args') or {}).get('code')
                env_ids += Places.ids_in(code) + Places.ids_in(res.get('text'))
                # every python cell of the model's side counts (the export marks a wrong cell 'assistant_context')
                if call.get('name') == 'python' and t.get('role') != 'user':
                    cells.append({'pics': [], 'say': said.strip()[:300] or None, 'code': code if isinstance(code, str) else '',
                                  'reply': str(res.get('text') or '')})
                for im in res.get('images') or []:
                    if isinstance(im, dict) and SHA_RE.match(str(im.get('sha256'))) and reg(im['sha256']):
                        pics.append({'key': im['sha256'], 'view': im.get('view'), 'tier': im.get('tier')})
                        if cells and call.get('name') == 'python':
                            cells[-1]['pics'].append(im['sha256'])
        ff = (runner.get('final_front') or {}).get('sha256')
        if dropped or lock and not (task.get('kind') == 'full' and lock['read'] == ('PASS', ff)):
            ff = None                               # a check shot is shown only when the adult read passed exactly it
        if SHA_RE.match(str(ff)):
            images.setdefault(ff, os.path.join(job_dir, ff + '.jpg'))
        calls = r.get('server_calls') or []
        env_ids += V.env_ids_in(calls)
        for c in calls:
            if isinstance(c, dict) and isinstance(c.get('name'), str):
                if c.get('turn', -1) != -1:
                    ev['used_calls'].add(c['name'])
                if c['name'] == 'render' and isinstance((c.get('args') or {}).get('expression'), str):
                    ev['expressions'].add(c['args']['expression'])
        for x in runner.get('built') or []:
            ev['built'].add(str(x))
        ask = ''
        u = (turns or [{}])[0].get('content')
        users = [t.get('content') for t in turns if t.get('role') == 'user']
        u = users[-1] if users else u
        if isinstance(u, str):
            ask = u
        elif isinstance(u, list):
            ask = ' '.join(str(it.get('text') or '') for it in u if isinstance(it, dict) and it.get('type') == 'text')
        kind = 'full' if task.get('kind') == 'full' else 'short'
        # kept whole (cut only at a space, far out): a cut inside a place id would leave a piece of it unmasked
        ask = ask if len(ask) <= 4000 else ask[:4000].rsplit(' ', 1)[0]
        row = {'id': recid, 'person': p['id'], 'kind': kind, 'family': fam, 'ask': ask, 'path': rpath, 'line': line,
               'run': run, 'task': str(runner.get('task_id')), 'split': exp[0] if exp else None,
               'n_tokens': exp[1].get('n_tokens') if exp else None, 'n_loss': exp[1].get('n_loss_tokens') if exp else None,
               'slip': bool(exp and exp[1].get('slip')), 'pics': pics, 'final': ff if SHA_RE.match(str(ff)) else None,
               'cells': sum(1 for t in turns for c in t.get('calls') or [] if c.get('name') == 'python'),
               'submitted': bool(runner.get('submitted')), 'same': bool(runner.get('same'))}
        if lock:
            row['at'] = lock['at']
        if kind == 'full':
            orc = self._oracle(rpath, runner.get('task_id'))
            if lock:                                # what the export trains on: its own list of faults and slip
                orc = {'faults': exp[1].get('faults'), 'slip': exp[1].get('slip'), 'reactive': orc.get('reactive')}
            row['planted'] = self._planted(orc, cells)
            places = [m for c in cells for m in _SET_HDRI.findall(c['code'])]
            row['_end_place'] = places[-1] if places else None
            if self.cfg.get('format') == 'round_a':
                row['ra'] = ra_read(orc.get('reactive'), cells, pics, ra_phases(self._phase_file(rpath), cells))
        else:                                   # a short task's pair: the head before the instruction, and after it
            row['before'] = pics[0]['key'] if pics else None
            row['after'] = pics[-1]['key'] if len(pics) > 1 else None
        if kind == 'full':
            fc = final_calls(calls)
            row['_state'] = fc
            row['end_tone'] = (fc.get('skin.set_tone') or {}).get('tone')        # what the build ends with
            row['end_tex'] = (fc.get('skin.set_texture') or {}).get('index')
            last_shape = last_de = cheeks = None
            moved = False                           # face moves written after the last face measurement
            for t in turns:
                for call in t.get('calls') or []:
                    txt = str((call.get('result') or {}).get('text') or '')
                    rows = SHAPE_ROW.findall(txt)
                    if rows:
                        last_shape, moved = rows, False
                    elif 'cg.face.' in str((call.get('args') or {}).get('code') or ''):
                        moved = True
                    de = DE_ROW.findall(txt)
                    if de:
                        last_de = de
                        if 'region="cheeks"' in str((call.get('args') or {}).get('code') or ''):
                            cheeks = de             # the export's own rule: the last reading of a cheeks cell
            if last_shape:
                gaps = [(abs(float(t) - float(cu)), float(se)) for _n, t, se, cu in last_shape]
                row['shape'] = {'n': len(gaps), 'out': sum(1 for g, se in gaps if g > 2 * se),
                                'mean_mm': round(sum(g for g, _ in gaps) / len(gaps), 2),
                                'max_mm': round(max(g for g, _ in gaps), 2), 'then_moved': moved}
            if cheeks or last_de:
                row['de_cheeks'] = _r(float(cheeks[-1] if cheeks else last_de[0]), 2)
            row['cheek_read'] = bool(cheeks)
            if dropped:
                row['dropped'] = self._why_dropped(orc, turns, float(cheeks[-1]) if cheeks else None)
        else:
            row['_state'] = final_calls(calls, turns=(-1,))
        st = row['_state'].get('hair')
        if isinstance(st, dict) and isinstance(st.get('style'), str):
            ev['styles_used'].add(st['style'])
        recs[recid] = row
        p['recs'].append(recid)

    @staticmethod
    def _settle(p, recs, looks):
        """A person's hair, iris and wall pictures, from their records: the full build's last values, else the start
        of their short task (the same person, before the edit)."""
        mine = [recs[r] for r in p['recs']]
        full = next((r for r in mine if r['kind'] == 'full' and not r.get('dropped')), None) or \
            next((r for r in mine if r['kind'] == 'full'), None)
        short = next((r for r in mine if r['kind'] == 'short'), None)
        p['full'], p['short'] = (full or {}).get('id'), (short or {}).get('id')
        p['shorts'] = [r['id'] for r in mine if r['kind'] == 'short']     # a person can have several short tasks
        src = full or short
        state = (src or {}).get('_state') or {}
        hs = state.get('hair', 'unset')
        col = state.get('hair.set_colour') or {}
        hair = {'style': None, 'family': None, 'length': None, 'plain': None, 'source': None, 'known': hs != 'unset',
                'melanin': _r(col.get('melanin')), 'redness': _r(col.get('redness')), 'grey': _r(col.get('grey_share')),
                'colour': looks.hair_colour(col.get('melanin'), col.get('redness')) if col else None}
        if isinstance(hs, dict) and isinstance(hs.get('style'), str):
            hair.update(looks.style(hs['style']), style=hs['style'])
        elif hs is None:
            hair.update(family='none', plain='no scalp hair')
        p['hair'] = hair
        sc = state.get('eyes.set_iris_scatter') or {}
        mel, ph = (state.get('eyes.set_iris_melanin') or {}).get('od550'), (state.get('eyes.set_iris_pheomelanin') or {}).get('share')
        cat, rgb = looks.iris(mel, ph, sc.get('strength'), sc.get('power'))
        p['iris'] = {'melanin': _r(mel), 'pheo': _r(ph), 'scatter': _r(sc.get('strength')), 'power': _r(sc.get('power')),
                     'cls': cat, 'rgb': rgb}
        built = kind = None
        if full:
            # "the build" is the LAST picture in the reference's view, whatever its quality tier: a look-and-fix
            # build goes on after its one P2 picture (a planted wrong value is shown first and fixed in a later cell)
            match = [x for x in full['pics'] if str(x.get('view')).startswith('match:')]
            if full.get('ra') and full['ra'].get('own_last'):
                # Round A: a match view copies the photo's own camera and light, so it cannot show the scene the
                # build set up. The headline is the build's LAST own view (the last look, or the turn after it)
                built, kind = full['ra']['own_last'], 'own'
            elif match:
                built, kind = match[-1]['key'], 'match'
            elif full['pics']:
                built, kind = full['pics'][-1]['key'], 'render'
            elif full['final']:
                built, kind = full['final'], 'final'
        elif short:
            shown = next((r for r in mine if r['kind'] == 'short' and r['pics']), None)
            if shown:
                built, kind = shown['pics'][0]['key'], 'start'
            elif short['final']:
                built, kind = short['final'], 'final'
        p['built'], p['built_kind'] = built, kind
        end = (full or {}).get('_end_place')
        # the build ends in another place than the photos were lit with (its instruction did not name the place)
        p['_place_end'] = end if full and end and p.get('_hdri') and end != p['_hdri'] else None
        if full and full.get('ra'):
            # a place the task did not note: any place of the photo's kind is right (the export keeps it when the
            # light agrees). Did the build end in the photo's own place?
            full['ra']['same_place'] = (end == p['_hdri']) if full['ra'].get('place') == 'kind' and end and p.get('_hdri') \
                else None
            # the expression standing in the last own picture: which photos carry it, and is photo 1 at rest
            e = full['ra'].get('expr_end')
            if e:
                nm = re.search(r'name="([^"]*)"', e['args'])
                mm = re.search(r'mm=([\d.]+)', e['args'])
                want = nm.group(1) if e['call'] in ('set', 'set_preset') and nm else \
                    'jaw_%gmm' % float(mm.group(1)) if e['call'] == 'open_jaw' and mm else None
                shots = p.get('shots') or []
                e['photos'] = [i + 1 for i, sh in enumerate(shots) if want and (sh.get('expr') or {}).get('name') == want]
                e['rest'] = want == 'neutral'
                e['main_rest'] = bool(shots) and not shots[0].get('expr')
        p['check'] = (full or short or {}).get('final')
        for r in mine:
            r.pop('_state', None)

    # ------------------------------------------------------------------------------------------- the model's runs
    def _model_build(self, people, recs, images, env_ids, export):
        c = self.cfg
        out = {'metrics': None, 'config': None, 'done': None, 'turns': [], 'probes': [], 'live': [], 'template_ok': None}
        by_task = {}
        for r in recs.values():
            if r['split'] == 'heldout':
                by_task[(r['task'], r['person'])] = r
        g = c.get('gen_root')
        if g:
            met = _json(os.path.join(g, 'metrics_v2.json'))
            if isinstance(met, dict):
                out['metrics'] = {k: {kk: met[k].get(kk) for kk in ('all', 'short', 'full', 'by_family') if kk in met[k]}
                                  for k in ('tuned', 'base') if isinstance(met.get(k), dict)}
                out['val_loss'] = [{'step': x.get('step'), 'epoch': x.get('epoch'), 'all': x.get('all')}
                                   for x in met.get('val_loss') or [] if isinstance(x, dict)]
            cf, dn = _json(os.path.join(g, 'config.json')) or {}, _json(os.path.join(g, 'done.json')) or {}
            out['config'] = {k: cf.get(k) for k in ('epochs', 'lr', 'r', 'optimizer_steps', 'lora_modules',
                                                    'train_examples', 'val_examples', 'gpu')}
            out['done'] = {k: dn.get(k) for k in ('best_val_loss', 'best_step', 'steps', 'train_seconds', 'peak_mem_gb')}
            base, same, n = {}, 0, 0
            for name in _ls(g):
                if re.match(r'^gen_base\.s\d+\.jsonl$', name):
                    for x in _jsonl(os.path.join(g, name)):
                        base[(x.get('id'), x.get('person_id'), x.get('turn'))] = x
            for name in _ls(g):
                if not re.match(r'^gen_tuned\.s\d+\.jsonl$', name):
                    continue
                for li, x in enumerate(_jsonl(os.path.join(g, name))):
                    r = by_task.get((x.get('id'), x.get('person_id')))
                    if r is None or x.get('person_id') not in people:
                        continue
                    b = base.get((x.get('id'), x.get('person_id'), x.get('turn'))) or {}
                    gold = str(x.get('gold') or '')
                    env_ids += Places.ids_in(gold) + Places.ids_in(str(x.get('pred'))) + Places.ids_in(str(b.get('pred')))
                    exp = export.get((r['run'], r['task']))
                    turn = x.get('turn')
                    if exp and isinstance(turn, int) and 0 <= turn < len(exp[1].get('turns') or []):
                        n += 1
                        same += template_of(exp[1]['turns'][turn]).strip() == gold.strip()
                    out['turns'].append({'rec': r['id'], 'person': r['person'], 'family': r['family'], 'kind': r['kind'],
                                         'turn': turn, 'step': x.get('step'), 'n_steps': x.get('n_steps'),
                                         'exact': norm_pred(x.get('pred')) == gold.strip(),
                                         'base_exact': bool(b) and norm_pred(b.get('pred')) == gold.strip(),
                                         'hit_cap': bool(x.get('hit_cap')), 'after_no_loss': bool(x.get('after_no_loss')),
                                         'tool': code_of(gold)[0], 'file': name, 'line': li})
            out['template_ok'] = [same, n]
        lv = c.get('live_root')
        if lv:
            for case in _json(os.path.join(lv, 'probe2_report.json')) or []:
                if not isinstance(case, dict) or case.get('person_id') not in people:
                    continue
                tid = str(case.get('task_id'))
                key = None
                if TASK_RE.match(tid):
                    src = os.path.join(lv, 'report_images', f'{tid}_model_final.jpg')
                    if os.path.isfile(src):
                        key = f'live.{tid}'
                        images[key] = src
                for k in ('hdri_chosen',):
                    if isinstance(case.get(k), str):
                        env_ids.append(case[k])
                for txt in [str(case.get('why')), str(case.get('instruction'))] + \
                        [str(b) for _a, b in case.get('model_cells') or []] + [str(e) for e in case.get('errors') or []]:
                    env_ids += Places.ids_in(txt) + re.findall(r"HDRI is still '([a-z0-9_-]+)'", txt) + \
                        re.findall(r"HDRI still ([a-z0-9_-]+)", txt) + re.findall(r"'([a-z0-9_-]+)' came from", txt)
                out['probes'].append({
                    'id': tid, 'category': case.get('category'), 'what': case.get('what'),
                    'ask': case.get('instruction'), 'person': case.get('person_id'), 'passed': bool(case.get('passed')),
                    'why': case.get('why') or '', 'behaviour': case.get('behaviour') or '',
                    'cells': [[str(a), str(b)] for a, b in case.get('model_cells') or [] if True],
                    'text': [str(t) for t in case.get('model_text') or []], 'submitted': bool(case.get('submitted')),
                    'errors': [str(e.get('what') if isinstance(e, dict) else e)[:600] for e in case.get('errors') or []],
                    'finds': case.get('finds') or [], 'missing': case.get('missing') or {},
                    'unasked': case.get('unasked') or {}, 'change': case.get('document_change') or {},
                    'pic': key, 'turns': case.get('model_turns')})
            for row in _json(os.path.join(lv, 'full_builds_compare.json')) or []:
                if not isinstance(row, dict) or row.get('person_id') not in people:
                    continue
                tid = str(row.get('task_id'))
                pairs, key = [], None
                for k, v in row.items():
                    m = re.match(r'^(.+) \(model \| script\)$', k)
                    if m and isinstance(v, str) and ' | ' in v:
                        a, b = v.split(' | ', 1)
                        if m.group(1).endswith('.hdri_id'):
                            env_ids += [a, b]
                            a, b = [x if x in ('None', '') else f'hdri_id="{x}"' for x in (a, b)]
                        pairs.append([m.group(1), a, b])
                if TASK_RE.match(tid):
                    for d in _ls(lv):
                        src = os.path.join(lv, d, 'images', f'final_front_{tid}.jpg')
                        if re.match(r'^out_full\d+$', d) and os.path.isfile(src):
                            key = f'live.full_{tid}'
                            images[key] = src
                r = by_task.get((tid, row.get('person_id')))
                out['live'].append({'task': tid, 'person': row.get('person_id'), 'rec': r['id'] if r else None,
                                    'submitted': bool(row.get('submitted')), 'identical': bool(row.get('rebuild_identical')),
                                    'model_turns': row.get('model_turns'), 'script_turns': row.get('script_turns'),
                                    'errors': len(row.get('cell_errors') or []), 'same_sign': row.get('face_same_sign'),
                                    'face_diff_mm': row.get('face_median_abs_diff_mm'),
                                    'de_model': row.get('colour_de2000_printed_model'),
                                    'de_script': row.get('colour_de2000_printed_script'),
                                    'seconds': _r((row.get('timing') or {}).get('wall_s'), 0), 'pairs': pairs, 'pic': key})
        return out

    # --------------------------------------------------------------------------------------------------- answers
    def _out(self, obj):
        """Everything that leaves: environment ids replaced, absolute paths removed."""
        envs = self.index()['envs_obj']

        def walk(o):
            if isinstance(o, str):
                return D.scrub(envs.mask(o), 400000)
            if isinstance(o, list):
                return [walk(x) for x in o]
            if isinstance(o, dict):
                return {k: walk(v) for k, v in o.items() if not str(k).startswith('_')}
            return o
        return walk(obj)

    def wall(self):
        ix = self.index()
        if self._wall is None:
            envs, rows = ix['envs_obj'], []
            ra_set = self.cfg.get('format') == 'round_a'
            for pid in sorted(ix['people']):
                p = ix['people'][pid]
                short = ix['recs'].get(p.get('short') or '')
                full = ix['recs'].get(p.get('full') or '')
                gone = full if full and full.get('dropped') else None      # a dropped build counts as no full build
                full = None if gone else full
                shorts = [ix['recs'][k] for k in p.get('shorts') or [] if k in ix['recs']]
                s0 = p['shots'][0] if p['shots'] else {}
                rows.append({
                    'id': pid, 'block': p['block'], 'draw_block': p['draw_block'],
                    'ref': p['refs'][0]['key'] if p['refs'] else None, 'n_refs': len(p['refs']),
                    'refs': [x['key'] for x in p['refs']],
                    'built': p.get('built'), 'built_kind': p.get('built_kind'), 'check': p.get('check'),
                    'tone': p['skin']['tone'], 'tex': p['skin']['index'], 'age': p['skin']['wrinkles'],
                    'stubble': p['skin']['stubble'], 'marks': p['skin']['marks'],
                    'hair': p['hair']['style'], 'hfam': p['hair']['family'], 'hlen': p['hair']['length'],
                    'hplain': p['hair']['plain'], 'hsrc': p['hair']['source'], 'hcol': p['hair']['colour'],
                    'hmel': p['hair']['melanin'], 'hred': p['hair']['redness'], 'grey': p['hair']['grey'],
                    'iris': p['iris']['cls'], 'iris_rgb': p['iris']['rgb'], 'imel': p['iris']['melanin'],
                    'light': 'built' if p['light']['source'] == 'rig' else p['light']['cls'],
                    'lsrc': p['light']['source'], 'place': envs.ordinal(p.get('_hdri')),
                    'place_end': envs.ordinal(p.get('_place_end')) if p.get('_place_end') else None,
                    'out': 'place_other' if p.get('_place_end') and self.cfg.get('kept_only') and not ra_set else None,
                    'ra': self._ra_row(p, full) if ra_set else None,
                    'dropped': {'id': gone['id'], 'why': gone['dropped'], 'place': (gone.get('ra') or {}).get('place'),
                                'place_light': (gone.get('ra') or {}).get('place_light')} if gone else None,
                    'lkinds': [x['kind'] for x in p['light']['lights'] if x.get('kind')], 'wb': p['light']['wb_k'],
                    'yaw': s0.get('yaw'), 'pitch': s0.get('pitch'), 'focal': s0.get('focal'), 'frac': s0.get('frac'),
                    'angles': [p['shots'][int(x['key'].rsplit('.', 1)[1]) - 1].get('angle')
                               if int(x['key'].rsplit('.', 1)[1]) <= len(p['shots']) else None for x in p['refs'][1:]],
                    'bases': p['face']['bases'], 'nearest': p['face']['nearest'], 'offset_mm': p['face']['offset_mm'],
                    'fit_end': p['face']['fit_end'], 'fit_start': p['face']['fit_start'],
                    'fit_moves': p['face'].get('fit_moves'),
                    'seen_start': (p.get('seen') or {}).get('start_front'), 'seen_end': (p.get('seen') or {}).get('built_front'),
                    'full': full['id'] if full else None, 'short': p.get('short'),
                    'sfam': short['family'] if short else None, 'ask': envs.mask(short['ask'])[:400] if short else '',
                    'shorts': [{'id': x['id'], 'fam': x['family'], 'ask': envs.mask(x['ask']), 'before': x.get('before'),
                                'after': x.get('after') or x.get('final'),
                                'after_kind': 'render' if x.get('after') else 'check' if x.get('final') else None}
                               for x in shorts],
                    'planted': [{'stage': x['stage'], 'kind': x['kind'], 'what': x['what'], 'wrong': x.get('wrong_pic'),
                                 'fixed': x.get('fixed_pic'), 'unfixed': bool(x.get('unfixed'))}
                                for x in (full or {}).get('planted') or []],
                    'cam': p.get('cam'),
                    'tone_end': (full or {}).get('end_tone') if full and full.get('end_tone') not in (None, p['skin']['tone'])
                    else None,
                    'tex_end': (full or {}).get('end_tex') if full and full.get('end_tex') not in (None, p['skin']['index'])
                    else None,
                    'slip': bool(full and full.get('slip')), 'shape': (full or {}).get('shape'),
                    'de': (full or {}).get('de_cheeks'), 'tokens': (full or {}).get('n_tokens')})
            # a short task's instruction is in its person's row ('shorts'): the page puts it back, so it travels once
            recs = [{'id': r['id'], 'person': r['person'], 'kind': r['kind'], 'family': r['family'], 'split': r['split'],
                     'ask': envs.mask(r['ask'])[:140] if r['kind'] == 'full' else None, 'cells': r['cells'], 'n_tokens': r['n_tokens'], 'n_loss': r['n_loss'],
                     'slip': r['slip'], 'block': ix['people'][r['person']]['block'],
                     'planted': [x['kind'] for x in r.get('planted') or []] if r['kind'] == 'full' else None,
                     'out': 'place_other' if r['kind'] == 'full' and self.cfg.get('kept_only') and not ra_set
                     and ix['people'][r['person']].get('_place_end') else None} for r in ix['recs'].values()
                    if not r.get('dropped')]
            ev = dict(ix['evidence'])
            ev['styles_unused'] = sorted(set(ev.get('style_table') or {}) - set(ev.get('styles_used') or []))
            ev['calls_unused'] = sorted(set(ev.get('api_calls') or []) - set(ev.get('used_calls') or []))
            ev['places_used'] = len({r['place'] for r in rows if r['place']})
            ev['heads'] = max([b[0] for r in rows for b in r['bases']] + [ev.get('presets_pool') or 0])
            if ra_set:
                ev['ra'] = self._ra_summary(ix)
            self._wall = self._out({
                'key': self.key, 'name': self.cfg['name'], 'note': self.cfg.get('note') or '', 'rows': rows, 'recs': recs,
                'blocks': [{'key': k, 'label': lab, 'blurb': bl} for k, lab, bl in BLOCKS],
                'kinds': [{'key': k, 'label': lab, 'blurb': bl} for k, lab, bl in KINDS],
                'fault_stages': FAULT_STAGES, 'fault_words': FAULT_WORDS, 'out_words': OUT_WORDS, 'stamp': ix.get('built_at'),
                'kept_only': bool(self.cfg.get('kept_only')), 'format': self.cfg.get('format'),
                # the adult check (a pass list per block) belongs to the sets made up to 22 Nov
                'adult_check': any(b['pass'] for b in self.cfg['blocks']), 'ra_phases': RA_PHASES if ra_set else None,
                'dropped_why': {k: {'short': v[0], 'long': v[1].replace('%s', '%g' % FINAL_GAP_MAX)}
                                for k, v in DROPPED_WHY.items()} if ra_set else None,
                'tones': V.TONES, 'places': V.PLACES, 'light_kinds': V.LIGHT_KINDS, 'angles': V.ANGLES,
                'iris_words': IRIS_WORDS, 'hair_colours': HAIR_COLOUR_WORDS, 'evidence': ev,
                'system_words': len(ix['system'].split()), 'has_model': bool(ix['model']['turns'])})
        return self._wall

    @staticmethod
    def _ra_row(p, full):
        """What the wall knows of a person's Round A build: for the filters and the summary's links."""
        ra = (full or {}).get('ra')
        ex = [(s.get('expr') or {}).get('words') for s in p['shots']]
        if not ra:
            return {'photo_expr': ex}
        e = ra.get('expr_end') or {}
        return {'unknown': (ra['unknown'] or []) + (['place'] if ra['place'] == 'kind' else []), 'place': ra['place'],
                'place_light': ra['place_light'], 'place_tries': ra['place_tries'], 'place_turns': ra['place_turns'],
                'same_place': ra.get('same_place'), 'shape': ra['shape'], 'unmeasured': ra['unmeasured'],
                'refused': sorted({x['key'] for x in ra['refused']}), 'expr_cell': [x['call'] for x in ra['expr']],
                'photo_expr': ex, 'n_own': ra['n_own'], 'n_match': ra['n_match'],
                'pitch': ra.get('pitch'), 'key_by': ra.get('key_by'), 'readout': ra.get('readout'),
                'readout_rows': ra.get('readout_rows'),
                # the last own picture carries an expression although photo 1 shows a face at rest
                'ends_posed': bool(e and not e.get('rest') and e.get('main_rest'))}

    def _ra_summary(self, ix, only=None):
        """The set's Round A numbers, counted from the builds shown (their script notes and their cells' replies),
        with the export's own stats file beside them: {builds, unknown, place, fit, refusals, shape, colour, expr,
        limits, file: the 'ra.*' counts of export_stats.json, differs: the counts where the two disagree}.
        only: count these builds. A set that also shows builds its export dropped gets the kept builds' numbers,
        plus {made, dropped: builds by the export's reason, fit_made: the place fit of all builds made}; the stats
        file's 'ra.*' counts are of all builds made and are compared with those."""
        made = [r for r in ix['recs'].values() if r['kind'] == 'full' and r.get('ra')]
        if only is None and any(r.get('dropped') for r in made):
            # the set shows what its export kept; the stats file counts every build made. Both are counted, and the
            # numbers shown are the kept builds' (with the place fit of all builds made beside them)
            out, every = self._ra_summary(ix, [r for r in made if not r.get('dropped')]), self._ra_summary(ix, made)
            out.update(made=len(made), fit_made=every['fit'], file=every['file'],
                       dropped={k: sum(1 for r in made if k in (r.get('dropped') or [])) for k in DROPPED_WHY},
                       ends_posed_made=every['expr']['ends_posed'])
            fs = {}
            for b in self.cfg['blocks']:
                d = (_json(os.path.join(b['export'], 'final_stats.json')) or {}).get('dropped') if b['export'] else None
                for k, v in d.items() if isinstance(d, dict) else ():
                    if str(k).startswith('full_dropped_') and isinstance(v, int) and k != 'full_dropped_measure_or_cell':
                        fs[str(k)[len('full_dropped_'):]] = fs.get(str(k)[len('full_dropped_'):], 0) + v
            out['differs'] = every['differs'] + out['differs_kept'] + [
                {'key': 'full_dropped_' + k, 'here': out['dropped'].get(k, 0), 'file': fs.get(k, 0)}
                for k in sorted(set(fs) | {k for k, v in out['dropped'].items() if v}) if out['dropped'].get(k, 0) != fs.get(k, 0)]
            return out
        fulls = made if only is None else only
        ras = [r['ra'] for r in fulls]
        count = lambda vals: {str(k): sum(1 for v in vals if v == k) for k in sorted({str(v) for v in vals})}
        unknown = {k: sum(1 for a in ras if k in (a['unknown'] or [])) for k in ('framing', 'lens', 'light', 'pitch')}
        unknown['place'] = sum(1 for a in ras if a['place'] == 'kind')
        unknown['none'] = sum(1 for a in ras if a['unknown'] == [])
        unknown['nothing'] = sum(1 for a in ras if a['unknown'] == [] and a['place'] != 'kind')
        kind = [a for a in ras if a['place'] == 'kind']
        refusals = {}
        for a in ras:
            for x in a['refused']:
                e = refusals.setdefault(x['key'], {'key': x['key'], 'why': x['why'], 'short': x['short'], 'measure': x['measure'], 'times': 0,
                                                   'builds': 0, 'on_photo': 0, 'on_own': 0, '_b': set()})
                e['times'] += 1
                e['on_photo' if x['on'] else 'on_own'] += 1
                e['_b'].add(id(a))
        for e in refusals.values():
            e['builds'] = len(e.pop('_b'))
        photos = {}
        for r in fulls:
            for i, sh in enumerate(ix['people'][r['person']]['shots']):
                e = photos.setdefault(i + 1, {'photo': i + 1, 'n': 0, 'rest': 0, 'by': {}})
                e['n'] += 1
                w = (sh.get('expr') or {}).get('words')
                if w:
                    e['by'][w] = e['by'].get(w, 0) + 1
                else:
                    e['rest'] += 1
        calls = {}
        for a in ras:
            for n in {x['call'] for x in a['expr']}:
                calls[n] = calls.get(n, 0) + 1
        files, limits, face = {}, [], None
        for b in self.cfg['blocks']:
            st = _json(os.path.join(b['export'], 'export_stats.json')) if b['export'] else None
            fe = st.get('face_edits') if isinstance(st, dict) else None
            if isinstance(fe, dict) and face is None:
                # Round B: the face read-out's table, as the stats file has it: which controls a photo gives (with
                # the error of each on held-out people against its spread over people), which stay as they start
                ctl = lambda key: [{'control': str(x.get('control')), 'err': _r(x.get('held_out_error_sd_mm'), 2),
                                    'spread': _r(x.get('spread_sd_mm'), 2)} for x in fe.get(key) or [] if isinstance(x, dict)]
                by = fe.get('kept_full_builds_by_photo_read')
                face = {'set': ctl('edited_from_the_photo'), 'left': ctl('left_at_the_start'),
                        'fitted_on': fe.get('fitted_on_people') if isinstance(fe.get('fitted_on_people'), int) else None,
                        'held_out': fe.get('held_out_people') if isinstance(fe.get('held_out_people'), int) else None,
                        'kept_by_photo': {str(k): v for k, v in by.items() if isinstance(v, int)} if isinstance(by, dict) else {}}
            for k, v in ((st or {}).get('r3b') or {}).items() if isinstance(st, dict) else ():
                if str(k).startswith('ra.') and isinstance(v, int) and not isinstance(v, bool):
                    files[str(k)] = files.get(str(k), 0) + v
            limits += [str(x)[:600] for x in (st or {}).get('limits') or [] if isinstance(x, str) and str(x) not in limits] \
                if isinstance(st, dict) else []
        out = {'builds': len(ras), 'unknown': unknown,
               'place': {k: sum(1 for a in ras if a['place'] == k) for k in ('given', 'studio', 'words', 'kind')},
               'fit': {'builds': len(kind), 'light': count([a['place_light'] for a in kind if a['place_light']]),
                       'turned': sum(1 for a in kind if a['place_turns']), 'another': sum(1 for a in kind if a['place_tries']),
                       'same_place': sum(1 for a in kind if a.get('same_place') is True),
                       'other_place': sum(1 for a in kind if a.get('same_place') is False)},
               'refusals': sorted(refusals.values(), key=lambda e: (-e['builds'], e['key'])),
               'refused_builds': sum(1 for a in ras if a['refused']),
               'shape': count([a['shape'] or 'none' for a in ras]),
               'colour': {'refused': sum(1 for a in ras if a['colour_refused']),
                          'no_cheek': sum(1 for r in fulls if not r.get('cheek_read'))},
               'expr': {'photos': [photos[k] for k in sorted(photos)], 'cells': sum(1 for a in ras if a['expr']),
                        'calls': calls,
                        'ends_posed': sum(1 for a in ras if (a.get('expr_end') or {}).get('main_rest')
                                          and not a['expr_end'].get('rest'))},
               # Round B: the camera tilt, the one lamp of a build without light notes, the face read-out
               'pitch': count([a['pitch'] for a in ras if a.get('pitch')]),
               'key': count([a.get('key_by') or 'none' for a in ras if 'light' in (a['unknown'] or [])]),
               'readout': count([a['readout'] for a in ras if a.get('readout')]), 'face': face,
               'pictures': {'own': sum(a['n_own'] for a in ras), 'match': sum(a['n_match'] for a in ras)},
               'limits': limits, 'limit_builds': sum(1 for a in ras if a['unknown']), 'file': files}
        # the same counts as the stats file has them (it counts a built studio as a given place)
        mine = {'ra.full_read': out['builds'], 'ra.unknown.framing': unknown['framing'], 'ra.unknown.lens': unknown['lens'],
                'ra.unknown.light': unknown['light'], 'ra.unknown.none': unknown['none'],
                'ra.place.given': out['place']['given'] + out['place']['studio'], 'ra.place.words': out['place']['words'],
                'ra.place.kind': out['place']['kind'], 'ra.place_turned': out['fit']['turned'],
                'ra.place_tried_another': out['fit']['another'], 'ra.place_kind_same_place': out['fit']['same_place'],
                'ra.place_kind_other_place': out['fit']['other_place'], 'ra.colour_compare_refused': out['colour']['refused'],
                'ra.kept_without_cheek_reading': out['colour']['no_cheek']}
        mine.update({'ra.place_light.' + k: v for k, v in out['fit']['light'].items()})
        mine.update({'ra.face_rows_from.' + k: v for k, v in out['shape'].items()})
        mine.update({'ra.face_edit_from.' + k: v for k, v in out['readout'].items()})
        if unknown['pitch'] or 'ra.unknown.pitch' in files:
            mine['ra.unknown.pitch'] = unknown['pitch']
        for m in ('light', 'compare_colour', 'compare_shape', 'face_points'):      # the file counts the measures that raised
            mine['ra.kept_not_measured.' + m] = sum(1 for a in ras for x in a['refused']
                                                    if x['measure'] == m and x['key'] != RA_NO_ROW[0])
        out['differs'] = [{'key': k, 'here': mine.get(k, 0), 'file': files.get(k, 0)} for k in sorted(set(mine) | set(files))
                          if files and mine.get(k, 0) != files.get(k, 0) and (k in mine or files.get(k))]
        # the stats file's count of KEPT builds by the photo their face edits were read from
        kb = (face or {}).get('kept_by_photo') or {}
        out['differs_kept'] = [{'key': 'face_edits.kept_by_photo.' + k, 'here': out['readout'].get(k, 0), 'file': kb.get(k, 0)}
                               for k in sorted(set(kb) | set(out['readout'])) if kb and out['readout'].get(k, 0) != kb.get(k, 0)]
        if only is None:
            out['differs'] += out['differs_kept']
        return out

    def _raw(self, row):
        key = row['path']
        got = self._recs.get(key)
        if got is None:
            got = _jsonl(key)
            if len(self._recs) > 64:
                self._recs.clear()
            self._recs[key] = got
        r = got[row['line']] if row['line'] < len(got) else None
        if not isinstance(r, dict) or (r.get('meta') or {}).get('person_id') != row['person']:
            return None
        return r

    def _export(self, row):
        if row.get('at'):                           # a kept-only set: the row is read alone, from its offset
            files = self.index().get('exp_files') or []
            r = _row_at(files[row['at'][0]], row['at'][1]) if row['at'][0] < len(files) else None
            ok = r and r.get('person_id') == row['person'] and str(r.get('run')) == row['run'] and \
                str(r.get('id')).split('@')[0] == row['task']
            return r if ok else None
        if not row.get('split'):
            return None
        name = 'train.jsonl' if row['split'] == 'train' else 'val.jsonl'
        key = ('export', name)
        got = self._recs.get(key)
        if got is None:
            got = {(str(r.get('run')), r.get('id')): r for r in _jsonl(os.path.join(self.cfg['export_root'], name))} \
                if self.cfg.get('export_root') else {}
            self._recs[key] = got
        return got.get((row['run'], row['task']))

    def _trace(self, row, with_model=True):
        """One example step by step. The turns are the export's when the example is in it (they say what is trained
        on); the job record gives each step's server calls (for the plain words) and the start state."""
        ix = self.index()
        raw, exp = self._raw(row), self._export(row)
        gone = row.get('dropped')
        if raw is None or (self.cfg.get('kept_only') and exp is None and not gone):
            return None
        envs = ix['envs_obj']
        turns = (exp or raw).get('turns') or []
        by_turn = {}
        for c in raw.get('server_calls') or []:
            if isinstance(c, dict):
                by_turn.setdefault(c.get('turn'), []).append(c)
        gen = self._gen(row) if with_model and row.get('split') == 'heldout' else {}
        steps, n_cell = [], 0
        for i, t in enumerate(turns):
            role = str(t.get('role'))
            st = {'i': i, 'role': role, 'text': '', 'pics': [], 'calls': []}
            c = t.get('content')
            if isinstance(c, str):
                st['text'] = c
            elif isinstance(c, list):
                st['text'] = '\n'.join(str(it.get('text') or '') for it in c if isinstance(it, dict) and it.get('type') == 'text')
                st['pics'] = [{'key': it['sha256'], 'size': it.get('size'), 'label': f'ref{k + 1}'} for k, it in
                              enumerate(x for x in c if isinstance(x, dict) and x.get('type') == 'image')
                              if it.get('sha256') in ix['images']]
            if role.startswith('assistant'):
                st['trained'] = role == 'assistant' and not t.get('no_loss') and not gone
                st['no_loss'] = 'dropped' if gone else t.get('no_loss') or (None if role == 'assistant' else 'history')
                st['as_seen'] = template_of(t)
            for call in t.get('calls') or []:
                name = str(call.get('name'))
                args, res = call.get('args') or {}, call.get('result') or {}
                code = args.get('code') if isinstance(args.get('code'), str) else ''
                if name == 'python':
                    n_cell += 1
                reply = str(res.get('text') or '')
                ok = res.get('ok') is not False and not re.search(r'\[cell \d+ failed', reply)
                rac = (row.get('ra') or {}).get('cells') or []
                st['calls'].append({
                    'tool': name, 'cell': n_cell if name == 'python' else None, 'code': code, 'reply': reply, 'ok': ok,
                    'ra': rac[n_cell - 1] if name == 'python' and 0 < n_cell <= len(rac) else None,
                    'caption': V.caption(by_turn.get(i) or [], code, name, ok, envs),
                    'words': V.reply_words(envs.mask(reply), D.parse_reply(reply, by_turn.get(i) or [])['groups']
                                           if hasattr(D, 'parse_reply') else ()),
                    'pics': [{'key': im['sha256'], 'view': im.get('view'), 'tier': im.get('tier'), 'size': im.get('size'),
                              'id': im.get('image_id')} for im in res.get('images') or []
                             if isinstance(im, dict) and im.get('sha256') in ix['images']]})
            g = gen.get(i)
            if g:
                tool, code, text = code_of(g['pred'])
                st['model'] = {'exact': norm_pred(g['pred']) == str(g['gold']).strip(), 'tool': tool, 'code': code,
                               'text': text, 'hit_cap': bool(g.get('hit_cap')), 'raw': norm_pred(g['pred']),
                               'gold': str(g['gold']).strip()}
                b = g.get('_base')
                if b:
                    bt, bc, bx = code_of(b['pred'])
                    st['base'] = {'exact': norm_pred(b['pred']) == str(g['gold']).strip(), 'tool': bt, 'code': bc,
                                  'text': bx, 'hit_cap': bool(b.get('hit_cap'))}
            steps.append(st)
        start = [{'area': e['area'], 'what': e['what'], 'value': e['value']} for e in
                 (V.edit_of(str(c.get('name')), c.get('args'), envs) for c in by_turn.get(-1) or []) if e]
        runner = (raw.get('meta') or {}).get('runner') or {}
        fam = KIND_BY.get(row['family'])
        return {'id': row['id'], 'person': row['person'], 'kind': row['kind'], 'family': row['family'],
                'label': fam[1] if fam else V.words(row['family']), 'blurb': fam[2] if fam else '', 'ask': row['ask'],
                'split': row['split'], 'n_tokens': row['n_tokens'], 'n_loss': row['n_loss'],
                'slip': (exp or {}).get('slip'), 'steps': steps, 'start': start, 'final': row.get('final'),
                'shape': row.get('shape'), 'budget': (runner.get('budget') or {}).get('budget'),
                'submitted': row['submitted'], 'same': row['same'], 'has_model': bool(gen),
                'start_face': (runner.get('start_face') or {}).get('kind'),
                'planted': row.get('planted') or [], 'end_tone': row.get('end_tone'), 'end_tex': row.get('end_tex'),
                'before': row.get('before'),
                'after': row.get('after') or (row.get('final') if row['kind'] == 'short' else None),
                'ra': {k: v for k, v in row['ra'].items() if k != 'cells'} if row.get('ra') else None,
                'dropped': gone or None, 'de': row.get('de_cheeks') if row.get('cheek_read') else None,
                'out': 'place_other' if row['kind'] == 'full' and self.cfg.get('kept_only')
                and self.cfg.get('format') != 'round_a'
                and self.index()['people'][row['person']].get('_place_end') else None}

    def _gen(self, row):
        """{turn index: the tuned model's row (+ '_base': the untrained model's)} of a held-out example."""
        ix, g, out = self.index(), self.cfg.get('gen_root'), {}
        if not g:
            return out
        for t in ix['model']['turns']:
            if t['rec'] != row['id']:
                continue
            rows = self._recs.get(('gen', t['file']))
            if rows is None:
                rows = _jsonl(os.path.join(g, t['file']))
                self._recs[('gen', t['file'])] = rows
                base = _jsonl(os.path.join(g, t['file'].replace('gen_tuned', 'gen_base')))
                self._recs[('genb', t['file'])] = {(x.get('id'), x.get('person_id'), x.get('turn')): x for x in base}
            if t['line'] < len(rows):
                x = dict(rows[t['line']])
                if x.get('person_id') != row['person'] or x.get('id') != row['task']:
                    continue
                x['_base'] = self._recs[('genb', t['file'])].get((x.get('id'), x.get('person_id'), x.get('turn')))
                out[t['turn']] = x
        return out

    def person(self, pid):
        if not isinstance(pid, str) or not PID_RE.match(pid):
            return None
        ix = self.index()
        p = ix['people'].get(pid)                       # only people on a pass list are in the index
        if p is None:
            return None
        envs = ix['envs_obj']
        ids = sorted(ix['people'])
        k = ids.index(pid)
        light = dict(p['light'], place=envs.ordinal(p.get('_hdri')), turn=p.get('hdri_turn'), strength=p.get('hdri_strength'),
                     place_end=envs.ordinal(p.get('_place_end')) if p.get('_place_end') else None)
        out = {'id': pid, 'block': p['block'], 'draw_block': p['draw_block'], 'n': k + 1, 'of': len(ids),
               'prev': ids[k - 1] if k else None, 'next': ids[k + 1] if k + 1 < len(ids) else None,
               'refs': [dict(r, angle=(p['shots'][i].get('angle') if i < len(p['shots']) else None))
                        for i, r in enumerate(p['refs'])],
               'built': p.get('built'), 'built_kind': p.get('built_kind'), 'check': p.get('check'),
               'skin': p['skin'], 'sclera': p['sclera'], 'hair': p['hair'], 'iris': p['iris'], 'light': light,
               'shots': p['shots'], 'face': p['face'], 'seen': p.get('seen'), 'full': None, 'short': None,
               'system': ix['system'], 'probes': [x for x in ix['model']['probes'] if x['person'] == pid],
               'live': [x for x in ix['model']['live'] if x['person'] == pid]}
        for key in ('full', 'short'):
            row = ix['recs'].get(p.get(key) or '')
            if row:
                out[key] = self._trace(row)
        out['shorts'] = [t for t in (out['short'] if k == p.get('short') else self._trace(ix['recs'][k])
                                     for k in p.get('shorts') or [] if k in ix['recs']) if t]
        return self._out(out)

    def trace(self, recid):
        if not isinstance(recid, str) or not RECID_RE.match(recid):
            return None
        ix = self.index()
        row = ix['recs'].get(recid)
        if row is None or row['person'] not in ix['people']:
            return None
        t = self._trace(row)
        if t is None:
            return None
        raw, exp = self._raw(row), self._export(row)
        t['raw_text'] = V.training_text(ix['system'], (exp or raw).get('turns') or [])
        t['system'] = ix['system']
        p = ix['people'][row['person']]
        t['block'] = p['block']
        t['ref'] = p['refs'][0]['key'] if p['refs'] else None
        return self._out(t)

    def model(self):
        ix = self.index()
        if self._model is None:
            m = ix['model']
            self._model = self._out({
                'metrics': m.get('metrics'), 'config': m.get('config'), 'done': m.get('done'),
                'val_loss': m.get('val_loss'), 'template_ok': m.get('template_ok'),
                'turns': [{k: v for k, v in t.items() if k not in ('file', 'line')} for t in m['turns']],
                'probes': m['probes'], 'live': m['live'],
                'kinds': [{'key': k, 'label': lab} for k, lab, _ in KINDS]})
        return self._model

    # ---------------------------------------------------------------------------------------------------- pictures
    def image(self, key):
        """(bytes, content type, cacheable) of one picture a shown person's data names; None for anything else."""
        if not isinstance(key, str) or not KEY_RE.match(key):
            return None
        path = self.index()['images'].get(key)
        if not path or D.denied(path):
            return None
        try:
            fd = os.open(path, os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0))
            with os.fdopen(fd, 'rb') as f:
                raw = f.read(64 << 20)
        except OSError:
            return None
        if raw.startswith(b'\xff\xd8'):
            return raw, 'image/jpeg', True
        if raw.startswith(b'\x89PNG\r\n\x1a\n'):
            return raw, 'image/png', True
        return None

    def _thumb_path(self, src, size):
        k = (src, size)
        if k not in self._tp:
            # a job picture is named by its sha256 and never changes; a reference photo can be rendered again
            sig = (0, 0) if SHA_RE.match(os.path.basename(src)[:-4]) else D._sig(src)
            if not self.cache_root or sig is None or size not in THUMB_W:
                return None
            h = hashlib.sha256(f'r3b-thumb/1|{src}|{sig[0]}|{sig[1]}|{THUMB_W[size]}'.encode()).hexdigest()[:40]
            self._tp[k] = os.path.join(self.cache_root, 'thumbs_sets', f'{size}_{h}.jpg')
        return self._tp[k]

    def thumb(self, key, size):
        if size not in THUMB_W or not isinstance(key, str) or not KEY_RE.match(key):
            return None
        src = self.index()['images'].get(key)
        if not src or D.denied(src):
            return None
        dst = self._thumb_path(src, size)
        if dst:
            try:
                with open(dst, 'rb') as f:
                    raw = f.read(8 << 20)
                if raw.startswith(b'\xff\xd8'):
                    return raw, 'image/jpeg', True
            except OSError:
                pass
        got = self.image(key)
        return (got[0], got[1], False) if got else None

    def thumb_jobs(self):
        """Every small copy not made yet, the wall's pictures first: [{src, dst, w}]."""
        if not self.cache_root:
            return []
        ix = self.index()
        if self._thumbs_done:                     # nothing was missing last time and the set has not changed since
            return []
        try:
            have = set(os.listdir(os.path.join(self.cache_root, 'thumbs_sets')))
        except OSError:
            have = set()
        first = []
        for p in ix['people'].values():
            first += [k for k in ((p['refs'][0]['key'] if p['refs'] else None), p.get('built')) if k]
        out, seen = [], set()
        for key in first + sorted(ix['images']):
            src = ix['images'].get(key)
            if not src or src in seen:
                continue
            seen.add(src)
            for size, w in THUMB_W.items():
                dst = self._thumb_path(src, size)
                if dst and os.path.basename(dst) not in have:
                    out.append({'src': src, 'dst': dst, 'w': w})
        self._thumbs_done = not out
        return out


# ------------------------------------------------------------------------------------------------- review flags
NOTE_MAX = 600


class Flags:
    """The owner's review flags of one set: a person or one picture marked "defect", with a note. One JSON file per
    set under flags_root (the review's output), rewritten whole on every change (temporary name, then rename), plus
    an append-only log beside it, so no flag is ever lost to a later change."""

    def __init__(self, root, key):
        self.path = os.path.join(root, f'flags_{key}.json') if root else None
        self.log = os.path.join(root, f'flags_{key}.log.jsonl') if root else None
        self.key = key
        self._lock = threading.Lock()

    def read(self):
        got = _json(self.path) if self.path else None
        flags = got.get('flags') if isinstance(got, dict) and isinstance(got.get('flags'), dict) else {}
        return {k: v for k, v in flags.items() if isinstance(v, dict)}

    def set(self, person, picture, on, note):
        """Flag (on) or clear (not on) a person (picture None) or one of their pictures. -> the flags, or None."""
        if not self.path or not PID_RE.match(str(person)) or (picture is not None and not KEY_RE.match(str(picture))):
            return None
        target = person if picture is None else f'{person}|{picture}'
        note = re.sub(r'[\x00-\x08\x0b-\x1f]', ' ', str(note or ''))[:NOTE_MAX].strip()
        with self._lock:
            flags = self.read()
            when = time.strftime('%Y-%m-%d %H:%M:%S')
            if on:
                flags[target] = {'person': person, 'picture': picture, 'defect': True, 'note': note, 'time': when}
            else:
                flags.pop(target, None)
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            with open(self.log, 'a', encoding='utf-8') as f:
                f.write(json.dumps({'time': when, 'person': person, 'picture': picture, 'on': bool(on), 'note': note}) + '\n')
            tmp = f'{self.path}.tmp{os.getpid()}'
            with open(tmp, 'w', encoding='utf-8') as f:
                json.dump({'schema': 'explorer_flags/1', 'set': self.key, 'saved': when, 'flags': flags}, f, indent=1)
            os.replace(tmp, self.path)
            return flags


def _seen_gap(row, points):
    """One person's row of the seen-face gap table as the page shows it, or None: millimetres, start and built, on
    the front view and in 3-D."""
    if not isinstance(row, dict):
        return None
    num = lambda v: round(float(v), 3) if isinstance(v, (int, float)) and not isinstance(v, bool) and 0 <= v < 1000 else None
    out = {k: num(row.get(k)) for k in ('start_front', 'built_front', 'start_3d', 'built_3d')}
    if out['start_front'] is None and out['built_front'] is None and out['start_3d'] is None and out['built_3d'] is None:
        return None
    out['face_edits'] = int(row['face_edits']) if isinstance(row.get('face_edits'), int) and not isinstance(row.get('face_edits'), bool) \
        and 0 <= row['face_edits'] < 10000 else None
    out['points'] = int(points) if isinstance(points, int) and not isinstance(points, bool) and 0 < points < 10 ** 7 else None
    return out



class Sets:
    """Every people set of the config, by key, and its flags."""

    def __init__(self, cfg):
        self.cfg = cfg or {'sets': []}
        self.stores = {s['key']: SetStore(s) for s in self.cfg['sets']}
        self.order = [s['key'] for s in self.cfg['sets']]
        self.flags = {k: Flags(self.cfg.get('flags_root'), k) for k in self.order}

    def get(self, key):
        return self.stores.get(key) if isinstance(key, str) else None

    def listing(self):
        out = []
        for k in self.order:
            st = self.stores[k]
            ix = st.index()
            out.append({'key': k, 'name': st.cfg['name'], 'note': st.cfg.get('note') or '', 'people': len(ix['people']),
                        'examples': sum(1 for r in ix['recs'].values() if not r.get('dropped')), 'flags': len(self.flags[k].read()), 'stamp': ix.get('built_at'),
                        'can_flag': bool(self.cfg.get('flags_root'))})
        return out

    def flag(self, key, body):
        """One flag change from the page: {person, picture?, on, note?}. -> {flags} or None (refused)."""
        st = self.get(key)
        if st is None or not isinstance(body, dict):
            return None
        ix = st.index()
        person, picture = body.get('person'), body.get('picture')
        if person not in ix['people'] or (picture is not None and picture not in ix['images']):
            return None
        got = self.flags[key].set(person, picture, bool(body.get('on')), body.get('note'))
        return None if got is None else {'flags': got}

    def thumb_jobs(self):
        out = []
        for k in self.order:
            out += self.stores[k].thumb_jobs()
        return out
