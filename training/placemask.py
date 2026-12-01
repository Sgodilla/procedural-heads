"""train1 Round A: the place masker of the Try page (tryit/code/server.py, class Masker, copied unchanged on 25 Nov
2026; its test is tryit/code/test_masker.py) for the live page's sample files, and the place check of a held-out person.
Place ids come from the scene server's own list (hdri_manifest_63f0221a); the people flags from people_detect.json."""
import json, os, re
MANIFEST = '/data/chargen_data/server_env/hdri_manifest_63f0221a/hdri_manifest.json'
FLAGS = '/data/chargen_data/people_detect_2026-11-11/people_detect.json'
_rows = json.load(open(MANIFEST))['rows']
HDRI = {r['id'] for r in _rows}
CLASS = {r['id']: r['class'] for r in _rows}
KIND = {'park_nature': 'park or nature', 'beach_mountain': 'beach or mountain', 'night': 'night', 'studio': 'studio', 'home': 'home', 'office': 'office'}
FLAGGED = {h['hdri_id'] for h in json.load(open(FLAGS))['hdris'] if h['people_detected']}
LABEL_WORD = re.compile(r'\b(?:he|she|him|her|his|hers)\b', re.I)      # person words the texts never use (they say "them")
DRAWS = ('/data/chargen_data/agent_tmp/rounda/draw/prod/ra_dev_posed', '/data/chargen_data/agent_tmp/rounda/draw/prod/ra_eval_posed',
         '/data/chargen_data/agent_tmp/rounda/draw/reh1_posed')


def place_ids(o):
    """Every place id inside a JSON value (a target file, a record)."""
    if isinstance(o, dict):
        return set().union(*[place_ids(v) for v in o.values()]) if o else set()
    if isinstance(o, list):
        return set().union(*[place_ids(v) for v in o]) if o else set()
    return {o} if isinstance(o, str) and o in HDRI | FLAGGED else set()


def person_check(person_id, texts=()):
    """(ok, why): the person is a real held-out one of a draw folder, and every place of the photos (target.json env)
    and every place the given texts name is on the scene server's list and has no people flag."""
    d = next((os.path.join(D, person_id) for D in DRAWS if os.path.exists(os.path.join(D, person_id, 'target.json'))), None)
    if d is None:
        return False, 'not a person of the held-out draw folders'
    rec = (json.load(open(os.path.join(d, 'target.json'))).get('env') or {}).get('record') or {}
    # the place the photos were made in: the record's own id and its calls (its 'why' notes can name a place that was
    # NOT used, e.g. one the draw replaced because it is not offered: those are not this person's place)
    ids = place_ids(rec.get('hdri_id')) | place_ids([c.get('args') for c in rec.get('calls') or []])
    mk = Masker()
    for t in texts:
        mk.learn(t)
    ids |= mk.named | {w for t in texts for w in re.findall(r'[A-Za-z0-9_]+', t) if w in Masker.WORDY_SET}
    if not ids:
        return True, 'no place (plain backdrop)'
    bad = [i for i in ids if i in FLAGGED or i not in HDRI]
    return (not bad), ('passed' if not bad else 'a place of this person has a people flag')


class Masker:
    """Place ids never reach the page.
    One masker per run. An id the run NAMES is masked everywhere in that run, in every form, as a whole word: in the
    model's sentences, its code, the scene's lines, file names. A run names an id when the id
      - is its start place;
      - stands in quotes of any kind ("x", 'x', `x`, curly quotes, also behind a backslash) outside a query= or kind= value;
      - follows hdri_id / hdri / place (with = or :), 'place is', 'HDRI ' or 'still ';
      - opens a line of the look-up's listing (x: <kind> HDRI (env.set_hdri));
      - is the stem of a file name (x_2k, x.exr, x.hdr);
      - stands on a line made of ids only (alone, or a list of ids).
    An id with a _ or a digit is masked anywhere even when nothing named it (such a word is nothing but an id).
    Left alone on purpose: the values of query= and kind= (the model's own search words, English) and the kind of place
    in a listing line. A one-word id the run never names ("at night" in a run that sets no such place) is English.
    The run's own start place is called 'start place'; the others 'place N' in order of first appearance."""
    WORDY = sorted((i for i in HDRI if re.search(r'[_0-9]', i)), key=len, reverse=True)
    QQ = '(?:\\\\*["\'`\u2018\u2019\u201c\u201d])'
    PROT = re.compile('\\b(?:query|kind)\\s*=\\s*(?:\\\\*"[^"\\n]*"|\\\\*\'[^\'\\n]*\')|(?<=: )[a-z_]+(?= HDRI \\(env\\.set_hdri\\))')
    NAME = re.compile(QQ + r'(?P<q>[A-Za-z0-9_]+?)(?=' + QQ + r')'
                      r'|(?:\b(?:hdri_id|hdri|place)\s*[=:]\s*|\bplace is (?:still |now |called )?|\bHDRI |\bstill )(?P<p>[A-Za-z0-9_]+)'
                      r'|(?<![A-Za-z0-9_])(?P<f>[A-Za-z0-9_]+?)(?=_[0-9]+k(?![A-Za-z0-9_])|\.(?:exr|hdr)(?![A-Za-z0-9_]))')
    LISTING = re.compile(r'(?<![^\n])(?P<l>[A-Za-z0-9_]+): (?P<cls>[a-z_]+) HDRI \(env\.set_hdri\)')
    LIST = re.compile('^[\\s,;|/\\[\\]\\(\\)\\{\\}"\'`\u2018\u2019\u201c\u201d\\\\-]*$')

    def __init__(self, start=None):
        self.n, self.start, self.seen = {}, start, {}
        self.named, self._rx, self._for = ({start} if start in HDRI else set()), None, -1

    def name(self, i):
        if i == self.start:
            return 'start place'
        if i not in self.n:
            self.n[i] = len(self.n) + 1
        return f'place {self.n[i]}'

    def kind(self, i):
        return KIND.get(self.seen.get(i) or CLASS.get(i) or '', '')

    def learn(self, text):
        """Note every id this text names (see the class text). Nothing is changed."""
        if not isinstance(text, str) or not text:
            return
        for m in self.LISTING.finditer(text):
            if m.group('l') in HDRI:
                self.named.add(m.group('l'))
                self.seen[m.group('l')] = m.group('cls')         # the kind of place, as the scene's own look-up printed it
        open_text = self.PROT.sub(' ', text)
        for m in self.NAME.finditer(open_text):
            for g in ('q', 'p', 'f'):
                if m.group(g) in HDRI:
                    self.named.add(m.group(g))
        for line in re.split(r'\n|\\n', open_text):              # a line made of ids only: alone, or a list
            toks = re.findall(r'[A-Za-z0-9_]+', line)
            if toks and all(t in HDRI for t in toks) and self.LIST.match(re.sub(r'[A-Za-z0-9_]+', '', line)):
                self.named.update(toks)

    CACHE = {}                                                   # compiled once per set of named ids

    def rx(self):
        if self._for != len(self.named):
            key = frozenset(self.named)
            if key in self.CACHE:
                self._rx, self._for = self.CACHE[key], len(self.named)
                return self._rx
            ids = sorted(set(self.WORDY) | self.named, key=len, reverse=True)
            if len(self.CACHE) > 400:
                self.CACHE.clear()
            self._rx = self.CACHE[key] = re.compile(r'(?<![A-Za-z0-9_])(?:' + '|'.join(map(re.escape, ids)) + r')(?=_[0-9]+k(?![A-Za-z0-9_])|(?![A-Za-z0-9_]))', re.I)      # "Beach" at the start of a sentence too
            self._for = len(self.named)
        return self._rx

    def __call__(self, text):
        if not isinstance(text, str) or not text:
            return text
        self.learn(text)
        rx, out, at = self.rx(), [], 0
        for m in self.PROT.finditer(text):                       # query= and kind= values and the listing's kind stay as they are
            out.append(rx.sub(lambda x: self.name(x.group(0).lower()), text[at:m.start()]))
            out.append(m.group(0))
            at = m.end()
        out.append(rx.sub(lambda x: self.name(x.group(0).lower()), text[at:]))
        return ''.join(out)


# ------------------------------------------------------------------------------------------------ runs on disk


Masker.WORDY_SET = set(Masker.WORDY)
