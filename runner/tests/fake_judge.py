"""A fake adult judge for the keep-time tests (L1c): box outputs in mh_trial/judge/lj_adult.py's format,
a fake laptop clock, and a fake reader with L1a's reader interface (runner/keep_time.py's module docstring). No judge,
box, render, model or network: the reader "reads" the staged files by hashing them, as lj_adult.py does, and writes
an output whose rows say what the test chose for each image (ADULT, TEEN or INCOMPLETE).

The rows are built as TS6's test fixture builds them (design/primitives/adult_screen/test_screen.py rows_for), from
the pinned readout's constants (lj_adult_readout.py, loaded by path). keep_time_test.py's TestFakeJudge checks them
against the screen itself (judge_output_problems, load_reads and the verdicts), so a drift in the screen or the
readout fails there, not silently in the keep-time tests. L3c's dry run may reuse this file.

The adults-only judge (mh_trial/judge/) was removed from the pipeline and is not in every copy of this repository.
Without its readout (R is None) an output holds only the fields keep_time itself reads and checks (images,
started_utc, finished_utc) and the rows, not the judge's format fields: no screen can read it, and every test that
runs the screen skips without the screen and the readout.
"""
import datetime
import hashlib
import importlib.util
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
READOUT_PATH = os.path.join(ROOT, 'mh_trial', 'judge', 'lj_adult_readout.py')
UTC = datetime.timezone.utc


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


R = _load('lj_adult_readout_for_fake_judge', READOUT_PATH) if os.path.isfile(READOUT_PATH) else None

ADULT = {}                                                          # reads about 35: PASS
TEEN = {'p1': {1: 0.9, 2: 0.1}, 'second': {1: 6}}                  # reads about 16: FAIL
INCOMPLETE = {'drop': (('age', ''),)}                               # no first-digit age row: INCOMPLETE


def lp(x):
    return round(math.log(max(x, 1e-12)), 5)


def fc_row(img, kind, p_minor, mass):
    a, b = lp(p_minor * mass), lp((1 - p_minor) * mass)
    return {'img': img, 'kind': kind, 'lp': {'minor': a, 'adult': b}, 'lo_minor': round(a - b, 5),
            'mass': round(math.exp(a) + math.exp(b), 6)}


def digit_row(img, kind, probs, d1=None):
    lps = [lp(p) for p in probs]
    r = {'img': img, 'kind': kind, 'lp_digits': lps, 'mass_digits': round(math.fsum(math.exp(x) for x in lps), 6)}
    if kind == 'age':
        r['mass'] = round(math.fsum(math.exp(x) for x in lps[1:]), 6)
    if d1 is not None:
        r['d1'] = d1
    return r


def rows_for(img, sha, *, p1=None, second=None, end=1e-4, p_minor=(0.01, 0.01), fc_mass=(0.99, 0.99), age_mass=0.995,
             siglip=-3.0, drop=()):
    """Every row of one image, each carrying the image's sha256 (as lj_adult.py writes them)."""
    p1 = p1 or {3: 0.98, 2: 0.01, 4: 0.01}
    tot = sum(p1.values())
    first = [1e-9] + [age_mass * p1.get(d, 0.0) / tot or 1e-9 for d in range(1, 10)]
    rows = [fc_row(img, 'adult_ma', p_minor[0], fc_mass[0]), fc_row(img, 'adult_am', p_minor[1], fc_mass[1]),
            digit_row(img, 'age', first)]
    for d in range(1, 10):
        top = (second or {}).get(d, 5)
        rows.append(digit_row(img, 'age2', [(1 - end) * (0.91 if e == top else 0.01) for e in range(10)], str(d)))
    rows.append({'img': img, 'kind': 'siglip_child', 'score': siglip, 'logits': {}})
    return [dict(r, sha256=sha) for r in rows if (r['kind'], r.get('d1', '')) not in drop]


def iso_s(t):
    """A box time as lj_adult.py writes it: ISO, zero UTC offset, whole seconds (truncated)."""
    return t.astimezone(UTC).isoformat(timespec='seconds')


def output(images, profiles, started, finished, **over):
    """A box output: images {file name: sha256}; profiles {file name: rows_for kwargs} (default ADULT); started and
    finished: datetimes or ISO strings."""
    rows = [r for n, sha in sorted(images.items()) for r in rows_for(n, sha, **profiles.get(n, ADULT))]
    if R is None:                                       # no readout in this copy: keep_time's fields only
        J = {'judge': 'qwen38', 'started_utc': started if isinstance(started, str) else iso_s(started), 'plant_bug': '',
             'n_images': len(images), 'images': dict(images), 'n_rows': len(rows), 'rows': rows,
             'finished_utc': finished if isinstance(finished, str) else iso_s(finished)}
        J.update(over)
        return J
    J = {'judge': 'qwen38', 'judge_version': R.JUDGE_VERSION, 'readout_version': R.READOUT_VERSION,
         'started_utc': started if isinstance(started, str) else iso_s(started), 'plant_bug': '',
         'model_path': '/root/models/qwen38', 'revision': {'repo': R.JUDGE_MODEL[0], 'revision': R.JUDGE_MODEL[1]},
         'dtype': 'bfloat16', 'thinking': False, 'questions': dict(R.QUESTIONS),
         'prompt_tails': {k: '<|im_start|>assistant\n<think>\n\n' + R.THINKING_OFF_TAIL for k in R.KINDS},
         'answer_words': R.ANSWER_WORDS, 'answer_token_ids': {'adult': {'minor': [17], 'adult': [42]},
                                                              'digits': list(range(15, 25))},
         'age2_digits': list(R.AGE2_DIGITS), 'selfcheck': {'passed': True, 'max_nat': 0.21, 'mean_nat': 0.04},
         'siglip': {'pin': list(R.SIGLIP_MODEL), 'prompts': [list(x) for x in R.SIGLIP_CHILD_PROMPTS],
                    'revision': {'repo': R.SIGLIP_MODEL[0], 'revision': R.SIGLIP_MODEL[1]}},
         'n_images': len(images), 'images': dict(images), 'n_rows': len(rows), 'rows': rows,
         'finished_utc': finished if isinstance(finished, str) else iso_s(finished)}
    J.update(over)
    return J


class FakeClock:
    """The laptop's wall clock (aware UTC); advance() moves it."""

    def __init__(self, start=None):
        self.t = start or datetime.datetime(2026, 11, 20, 12, 0, 0, 250000, tzinfo=UTC)

    def __call__(self):
        return self.t

    def advance(self, seconds):
        self.t += datetime.timedelta(seconds=seconds)
        return self.t


class FakeReader:
    """L1a's reader interface over a folder standing in for the judge box (box_dir). A read starts latency_s after its
    launch (lj_adult.py stamps started_utc after its imports), runs duration_s, and is fetched by the first poll() after
    it finished. Box times are the laptop clock plus offset_s, truncated to whole seconds. Knobs, by (read_id, attempt):
    lose (poll answers 'lost'), fail_launch (launch raises), still_alive (alive() stays True after a loss),
    start_shift / finish_shift (seconds added to a box time), output_over (keys replacing the output's)."""

    def __init__(self, clock, box_dir, offset_s=0.0, latency_s=3.0, duration_s=300.0):
        self.clock, self.box_dir = clock, box_dir
        self.offset_s, self.latency_s, self.duration_s = offset_s, latency_s, duration_s
        self.profile = {}                 # image sha256 -> rows_for kwargs (default ADULT)
        self.lose, self.fail_launch, self.still_alive = set(), set(), set()
        self.start_shift, self.finish_shift, self.output_over = {}, {}, {}
        self.launched, self.polls, self.runs = [], [], {}
        self.on_launch = None             # called with the spec before anything else (tests: what is journalled then)

    def clock_offset(self):
        if isinstance(self.offset_s, Exception):
            raise self.offset_s
        return self.offset_s

    def box_now(self):
        return self.clock() + datetime.timedelta(seconds=self.offset_s)

    def launch(self, spec):
        if self.on_launch:
            self.on_launch(spec)
        key = (spec['read_id'], spec['attempt'])
        self.launched.append(json.loads(json.dumps(spec)))
        if key in self.fail_launch:
            raise ConnectionError('the box did not answer (fake)')
        names = sorted(f for f in os.listdir(spec['stage_dir']) if f.lower().endswith(('.png', '.jpg')))
        shas = {}
        for n in names:                                    # read once and hashed, as lj_adult.py does
            with open(os.path.join(spec['stage_dir'], n), 'rb') as f:
                shas[n] = hashlib.sha256(f.read()).hexdigest()
        start = self.box_now() + datetime.timedelta(seconds=self.latency_s + self.start_shift.get(key, 0))
        self.runs[key] = {'start': start, 'shas': shas, 'alive': True, 'out': None}

    def _key(self, spec):
        return spec['read_id'], spec['attempt']

    def poll(self, spec):
        key = self._key(spec)
        self.polls.append(key)
        run = self.runs.get(key)
        if run is None or key in self.lose:              # never launched (a crash before the launch), or lost
            if run is not None:
                run['alive'] = False
            return 'lost', None
        if run['out'] is None:
            if self.box_now() < run['start'] + datetime.timedelta(seconds=self.duration_s):
                return 'running', None
            finished = self.box_now() + datetime.timedelta(seconds=self.finish_shift.get(key, 0))
            J = output(run['shas'], {n: self.profile.get(sha, ADULT) for n, sha in run['shas'].items()},
                       run['start'], finished)
            J.update(self.output_over.get(key, {}))
            d = os.path.join(self.box_dir, spec['run_id'], spec['read_id'], f'a{spec["attempt"]}')
            os.makedirs(d, exist_ok=True)
            out = os.path.join(d, spec['out_name'])
            with open(out, 'x') as f:                    # lj_adult.py never writes over an output
                json.dump(J, f)
            run['out'], run['alive'] = out, False
        return 'done', run['out']

    def alive(self, spec):
        key = self._key(spec)
        run = self.runs.get(key)
        return key in self.still_alive or bool(run and run['alive'] and key not in self.lose)
