"""train1 Round A: the files the live page reads (the telemetry contract of 25 Nov 2026). One folder per run:
  run.json       what the run is and where it stands (rewritten whole, atomically)
  metrics.jsonl  one line per optimizer step
  eval_box.jsonl one line per check result made on the training machine (the laptop merges it into eval.jsonl)
  eval.jsonl     (laptop) every check result: held-out loss, next-step tests, live checks
  events.jsonl   milestones and failures in plain words
  samples/step_<N>/<person>/  photo.jpg build.jpg trace.txt result.json   (laptop, from the live checks)
Times are UTC, written as 2026-11-25T13:05:11Z. Nothing here holds a place file name, a person label, a key or a run id of
the rental service. Plain Python, no torch: the trainer, the laptop sync loop and the demo writer all use this file."""
import json, os, time


def now(t=None):
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(t))


def write_json(path, obj):
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def read_json(path, default=None):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def read_jsonl(path):
    """Every complete line; a half-written last line is left out."""
    out = []
    try:
        with open(path) as f:
            for ln in f:
                if ln.endswith('\n') and ln.strip():
                    try:
                        out.append(json.loads(ln))
                    except ValueError:
                        pass
    except OSError:
        pass
    return out


METRIC_KEYS = ('t', 'step', 'epoch', 'loss', 'lr', 'grad_norm', 'tokens_per_s', 'gpu_mem_gb', 'elapsed_s', 'eta_s', 'usd_so_far')
EVAL_KEYS = ('t', 'step', 'set', 'metric', 'value', 'n', 'detail')
SETS = ('val', 'dev', 'eval', 'test_short', 'test_full', 'live')
STATES = ('preparing', 'training', 'evaluating', 'done', 'failed', 'stopped', 'fake')


class Tele:
    def __init__(self, folder):
        self.dir = folder
        os.makedirs(folder, exist_ok=True)
        self.run_path = os.path.join(folder, 'run.json')
        self._run = read_json(self.run_path, {}) or {}

    def _append(self, name, row):
        with open(os.path.join(self.dir, name), 'a') as f:
            f.write(json.dumps(row) + '\n')

    def run(self, **kw):
        """Merge into run.json (one level deep for dict values) and write it."""
        for k, v in kw.items():
            if isinstance(v, dict) and isinstance(self._run.get(k), dict):
                self._run[k] = dict(self._run[k], **v)
            else:
                self._run[k] = v
        assert self._run.get('state') in STATES, self._run.get('state')
        self._run['updated_at'] = now()
        write_json(self.run_path, self._run)
        return self._run

    def metric(self, **row):
        assert all(k in row for k in METRIC_KEYS), [k for k in METRIC_KEYS if k not in row]
        self._append('metrics.jsonl', row)

    def check(self, name='eval_box.jsonl', **row):
        assert all(k in row for k in EVAL_KEYS), [k for k in EVAL_KEYS if k not in row]
        assert row['set'] in SETS, row['set']
        assert isinstance(row['value'], (int, float)) or row['value'] is None
        self._append(name, row)

    def event(self, note, level='info', t=None):
        assert level in ('info', 'warn', 'fail')
        self._append('events.jsonl', {'t': t or now(), 'note': note, 'level': level})
