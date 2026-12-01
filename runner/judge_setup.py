"""The adult judge box's setup (L1a). Runs ON a rented judge box through runner/box_job.py, never on the
laptop: runner/keep_reader.prepare_judge starts it as `box_job.py --entry judge_setup.py:setup -- MODELS_ROOT`.

  1. pip installs the judges' pins (mh_trial/judge/lj_run.sh: transformers 5.22.1, accelerate 1.15.0, and the
     download helpers) into this interpreter; no apt, no other package manager;
  2. downloads Qwen3.8-27B and SigLIP 2 at the revisions lj_adult_readout.py pins (JUDGE_MODEL, SIGLIP_MODEL; a test
     checks they agree) into MODELS_ROOT/qwen38 and MODELS_ROOT/siglip2, ungated and with no token
     (HF_HUB_DISABLE_IMPLICIT_TOKEN=1), each with a chargen_revision.json; a folder whose chargen_revision.json names
     the pinned revision is kept as it is.
   The download is the judge box's one online step (L1a patch 7, 18 Nov: the G14 round's setup crashed with
     LocalEntryNotFoundError): every judge job runs under box_round.JUDGE_SET, whose HF_HUB_OFFLINE=1 keeps the reads
     (lj_adult) offline, so setup sets HF_HUB_OFFLINE=0 in its own process before it imports huggingface_hub, refuses
     if the hub still reads as offline, and restores the variable after the downloads. The job's environment stays
     the declared one.
verify(args) only checks that each model folder's chargen_revision.json names its pinned revision (a box whose models
are there already, and the tests); it installs and downloads nothing and stays offline.
It writes $CHARGEN_BOX_STATUS/progress.json ({'counters': {'stage': n}}) as it goes (box_round's stall rule) and
returns {name: revision}. Any failure raises (box_job records a crash; the round is torn down, the run goes on).
"""
import json
import os
import subprocess
import sys
import time

PIP_PINS = ('transformers==5.22.1', 'accelerate==1.15.0', 'huggingface_hub', 'hf_xet', 'hf_transfer', 'pillow')
MODELS = (('qwen38', 'Qwen/Qwen3.8-27B', '37561816e66b5b9153b1b64c10968c18c1e6f4a0'),
          ('siglip2', 'google/siglip2-so400m-patch16-256', 'e8708ab72d125807e45b36fb7d4e0aacbb59f379'))
ENV = {'HF_HUB_DISABLE_TELEMETRY': '1', 'HF_HUB_DISABLE_IMPLICIT_TOKEN': '1', 'HF_HUB_ENABLE_HF_TRANSFER': '1',
       'HF_XET_HIGH_PERFORMANCE': '1', 'TOKENIZERS_PARALLELISM': 'false'}


def progress(n, what):
    d = os.environ.get('CHARGEN_BOX_STATUS')
    if not d:
        return
    p = os.path.join(d, 'progress.json')
    with open(p + '.tmp', 'w') as f:
        json.dump({'counters': {'stage': n}, 'what': what, 'box_epoch': time.time()}, f)
    os.replace(p + '.tmp', p)


def present(folder, rev):
    try:
        with open(os.path.join(folder, 'chargen_revision.json')) as f:
            return json.load(f).get('revision') == rev
    except (OSError, ValueError, AttributeError):
        return False


def setup(args):
    root = args[0] if args else '/root/models'
    os.environ.update(ENV)
    for k in ('HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN'):
        os.environ.pop(k, None)
    progress(1, 'pip')
    p = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', *PIP_PINS], capture_output=True, text=True,
                       stdin=subprocess.DEVNULL)
    if p.returncode != 0:
        raise RuntimeError(f'pip install failed ({p.returncode}): {(p.stdout + p.stderr)[-1500:]}')
    prior = os.environ.get('HF_HUB_OFFLINE')
    os.environ['HF_HUB_OFFLINE'] = '0'             # patch 7: online for the downloads only (read at hub import)
    try:
        from huggingface_hub import constants as hub_constants, snapshot_download
        if hub_constants.HF_HUB_OFFLINE:
            raise RuntimeError('huggingface_hub reads as offline after HF_HUB_OFFLINE=0 (imported before setup?): '
                               'the pinned models cannot be downloaded')
        out = {}
        for i, (name, repo, rev) in enumerate(MODELS, 2):
            d = os.path.join(root, name)
            progress(i, f'download {name}')
            if not present(d, rev):
                t0 = time.time()
                snapshot_download(repo, revision=rev, local_dir=d, token=False, max_workers=16,
                                  user_agent='chargen-bench/1.0')
                n = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(d) for f in fs)
                with open(os.path.join(d, 'chargen_revision.json'), 'w') as f:
                    json.dump({'repo': repo, 'revision': rev, 'bytes': n, 'seconds': round(time.time() - t0, 1)}, f)
            out[name] = rev
    finally:
        if prior is None:
            os.environ.pop('HF_HUB_OFFLINE', None)
        else:
            os.environ['HF_HUB_OFFLINE'] = prior
    progress(len(MODELS) + 2, 'ready')
    return out


def verify(args):
    root = args[0] if args else '/root/models'
    bad = [name for name, _, rev in MODELS if not present(os.path.join(root, name), rev)]
    if bad:
        raise RuntimeError(f'not at the pinned revision (or missing): {bad}')
    progress(len(MODELS) + 2, 'ready')
    return {name: rev for name, _, rev in MODELS}
