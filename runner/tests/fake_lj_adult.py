"""A fake mh_trial/judge/lj_adult.py for the keep-reader tests (L1a): it runs on the fake box (a laptop
folder), reads the image folder once (hashing each file, as lj_adult.py does), refuses an existing OUT, stamps
started_utc and finished_utc from this machine's clock in whole seconds, and writes OUT atomically in lj_adult.py's
format through runner/tests/fake_judge.py (every image ADULT). No model, box or network.

  python -I fake_lj_adult.py --images DIR --out OUT [--seconds S] [--fail-once MARKER]
--fail-once: when MARKER does not exist, create it and exit 1 with no OUT (a lost attempt). Before it exits it prints
--fail-noise filler bytes, then the image folder (it holds the run ID), each image name and its sha256, and a last
line FAKE_LAST_LINE (patch 8: the round journal's attempt tail must hold the last line and none of the others).
"""
import argparse
import datetime
import hashlib
import importlib.util
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument('--images', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--seconds', type=float, default=1.2)
    ap.add_argument('--fail-once', default='')
    ap.add_argument('--fail-noise', type=int, default=0)
    a = ap.parse_args(argv)
    if os.path.lexists(a.out):
        print('OUT exists: refused', file=sys.stderr)
        return 2
    if a.fail_once and not os.path.exists(a.fail_once):
        open(a.fail_once, 'w').close()
        sys.stdout.write('n' * (a.fail_noise - 1) + '\n' if a.fail_noise else '')
        for n in sorted(os.listdir(a.images)):
            with open(os.path.join(a.images, n), 'rb') as f:
                print(os.path.join(a.images, n), hashlib.sha256(f.read()).hexdigest(), flush=True)
        print('fake failure (no OUT)', file=sys.stderr, flush=True)
        print('FAKE_LAST_LINE torch.OutOfMemoryError: CUDA out of memory (fake)', file=sys.stderr, flush=True)
        return 1
    spec = importlib.util.spec_from_file_location('fake_judge_for_fake_lj', os.path.join(HERE, 'fake_judge.py'))
    FJ = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(FJ)
    started = datetime.datetime.now(datetime.timezone.utc)
    shas = {}
    for n in sorted(os.listdir(a.images)):
        if n.lower().endswith(('.jpg', '.png')):
            with open(os.path.join(a.images, n), 'rb') as f:
                shas[n] = hashlib.sha256(f.read()).hexdigest()
    time.sleep(a.seconds)
    J = FJ.output(shas, {}, started, datetime.datetime.now(datetime.timezone.utc))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out + '.tmp', 'w') as f:
        json.dump(J, f)
    os.replace(a.out + '.tmp', a.out)
    print('@@LJ_ADULT_DONE@@')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
