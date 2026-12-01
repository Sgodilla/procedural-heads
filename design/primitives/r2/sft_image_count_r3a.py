"""L2a's processor leg (package L2a, ruling 1 on the L2a design note): the LFM3 processor's image-token
count for each image of an R3a SFT build, in a child process of its own.

The LFM3-VL processor is the model's own code (processing_lfm3_vl.py, image_processing_lfm3_vl.py: transformers loads
them with trust_remote_code; the probe venv's transformers has lfm2_vl, not lfm3_vl). So it runs only here, never in
the checker's process, and only when:
  - this process runs isolated (python -I) with HF_HUB_OFFLINE=1 and TRANSFORMERS_OFFLINE=1, and HF_MODULES_CACHE and
    HF_HOME are folders under /var/tmp/l2a_* (the parent makes them new for each run): nothing is fetched;
  - every file of MODEL_PINS is in the model folder with its sha256, and the folder holds no other .py file (the code
    transformers may import is exactly the pinned code). A missing or changed file stops the run (exit 3): the ruling
    is "never fetch; if the files are absent, stop and tell the coordinator".
For each image (its sha256 and its path) it re-hashes the bytes (read with O_NOFOLLOW), decodes them the way
r1_codeact.codeact_episode.to_jpeg's bytes are decoded (PIL open + load, mode RGB, no convert, no resize, no
re-encode) and runs the full processor on the text '<|image|>' with that one image. The count is the number of image
tokens in the processor's input_ids, which must equal image_grid_thw.prod() // merge_size**2 (the processor's own
replace_image_token rule). Output: {counts {sha: n}, sizes {sha: [w, h]}, versions, model_pins}.

    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_MODULES_CACHE=/var/tmp/l2a_x/mod HF_HOME=/var/tmp/l2a_x/home \\
        nice -n 19 PY -I -B sft_image_count_r3a.py --model DIR --list LIST.json --out OUT.json
"""
import argparse
import hashlib
import io
import json
import os
import re
import stat
import sys

# The LFM3-VL-2B files on the laptop (~/models/lfm3-vl-2b), sha256 taken 17 Nov 2026 (L2a build). The
# tokenizer.json and chat_template.jinja md5s are r2_inputs.MODEL_MD5 (E7's C18 pins: ddd43add..., c04953ad...).
MODEL_PINS = {
    'chat_template.jinja': 'f45005c50cd2a97329722bf3a2dee9f16c04cdf825a589b280fb7e99e6827818',
    'config.json': '18a02e8b5963e38c98683e2c948705ea45220d75f017e9b4bdd9cf54692e6dc3',
    'configuration_lfm3.py': 'dd2f4b18eed69f3a303dbf438a5ecd20d6375abad8d1aa62699b3d5294e6a71a',
    'configuration_lfm3_vl.py': 'ddd68fa327d634db8bbaade1080264dc1206be613db6fbc3521998251a00e2a5',
    'generation_config.json': '08622a2580962f8ca4b15acaf85c9ddf6a3d8de1be132e5572f40c433b53dbf9',
    'image_processing_lfm3_vl.py': '57db0cfa668bf89a6ff898874e1321e78c257d200f25c98e0ea52b30b8740088',
    'lfm3_conv.py': '80d4a985382a22774212759248a6b4c737bfbf9c2a47b3dd7f797dda748e4bb4',
    'modeling_lfm3.py': '4a676bee2cf184d51a9dacbb9d7c4abae85515a042a920f8e2578b22bba3d6e8',
    'modeling_lfm3_vl.py': 'a41cbe7242f379808bcc005207ee0d7b1709528966c1e4da46baa7c41827ac79',
    'processing_lfm3_vl.py': 'd770011e71c8b8e94ea9436d4f6768b42db60c5db70145d47f326f5d76f633f6',
    'processor_config.json': 'd3d5c3f9dc3d3f25c3177ba8bb05938b53c51799244af1ca6406cde78924b84e',
    'tokenizer_config.json': '0117c195c81c937dbef42e384fa2850aebd066d14b7ea8345cabfbb5c05e584c',
    'tokenizer.json': 'a39eed58008cbcbc09e5b629b81338a654269c64cd13348aaa6090f4db75c7e7',
    'video_processing_lfm3_vl.py': '9a6b7804c520b59ae6a20bff4814196c187ef5b3ed8c93cbd7d0a9a66c413478',
}
ENV_ON = ('HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE')
ENV_DIRS = ('HF_MODULES_CACHE', 'HF_HOME')
TMP_PREFIX = '/var/tmp/l2a_'
EXIT_PINS = 3          # a pinned model file is missing or changed, or an extra code file is present
EXIT_IMAGE = 4         # an image does not hash to its name, does not decode, or is not RGB
EXIT_COUNT = 5         # the processor's two counts differ


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def read_nofollow(path):
    """The bytes of a regular file, opened without following a symlink (a symlink raises)."""
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise OSError(f'{path}: not a regular file')
        with os.fdopen(fd, 'rb', closefd=False) as f:
            return f.read()
    finally:
        os.close(fd)


def env_problems(environ=None):
    """[problem] of the process's isolation: -I, offline variables, and the HF folders under /var/tmp/l2a_*."""
    env = os.environ if environ is None else environ
    out = []
    if not sys.flags.isolated:
        out.append('not run with python -I')
    out += [f'{k} is not 1' for k in ENV_ON if env.get(k) != '1']
    for k in ENV_DIRS:
        v = env.get(k) or ''
        if not (os.path.isabs(v) and os.path.realpath(v).startswith(TMP_PREFIX)):
            out.append(f'{k} is not a folder under {TMP_PREFIX}*')
    return out


UNPINNED_OK = ('LICENSE', 'README.md', '.gitattributes', '.cache', '.eval_results')   # never read by the processor


def unpinned_ok(name):
    """A model-folder entry that may go unpinned: the weights (no processor reads them) and the listed docs and tool
    folders. Anything else (a .py, .json, .jinja, .txt or other file AutoProcessor might read) must be pinned."""
    return name in UNPINNED_OK or re.fullmatch(r'model(-[0-9]{5}-of-[0-9]{5})?\.safetensors', name) is not None


def model_problems(model_dir, pins=None):
    """[problem] of the model folder against the pins: every pinned file present (a regular file) with its sha256, and
    no other entry in the folder but the weights and UNPINNED_OK (review NIT: a json or template the processor would
    read must be pinned too)."""
    pins = MODEL_PINS if pins is None else pins
    out = []
    for name, want in sorted(pins.items()):
        p = os.path.join(model_dir, name)
        try:
            got = sha256_bytes(read_nofollow(p))
        except OSError as e:
            out.append(f'{name}: missing or not a regular file ({type(e).__name__})')
            continue
        if got != want:
            out.append(f'{name}: sha256 {got[:16]}... is not the pin {want[:16]}...')
    try:
        names = os.listdir(model_dir)
    except OSError:
        names = []
        out.append('the model folder cannot be listed')
    out += [f'{n}: a file the processor may read that is not pinned' for n in sorted(names)
            if n not in pins and not unpinned_ok(n)]
    return out


def versions():
    import PIL
    from PIL import features
    import torch
    import torchvision
    import transformers
    return {'python': sys.version.split()[0], 'transformers': transformers.__version__, 'torch': torch.__version__,
            'torchvision': torchvision.__version__, 'pillow': PIL.__version__,
            'libjpeg_turbo': bool(features.check_feature('libjpeg_turbo')),
            'libjpeg_turbo_version': features.version_feature('libjpeg_turbo')}


def count_all(model_dir, items):
    """{sha: n} by the processor, {sha: [w, h]}; raises SystemExit with EXIT_IMAGE or EXIT_COUNT on a fault."""
    from PIL import Image
    from transformers import AutoProcessor
    proc = AutoProcessor.from_pretrained(model_dir, trust_remote_code=True, local_files_only=True)
    merge = int(proc.image_processor.merge_size)
    img_id = int(proc.image_token_id)
    counts, sizes = {}, {}
    for sha, path in sorted(items.items()):
        try:
            b = read_nofollow(path)
        except OSError as e:
            print(f'image {sha[:12]}: cannot be read ({type(e).__name__})', file=sys.stderr)
            raise SystemExit(EXIT_IMAGE)
        if sha256_bytes(b) != sha:
            print(f'image {sha[:12]}: the bytes hash to another sha256', file=sys.stderr)
            raise SystemExit(EXIT_IMAGE)
        im = Image.open(io.BytesIO(b))
        im.load()
        if im.format != 'JPEG' or im.mode != 'RGB':
            print(f'image {sha[:12]}: {im.format} {im.mode}, not an RGB JPEG', file=sys.stderr)
            raise SystemExit(EXIT_IMAGE)
        out = proc(text='<|image|>', images=[im], return_tensors='pt')
        n_ids = int((out['input_ids'] == img_id).sum())
        n_grid = int(out['image_grid_thw'][0].prod()) // (merge * merge)
        if n_ids != n_grid:
            print(f'image {sha[:12]}: {n_ids} image tokens in input_ids, {n_grid} by the grid', file=sys.stderr)
            raise SystemExit(EXIT_COUNT)
        counts[sha] = n_ids
        sizes[sha] = [int(im.size[0]), int(im.size[1])]
    return counts, sizes


def main(argv=None):
    ap = argparse.ArgumentParser(description='L2a: the LFM3 processor image-token count per image (child process)')
    ap.add_argument('--model', required=True)
    ap.add_argument('--list', required=True, help='JSON {sha256: path}')
    ap.add_argument('--out', required=True, help='a new file')
    a = ap.parse_args(argv)
    probs = env_problems()
    if probs:
        print('refused: ' + '; '.join(probs), file=sys.stderr)
        return 2
    probs = model_problems(a.model)
    if probs:
        print('model pins: ' + '; '.join(probs), file=sys.stderr)
        return EXIT_PINS
    with open(a.list, encoding='utf-8') as f:
        items = json.load(f)
    counts, sizes = count_all(a.model, items)
    res = {'counts': counts, 'sizes': sizes, 'versions': versions(), 'model_pins': MODEL_PINS}
    fd = os.open(a.out, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644)
    with os.fdopen(fd, 'w', encoding='utf-8') as f:
        json.dump(res, f, sort_keys=True)
        f.write('\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
