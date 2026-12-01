"""Environment and secret scrub for boxes (SPEC S33; PREREG_P22 draft 1 section 3.10). Pure: standard library
only. Works on variable NAMES and file modes only: no function here returns, logs or raises with a value.

  trusted_env   the environment of every trusted exec (runner, episode process, keeper, H3 lane): an empty one plus
                an allowlist, then a second check that drops every secret-like name whatever the allowlist says
  secret names  CONTAINER_API_KEY (Vast sets it in every instance), *_KEY, *_TOKEN, *_SECRET, *PASSWORD*, ... by name
  scrub_plan    which files start_box.py makes root-only: /etc/environment always (0600 root:root), /root (0700), and
                a fixed list of profile files that are readable by others and name a secret-like variable (their
                other-read bit is removed); the plan holds paths and modes only
"""
import re
import stat

FIXED_PATH = '/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin'
ALLOW_EXACT = ('LANG', 'LC_ALL', 'TZ', 'CUDA_VISIBLE_DEVICES', 'CUDA_DEVICE_ORDER', 'NVIDIA_VISIBLE_DEVICES',
               'NVIDIA_DRIVER_CAPABILITIES', 'OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
               'OPENBLAS_CORETYPE', 'NPY_DISABLE_CPU_FEATURES', 'NUMPY_MADVISE_HUGEPAGE', 'OPENCV_FOR_THREADS_NUM')
ALLOW_PREFIX = ('CHARGEN_',)
SECRET_EXACT = ('CONTAINER_API_KEY', 'CONTAINER_ID', 'HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN', 'WANDB_API_KEY',
                'OPENAI_API_KEY', 'ANTHROPIC_API_KEY', 'JUPYTER_TOKEN', 'JUPYTER_PASSWORD', 'SSH_AUTH_SOCK',
                'PUBLIC_KEY', 'SSH_PUBLIC_KEY', 'AWS_ACCESS_KEY_ID', 'AWS_SECRET_ACCESS_KEY', 'AWS_SESSION_TOKEN',
                'GITHUB_TOKEN', 'GH_TOKEN', 'OPEN_BUTTON_TOKEN')
SECRET_PREFIX = ('VAST_', 'AWS_', 'GOOGLE_', 'AZURE_')
SECRET_RE = re.compile(r'(KEY|TOKEN|SECRET|PASSW|CREDENTIAL|AUTH|COOKIE|SESSION_ID|PRIVATE)', re.I)
PROFILE_FILES = ('/etc/profile', '/etc/bash.bashrc', '/root/.bashrc', '/root/.profile')
PROFILE_DIRS = ('/etc/profile.d',)
NAME_IN_TEXT = re.compile(r'(?m)^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=')


def is_secret_name(name):
    n = str(name)
    return n in SECRET_EXACT or n.startswith(SECRET_PREFIX) or bool(SECRET_RE.search(n))


def trusted_env(src, home, extra=None):
    """The environment for a trusted exec: the allowlist from src, PATH fixed, HOME given, plus extra (start.sh's own
    CHARGEN_* settings); then every secret-like name is dropped (a second check). Values are copied, never shown."""
    out = {'PATH': FIXED_PATH, 'HOME': str(home)}
    for k, v in (src or {}).items():
        if k in ALLOW_EXACT or k.startswith(ALLOW_PREFIX):
            out[k] = v
    for k, v in (extra or {}).items():
        out[str(k)] = str(v)
    return {k: v for k, v in out.items() if not is_secret_name(k)}


def dropped_names(src, env):
    """Names of src that env does not carry (for the start report: names only)."""
    return sorted(k for k in (src or {}) if k not in env)


def secret_names_in_text(text):
    """Secret-like variable NAMES assigned in a shell profile or environment file. Names only, sorted."""
    return sorted({m.group(1) for m in NAME_IN_TEXT.finditer(text or '') if is_secret_name(m.group(1))})


def scrub_plan(files):
    """files: {path: (mode, uid, gid, text or None)} for /etc/environment, /root and the profile files that exist
    (start_box.py reads them as root). Returns [{'path', 'chmod', 'chown', 'why'}]: modes and owners only."""
    plan = []
    env = files.get('/etc/environment')
    if env is not None:
        mode, uid, gid, _ = env
        if stat.S_IMODE(mode) != 0o600 or (uid, gid) != (0, 0):
            plan.append({'path': '/etc/environment', 'chmod': 0o600, 'chown': (0, 0), 'why': 'root only (S33)'})
    root = files.get('/root')
    if root is not None and stat.S_IMODE(root[0]) & 0o077:
        plan.append({'path': '/root', 'chmod': stat.S_IMODE(root[0]) & 0o700, 'chown': None,
                     'why': 'root only (the self-delete deadline and log live here)'})
    for path in sorted(files):
        if path in ('/etc/environment', '/root'):
            continue
        mode, uid, gid, text = files[path]
        if stat.S_IMODE(mode) & 0o004 and secret_names_in_text(text):
            plan.append({'path': path, 'chmod': stat.S_IMODE(mode) & ~0o007, 'chown': None,
                         'why': 'names a secret-like variable: no other-read'})
    return plan
