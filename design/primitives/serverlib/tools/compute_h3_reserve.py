"""Compute the H3 held-out reserve list (package P2), once, from the registration whose sha256 the
coordinator recorded in R2_RULINGS. Claude-written tooling code, committed beside the data it writes.

    cd <repo> && env OPENBLAS_NUM_THREADS=1 OPENBLAS_CORETYPE=HASWELL NPY_DISABLE_CPU_FEATURES="X86_V4 AVX512_ICL" \\
        <a Python that passes S3> -I -B design/primitives/serverlib/tools/compute_h3_reserve.py \\
        --registration-sha256 <the sha256 recorded in R2_RULINGS> --hdri-rule <hdri_rule.py as committed at 1e8c022> \\
        --commit <the worktree's commit> --log <the registration's computation.log>

Each step follows the registration (its JSON governs); the stops S1-S14 are its 'stops'. Any stop ends the script
before the list is written: a stop is a question for the coordinator (exit status 3). The log (--log, which must be
the registration's computation.log) is created with mode 'x' before S1 and kept on a stop, so any re-run needs a
ruling (S14's log part).
  1. pins     S1 the registration has the recorded sha256; S2 it carries the ruled constants (schema string, salt
              form, classes, E1-E4, the E3 population and statistics, rank, pick, computation, log path, environment)
              and no home path, and --log is its computation.log; S3 the running environment is the registered one,
              identified by what it is, never where, and read exactly (Python, numpy, the sha256 of numpy's
              lib/_function_base_impl.py, the BLAS name and version, OpenBLAS's core b'Haswell' and 1 thread at run
              time, numpy's SIMD baseline ['X86_V2'] and enabled dispatch ['X86_V3'], and the three variables as the
              launching shell set them, read before numpy is imported; the script sets none); S4 every file pinned in inputs, the text and the schema file has its
              sha256, and the text and the schema hold no home path; S5 the report and the table quote each other's
              shas; S6 the condition-5 variant is 'general'
  2. offered  S7 hdri_rule.py as committed at 1e8c022 (--hdri-rule) has its pin and the registration's constants;
              S8 its offered_ids() has the registered sha256, every offered_352 flag is a JSON bool equal to
              membership, the class counts agree, and the catalogue it read unpinned still has its pin
  3. E3       S9 the population is offered_ids()' park_nature and beach_mountain ids, exactly 286 (ruled 16:23); S10
              each has one v3 frozen record with finite statistics; p10 and p90 of dominance and dominant_el_deg over
              it, numpy.percentile method 'linear' in float64; an id outside either closed band [p10, p90] is extreme
  4. E1-E4    over report.eligible_groups.groups: S11 E1 is asserted (with the row's members equal to the table's and
              its n_offered_352 equal to its counted members); S12 every counted member is in the population; then E2
              (the flag is the JSON true), E3 (no counted member is extreme) and E4 (at least one counted member) are
              evaluated on every row, and an excluded row lists every condition it fails
  5. rank     sha256(salt + group key), hex, ascending, ties by key; S13 the pick takes 6-10 counted HDRIs;
              the reserve is the taken groups' pool members plus the pure-sky variants the report maps to them
  6. write    S14 the list's text holds no home path; the list is written with mode 'x' (never over a file); the log
              records its sha256 and the sha256 of its canonical JSON without 'computed' (the step-5 comparison).
              Floats are written as float(x) + 0.0; report_only's labels are the catalogue's. sys.executable and
              glibc go into the log only, never into the list (D9). The list is then scanned again and validated
              with jsonschema 4.26.0 outside this script, before its sha256 is recorded
JSON only: no HDRI is opened or viewed. numpy is needed for steps 1 (its version) and 3.
"""
import argparse
import collections
import hashlib
import json
import math
import os
import platform
import re
import sys
import time
import types

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..'))      # tools, serverlib, primitives, design
SCRIPT_REL = 'design/primitives/serverlib/tools/compute_h3_reserve.py'
REGISTRATION_REL = 'design/primitives/serverlib/data/h3_reserve_registration.json'
REGISTRATION_SCHEMA = 'h3_reserve_registration v1 (R2 ruling C1)'
LIST_SCHEMA = 'h3_reserve_list v1 (R2 ruling C1)'
SALT_PREFIX = 'chargen H3 reserve C1 '
CLASSES = ['park_nature', 'beach_mountain']
STATS = [('contrast', 'dominance'), ('time_of_day', 'dominant_el_deg')]
POPULATION_N = 286                        # the 16:23 ruling: the offered park_nature and beach_mountain ids
PICK_MIN, PICK_MAX = 6, 10
METHOD = "numpy.percentile(numpy.asarray(values, dtype=numpy.float64), [10, 90], method='linear')"
RANK_CALL = "hashlib.sha256(SALT + group_id.encode('utf-8')).hexdigest()"
HEX64 = re.compile(r'[0-9a-f]{64}')
COMMIT = re.compile(r'[0-9a-f]{7,40}')
ENV_VARS = ('OPENBLAS_NUM_THREADS', 'OPENBLAS_CORETYPE', 'NPY_DISABLE_CPU_FEATURES')
ENVIRONMENT = {'python': '3.12.7', 'numpy': '2.5.4',
               'numpy_function_base_impl_sha256': '6b892b2733cdd036443c360cbf5ff702f62e2b37affe7a541c424236d8f18a27',
               'blas': {'name': 'scipy-openblas', 'version': '0.3.34.106.0'},
               'openblas_runtime': {'corename': 'Haswell', 'num_threads': 1},
               'numpy_simd': {'baseline': ['X86_V2'], 'dispatch_enabled': ['X86_V3']},
               'env': {'OPENBLAS_NUM_THREADS': '1', 'OPENBLAS_CORETYPE': 'HASWELL',
                       'NPY_DISABLE_CPU_FEATURES': 'X86_V4 AVX512_ICL'}}  # 16:56 ruling 1; D9; 17:27 ruling 2 (exact)
SIMD_NEVER = {'names': ['X86_V4'], 'prefixes': ['AVX512_']}  # on the baseline and enabled dispatch only
OPENBLAS_LIB = 'libscipy_openblas64_*.so'                   # the one file in numpy's .libs folder
OPENBLAS_CALLS = {'corename': 'scipy_openblas_get_corename64_', 'num_threads': 'scipy_openblas_get_num_threads64_'}
HOME = re.compile(r'/home/|/Users/|/root/|~/|[A-Za-z]:\\+Users\\+')    # D9: a home path, POSIX or Windows


class Stop(Exception):
    """A failed check: the list is not written, and the coordinator is asked (exit status 3)."""


def read_pinned(path, sha256, what):
    """The file's bytes when its sha256 is the pinned one; Stop otherwise."""
    try:
        with open(path, 'rb') as f:
            raw = f.read()
    except OSError as e:
        raise Stop(f'{what}: {path} is not readable ({type(e).__name__})')
    got = hashlib.sha256(raw).hexdigest()
    if got != sha256:
        raise Stop(f'{what}: {path} has sha256 {got}, not the pinned {sha256}')
    return raw


def finite_number(x):
    """A JSON number that is finite: not a bool, null, NaN or an infinity."""
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return False
    try:
        return math.isfinite(x)
    except OverflowError:
        return False


def salt_of(table_sha256):
    return SALT_PREFIX + table_sha256


def rank_hex(salt, group):
    """The registration's rank call: sha256 of the salt's UTF-8 bytes followed by the group key's, as hex."""
    return hashlib.sha256(salt.encode('utf-8') + group.encode('utf-8')).hexdigest()


def ranked(groups, salt):
    """[(rank_hex, group)], ascending by rank_hex, ties by the group key."""
    return sorted((rank_hex(salt, g), g) for g in groups)


def pick(order, count, lo=PICK_MIN, hi=PICK_MAX):
    """Ruling (a): take groups in rank order, skipping any group that would push the counted HDRIs over hi, until the
    count is at least lo. ([action of each group: 'take', 'skip_over_max' or 'not_reached'], total); Stop when the
    list runs out below lo."""
    total, actions, done = 0, [], False
    for g in order:
        if done:
            actions.append('not_reached')
        elif total + count[g] > hi:
            actions.append('skip_over_max')
        else:
            actions.append('take')
            total += count[g]
            done = total >= lo
    if not done:
        raise Stop(f'the ranked list runs out at {total} counted HDRIs, below {lo}: stop and ask (ruling (a))')
    return actions, total


def home_paths(text):
    """The home paths in a text (D9): none may be in the registration, its text or its schema."""
    return HOME.findall(text)


def check_no_home(raw, what):
    """S2 (the registration) and S4 (its text and schema): stop on a home path."""
    hits = home_paths(raw.decode('utf-8', 'replace'))
    if hits:
        raise Stop(f'{what} holds a home path ({len(hits)}: {sorted(set(hits))}); D9 forbids any')


def openblas_runtime(numpy):
    """{'corename', 'num_threads'} of the OpenBLAS library numpy loaded (call after numpy is imported): the one
    libscipy_openblas64_*.so in numpy's .libs folder, opened with RTLD_NOLOAD so it is never loaded a second time.
    corename is the bytes scipy_openblas_get_corename64_() returns, as ASCII; None where a value cannot be read, which
    S3 refuses."""
    import ctypes
    import glob
    out = {'corename': None, 'num_threads': None}
    libs = glob.glob(os.path.join(os.path.dirname(os.path.dirname(numpy.__file__)), 'numpy.libs', OPENBLAS_LIB))
    if len(libs) != 1:
        return out
    try:
        lib = ctypes.CDLL(libs[0], mode=os.RTLD_NOLOAD | os.RTLD_NOW)
    except OSError:
        return out
    for key, name in OPENBLAS_CALLS.items():
        if not hasattr(lib, name):
            continue
        f = getattr(lib, name)
        f.restype = ctypes.c_char_p if key == 'corename' else ctypes.c_int
        v = f()
        if key == 'num_threads':
            out[key] = int(v)
        elif isinstance(v, bytes) and v.isascii():
            out[key] = v.decode('ascii')
    return out


def function_base_sha256(numpy):
    """The sha256 of numpy's lib/_function_base_impl.py (its 'linear' percentile), found through numpy's own module,
    never through a path (17:27 NIT 11)."""
    import numpy.lib._function_base_impl as fb
    with open(fb.__file__, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def numpy_simd(numpy):
    """numpy's SIMD baseline and the dispatch targets it enabled at import."""
    try:
        from numpy._core import _multiarray_umath as mu
    except ImportError:                                   # numpy 1.x
        from numpy.core import _multiarray_umath as mu
    feats = mu.__cpu_features__                           # read only through the dispatch targets (17:27 ruling 2)
    return {'baseline': [str(t) for t in mu.__cpu_baseline__],
            'dispatch_enabled': [str(t) for t in mu.__cpu_dispatch__ if feats[t]]}


def environment_now():
    """The running environment in the registration's terms, with no path (D9). The variables are read before numpy
    is imported here."""
    env = {k: os.environ.get(k) for k in ENV_VARS}
    import numpy
    blas = numpy.__config__.CONFIG.get('Build Dependencies', {}).get('blas', {})
    return {'python': platform.python_version(), 'numpy': numpy.__version__,
            'numpy_function_base_impl_sha256': function_base_sha256(numpy),
            'blas': {'name': blas.get('name'), 'version': blas.get('version')},
            'openblas_runtime': openblas_runtime(numpy), 'numpy_simd': numpy_simd(numpy), 'env': env}


def check_environment(want):
    """S3: the running environment is the registration's (computation.environment); returns the record the list
    keeps (no path). The script sets none of the variables."""
    now = environment_now()
    bad = [f'{k} {now[k]!r} (registered {want[k]!r})' for k in ENVIRONMENT if now[k] != want[k]]
    never = want['numpy_simd_never']
    hits = [t for t in now['numpy_simd']['baseline'] + now['numpy_simd']['dispatch_enabled']
            if t in never['names'] or t.startswith(tuple(never['prefixes']))]
    if hits:
        bad.append(f"numpy's SIMD baseline or enabled dispatch has {hits}, which the registration refuses")
    if bad:
        raise Stop('the running environment is not the registered one: ' + ', '.join(bad))
    return now


def canonical(x):
    """The step-5 comparison's canonical JSON (registration computation.comparison)."""
    return json.dumps(x, sort_keys=True, separators=(',', ':'), ensure_ascii=True, allow_nan=False)


def percentile_band(values):
    """(p10, p90) of the values: numpy.percentile, method 'linear', in float64."""
    import numpy
    p10, p90 = numpy.percentile(numpy.asarray(values, dtype=numpy.float64), [10, 90], method='linear')
    return float(p10), float(p90)


def extremes(stats, bands):
    """{id: [the fields outside their closed band]} of every id with at least one; stats {id: {field: value}}, bands
    {field: (p10, p90)}."""
    out = {}
    for k in sorted(stats):
        bad = [f for _, f in STATS if not bands[f][0] <= stats[k][f] <= bands[f][1]]
        if bad:
            out[k] = bad
    return out


def load_rule(path, sha256):
    """A fresh module of the hdri_rule.py file at path, which must have the pinned sha256."""
    src = read_pinned(path, sha256, 'hdri_rule.py for the offered cross-check').decode('utf-8')
    mod = types.ModuleType('h3_offered_rule')
    mod.__file__ = path
    exec(compile(src, path, 'exec'), mod.__dict__)
    return mod


def check_registration(reg):
    """Stop unless the registration carries the ruled constants (its schema string, salt form, classes, E1-E4, rank,
    pick, the E3 population and statistics, and the computation's paths)."""
    if not isinstance(reg, dict) or reg.get('schema') != REGISTRATION_SCHEMA:
        raise Stop('the registration does not carry its schema string')
    h, inp = reg['hdri'], reg['inputs']
    table_sha = inp['ts12_table']['sha256']
    salt = h['salt']
    if not (isinstance(table_sha, str) and HEX64.fullmatch(table_sha) and salt['utf8'] == salt_of(table_sha)
            and salt['n_bytes'] == len(salt['utf8'].encode('utf-8'))
            and salt['sha256_of_salt'] == hashlib.sha256(salt['utf8'].encode('utf-8')).hexdigest()):
        raise Stop("the registration's salt is not the prefix plus the table's sha256")
    el = h['eligibility']
    e3 = el['E3']
    checks = [
        (h['classes'] == CLASSES, 'classes'),
        (el['E1']['row_set'] == 'report.eligible_groups.groups', 'E1 row set'),
        (el['E2']['flag'] == 'passes_c1_recommended_pick_rule' and el['E2']['must_be'] is True
         and el['E2']['condition_5_variant'] == 'general', 'E2'),
        (e3['kind'] == 'measured_filter' and e3['stats_file'] == 'inputs.frozen_stats', 'E3 kind'),
        (e3['population']['classes'] == CLASSES and e3['population']['n'] == POPULATION_N, 'E3 population'),
        ([(s['measures'], s['field']) for s in e3['statistics']] == [tuple(x) for x in STATS], 'E3 statistics'),
        (e3['percentiles'] == [10, 90] and e3['method'] == METHOD, 'E3 percentiles and method'),
        (el['E4'] == {'min_count': 1}, 'E4'),
        (h['count']['reading'] == 'offered_ids', 'the count'),
        (h['rank']['call'] == RANK_CALL and h['rank']['order'] == 'ascending by (rank_hex, group_id)', 'rank'),
        (h['pick']['min_count'] == PICK_MIN and h['pick']['max_count'] == PICK_MAX, 'pick'),
        (reg['computation']['script'] == SCRIPT_REL and reg['computation']['runs'] == 1, 'computation'),
        ({k: v for k, v in reg['computation']['environment'].items() if k in ENVIRONMENT} == ENVIRONMENT
         and {k: reg['computation']['environment']['numpy_simd_never'][k] for k in SIMD_NEVER} == SIMD_NEVER,
         'environment'),
        (isinstance(reg['computation']['log'], str) and os.path.isabs(reg['computation']['log']), 'the log path'),
    ]
    bad = [what for ok, what in checks if not ok]
    if bad:
        raise Stop('the registration differs from the ruled constants: ' + ', '.join(bad))


def verify_pins(reg, repo):
    """Stop unless every file the registration pins has its sha256; returns {input name: bytes} of the files read."""
    raw = {}
    for name, pin in sorted(reg['inputs'].items()):
        if not isinstance(pin, dict):
            if not (isinstance(pin, str) and HEX64.fullmatch(pin)):
                raise Stop(f'inputs.{name} is not a sha256')
            continue
        if name == 'hdri_rule_for_offered':
            continue                                      # read from --hdri-rule, at its pinned commit (D1)
        if 'd_path' in pin:
            path = pin['d_path']
        else:
            path = os.path.join(repo, *pin['path'].split('/'))
        raw[name] = read_pinned(path, pin['sha256'], f'inputs.{name}')
    check_no_home(read_pinned(reg['text']['d_path'], reg['text']['sha256'], "the registration's text"),
                  "the registration's text")
    check_no_home(read_pinned(reg['schema_file']['d_path'], reg['schema_file']['sha256'], "the registration's schema"),
                  "the registration's schema")
    return raw


def compute(a, say):
    """(the list as a dict, its path) for the arguments a; say(line) records the trace. Stop on any failed check."""
    reg_raw = read_pinned(a.registration, a.registration_sha256, 'the registration')
    check_no_home(reg_raw, 'the registration')
    reg = json.loads(reg_raw)
    check_registration(reg)
    if os.path.abspath(a.log) != reg['computation']['log']:
        raise Stop(f"--log {a.log} is not the registration's computation.log")
    env = check_environment(reg['computation']['environment'])
    say(f'interpreter {sys.executable}; {"-".join(platform.libc_ver())} (recorded in this log only, D9)')
    say(f"environment: Python {env['python']}, numpy {env['numpy']} (_function_base_impl.py "
        f"{env['numpy_function_base_impl_sha256']}), {env['blas']['name']} {env['blas']['version']}, "
        f"OpenBLAS {env['openblas_runtime']}, numpy SIMD {env['numpy_simd']}, {env['env']}")
    out = a.out or os.path.join(a.repo, *reg['computation']['output'].split('/'))
    inp = reg['inputs']
    raw = verify_pins(reg, a.repo)
    say(f'registration {a.registration_sha256}: schema, constants and {len(raw) + 2} pinned files verified')
    table, report = json.loads(raw['ts12_table']), json.loads(raw['ts12_report'])
    catalogue = json.loads(raw['catalogue'])['entries']          # report_only's labels (17:27 NIT 8)
    t_sha, l_sha = inp['ts12_table']['sha256'], inp['ts12_links']['sha256']
    if report['table_sha256'] != t_sha or report['links_sha256'] != l_sha or table['evidence']['sha256'] != l_sha:
        raise Stop("TS12's report, table and links do not quote each other's sha256s")
    eg = report['eligible_groups']
    if eg['c1_condition_5_variants']['applied'] != 'general':
        raise Stop("the report's condition 5 variant is not 'general'")
    salt = reg['hdri']['salt']['utf8']

    # 2. the offered cross-check (D1)
    rule_sha = inp['hdri_rule_for_offered']['sha256']
    R = load_rule(a.hdri_rule, rule_sha)
    for name, want in (('CATALOGUE', inp['catalogue']['d_path']), ('PEOPLE_DETECT', inp['people_detect']['d_path']),
                       ('PEOPLE_DETECT_SHA256', inp['people_detect']['sha256']),
                       ('FROZEN_STATS', inp['frozen_stats']['d_path']),
                       ('FROZEN_STATS_SHA256', inp['frozen_stats']['sha256']),
                       ('USER_CLEARED_SHA256', inp['user_cleared_sha256'])):
        if getattr(R, name, None) != want:
            raise Stop(f"hdri_rule.{name} is not the registration's")
    offered = R.offered_ids()
    read_pinned(inp['catalogue']['d_path'], inp['catalogue']['sha256'], 'inputs.catalogue, after offered_ids()')
    ids_sha = hashlib.sha256('\n'.join(sorted(offered)).encode('utf-8')).hexdigest()
    if ids_sha != inp['offered_ids_sha256']:
        raise Stop(f'offered_ids() has sha256 {ids_sha}, not the registered {inp["offered_ids_sha256"]}')
    rows = eg['groups']
    for row in rows:
        for m in row['members']:
            if not isinstance(m['offered_352'], bool):
                raise Stop(f"the report's offered_352 flag of {m['id']} is not a JSON bool (NIT 15)")
            if m['offered_352'] is not (m['id'] in offered):
                raise Stop(f"the report's offered_352 flag of {m['id']} differs from offered_ids()")
    if dict(collections.Counter(offered.values())) != report['pool_check']['offered_352_by_class']:
        raise Stop("offered_ids()' class counts differ from the report's offered_352_by_class")
    say(f'offered cross-check: {len(offered)} ids, sha256 {ids_sha}; report flags and class counts agree')

    # 3. E3: the population, its percentiles and its extreme ids
    population = sorted(k for k, c in offered.items() if c in CLASSES)
    if len(population) != POPULATION_N:
        raise Stop(f'the population has {len(population)} ids, not {POPULATION_N}: stop and ask')
    frozen = json.loads(read_pinned(inp['frozen_stats']['d_path'], inp['frozen_stats']['sha256'], 'frozen stats'))
    fz_md5, why = R.frozen_md5s()
    if fz_md5 is None:
        raise Stop('frozen md5s: ' + why)
    by_id = collections.defaultdict(list)
    for key, rec in frozen['stats'].items():
        if key.startswith('v3|'):
            by_id[rec['hdri_id']].append(rec)
    stats = {}
    for k in population:
        recs = [r for r in by_id.get(k, []) if r['md5'] == fz_md5.get(k)]
        if len(recs) != 1 or len(by_id[k]) != 1:
            raise Stop(f'{k}: not exactly one v3 frozen-stats record, with its single frozen md5: stop and ask')
        vals = {}
        for _, field in STATS:
            v = recs[0].get(field)
            if not finite_number(v):
                raise Stop(f'{k}: {field} is missing or not a finite number: stop and ask')
            vals[field] = float(v)
        stats[k] = vals
    bands = {field: percentile_band([stats[k][field] for k in population]) for _, field in STATS}
    extreme = extremes(stats, bands)
    for measures, field in STATS:
        say(f'E3 {field} ({measures}) over {len(population)} ids: p10 {bands[field][0]!r}, p90 {bands[field][1]!r}')
    say(f'E3 extreme ids: {len(extreme)}')

    # 4. E1-E4 over the report's rows
    pop = set(population)
    seen, count, n_pool, counted_of, labels = set(), {}, {}, {}, {}
    eligible, excluded = [], []
    for row in sorted(rows, key=lambda r: str(r['group'])):
        g = row['group']
        if not isinstance(g, str) or g in seen:
            raise Stop('E1: a row without a group key, or two rows for one group')
        seen.add(g)
        tg = table['groups'].get(g)
        if not isinstance(tg, dict) or tg['eligible'] is not True:
            raise Stop(f'E1: {g} is not an eligible group of the table')
        members = tg['members']
        if any(table['ids'][h]['class'] not in CLASSES for h in members):
            raise Stop(f'E1: a member of {g} is not park_nature or beach_mountain')
        row_ids = [m['id'] for m in row['members']]
        if len(set(row_ids)) != len(row_ids) or sorted(row_ids) != sorted(members):
            raise Stop(f"{g}: the row's members are not the table's members of the group (stop-only check)")
        counted = sorted(m['id'] for m in row['members'] if m['offered_352'] is True)
        if row['n_offered_352'] != len(counted):
            raise Stop(f"{g}: the row's n_offered_352 is not its counted members (stop-only check)")
        outside = [h for h in counted if h not in pop]
        if outside:
            raise Stop(f'{g}: counted members outside the population ({", ".join(outside)}): stop and ask')
        fails = []
        if row['passes_c1_recommended_pick_rule'] is not True:
            fails.append('E2')
        ext = [h for h in counted if h in extreme]
        if ext:
            fails.append('E3')
        if len(counted) < 1:
            fails.append('E4')
        if fails:
            excluded.append(dict({'group': g, 'fails': fails}, **({'extreme_counted': ext} if ext else {})))
            continue
        eligible.append(g)
        count[g], n_pool[g], counted_of[g] = len(counted), len(members), counted
        labels.update({m['id']: catalogue[m['id']] for m in row['members'] if m['offered_352'] is True})
    say(f'rows {len(rows)}: eligible {len(eligible)}, excluded {len(excluded)} '
        f'(E2 {sum("E2" in e["fails"] for e in excluded)}, E3 {sum("E3" in e["fails"] for e in excluded)}, '
        f'E4 {sum("E4" in e["fails"] for e in excluded)})')

    # 5. rank and pick
    order = ranked(eligible, salt)
    actions, total = pick([g for _, g in order], count)
    taken = [g for (_, g), act in zip(order, actions) if act == 'take']
    counted_ids = sorted(h for g in taken for h in counted_of[g])
    if len(counted_ids) != total or len(set(counted_ids)) != total:
        raise Stop('the counted ids of the taken groups are not distinct')
    twin_of = report['puresky_variants_not_pooled']
    variants = {g: sorted(v for v, tg in twin_of.items() if tg == g) for g in taken}
    for (rh, g), act in zip(order, actions):
        say(f'rank {rh} {g} count {count[g]} pool {n_pool[g]} {act}')
    say(f'reserved groups {len(taken)}, counted HDRIs {total}, pure-sky variants {sum(map(len, variants.values()))}')
    with open(__file__, 'rb') as f:
        script_sha = hashlib.sha256(f.read()).hexdigest()
    return out, {
        'schema': LIST_SCHEMA,
        'registration_sha256': a.registration_sha256,
        'computed': {'time_est': time.strftime('%a %b %d %I:%M:%S %p %Z %Y'),
                     'script': {'path': SCRIPT_REL, 'sha256': script_sha},
                     'environment': env,
                     'worktree_commit': a.commit, 'hdri_rule_for_offered_sha256': rule_sha},
        'offered_cross_check': {'offered_ids_sha256': ids_sha, 'n_offered': len(offered),
                                'user_cleared_sha256': inp['user_cleared_sha256'],
                                'report_flags_agree': True, 'class_counts_agree': True, 'catalogue_unchanged': True},
        'thresholds': [{'measures': m, 'field': f, 'n': len(population), 'p10': bands[f][0] + 0.0,
                        'p90': bands[f][1] + 0.0} for m, f in STATS],                  # + 0.0: never -0.0 (NIT 9)
        'extreme_ids': extreme,
        'excluded': excluded,
        'ranked': [{'group': g, 'rank_hex': rh, 'count': count[g], 'n_pool': n_pool[g], 'action': act}
                   for (rh, g), act in zip(order, actions)],
        'reserved_groups': taken,
        'reserved_ids': {g: sorted(table['groups'][g]['members']) for g in taken},
        'reserved_variants': variants,
        'counted_ids': counted_ids,
        'total_counted': total,
        'report_only': {h: {'contrast': labels[h]['contrast'], 'time_of_day': labels[h]['time_of_day'],
                            'dominance': stats[h]['dominance'] + 0.0,
                            'dominant_el_deg': stats[h]['dominant_el_deg'] + 0.0}
                        for h in counted_ids},
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--registration-sha256', required=True, help='the sha256 the coordinator recorded in R2_RULINGS')
    ap.add_argument('--hdri-rule', required=True, help='hdri_rule.py as committed at the pinned commit (1e8c022)')
    ap.add_argument('--commit', required=True, help="the worktree's commit")
    ap.add_argument('--repo', default=REPO, help='the repository root (default: this file\'s)')
    ap.add_argument('--registration', help='default: <repo>/' + REGISTRATION_REL)
    ap.add_argument('--out', help="default: <repo>/<the registration's computation.output>")
    ap.add_argument('--log', required=True, help="the registration's computation.log (created with mode 'x')")
    a = ap.parse_args(argv)
    try:                                           # S14's log part: before S1, so a stopped run leaves its log
        log = open(a.log, 'x', encoding='utf-8')
    except OSError as e:
        print(f'STOP: the log {a.log} cannot be created new ({type(e).__name__}): a re-run needs a ruling',
              file=sys.stderr)
        return 3
    with log:
        return run(a, log)


def run(a, log):
    def say(line):
        print(line, flush=True)
        log.write(line + '\n')
        log.flush()

    status = 0
    try:
        if not HEX64.fullmatch(a.registration_sha256) or not COMMIT.fullmatch(a.commit):
            raise Stop('--registration-sha256 must be 64 hex digits and --commit 7-40 hex digits')
        a.registration = a.registration or os.path.join(a.repo, *REGISTRATION_REL.split('/'))
        out, doc = compute(a, say)
        text = json.dumps(doc, indent=1, ensure_ascii=True) + '\n'
        if home_paths(text):
            raise Stop(f'the list holds a home path ({sorted(set(home_paths(text)))}); D9 forbids any')
        try:
            with open(out, 'x', encoding='ascii') as f:
                f.write(text)
        except FileExistsError:
            raise Stop(f'{out} exists: the list is computed once and never written over')
        say(f'wrote {out} sha256 {hashlib.sha256(text.encode("ascii")).hexdigest()}')
        body = {k: v for k, v in doc.items() if k != 'computed'}
        say(f'canonical sha256 (the list without computed; step 5): '
            f'{hashlib.sha256(canonical(body).encode("ascii")).hexdigest()}')
    except Stop as e:
        say(f'STOP: {e}')
        status = 3
    except (KeyError, TypeError, ValueError, AttributeError, IndexError) as e:
        say(f'STOP: the inputs do not have the registered form ({type(e).__name__}: {e})')
        status = 3
    return status


if __name__ == '__main__':
    sys.exit(main())
