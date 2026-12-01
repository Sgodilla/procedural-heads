"""Data-split guards (generator v2 plan, sections 1.4 and 2.8; milestone G3) and person lists (R2 plan v2, section 3
H1, gate G13a, rulings C11 and U4).

Seed spaces: battery 7,000,000 + k; gen 8,000,000 + k; trn 9,000,000 + k; dev 9,500,000 + k; pt 20,000,000 + k (the
P-test faces). Each split caps its index (INDEX_MAX): battery and gen below 1,000,000, trn and dev below 500,000, pt
below PT_MAX = 100,000. So the splits' seed ranges are disjoint by construction, and pt's (20,000,000-20,099,999) lies
below the library seed 20,261,114 (mh_trial/scale/identity_spec.py SEED). seed_of() refuses an index at or over its
split's cap; validate() refuses a block over it, and any two blocks whose seeds overlap, of one split or of two.

The block ledger (photoreal/block_ledger.json) defines the people blocks of section 1.4 and records which test used
each single-use block. check_use() is the split guard. render_photo.py, rerender.py, g3/g3_timing.py and g3/g3_warm.py
ask it for every person before anything is built. Other code that builds people from task recipes does not ask it yet
(the skin2, skin3, hair and g5 render loops, some diagnostics, the R1 environment, r1/tasks.py); out/g3/README.md,
section 8, lists it.
  development   dev000-dev299: development and calibration rounds, any number of times; never a test
  retired       dev300-dev399: already used as a test three times; development only
  tool_test     dev400-dev999 (100 people each): one test each; the block must be claimed by that test first
  reserve       dev1000-dev1199: refused until the ledger assigns it
  release       dev1200-dev2399 (A), dev2400-dev3599 (B): one release measurement each, claimed first
  r_run_test    gen000-gen049: R-run evaluation only; never training, tuning or development
  r_run_once    R-run evaluation people read once (R5-fresh, the solver check's fresh re-test); claimed first
  training      a trn block (the SFT or the RL block): training and development rounds; never a test
  trn           trn people outside every block: training and development rounds; never a test
  p_test        a pt block (P-test faces; the coordinator adds the entries): purpose test only, by any test and any
                number of runs, never claimed; no use_n, so no spares: a held-back face is not replaced
  r3a_trn, r3a_eval, r3a_test, r3a_dev
                the R3a people (package R2d-a): single use, each kind takes only the
                purpose of its own name, claimed by milestone R3a; dev ids; use_n with spares; no cell_keys
pt ids are only in p_test blocks, and a p_test block holds only pt ids, so a P-test face is never claimed, trained on or
used in development. A pt id is taken only in its canonical form, format_id('pt', k) (pt000 to pt99999): one id per
seed, as the id is also the key of the face's random stream. The other splits still take ids without or with extra zero
padding (dev42 and dev0042 are dev042); ledger entries must be canonical.
Single use: a tool_test block takes purpose test only, a release block purpose release only, an r_run_once block
purpose r_run only, and an r3a block only the purpose of its kind's name (r3a_trn, r3a_eval, r3a_test, r3a_dev).
claim() records the test and returns a run ID once (the ledger keeps only its SHA-256); every use must give the
claiming test's name and that run ID, so a resumed run passes and a new run of the same test does not.
close() records that the test has reported; from then on every use is refused. A second claim of a block is refused,
and so is any use by another test. check_use(..., block=NAME) also requires the person to be in that ledger block.
R3a quarantine (R-2: the r3a blocks are never reused, and R3a people never enter R2-R5 data or starts). The four r3a
purposes are taken only by the r3a block of that kind, and an r3a block takes no other purpose, so every R2-R5 use
(train, dev, test, release, r_run) of an R3a person is refused, and so is an R3a use of another block or of another
r3a role. Each r3a block holds only dev ids, declares use_n (its list; the other ids are its spares) and no cell_keys
(R-1: one pooled draw, label-free), and is assigned to R3a, so only milestone R3a claims it. One claim per block; once
R3a reports, close() ends every use, and a second claim is refused.

Lists: a block may declare use_n. Its list, admitted(block), is its first use_n ids in id order that pass the
registered exclusions (the ledger's exclusions, which refuse() appends); its other ids are its spares. A refused
listed person's place goes only to the next admitted spare of the same block, and of the same cell when the block
declares cell_keys. A block that runs out raises BlockStop (stop for review). A test block (r_run_test, r_run_once,
tool_test, release) without use_n has no spares. Its on_refusal entry says what a refusal does:
  "stop" (the default)  the block stops: BlockStop now and at every later use, until the coordinator reviews it;
  "retire"              the person is retired (U4 (a); R2d sets it for gen000-gen049): refuse() raises PersonRetired
                        once; from then on admitted() lists the other ids, check_use() refuses only that person, nobody
                        takes its place, and the block keeps working.
on_refusal is refused on a block with use_n, and at use on a block of any other kind. It does not freeze: a change
only switches a block between stopping and retiring, and never puts anyone on a list. split_guard only gives n, the
length of admitted(block); scaling the pass bars to shares (U4: 42 of 50 becomes ceil(0.84 n)) belongs to the R1
PREREG and its test runner. check_use() refuses refused and retired people and spares.
list_rule "pass_only" (amendment 2026-11-18e, the user's "Go with 17", 18 Nov; extended to R3a blocks by amendment
2026-11-19a, 19 Nov): an R3a block may carry it (the coordinator sets it in the ledger). Its list is then its first
use_n ids minus every refused id, with no replacements and no BlockStop: admitted() lists the people that passed,
check_use() refuses the refused people and every spare, refuse() records replacement None and returns None, and
replacement() answers None. A replacement recorded before the rule must itself be refused (nobody may hold a place
through it): fail closed.
list_rule "spares_then_pass_only" (amendment 2026-11-19a): an R3a block may carry it. Refusals take admitted
spares in order while spares remain, exactly as without a list_rule (and fail closed on any recorded mismatch); once no
admitted spare is left, further refusals record replacement None and return None instead of raising BlockStop, so
admitted() lists every non-refused listed person and passing replacement without stopping the block.
A p_test block takes neither use_n nor on_refusal (each refused at its uses). refuse() records a held-back face and
returns None: nobody takes its place, admitted() lists the other faces, check_use() refuses that face, and the block
keeps working, as a development block does.

Lists are fixed by the ledger. Each exclusion records the block's use_n and cell_keys at refusal time, the
person's cell, and who took its place (replacement; replacement_cell for a block with cell_keys). Each claim records
the block's use_n and cell_keys; a claim made before TS4 recorded neither, which counts as none. Since R2d-a a claim
also records the block's kind (a claim without one, made before, is not checked for it; an r3a block's claim must
have one). Every use replays the block's
exclusions and refuses with SplitGuardError (fail closed; never a silent re-derivation) when:
  - the block's use_n or cell_keys now differ from a recorded value. They freeze once a block has a refusal or a claim;
    a reserve block that refuses ahead freezes without them, so R2d assigns them first;
  - or the block's kind differs from the kind a claim recorded (a closed r3a block relabelled development, say, or an
    r3a_trn block relabelled r3a_eval), or a claim of an r3a block names another milestone than R3a;
  - or the cells given put a refused person in another cell, or derive another replacement than the recorded one.
Every load validates the ledger (validate()). A structural fault (overlapping blocks or seeds, an unknown split, an
index over its split's cap, a malformed entry) refuses every use. A fault between one block's exclusions or claims and
its current entry refuses only the uses of that block, and so does a fault of its kind (the P-test rules among them).

Who writes the ledger. The coordinator writes the block entries (ranges, kinds, use_n, cell_keys,
on_refusal: R2d). Exclusions are written only through refuse(), only for a reason in the closed EXCLUSION_REASONS
(adding one needs a reviewed ruling), and only by the registered screens' code paths (adult_screen: the G14 adult
screen; face_overlap: the G13a face check), run in a build or screen step the coordinator launches. Agents never write
the real ledger. Every exclusion is listed in the G16 report and reviewed by the coordinator. Entries are never removed.

refuse(pid, reason, source, cells=...) records the exclusion first. Then it does one of three things (TS6 builds on
this):
  replaced  returns the spare that takes the place. In gen050-gen349 with use_n 250, refuse('gen060', 'adult_screen',
            SRC) returns 'gen300', its first spare. A person who held no place (a spare, or a person of an open block
            or of a p_test block) returns None.
  retired   raises PersonRetired. With gen000-gen049 on_refusal "retire", refuse('gen007', 'adult_screen', SRC) retires
            gen007, and admitted('gen000-gen049') then lists the other 49.
  stopped   raises BlockStop. With gen000-gen049 on_refusal "stop" (today's ledger), refuse('gen007', ...) stops the
            block. A block with use_n stops when no admitted spare of the cell is left. The block stops for review.
PersonRetired and BlockStop are not SplitGuardErrors, so a loop that skips refused people still stops and reports. A
SplitGuardError from refuse() means nothing was written.

  python3 -I photoreal/split_guard.py --check dev042 --purpose dev
  python3 -I photoreal/split_guard.py --claim dev400-dev499 --test T1:v1 --milestone T1     (prints the run ID)
  python3 -I photoreal/split_guard.py --check dev450 --purpose test --test T1:v1 --run RUN
  python3 -I photoreal/split_guard.py --close dev400-dev499 --test T1:v1 --run RUN          (when T1:v1 reports)
  python3 -I photoreal/split_guard.py --check trn100007 --purpose train --block trn100000-trn199999
  python3 -I photoreal/split_guard.py --admitted gen050-gen349 [--cells CELLS.json]          (prints the list)
  python3 -I photoreal/split_guard.py --refuse gen123 --reason adult_screen --source SRC     (prints its replacement)
  python3 -I photoreal/split_guard.py --check pt042 --purpose test      (a P-test face: any test, any number of runs)
  python3 -I photoreal/split_guard.py --check dev30042 --purpose r3a_trn --test R3a:v1 --run RUN    (an R3a person)
A retirement or a stop exits 1, with PersonRetired or BlockStop.
"""
import argparse
import datetime
import fcntl
import hashlib
import json
import os
import re
import secrets

HERE = os.path.dirname(os.path.abspath(__file__))
LEDGER = os.environ.get('CHARGEN_LEDGER') or os.path.join(HERE, 'block_ledger.json')
SEED0 = {'battery': 7_000_000, 'gen': 8_000_000, 'trn': 9_000_000, 'dev': 9_500_000, 'pt': 20_000_000}
TRN_MAX = 500_000
PT_MAX = 100_000
# Index caps, k < INDEX_MAX[split]: the seed ranges SEED0[split] + [0, INDEX_MAX[split]) are pairwise disjoint.
INDEX_MAX = {'battery': 1_000_000, 'gen': 1_000_000, 'trn': TRN_MAX, 'dev': 500_000, 'pt': PT_MAX}
# R3a (R2d-a): four single-use kinds, each taking only the purpose of its own name, claimed by R3a
R3A_KINDS = ('r3a_trn', 'r3a_eval', 'r3a_test', 'r3a_dev')
R3A_MILESTONE = 'R3a'
PURPOSES = ('train', 'dev', 'test', 'release', 'r_run') + R3A_KINDS
SINGLE_USE = {'tool_test': 'test', 'release': 'release', 'r_run_once': 'r_run',
              **{k: k for k in R3A_KINDS}}                       # single-use kind -> its one purpose
FIXED_KINDS = ('r_run_test', 'r_run_once', 'tool_test', 'release')   # test sets: without use_n, no spares
# p_test, the P-test faces' test set, lists as an open block: never use_n (refused at use), and a refusal stops nothing
OPEN_KINDS = ('development', 'retired', 'training', 'p_test')        # without use_n: every admitted id, no stop
ON_REFUSAL = ('stop', 'retire')    # a test block without use_n: a refusal stops it (the default) or retires the person
LIST_RULES = ('pass_only', 'spares_then_pass_only')   # 18e / 19a: R3a blocks only; no BlockStop when short
LIST_RULE_KINDS = R3A_KINDS                           # only R3a blocks may set list_rule (never R2-R5 blocks)
# The registered exclusions, the only reasons refuse() takes (C6: the drop list is closed). Never a reward, a gain or
# an outcome, and never the review of one example (INT-12). A new reason is a reviewed change to this table.
EXCLUSION_REASONS = {
    'adult_screen': 'C16 / G14: the person failed the pre-registered adult screen',
    'face_overlap': 'G13a: the face is shared with a person of another block or with a library face',
}


class SplitGuardError(Exception):
    pass


class BlockStop(Exception):
    """A block stops for review: it ran out of admitted spares, or it has none and its on_refusal is "stop".
    Deliberately not a SplitGuardError, so a loop that skips refused people on SplitGuardError still stops."""


class PersonRetired(Exception):
    """refuse() retired a person from a test block whose on_refusal is "retire" (U4 (a)): the refusal is recorded,
    nobody takes its place, and the block keeps working without that person. Raised once, by that refuse() call.
    Neither a SplitGuardError nor a BlockStop, so the caller stops and reports it (TS6)."""


def parse_id(pid):
    """'dev042' -> ('dev', 42); 'dev1200' -> ('dev', 1200); 'trn000123' -> ('trn', 123); 'gen007' -> ('gen', 7);
    'pt042' -> ('pt', 42). A pt id is taken only in its canonical form, format_id('pt', k) with k below PT_MAX: one id
    per seed, so 'pt42', 'pt0042' and 'pt100000' are refused. The other splits still take ids without or with extra zero
    padding ('dev42' and 'dev0042' -> ('dev', 42)), and parse_id caps no index of theirs (seed_of does)."""
    m = re.fullmatch(r'(dev|trn|gen|battery|pt)(\d+)', str(pid))
    if not m:
        raise SplitGuardError(f'unknown person id {pid!r} (expected dev###, trn######, gen###, battery### or pt###)')
    split, digits = m.groups()
    # pt: exactly format_id's form, which refuses k >= PT_MAX; a string with more digits than PT_MAX is refused before
    # int(), which raises ValueError on a very long one
    if split == 'pt' and (len(digits) > len(str(PT_MAX)) or format_id(split, int(digits)) != m.group(0)):
        raise SplitGuardError(f'person id {pid!r} is not a canonical pt id (pt000 to {format_id("pt", PT_MAX - 1)}, '
                              'as format_id writes them: no missing or extra zero padding)')
    return split, int(digits)


def seed_of(split, k):
    """The person seed of index k in a split. Refuses an index at or over the split's cap, INDEX_MAX[split] (trn and
    dev 500,000, battery and gen 1,000,000, pt PT_MAX), whose seed could run into another split's seed range."""
    if split not in SEED0:
        raise SplitGuardError(f'unknown split {split!r}')
    k = int(k)
    if k < 0:
        raise SplitGuardError(f'negative index {k}')
    if k >= INDEX_MAX[split]:
        raise SplitGuardError(f'{split} index {k:,} >= {INDEX_MAX[split]:,}: its seed {SEED0[split] + k:,} would leave '
                              f'the {split} seed range ({SEED0[split]:,} + k, k < {INDEX_MAX[split]:,}) and could run '
                              "into another split's")
    return SEED0[split] + k


def check_seed(pid, seed):
    split, k = parse_id(pid)
    want = seed_of(split, k)
    if int(seed) != want:
        raise SplitGuardError(f'{pid}: seed {seed} is not the split seed {want} ({split} base + {k})')
    return want


def _load(path):
    with open(path) as f:
        return validate(json.load(f))


def block_of(pid, ledger=None):
    split, k = parse_id(pid)
    led = ledger if ledger is not None else _load(LEDGER)
    for b in led['blocks']:
        if b['split'] == split and b['lo'] <= k <= b['hi']:
            return b
    return None


def claims(ledger, block):
    return [u for u in ledger.get('uses', []) if u['block'] == block]


def _run_hash(run):
    return hashlib.sha256(str(run).encode()).hexdigest()


def _check_claim(c, where, test, run):
    """The claim of a single-use block against the test name and run ID of a use (or a close)."""
    if c['test'] != test:
        raise SplitGuardError(f'{where} was already used by {c["test"]!r}; a second use by {test!r} is refused')
    if not run:
        raise SplitGuardError(f'{where} needs the run ID that claim() gave {test!r}')
    if c.get('run_sha256') != _run_hash(run):
        raise SplitGuardError(f'{where}: run ID {run!r} is not the run that claimed it for {test!r}; '
                              'a new run of the test is refused')
    if c.get('closed'):
        raise SplitGuardError(f'{where}: {test!r} reported on {c["closed"]} and closed its claim; every later use is '
                              'refused')


def check_use(pid, purpose, test=None, ledger_path=None, run=None, *, block=None, cells=None):
    """The split guard. Returns the person's block (or None for a trn person outside every block) or raises
    SplitGuardError; raises BlockStop when the person's block has stopped. A single-use block (tool_test, release,
    r_run_once, the r3a kinds) also needs its own purpose, the claiming test's name and the run ID claim() returned. An
    r3a block (R3a people, dev ids) takes only the purpose of its kind's name, which no other block takes. A p_test
    block (P-test faces, pt ids) takes purpose test only, from any test and any number of runs, with no claim.
    block=NAME: the person must be in that ledger block (the SFT or the RL trn block, say); a block the ledger does not
    declare is refused. Refused and retired people and spares are refused; a block with cell_keys needs cells (see
    admitted)."""
    if purpose not in PURPOSES:
        raise SplitGuardError(f'unknown purpose {purpose!r}; choose from {PURPOSES}')
    split, k = parse_id(pid)
    seed_of(split, k)                                     # range checks: k below its split's cap (INDEX_MAX)
    led = _load(ledger_path or LEDGER)
    b = block_of(pid, led)
    if block is not None:
        want = _named(led, block)['block']
        if b is None or b['block'] != want:
            raise SplitGuardError(f'{pid}: not in {want} (it is in {b["block"] if b else "no ledger block"})')
    if split == 'trn':
        if purpose not in ('train', 'dev'):
            raise SplitGuardError(f'{pid}: trn people are for training and development rounds, not {purpose}')
        if b is None and cells is None:
            return b
        _usable_trn(pid, b)
    elif b is None:
        raise SplitGuardError(f'{pid}: in no ledger block; add the block to the ledger first')
    elif b['kind'] == 'r_run_test':
        if purpose != 'r_run':
            raise SplitGuardError(f'{pid}: {b["block"]} is the R-run test set; never used for {purpose}')
    elif b['kind'] == 'development':
        if purpose != 'dev':
            raise SplitGuardError(f'{pid}: {b["block"]} is for development rounds only, not {purpose}')
    elif b['kind'] == 'retired':
        if purpose != 'dev':
            raise SplitGuardError(f'{pid}: {b["block"]} is retired from testing (used as a test three times)')
    elif b['kind'] == 'p_test':
        if purpose != 'test':
            raise SplitGuardError(f'{pid}: {b["block"]} is a P-test block: purpose test only (any test, any number of '
                                  f'runs), never {purpose}')
    elif b['kind'] == 'reserve':
        raise SplitGuardError(f'{pid}: {b["block"]} is reserve; assign it in the ledger before any use')
    elif b['kind'] in SINGLE_USE:
        kind = b['kind']
        if purpose != SINGLE_USE[kind]:
            raise SplitGuardError(f'{pid}: {b["block"]} is a single-use {kind} block; only its own test may use it, '
                                  f'with purpose {SINGLE_USE[kind]!r} (not {purpose!r})')
        if not test:
            raise SplitGuardError(f'{pid}: {b["block"]} needs the name of the test that claimed it')
        c = claims(led, b['block'])
        if not c:
            raise SplitGuardError(f'{pid}: {b["block"]} has not been claimed; claim it for {test!r} first')
        _check_claim(c[0], f'{pid}: {b["block"]}', test, run)
    else:
        raise SplitGuardError(f'{pid}: unknown block kind {b["kind"]!r}')
    _check_listed(led, b, pid, k, cells)
    return b


def claim(block, test, milestone, note='', ledger_path=None):
    """Record that `test` uses a single-use block (tool_test, release, r_run_once, or an r3a kind, which only
    milestone R3a claims). Refuses a second claim of the same block. Returns the ledger entry plus 'run', the run ID
    every use must give; the ledger keeps only its SHA-256, so keep it from this return value. The entry records the
    block's use_n, cell_keys and kind, which then freeze."""
    path = ledger_path or LEDGER
    with open(path, 'r+') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        led = validate(json.load(f))
        b = next((x for x in led['blocks'] if x['block'] == block), None)
        if b is None:
            raise SplitGuardError(f'unknown block {block!r}')
        if b['kind'] not in SINGLE_USE:
            raise SplitGuardError(f'{block} is a {b["kind"]} block; only single-use blocks ({", ".join(SINGLE_USE)}) '
                                  'are claimed')
        if b.get('assigned_to') and b['assigned_to'] != milestone:
            raise SplitGuardError(f'{block} is assigned to {b["assigned_to"]}, not {milestone}')
        c = claims(led, block)
        if c:
            raise SplitGuardError(f'{block} was already used by {c[0]["test"]!r} ({c[0]["date"]}); a second use is refused')
        if not test:
            raise SplitGuardError(f'claiming {block} needs the name of the test')
        _block_rules(led, b)
        run = secrets.token_hex(6)
        led.setdefault('uses', []).append({'block': block, 'test': test, 'milestone': milestone, 'note': note,
                                           'date': _now(), 'run_sha256': _run_hash(run), 'closed': None,
                                           'use_n': b.get('use_n'), 'cell_keys': _keys_copy(b), 'kind': b['kind']})
        _write(f, led)
    return dict(led['uses'][-1], run=run)


def close(block, test, run, note='', ledger_path=None):
    """Record that the claiming run of `test` has reported. From then on check_use() refuses every use of the block.
    A close only tightens the guard, so a fault of the block's own exclusions or claims does not refuse it; a
    structural ledger fault does."""
    path = ledger_path or LEDGER
    with open(path, 'r+') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        led = validate(json.load(f))
        c = claims(led, block)
        if not c:
            raise SplitGuardError(f'{block} has no claim to close')
        _check_claim(c[0], block, test, run)
        c[0]['closed'] = _now()
        c[0]['close_note'] = note
        _write(f, led)
    return c[0]


# ---- lists, spares and refusals (R2 plan v2 section 3 H1, block rules; package TS4) ----

def format_id(split, k):
    """('trn', 123) -> 'trn000123'; ('gen', 50) -> 'gen050'; ('dev', 1200) -> 'dev1200'; ('pt', 7) -> 'pt007': the
    canonical person id. A pt index must be an int in 0..PT_MAX - 1, so every pt id names a seed and parses back."""
    if split not in SEED0:
        raise SplitGuardError(f'unknown split {split!r}')
    if split == 'pt' and not (_is_int(k) and 0 <= k < PT_MAX):
        raise SplitGuardError(f'pt index {k!r} is not an int in 0..{PT_MAX - 1:,}')
    return f'{split}{int(k):0{6 if split == "trn" else 3}d}'


def _is_int(x):
    return isinstance(x, int) and not isinstance(x, bool)


def _keys_ok(keys):
    """cell_keys: a non-empty list of distinct non-empty names."""
    return (isinstance(keys, list) and bool(keys) and all(isinstance(x, str) and x for x in keys)
            and len(set(keys)) == len(keys))


def _keys_copy(b):
    return None if b.get('cell_keys') is None else list(b['cell_keys'])


def validate(led):
    """Refuse a malformed ledger (SplitGuardError), so a hand edit cannot loosen the guard; returns it unchanged.
    Blocks: unique names '<first id>-<last id>' in canonical ids that match split, lo and hi; 0 <= lo <= hi below the
    split's cap (INDEX_MAX); no two blocks of a split overlap, and no two blocks of different splits share a seed; use_n
    an integer in 1..size; cell_keys distinct names, only with use_n; on_refusal "stop" or "retire", only without use_n.
    Uses: entries that name a block. Exclusions: a canonical id inside the block it names, refused once, for a
    registered reason, with a source, and the fields refuse() records (_recorded_ok). These faults are structural: each
    refuses every use. Kinds (the P-test rules among them), and each block's exclusions and claims against its current
    entry (the freeze, the cells, the recorded replacements), are checked only at the uses of that block (_block_rules,
    _replay)."""
    if not isinstance(led, dict) or not isinstance(led.get('blocks'), list):
        raise SplitGuardError('ledger: no blocks list')
    if not isinstance(led.get('uses', []), list) or not isinstance(led.get('exclusions', []), list):
        raise SplitGuardError('ledger: uses and exclusions must be lists')
    names, spans = {}, {}
    for b in led['blocks']:
        name = b.get('block') if isinstance(b, dict) else None
        if not isinstance(name, str) or name in names:
            raise SplitGuardError(f'ledger: block name {name!r} is missing or repeated')
        split, lo, hi, use_n, keys = (b.get(x) for x in ('split', 'lo', 'hi', 'use_n', 'cell_keys'))
        if split not in SEED0 or not (_is_int(lo) and _is_int(hi)) or not 0 <= lo <= hi:
            raise SplitGuardError(f'ledger block {name}: split {split!r}, lo {lo!r}, hi {hi!r} are not a split and '
                                  '0 <= lo <= hi')
        if hi >= INDEX_MAX[split]:
            raise SplitGuardError(f'ledger block {name}: {split} index {hi} >= {INDEX_MAX[split]:,}, the {split} cap')
        if name != f'{format_id(split, lo)}-{format_id(split, hi)}':
            raise SplitGuardError(f'ledger block {name}: the name must be {format_id(split, lo)}-{format_id(split, hi)}')
        if not isinstance(b.get('kind'), str):
            raise SplitGuardError(f'ledger block {name}: no kind')
        if use_n is not None and not (_is_int(use_n) and 1 <= use_n <= hi - lo + 1):
            raise SplitGuardError(f'ledger block {name}: use_n {use_n!r} is not an integer in 1..{hi - lo + 1}')
        if keys is not None and (use_n is None or not _keys_ok(keys)):
            raise SplitGuardError(f'ledger block {name}: cell_keys {keys!r} must be distinct names, on a block with use_n')
        rule = b.get('list_rule')
        if rule is not None and (rule not in LIST_RULES or use_n is None):
            raise SplitGuardError(f'ledger block {name}: list_rule {rule!r} must be one of {LIST_RULES}, on a block '
                                  'with use_n')
        on = b.get('on_refusal')
        if on is not None and (on not in ON_REFUSAL or use_n is not None):
            raise SplitGuardError(f'ledger block {name}: on_refusal {on!r} must be one of {ON_REFUSAL}, on a block '
                                  'without use_n')
        names[name] = b
        spans.setdefault(split, []).append((lo, hi, name))
    for sp in spans.values():
        sp.sort()
        for (_, hi1, n1), (lo2, _, n2) in zip(sp, sp[1:]):
            if lo2 <= hi1:
                raise SplitGuardError(f'ledger: blocks {n1} and {n2} overlap')
    # seeds: the caps keep the splits' ranges apart, and this refuses any shared seed all the same (blocks of one split
    # were checked above, so an overlap here is between two splits)
    seeds = sorted((SEED0[b['split']] + b['lo'], SEED0[b['split']] + b['hi'], b['block']) for b in led['blocks'])
    for (_, hi1, n1), (lo2, _, n2) in zip(seeds, seeds[1:]):
        if lo2 <= hi1:
            raise SplitGuardError(f'ledger: blocks {n1} and {n2} overlap in seed space (both hold seed {lo2:,})')
    for u in led.get('uses', []):
        if not isinstance(u, dict) or not isinstance(u.get('block'), str):
            raise SplitGuardError(f'ledger use {u!r}: not an entry that names its block')
    seen = set()
    for e in led.get('exclusions', []):
        pid = e.get('pid') if isinstance(e, dict) else None
        split, k = parse_id(pid)
        b = names.get(e.get('block'))
        if pid != format_id(split, k) or b is None or b['split'] != split or not b['lo'] <= k <= b['hi']:
            raise SplitGuardError(f'ledger exclusion {pid!r}: not a canonical id inside its block {e.get("block")!r}')
        if (split, k) in seen:
            raise SplitGuardError(f'ledger exclusion {pid}: refused twice')
        seen.add((split, k))
        if e.get('reason') not in EXCLUSION_REASONS:
            raise SplitGuardError(f'ledger exclusion {pid}: reason {e.get("reason")!r} is not registered')
        if not isinstance(e.get('source'), str) or not e['source'].strip():
            raise SplitGuardError(f'ledger exclusion {pid}: no source')
        _recorded_ok(e, b, pid, k)
    return led


def _recorded_ok(e, b, pid, k):
    """The fields refuse() records, as one consistent entry: use_n and cell_keys as they were then; a cell over
    exactly those cell_keys (none without them); replacement, none or another canonical id of the block; and
    replacement_cell, equal to the cell when both a replacement and cell_keys were recorded (same-cell replacement),
    none otherwise. Whether they agree with the block's current entry is checked at its uses (_block_rules, _replay)."""
    if any(x not in e for x in ('use_n', 'cell_keys', 'replacement')):
        raise SplitGuardError(f'ledger exclusion {pid}: use_n, cell_keys and replacement must be recorded (refuse() '
                              'records them)')
    use_n, keys, rep = e['use_n'], e['cell_keys'], e['replacement']
    if (use_n is not None and not _is_int(use_n)) or (keys is not None and not _keys_ok(keys)):
        raise SplitGuardError(f'ledger exclusion {pid}: the recorded use_n {use_n!r} or cell_keys {keys!r} is '
                              'malformed')
    if keys is None:
        if e.get('cell') is not None or e.get('replacement_cell') is not None:
            raise SplitGuardError(f'ledger exclusion {pid}: a cell recorded without cell_keys')
    else:
        if not isinstance(e.get('cell'), dict) or sorted(e['cell']) != sorted(keys):
            raise SplitGuardError(f'ledger exclusion {pid}: its cell must be recorded over its cell_keys {keys}')
        _cell_tuple(keys, e['cell'], pid)
    if rep is None:
        if e.get('replacement_cell') is not None:
            raise SplitGuardError(f'ledger exclusion {pid}: a replacement_cell without a replacement')
        return
    rsplit, rk = parse_id(rep)
    if rep != format_id(rsplit, rk) or rsplit != b['split'] or not b['lo'] <= rk <= b['hi'] or rk == k:
        raise SplitGuardError(f'ledger exclusion {pid}: replacement {rep!r} is not another canonical id of '
                              f'{b["block"]}')
    if keys is not None and e.get('replacement_cell') != e['cell']:
        raise SplitGuardError(f'ledger exclusion {pid}: replacement_cell {e.get("replacement_cell")!r} must be its '
                              f'cell {e["cell"]} (a place is filled from the same cell)')


def _named(led, name):
    for b in led['blocks']:
        if b['block'] == name:
            return b
    raise SplitGuardError(f'block {name!r} is not declared in the ledger (the coordinator adds blocks)')


def _exclusions(led, b):
    """The registered exclusions inside block b: {index: entry}."""
    return {parse_id(e['pid'])[1]: e for e in led.get('exclusions', []) if e['block'] == b['block']}


def _usable_trn(pid, b):
    if b is None:
        raise SplitGuardError(f'{pid}: in no ledger block, so no cells apply')
    if b['kind'] == 'reserve':
        raise SplitGuardError(f'{pid}: {b["block"]} is reserve; assign it in the ledger before any use')
    if b['kind'] != 'training':
        raise SplitGuardError(f'{pid}: {b["block"]} is a {b["kind"]} block; a trn block is training or reserve')


def _listable(b):
    """admitted() takes every known kind but reserve; a trn block must be a training block."""
    kind = b['kind']
    if kind == 'reserve':
        raise SplitGuardError(f'{b["block"]} is reserve; assign it in the ledger before any use')
    if kind not in FIXED_KINDS + OPEN_KINDS + R3A_KINDS or (kind == 'training') != (b['split'] == 'trn'):
        raise SplitGuardError(f'{b["block"]}: block kind {kind!r} has no list (a trn block is training or reserve)')


def _retires(b):
    """A test block without use_n whose on_refusal is "retire": a refusal retires the person (U4 (a))."""
    return b.get('use_n') is None and b['kind'] in FIXED_KINDS and b.get('on_refusal') == 'retire'


def _block_rules(led, b):
    """Block b against its own entry, its exclusions and its claims, checked at every use of b and only there (F4):
    the P-test rules (a pt block is a p_test block and a p_test block a pt block; a p_test block has no use_n, so no
    spares, and no claim), on_refusal only on a test block (kinds are checked at use), and the freeze: b's current
    use_n and cell_keys must be those each of its exclusions and claims recorded (a claim made before TS4 recorded
    neither: none), and its kind the one each claim recorded (a claim made before R2d-a recorded none: not checked);
    an r3a block also: dev ids, use_n, no cell_keys, assigned to R3a, and claimed only by milestone R3a, each claim
    with its kind (_r3a_rules)."""
    if (b['split'] == 'pt') != (b['kind'] == 'p_test'):
        raise SplitGuardError(f'{b["block"]}: a {b["kind"]} block of {b["split"]} ids; pt ids (the P-test faces) are '
                              'only in p_test blocks, and a p_test block holds only pt ids')
    if b['kind'] == 'p_test' and b.get('use_n') is not None:
        raise SplitGuardError(f'{b["block"]}: a p_test block has no use_n and no spares (a held-back face is not '
                              f'replaced), not use_n {b["use_n"]!r}')
    if b['kind'] == 'p_test' and claims(led, b['block']):
        raise SplitGuardError(f'{b["block"]}: a p_test block is never claimed (any number of runs), but the ledger '
                              'records a claim of it: stop for the coordinator')
    for u in claims(led, b['block']):
        if 'kind' in u and u['kind'] != b['kind']:
            raise SplitGuardError(f'{b["block"]}: claimed by {u.get("test")!r} as a {u["kind"]!r} block, but the ledger '
                                  f'now says {b["kind"]!r}; the kind freezes once a block is claimed: stop for the '
                                  'coordinator')
    if b['kind'] in R3A_KINDS:
        _r3a_rules(led, b)
    if b.get('list_rule') is not None and b['kind'] not in LIST_RULE_KINDS:
        raise SplitGuardError(f'{b["block"]}: list_rule applies to an R3a block ({", ".join(LIST_RULE_KINDS)}; '
                              f'amendments 2026-11-18e and 2026-11-19a), not to a {b["kind"]} block')
    if b.get('on_refusal') is not None and b['kind'] not in FIXED_KINDS:
        raise SplitGuardError(f'{b["block"]}: on_refusal applies to a test block ({", ".join(FIXED_KINDS)}) without '
                              f'use_n, not to a {b["kind"]} block')
    now = (b.get('use_n'), b.get('cell_keys'))
    recs = [(e['pid'], e['use_n'], e['cell_keys']) for e in led.get('exclusions', []) if e['block'] == b['block']]
    recs += [(f'the claim by {u.get("test")!r}', u.get('use_n'), u.get('cell_keys')) for u in claims(led, b['block'])]
    for who, use_n, keys in recs:
        if (use_n, keys) != now:
            raise SplitGuardError(f'{b["block"]}: use_n {now[0]!r} and cell_keys {now[1]!r} differ from those recorded '
                                  f'with {who} (use_n {use_n!r}, cell_keys {keys!r}); they freeze once a block has a '
                                  'refusal or a claim (R2): stop for the coordinator')


def _r3a_rules(led, b):
    """An r3a block: dev ids only, use_n declared (its spares are explicit), no cell_keys (one pooled
    draw, label-free), assigned to R3a, and every claim of it recorded by milestone R3a with the block's kind (claim()
    checks assigned_to and writes the kind; a hand-written claim is checked here)."""
    name = b['block']
    if b['split'] != 'dev':
        raise SplitGuardError(f'{name}: an {b["kind"]} block holds only dev ids, not {b["split"]} ids')
    if b.get('use_n') is None:
        raise SplitGuardError(f'{name}: an {b["kind"]} block declares use_n (its list; the other ids are its spares)')
    if b.get('cell_keys') is not None:
        raise SplitGuardError(f'{name}: an {b["kind"]} block has no cell_keys (R-1: one pooled draw, label-free)')
    if b.get('assigned_to') != R3A_MILESTONE:
        raise SplitGuardError(f'{name}: an {b["kind"]} block is assigned to {R3A_MILESTONE}, not '
                              f'{b.get("assigned_to")!r}')
    for u in claims(led, name):
        if u.get('milestone') != R3A_MILESTONE:
            raise SplitGuardError(f'{name}: an {b["kind"]} block is claimed only by milestone {R3A_MILESTONE}, but the '
                                  f'ledger records a claim by {u.get("test")!r} for milestone {u.get("milestone")!r}: '
                                  'stop for the coordinator')
        if 'kind' not in u:
            raise SplitGuardError(f'{name}: an r3a block\'s claim records its kind (claim() writes it), but the claim '
                                  f'by {u.get("test")!r} has none: stop for the coordinator')


def _cell_tuple(keys, cell, pid):
    if not isinstance(cell, dict) or any(x not in cell for x in keys):
        raise SplitGuardError(f'{pid}: a cell is a dict holding {keys}, not {cell!r}')
    vals = tuple(cell[x] for x in keys)
    if not all(isinstance(v, (str, int)) and not isinstance(v, bool) for v in vals):
        raise SplitGuardError(f'{pid}: cell values are strings or integers, not {cell!r}')
    return vals


def _cells(b, cells):
    """index -> cell (a tuple in cell_keys order) for a block with cell_keys, or None for a block without them.
    cells is a dict {canonical person id: cell} or a function person id -> cell; a cell is a dict holding every key in
    cell_keys (other keys are ignored), with str or int values. It must cover every id the list needs: the refused
    people of the block and the spares scanned for their places. The ledger records the cells of the refused people
    and of the spares that took their places, so cells that disagree refuse every use of the block (fail closed)."""
    keys = b.get('cell_keys')
    if not keys:
        if cells is not None:
            raise SplitGuardError(f'{b["block"]} declares no cell_keys, so its list does not depend on cells; give none')
        return None
    if cells is None:
        raise SplitGuardError(f'{b["block"]} declares cell_keys {keys}: give cells (person id -> cell)')
    if isinstance(cells, dict):
        def get(pid):
            if pid not in cells:
                raise SplitGuardError(f'cells give no cell for {pid} (keys are canonical ids, as admitted() prints them)')
            return cells[pid]
    elif callable(cells):
        get = cells
    else:
        raise SplitGuardError('cells must be a dict {person id: cell} or a function person id -> cell')
    memo = {}

    def cell_of(k):
        if k not in memo:
            pid = format_id(b['split'], k)
            memo[k] = _cell_tuple(keys, get(pid), pid)
        return memo[k]
    return cell_of


def _replay(led, b, cell_of, new=None):
    """Block b's list, rebuilt from its first use_n ids by replaying its exclusions in ledger order: a refused listed
    id hands its place to the next admitted spare of its cell (one cell when cell_of is None), found from a pointer per
    cell that only moves forward, so no place ever leaves the block. First _block_rules; then each exclusion's
    recorded cell and replacement must be the ones the cells given and the ledger derive (all but `new`, the entry
    refuse() is adding), or SplitGuardError. Returns (listed, taken, stop): the listed indices (None for an open block
    or a retiring one, which lists every admitted id); refused index -> the index that took its place (None when
    nobody did); and why the block cannot fill its list (None when it can). The final list is each cell's first
    admitted ids in id order, as many as the cell has among the first use_n ids."""
    _block_rules(led, b)
    name, lo, hi, use_n = b['block'], b['lo'], b['hi'], b.get('use_n')
    order = [(parse_id(e['pid'])[1], e) for e in led.get('exclusions', []) if e['block'] == name]
    if cell_of is not None:
        for k, e in order:
            if cell_of(k) != _cell_tuple(b['cell_keys'], e['cell'], e['pid']):
                raise SplitGuardError(f'{e["pid"]}: the cells given now put it outside the cell recorded when it was '
                                      f'refused ({e["cell"]})')

    def took(e, j):                     # the place as derived must be the place recorded (R2: never re-derive)
        want = None if j is None else format_id(b['split'], j)
        if e is not new and e['replacement'] != want:
            raise SplitGuardError(f'{e["pid"]}: the ledger records {e["replacement"]!r} in its place, but the cells '
                                  f'given now and the ledger put {want!r} there; fail closed: give the cells of its '
                                  'refusal, or stop for the coordinator')
        return j

    if use_n is None and (b['kind'] not in FIXED_KINDS or _retires(b)):
        return None, {k: took(e, None) for k, e in order}, None
    if b.get('list_rule') == 'pass_only':           # 18e: the first use_n ids that passed; nobody takes a place
        refused = {format_id(b['split'], k) for k, _e in order}
        for k, e in order:                          # at a use; refuse() (new) may still be refusing such a holder
            if new is None and e['replacement'] is not None and e['replacement'] not in refused:
                raise SplitGuardError(f'{e["pid"]}: the ledger records {e["replacement"]!r} in its place, but under '
                                      'list_rule pass_only nobody holds a place and that person is not refused: fail '
                                      'closed, stop for the coordinator')
        return set(range(lo, lo + use_n)) - {k for k, _e in order}, {k: None for k, _e in order}, None
    n = hi - lo + 1 if use_n is None else use_n
    listed, gone, nxt, taken = set(range(lo, lo + n)), set(), {}, {}
    for k, e in order:
        gone.add(k)
        if k not in listed:
            taken[k] = took(e, None)
            continue
        listed.discard(k)
        c = cell_of(k) if cell_of else None
        j = nxt.get(c, lo + n)
        while j <= hi and (j in gone or (cell_of is not None and cell_of(j) != c)):
            j += 1
        if j > hi:
            took(e, None)
            if b.get('list_rule') == 'spares_then_pass_only':     # 19a: spares exhausted; keep going with no BlockStop
                taken[k] = None
                continue
            if use_n is None:
                why = (f'{name} is a test block ({b["kind"]}) without use_n whose on_refusal is "stop", so it has no '
                       'spares')
                if (b['split'], lo) == ('gen', 0):
                    why += ' (U4 (a): with on_refusal "retire", which R2d sets, the person is retired instead)'
            else:
                why = f'{name} ran out: no admitted spare is left' + (
                    f' in cell {dict(zip(b["cell_keys"], c))}' if cell_of else '')
            return listed, taken, (f'{why}; {e["pid"]} ({e["reason"]}) has no replacement, and no replacement leaves '
                                   'its block: stop for review')
        listed.add(j)
        taken[k] = took(e, j)
        nxt[c] = j + 1
    return listed, taken, None


def _check_listed(led, b, pid, k, cells):
    """A use inside block b: BlockStop when the block has stopped; refused and retired people and spares are
    refused."""
    listed, taken, stop = _replay(led, b, _cells(b, cells))
    if stop:
        raise BlockStop(f'{pid}: {stop}')
    if k in taken:
        e = _exclusions(led, b)[k]
        what = f'retired from {b["block"]}, and nobody takes its place (U4 (a))' if _retires(b) else 'refused'
        raise SplitGuardError(f'{pid}: {what} ({e["reason"]}; {e["source"]}; {e.get("date")})')
    if listed is not None and k not in listed:
        raise SplitGuardError(f'{pid}: a spare of {b["block"]}, whose list is its first {b.get("use_n")} admitted ids; '
                              + ('under list_rule pass_only no spare enters the list (amendment 2026-11-18e)'
                                 if b.get('list_rule') == 'pass_only' else
                                 'a spare enters the list only in the place of a refused person'))


def admitted(block, cells=None, ledger_path=None):
    """The block's list as canonical person ids in id order: its first use_n ids in id order that pass the registered
    exclusions, each refused listed id replaced by the next admitted spare of the block (of its cell, when the block
    declares cell_keys: then cells is needed, see _cells). A test block without use_n lists all its ids (all but its
    retired people under on_refusal "retire": n is the length of this list); a development or training block without
    use_n, and a p_test block, lists every admitted id. Raises BlockStop when the block cannot fill its list."""
    led = _load(ledger_path or LEDGER)
    b = _named(led, block)
    _listable(b)
    listed, taken, stop = _replay(led, b, _cells(b, cells))
    if stop:
        raise BlockStop(stop)
    if listed is None:
        listed = [k for k in range(b['lo'], b['hi'] + 1) if k not in taken]
    return [format_id(b['split'], k) for k in sorted(listed)]


def replacement(pid, cells=None, ledger_path=None):
    """Who holds a refused person's place now: the spare that took it, or that one's replacement if it was refused in
    its turn. None when nobody took its place (a spare, a person of an open block, or a retired person). Raises
    SplitGuardError when the person has not been refused (or its block has a fault), and BlockStop when its block has
    stopped."""
    split, k = parse_id(pid)
    led = _load(ledger_path or LEDGER)
    b = block_of(pid, led)
    if b is None or k not in _exclusions(led, b):
        raise SplitGuardError(f'{pid} has not been refused; refuse() registers a refusal')
    listed, taken, stop = _replay(led, b, _cells(b, cells))
    if stop:
        raise BlockStop(f'{pid}: {stop}')
    j = taken[k]
    while j in taken:                                     # its replacement was refused in turn
        j = taken[j]
    return None if j is None else format_id(split, j)


def refuse(pid, reason, source, *, cells=None, note='', ledger_path=None):
    """Register a refused person: a registered exclusion (reason from EXCLUSION_REASONS; source names the check, its
    run and its record), recorded with the block's use_n and cell_keys, the person's cell and who takes its place.
    Returns who takes its place: the next admitted spare of its block, and of its cell when the block declares
    cell_keys; None when the person held no place (a spare, or a person of an open block). After recording the
    refusal, raises PersonRetired when the block retires the person (a test block without use_n whose on_refusal is
    "retire", as R2d sets for gen000-gen049 under U4 (a)), and BlockStop when no spare is left, or when the block has
    none and its on_refusal is "stop" (the default). Nothing is written when it raises SplitGuardError. Entries are
    never removed. The module docstring gives an example of each outcome. A p_test block lists as an open block: a
    held-back P-test face returns None, and nobody takes its place."""
    if reason not in EXCLUSION_REASONS:
        raise SplitGuardError(f'refusal reason {reason!r} is not registered; choose from {sorted(EXCLUSION_REASONS)}')
    if not isinstance(source, str) or not source.strip():
        raise SplitGuardError('a refusal needs its source: the check, its run and its record')
    split, k = parse_id(pid)
    seed_of(split, k)
    pid = format_id(split, k)
    with open(ledger_path or LEDGER, 'r+') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        led = validate(json.load(f))
        b = block_of(pid, led)
        if b is None:
            raise SplitGuardError(f'{pid}: in no ledger block; a refused person is replaced inside its block, so the '
                                  'block must be in the ledger first')
        if b['kind'] != 'reserve':
            _listable(b)                                      # a kind with a list (a reserve block may refuse ahead)
        if k in _exclusions(led, b):
            raise SplitGuardError(f'{pid} was already refused')
        done = [u for u in claims(led, b['block']) if u.get('closed')]
        if done:
            raise SplitGuardError(f'{pid}: {done[0]["test"]!r} closed its claim of {b["block"]} on {done[0]["closed"]}; '
                                  'its list is final')
        cell_of = _cells(b, cells)
        entry = {'pid': pid, 'block': b['block'], 'reason': reason, 'source': source, 'note': note, 'date': _now()}
        if cell_of is not None:
            entry['cell'] = dict(zip(b['cell_keys'], cell_of(k)))
        entry.update(use_n=b.get('use_n'), cell_keys=_keys_copy(b), replacement=None)
        led.setdefault('exclusions', []).append(entry)
        listed, taken, stop = _replay(led, b, cell_of, new=entry)   # a SplitGuardError here writes nothing
        j = None if stop else taken[k]
        if j is not None:
            entry['replacement'] = format_id(split, j)
            if cell_of is not None:
                entry['replacement_cell'] = dict(zip(b['cell_keys'], cell_of(j)))
        validate(led)
        _write(f, led)
    if stop:
        raise BlockStop(f'{pid} refused ({reason}) and recorded; {stop}')
    if _retires(b):
        raise PersonRetired(f'{pid} refused ({reason}) and recorded: retired from {b["block"]}, and nobody takes its '
                            f'place (U4 (a)); its list now holds {b["hi"] - b["lo"] + 1 - len(taken)} ids. Stop and '
                            'report.')
    return None if j is None else format_id(split, j)


def _write(f, led):
    f.seek(0)
    json.dump(led, f, indent=1)
    f.truncate()


def _now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')


def main(argv=None):
    ap = argparse.ArgumentParser(description='The split guard and the block ledger (see the module docstring).')
    ap.add_argument('--check')
    ap.add_argument('--purpose', default='dev')
    ap.add_argument('--test')
    ap.add_argument('--run', help='the run ID claim() printed (uses and close of single-use blocks)')
    ap.add_argument('--block', help='with --check: the person must be in this ledger block (the SFT or RL trn block)')
    ap.add_argument('--cells', help='JSON file {person id: cell}, for a block that declares cell_keys')
    ap.add_argument('--claim')
    ap.add_argument('--close', help='block whose claim to close when its test reports')
    ap.add_argument('--milestone')
    ap.add_argument('--admitted', metavar='BLOCK', help="print the block's list")
    ap.add_argument('--refuse', metavar='PID', help='register a refused person (--reason, --source); prints who takes '
                                                    'its place')
    ap.add_argument('--reason', choices=sorted(EXCLUSION_REASONS))
    ap.add_argument('--source')
    ap.add_argument('--note', default='')
    ap.add_argument('--replacement', metavar='PID', help="print who holds a refused person's place now")
    ap.add_argument('--ledger')
    a = ap.parse_args(argv)
    cells = None
    if a.cells:
        with open(a.cells) as f:
            cells = json.load(f)
    if a.check:
        b = check_use(a.check, a.purpose, a.test, a.ledger, run=a.run, block=a.block, cells=cells)
        print('OK', a.check, a.purpose, (b or {}).get('block'))
    if a.admitted:
        ids = admitted(a.admitted, cells=cells, ledger_path=a.ledger)
        print(json.dumps({'block': a.admitted, 'n': len(ids), 'ids': ids}))
    if a.refuse:
        print('REFUSED', a.refuse, 'place ->', refuse(a.refuse, a.reason, a.source, cells=cells, note=a.note,
                                                      ledger_path=a.ledger))
    if a.replacement:
        print('PLACE', a.replacement, '->', replacement(a.replacement, cells=cells, ledger_path=a.ledger))
    if a.claim:
        c = claim(a.claim, a.test, a.milestone, ledger_path=a.ledger)
        print('CLAIMED', c)
        print(f'run ID {c["run"]}: every use of {a.claim} needs --test {a.test} --run {c["run"]}; it is not stored '
              'in the ledger, so keep it')
    if a.close:
        print('CLOSED', close(a.close, a.test, a.run, ledger_path=a.ledger))


if __name__ == '__main__':
    main()
