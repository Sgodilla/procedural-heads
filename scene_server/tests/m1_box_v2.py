"""M1 box script v2 (laptop side), chargen P8, 16 Nov 2026. The rules and numbers are in
scene_server/tests/PREREG_m1_box_v2.md; until that PREREG is registered (PREREG_SHA256 below), stage, create and push
refuse.

Rulings (R2_RULINGS_2026-11-14.md):
  - 15:24 (h): a new M1 box script with its own PREREG. m1_box.py (amendment A1's script) never runs again.
    This script excludes DiffLocks by construction: OWN_STYLES are the 10 styles that styles2.json marks coil or p1.
  - P2 Q32 and the P2 review's 9(a)-(c): serverlib/data/ ships through an explicit allowlist (SERVERLIB_DATA), and
    the box checks every sha. h3_shadow_assignments.json and the list files never leave the laptop. No HDRI image
    ships; HDRI-derived files ship only as the env part below (the coordinator's ruling of 17 Nov).
  - P6 Q23, Q35-Q37 and the 19:15 must: an explicit allowlist. MetaHuman files go only to server and render boxes,
    under mh/. The P6 skin items are pinned.
  - RP11, 19:46 and P8's Q1-Q7: the B10 hair manifest and catalogue.json's lash_rule record; hair is off
    unless pinned. The HDRI source is P3's drawable-only manifest (data/env/), checked against the reserve on the
    laptop.
  - The coordinator's ruling of 17 Nov on PS1's env question (items 1-3 (a)-(c)): the env part is P3's drawable
    manifest folder, drawable-only, to server and render boxes only: data/env/hdri_manifest.json (parsed by
    prim/hdri_manifest.parse at prim/env.py's pin), data/env/hdri_stats_subset.json (the file that manifest pins) and
    data/env/maps/<md5>_256x128.npy (each a row of that manifest, with its map_sha256). Every row they name must be
    drawable by hdri_rule.drawable() with its md5. The frozen full stats stay on the laptop. On the box the folder is
    linked to prim/env.py's HDRI_MANIFEST_DIR by a box step (no code reads another folder).

Every file this script sends is a member of one of the staged archives or SHA256SUMS. Each archive is checked
three times:
  1. stage: every pin-set source passes bundle_guard.source_problem() and TS14 (as (src, box) pairs); the box plan is
     checked by scene_server/bundle_guard.py against rules(), with the content checks on the archived bytes; then
     TS14's licence guard checks every archive, in process.
  2. push (load_stage): nothing in stage.json or plan.json is trusted. The stage must be under the registered PREREG,
     at a commit whose PREREG blob and whose SELF_PINNED files (this script, bundle_guard.py, TS14's licence_guard.py,
     hdri_rule.py, prim/env.py, prim/hdri_manifest.py, prim/eyes.py) are the running ones (self-pin). The
     uploads must be exactly code.tar, one tar per part of the run profile and SHA256SUMS. The pins are derived again
     (git blobs at the commit; the PREREG's pin-sets), every tar is streamed (never unpacked) and its members must be
     regular files equal, name and sha256, to the derived rows; then both guards run again.
  3. each put: the file is hashed again, then sent by bench/vastbox.py put, whose licence guard runs again (its exit
     5 stops everything). No other code path sends a file.
On the box, each archive's sha256 is compared before it is unpacked, and `verify` runs m1_box_v2_side.py check before
any step; it passes only on exit 0 and a last line '@@BOX_CHECK_OK@@ <n> files' with n = SHA256SUMS's rows:
  - the bundle folders (TOPS) hold exactly SHA256SUMS's files and sha256s;
  - serverlib/data/ holds exactly SERVERLIB_DATA;
  - TS14's guard over the whole work folder, with the shipped list, says CLEAN. That also catches a file fetched on
    the box.

    P=<the pinned venv python>
    nice -n 19 $P -I -B scene_server/tests/m1_box_v2.py pinset PART SPEC.json         # a part's pin-set, on D:
    nice -n 19 $P -I -B scene_server/tests/m1_box_v2.py stage COMMIT --profile r3a    # laptop only; nothing sent
    nice -n 19 $P -I -B scene_server/tests/m1_box_v2.py stage DRYRUN --prereg PATH [--parts a,b,...]   # never sent
        (DRYRUN: HEAD's files as on disk, a file that differs from HEAD is refused by its git pin; the PREREG is
         PATH or the tree's copy; any parts)
    python3 -I scene_server/tests/m1_box_v2.py check            # load_stage's checks on the staged files
    python3 -I scene_server/tests/m1_box_v2.py create --ruling TEXT          # FOREGROUND, never inside `timeout`
    python3 -I scene_server/tests/m1_box_v2.py status | extend N | smi --ruling TEXT
    python3 -I scene_server/tests/m1_box_v2.py push --ruling TEXT            # every staged file, through vastbox put
    python3 -I scene_server/tests/m1_box_v2.py verify --ruling TEXT          # the box-side check
    python3 -I scene_server/tests/m1_box_v2.py run STEP | log STEP --ruling TEXT
    python3 -I scene_server/tests/m1_box_v2.py fetch | finish | delete --ruling TEXT
(L1a fix round 1: every verb that reaches Vast or the box takes --ruling, the coordinator's ruling for that step.)
Every box call goes through bench/vastbox.py with this session's own state and log (ENV_VB), or with a box round's
own state, log and journal when all three of M1V2_VASTBOX_STATE, _LOG and _JOURNAL are set (runner/box_round.py
stage_m1; L1a F2, 16 Nov). L1a F2 (the coordinator's ruling on the L1a note, 16 Nov about 22:00) also makes:
  - the r3a profile ship no presets_meta.json: its mh_settings part is the other three files (the D: SHA256SUMS, the
    pin, still lists all four), no rule allows it, and the r3a deny list refuses it by name (R3A_DENY);
  - extend N refuse a shortening (vastbox's extend sets the deadline to now + N) and read the deadline back;
  - fetch compare the box's sha256 of out.tgz with the laptop copy's;
  - finish report the cost (live price, billed minutes and USD) and refuse an unconfirmed delete.
L1a fix round 1: the r3a profile also ships R2g-a's R3a help tree (R3A_HELP, from git, every file), whose
manifest's sha256 is pinned (R3A_HELP_MANIFEST_SHA256; None until the tree lands: an r3a stage refuses) and recorded
in stage.json; load_stage derives it again. Every box verb takes --ruling.
"""
import argparse
import hashlib
import io
import json
import os
import re
import stat
import subprocess
import sys
import tarfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SS = os.path.dirname(HERE)
ROOT = os.path.dirname(SS)
if SS not in sys.path:
    sys.path.insert(0, SS)
import bundle_guard as BG  # noqa: E402

VB = os.path.join(ROOT, 'bench', 'vastbox.py')
STATE_DIR = os.path.join(os.path.expanduser('~'), '.local', 'state', 'chargen-vastbox')
ENV_VB = {'VASTBOX_STATE': os.path.join(STATE_DIR, 'vastbox_state_m1v2.json'),
          'VASTBOX_LOG': os.path.join(STATE_DIR, 'vastbox_m1v2.log')}
BASE = '/data/chargen_data/agent_tmp/m1_box_v2'           # on D:: the staged archives hold MetaHuman data
STAGE = f'{BASE}/stage'
PINSET_DIR = f'{BASE}/pinsets'
FETCH = f'{BASE}/fetched'
W = '/root/m1v2'
ROLE = 'server'                    # one M1 box serves and renders; a judge box never gets this bundle (P6 Q37)
TOPS = ('code', 'mh', 'data', 'vendor')                     # the bundle folders under W (the box-side check)
LIM = '20000'                      # put's 20 Mbit/s cap (O26: the user's line)
DEADLINE_MIN = 85                  # an on-box timer (deadline + 5 min) of 90 min or less
GPU, MAX_DPH, DISK_GB = 'RTX 4090', '0.6', '80'
PREREG_REL = 'scene_server/tests/PREREG_m1_box_v2.md'
PREREG_SHA256 = '3ede9ffdad2fe7460d1707c866e0336c1a2bf4942b4e13deeffb822835f198a6'   # registered 19 Nov 2026
SELF_REL = 'scene_server/tests/m1_box_v2.py'           # self-pin: these must be their blobs at the staged commit,
GUARD_REL = 'scene_server/bundle_guard.py'             # and the commit must hold the side script
SIDE_REL = 'scene_server/tests/m1_box_v2_side.py'
LICENCE_REL = 'design/primitives/serverlib/licence_guard.py'      # TS14: stage, load_stage and vastbox put run it
HDRI_REL = 'design/primitives/serverlib/hdri_rule.py'             # the env manifest's check
ENV_PRIM_REL = 'scene_server/prim/env.py'                         # the env manifest's pin and the laptop's folder
HMF_REL = 'scene_server/prim/hdri_manifest.py'                    # P3's manifest parser and the env part's names
EYES_PRIM_REL = 'scene_server/prim/eyes.py'                       # the eyes index's names and pattern file
BOX_STEPS = ('check',)             # P10 adds its steps by amendment
PINSET_FORMAT = 'm1v2_pinset_v1'

# --------------------------------------------------------------------------------------------------- the allowlist
SERVER_RENDER = frozenset(('server', 'render'))
CODE_EXTS = ('.py', '.json')              # no shell script (the old box and push scripts) reaches the box
# serverlib/data/: exactly these (P2 Q32; P8 Q1). The H3 list, h3_shadow_assignments.json, any other list file and
# serverlib/tools/ stay on the laptop (bundle_guard.DENY refuses them even if a rule named them).
SERVERLIB_DATA = ('h3_reserve_registration.json', 'hdri_location_groups.json', 'hdri_location_groups_links.json',
                  'hdri_location_groups_report.json')
# The 10 styles styles2.json marks 'coil' or 'p1' (U3 default (b)): DiffLocks is excluded by construction.
OWN_STYLES = ('afro_4b', 'braids', 'curly_3b_long', 'curly_3c_medium', 'curly_3c_short', 'fade_4c', 'puff_4a',
              'short_4a', 'twa_4c', 'twists')
OWN_KINDS = ('coil', 'p1')
LASH_RULE = {'lash_rule': 'c_prime_v1', 'tau_mm': 0.4, 'min_card_verts': 4}      # 19:46; P16 3e
# The P6 must (19:15): pinned in P6's code (prim/skinlib.py, prim/skin_find.py), copied here and cross-checked by
# m1_bundle_guard_test when P6's files are in the tree.
SKINS_INDEX_SHA256 = '5dcd6e761aa9db404b17bdb6890f4ffc38c842daa30dc2868fb20e4fcf3ad5e0'   # skinlib PINNED_INDEX_SHA256
SKIN_LABELS_SHA256 = '378d61eb21ef2f9a807e013dcbc4761707ce8b0417336d229c89cf086ce017bb'   # skin_find LABELS_SHA256
EPIC_ATTR_SHA256 = '247a65fed4784e2c78f7efd693dea99d575726b4e5415892c612716efdbdebea'     # skin_find EPIC_SHA256
REDNESS_SHA256 = 'bf0d0fa53bc146f28ac247cf0d0f58e634b99756c3bd5b0573733399a47a13cf'       # skinlib SIDE_TABLE_SHA256
SKINS = 'mh/lib/skins2k'                      # mh/lib is the box's MH_LIB (CHARGEN_MH_LIB)
EYES = 'mh/lib/eyes/patterns'                  # the eyes part (R3a): the iris maps and their index
EYES_INDEX = f'{EYES}/eyes_index.json'
# The env part (the coordinator's ruling of 17 Nov, items 2 and 3): P3's manifest folder at its box path (the names
# are prim/env.py's HDRI_MANIFEST_NAME and prim/hdri_manifest.py's SUBSET_NAME, MAPS_DIR and map_name(); a test
# checks they agree). A box step links prim/env.py's HDRI_MANIFEST_DIR to <W>/data/env.
ENV_MANIFEST = 'data/env/hdri_manifest.json'
ENV_SUBSET = 'data/env/hdri_stats_subset.json'
ENV_MAPS = 'data/env/maps'
# Patch 5 (an amendment to this PREREG ruled by the coordinator): the mh template. The part 'template'
# ships the files of the mh01 character folder that the template load reads (found by patch 5's audit of one real
# load: mh_run.load_head, with every Blender image's pixels read), from that folder on D: only, to
# mh/template/mh01/ on server and render boxes; the box run's template is mh:<W>/mh/template/mh01 (TEMPLATE_ARG).
TEMPLATE_CHAR = 'mh01'
TEMPLATE_SRC = '/data/chargen_data/metahuman/mh01'
TEMPLATE = f'mh/template/{TEMPLATE_CHAR}'
TEMPLATE_ARG = f'mh:{W}/{TEMPLATE}'
HAIR_MANIFEST = 'box_manifest_b10.json'       # P17b RP11's B10-only manifest (its name is P17's; an amendment fixes it)
# The user's decision of 16 Nov (about 15:00): these four MetaHuman-derived files leave git. Their read-only copies on
# D: (pinned by MH_SETTINGS_DIR/SHA256SUMS, the PREREG's mh_settings row) are the only source; they go to server and
# render boxes only, placed at their repo paths under code/ (the loaders read them there); code.tar never carries them.
MH_SETTINGS_DIR = '/data/chargen_data/mh_settings'
MH_SETTINGS = ('mh_character/heads_meta.json', 'mh_trial/trial_spec.json', 'mh_trial/trial_spec_blend2.json',
               'mh_trial/ue/presets_meta.json')
PRESETS_META = 'code/mh_trial/ue/presets_meta.json'
# L1a F2: the r3a profile ships no presets_meta.json; its mh_settings part is the other three files.
PROFILE_SETTINGS_DROP = {'r3a': ('mh_trial/ue/presets_meta.json',)}
R3A_DENY = (('name:presets_meta.json', 'presets_meta.json never ships in an R3a bundle (16 Nov ruling)'),)
VB_OVERRIDE = ('M1V2_VASTBOX_STATE', 'M1V2_VASTBOX_LOG', 'M1V2_VASTBOX_JOURNAL')
# The coordinator's ruling (L1a fix round 1): the r3a profile ships R2g-a's R3a help tree from git, and the
# sha256 of its manifest (bundle_guard.sums_text of '<sha256>  code/<path>' over every tracked file under the tree) is
# pinned here and recorded in stage.json. The tree is not in the repository yet: until R3A_HELP_MANIFEST_SHA256 is set
# with it, an r3a stage refuses. The full profile does not ship it.
R3A_HELP = 'design/primitives/proto/chargen_r3a'
R3A_HELP_EXTS = ('.py', '.json', '.md', '.txt')
R3A_HELP_MANIFEST_SHA256 = '48242baf7da071f092c5930a7d4d12b0fe6fe214a2035c1ee598f7ebba6a0421'   # R2g-a v3 (13 files)
PROFILE_CODE = {'r3a': (R3A_HELP,)}
# Every verb that reaches Vast or the box needs --ruling (L1a fix round 1 NIT: the coordinator rules each box step).
BOX_VERBS = ('create', 'status', 'delete', 'extend', 'smi', 'push', 'verify', 'run', 'log', 'fetch', 'finish')


def settings_of(profile):
    """The MH_SETTINGS files a run profile ships (r3a: all but presets_meta.json)."""
    drop = PROFILE_SETTINGS_DROP.get(profile, ())
    return tuple(p for p in MH_SETTINGS if p not in drop)


def deny_of(profile):
    """bundle_guard's deny list for a profile's plan: DENY, plus R3A_DENY for r3a."""
    return BG.DENY + (R3A_DENY if profile == 'r3a' else ())


def r3a_check(plan, profile):
    """Belt and braces beside rules() and deny_of(): an r3a plan holds no presets_meta.json."""
    if profile == 'r3a' and any(str(e.get('box', '')).rsplit('/', 1)[-1].casefold() == 'presets_meta.json'
                                for e in plan):
        raise SystemExit('the r3a profile ships no presets_meta.json (16 Nov ruling): nothing is staged or sent')


def code_text(data, box):
    """A '**' code rule ships code and text only (a tracked data file needs a rule of its own)."""
    return None if box.endswith(CODE_EXTS) else 'not a code or text file (a data file needs a rule of its own)'


def help_text(data, box):
    """The R3a help tree ships text and code only: every tracked file under it must pass (none is left out)."""
    return None if box.endswith(R3A_HELP_EXTS) else f'not a help file of the R3a help tree ({", ".join(R3A_HELP_EXTS)})'


def help_manifest(files):
    """(manifest text, file count) of the R3a help tree in files ({repo path: (bytes, mode)}, code_files')."""
    rows = {f'code/{p}': hashlib.sha256(d).hexdigest() for p, (d, _m) in files.items() if p.startswith(R3A_HELP + '/')}
    return BG.sums_text(rows), len(rows)


def r3a_help_check(files, profile):
    """A profile that ships the R3a help tree (PROFILE_CODE) needs it at the staged commit with the pinned manifest;
    returns the manifest's sha256 (None for a profile without it). Refused: no file under the tree, no pin yet, another
    manifest."""
    if R3A_HELP not in PROFILE_CODE.get(profile, ()):
        return None
    text, n = help_manifest(files)
    if not n:
        raise SystemExit(f'the {profile} profile ships the R3a help tree {R3A_HELP}/, which is not at the staged '
                         'commit: nothing is staged or sent')
    if R3A_HELP_MANIFEST_SHA256 is None:
        raise SystemExit('the R3a help tree\'s manifest sha256 is not pinned yet (R3A_HELP_MANIFEST_SHA256): nothing is '
                         'staged or sent')
    got = sha_text(text)
    if got != R3A_HELP_MANIFEST_SHA256:
        raise SystemExit(f'the R3a help tree at the staged commit is not the pinned one (manifest {got[:16]}, pinned '
                         f'{R3A_HELP_MANIFEST_SHA256[:16]}): nothing is staged or sent')
    return got


def _json_of(src):
    with open(src, 'rb') as f:
        data = f.read(64 << 20)
    return json.loads(data.decode('utf-8'))


def _json_bytes(data):
    if not isinstance(data, bytes) or len(data) > 64 << 20:
        raise ValueError('not bytes of at most 64 MiB')
    return json.loads(data.decode('utf-8'))


def _walk(obj):
    yield obj
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield k
            yield from _walk(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _walk(v)


def lash_rule_check(data, box):
    """catalogue.json carries exactly one lash_rule record, equal to the ruled one, and no lash_roots (19:46)."""
    doc = _json_bytes(data)
    recs = [x for x in _walk(doc) if isinstance(x, dict) and 'lash_rule' in x]
    if len(recs) != 1:
        return f'catalogue.json holds {len(recs)} lash_rule records, not 1'
    got = {k: recs[0].get(k) for k in LASH_RULE}
    if got != LASH_RULE or type(got['tau_mm']) is not float or type(got['min_card_verts']) is not int:
        return 'catalogue.json\'s lash_rule record is not the ruled one (c_prime_v1, 0.4 mm, 4)'
    if any(isinstance(x, str) and 'lash_roots' in x.casefold() for x in _walk(doc)):
        return 'catalogue.json names lash_roots (removed under rule (c\'))'
    return None


STYLES_REL = 'mh_hair2/styles2.json'


def styles_doc(cid=None):
    """styles2.json as the staged commit holds it (None: the working tree's, for DRYRUN and the read-only checks)."""
    if cid is None:
        return _json_of(os.path.join(ROOT, STYLES_REL))
    return json.loads(git('show', f'{cid}:{STYLES_REL}'))


def difflocks_styles(doc=None):
    """The styles styles2.json does not mark coil or p1 (DiffLocks, or anything unknown: fail closed)."""
    doc = styles_doc() if doc is None else doc
    return {n for n, v in doc['styles'].items()
            if ((v.get('params') or {}).get('source') or {}).get('kind') not in OWN_KINDS}


def hair_manifest_check_of(doc):
    """The B10 manifest's check against one styles2.json (the staged commit's): it names no DiffLocks style and no
    'difflocks' kind (RP11)."""
    dl = {s.casefold() for s in difflocks_styles(doc)}

    def hair_manifest_check(data, box):
        for x in _walk(_json_bytes(data)):
            if isinstance(x, str) and (x.casefold() in dl or 'difflocks' in x.casefold()):
                return 'the hair manifest names a DiffLocks style or kind'
        return None
    return hair_manifest_check


HDRI_RULE = None                   # the hdri_rule module (tests set a stand-in); None: serverlib/hdri_rule.py
EYES_PRIM = None                   # scene_server/prim/eyes.py (tests set a stand-in); None: this tree's, loaded once
ENV_PRIMS = None                   # .pe, .hmf: prim/env.py and prim/hdri_manifest.py (tests set a stand-in); None:
#                                    this tree's, loaded once


MD5_RE = re.compile(r'[0-9a-f]{32}')


def env_prims():
    """prim/env.py (.pe: the manifest's pin HDRI_MANIFEST_SHA256, the laptop's HDRI_MANIFEST_DIR and _NAME) and
    prim/hdri_manifest.py (.hmf: parse, load, the subset's and the maps' names) of this tree, both pure (standard
    library only), loaded once by their paths under names of their own; both are self-pinned. Tests set ENV_PRIMS."""
    global ENV_PRIMS
    if ENV_PRIMS is None:
        import importlib.util
        import types
        mods = []
        for name, rel in (('m1v2_prim_env', ENV_PRIM_REL), ('m1v2_prim_hdri_manifest', HMF_REL)):
            spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, rel))
            m = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(m)
            mods.append(m)
        ENV_PRIMS = types.SimpleNamespace(pe=mods[0], hmf=mods[1])
    return ENV_PRIMS


def hdri_rule_module():
    """(the HDRI rule, None) or (None, the refusal): HDRI_RULE, else this tree's self-pinned serverlib/hdri_rule.py; a
    module of that name loaded from another folder refuses every env file before it is asked anything (NIT 6)."""
    rule = HDRI_RULE
    if rule is None:
        p = os.path.join(ROOT, 'design', 'primitives', 'serverlib')
        if p not in sys.path:
            sys.path.insert(0, p)
        import hdri_rule as rule
        if os.path.realpath(rule.__file__) != os.path.realpath(os.path.join(ROOT, HDRI_REL)):
            return None, 'hdri_rule was not loaded from this tree (the self-pinned one)'
    return rule, None


def env_manifest_check(data, box):
    """Ruling (a): data/env/hdri_manifest.json is P3's drawable manifest: prim/hdri_manifest.parse takes its bytes at
    prim/env.py's pin (HDRI_MANIFEST_SHA256; P3's form, every row {id, class, md5, ...} with a 32-hex md5), and every
    row's id must be drawable by hdri_rule.drawable() with its md5 (the one rule: never a copy), none reserved. Ids are
    counted, never printed (parse's refusals name no id)."""
    ep = env_prims()
    try:
        mfst = ep.hmf.parse(data, ep.pe.HDRI_MANIFEST_SHA256, box)
    except ep.hmf.ManifestError as e:
        return f"not P3's drawable manifest at prim/env.py's pin ({str(e)[:160]})"
    rule, why = hdri_rule_module()
    if why:
        return why
    n_res = sum(1 for i in mfst.ids if rule.reserved(i)[0])
    n_not = sum(1 for i in mfst.ids if not rule.drawable(i, md5=mfst.rows[i]['md5'])[0])
    if n_res or n_not:
        return f'{n_res} reserved and {n_not} not drawable of {len(mfst.ids)} ids (a drawable-only manifest is required)'
    return None


def pinned_env_manifest():
    """(the Manifest, None) or (None, the refusal): P3's manifest at prim/env.py's pin, read from the laptop's folder
    (prim/env.py's HDRI_MANIFEST_DIR). Its bytes are the ones env_manifest_check takes (one pin), so the subset's and
    the maps' checks name the rows of the manifest that ships."""
    ep = env_prims()
    try:
        mfst = ep.hmf.load(os.path.join(ep.pe.HDRI_MANIFEST_DIR, ep.pe.HDRI_MANIFEST_NAME), ep.pe.HDRI_MANIFEST_SHA256)
    except ep.hmf.ManifestError as e:
        return None, f'the pinned HDRI manifest cannot be read on the laptop ({str(e)[:160]})'
    return mfst, None


def env_subset_check(data, box):
    """Ruling (b): data/env/hdri_stats_subset.json is the subset P3's pinned manifest pins (sha256), its entries are
    exactly that manifest's rows (stats_key(md5); each entry's md5, canonical sha256 and map_sha256 the row's), and
    every row is drawable by hdri_rule.drawable() with its md5, none reserved. Counts only."""
    ep = env_prims()
    mfst, why = pinned_env_manifest()
    if why:
        return why
    if ep.hmf.sha256_bytes(data) != mfst.subset['sha256']:
        return "not the stats subset P3's pinned manifest pins (sha256)"
    try:
        stats = json.loads(data.decode('utf-8'))['stats']
    except (UnicodeDecodeError, ValueError, KeyError, TypeError):
        return 'the stats subset does not parse'
    want = {ep.hmf.stats_key(r['md5']): r for r in mfst.rows.values()}
    if not isinstance(stats, dict) or sorted(stats) != sorted(want):
        return "the stats subset's entries are not the pinned manifest's rows"
    if not all(isinstance(stats[k], dict) and stats[k].get('md5') == r['md5'] and stats[k].get('map_sha256') ==
               r['map_sha256'] and ep.hmf.sha256_bytes(ep.hmf.canonical(stats[k])) == r['entry_sha256']
               for k, r in want.items()):
        return "a stats subset entry is not its pinned manifest row's"
    rule, why = hdri_rule_module()
    if why:
        return why
    k_res = sum(1 for r in want.values() if rule.reserved(r['id'])[0])
    k_not = sum(1 for r in want.values() if not rule.drawable(r['id'], md5=r['md5'])[0])
    if k_res or k_not:
        return f'the stats subset holds {k_res} reserved and {k_not} not drawable of {len(want)} rows'
    return None


def env_map_check(data, box):
    """Ruling (c): data/env/maps/<md5>_256x128.npy (prim/hdri_manifest.map_name) is the map of a row of P3's pinned
    manifest: its name's md5 is a row's md5, its bytes are that row's map_sha256, and the row's id is drawable by
    hdri_rule.drawable() with that md5, not reserved. No map outside the manifest ships. Never names an id or md5."""
    ep = env_prims()
    name = box.rsplit('/', 1)[-1]
    md5 = name[:32]
    if box != f'{ENV_MAPS}/{name}' or not MD5_RE.fullmatch(md5) or ep.hmf.map_name(md5) != name:
        return f"not a map name of P3's form (data/env/{ep.hmf.MAPS_DIR}/<md5>_256x128.npy)"
    mfst, why = pinned_env_manifest()
    if why:
        return why
    hid = mfst.by_md5.get(md5)
    if hid is None:
        return 'a map whose md5 is not a row of the pinned HDRI manifest'
    if ep.hmf.sha256_bytes(data) != mfst.rows[hid]['map_sha256']:
        return "a map that is not its pinned manifest row's bytes (map_sha256)"
    rule, why = hdri_rule_module()
    if why:
        return why
    if rule.reserved(hid)[0] or not rule.drawable(hid, md5=md5)[0]:
        return 'a map of a row that is reserved or not drawable'
    return None


def rules(parts=(), styles=None, profile=None):
    """The M1 v2 allowlist: code (always) plus the rules of each named data part. styles: the staged commit's
    styles2.json (None: the working tree's) for the hair manifest's check. profile: the run profile, whose
    settings_of() files get the mh_settings rules (r3a: no rule for presets_meta.json)."""
    R, C = BG.Rule, frozenset(BG.ROLES)        # code may go to every box role; data parts name theirs
    settings = tuple(f'code/{p}' for p in MH_SETTINGS)            # never from git, whatever the profile
    shipped = tuple(f'code/{p}' for p in settings_of(profile))
    out = [R('scene_server', 'code', 'code/scene_server/*.py', 'git', C),
           R('scene_server_prim', 'code', 'code/scene_server/prim/*.py', 'git', C),
           R('x1_expected', 'code', 'code/scene_server/x1_expected/*.json', 'git', C),
           R('box_side', 'code', 'code/scene_server/tests/m1_box_v2_side.py', 'git', C),
           R('m0_common', 'code', 'code/scene_server/tests/m0_common.py', 'git', C),
           # R3a (final check SHOULD 1): the runner's scene process and P12's measure service run on the
           # server/render box; a judge box needs neither. The service's tracked calibration and its pin go with it.
           R('runner', 'code', 'code/runner/*.py', 'git', SERVER_RENDER),
           R('measure', 'code', 'code/scene_server/measure/*.py', 'git', SERVER_RENDER),
           R('measure_calibration', 'code', 'code/scene_server/measure/data/shape_calibration_v1.json', 'git',
             SERVER_RENDER),
           R('measure_calibration_pin', 'code', 'code/scene_server/measure/data/shape_calibration_v1.json.sha256',
             'git', SERVER_RENDER),
           R('api_json', 'code', 'code/design/primitives/api.json', 'git', C),
           R('dsl', 'code', 'code/design/primitives/dsl.py', 'git', C),
           R('proto', 'code', 'code/design/primitives/proto/*.py', 'git', C),
           R('serverlib', 'code', 'code/design/primitives/serverlib/*.py', 'git', C),
           R('e2_face', 'code', 'code/design/primitives/e2_face/*.py', 'git', C),
           R('front_measures', 'code', 'code/design/primitives/v2_checks/front_measures.json', 'git', C),
           R('hair_manifest_ts14', 'code', 'code/mh_hair2/styles2.json', 'git', C),       # TS14's own input
           R('skin_labels_py', 'code', 'code/mh_trial/scale/skin_labels.py', 'git', C)]   # 19:15 (read with ast)
    if R3A_HELP in PROFILE_CODE.get(profile, ()):     # the r3a profile: R2g-a's help tree, every file (17 Nov ruling)
        out.append(R('r3a_help', 'code', f'code/{R3A_HELP}/**', 'git', C, check=help_text))
    out += [R(f'serverlib_data_{i}', 'code', f'code/design/primitives/serverlib/data/{n}', 'git', C)
            for i, n in enumerate(SERVERLIB_DATA)]
    out += [R(f'frozen_{i}', 'code', f'code/design/primitives/frozen/{n}', 'git', C)
            for i, n in enumerate(('e2_zero_sum_basis_28.json', 'e2_zero_sum_basis_28.npy', 'licence_list.json',
                                   'licence_list.json.sha256'))]
    gen = ('mh_character', 'mh_look', 'mh_makeup', 'mh_garment', 'mh_beard', 'mh_env', 'mh_trial/blender',
           'mh_trial/ue', 'mh_trial/e2e', 'mh_trial/pilot')
    out += [R('gen_' + g.replace('/', '_'), 'code', f'code/{g}/**', 'git', C, check=code_text,
              unless=tuple(p for p in settings if p.startswith(f'code/{g}/'))) for g in gen]
    out += [R('gen_scale', 'code', 'code/mh_trial/scale/**', 'git', C, unless=('code/mh_trial/scale/skin_labels.py',),
              check=code_text)]
    out += [R(f'gen_file_{i}', 'code', f'code/{p}', 'git', C) for i, p in enumerate(
        ('mh_trial/trial_spec.py', 'harness/envrender.py', 'harness/sceneinfo.py', 'photoreal/photostyle.py'))]
    out += [R(f'template_code_{i}', 'code', f'code/{p}', 'git', SERVER_RENDER) for i, p in enumerate(TEMPLATE_CODE)]
    if 'mh_settings' in parts:          # Q4 and the 15:00 decision: from D: only, server and render only, placed
        out += [R(f'mh_settings_{i}', 'mh', p, 'pinset:mh_settings', SERVER_RENDER, src_roots=(MH_SETTINGS_DIR,))
                for i, p in enumerate(shipped)]
    if 'authority' in parts:
        out.append(R('mh_authority', 'mh', 'mh/authority/**', 'pinset:authority', SERVER_RENDER))
    if 'lib_core' in parts:             # the skins and the eyes have parts of their own
        out.append(R('mh_lib', 'mh', 'mh/lib/**', 'pinset:lib_core', SERVER_RENDER,
                     unless=(f'{SKINS}/**', f'{EYES}/**')))
    if 'eyes' in parts:
        out.append(R('mh_eyes', 'mh', f'{EYES}/**', 'pinset:eyes', SERVER_RENDER))
    if 'skins' in parts:
        fixed = (('skins_index', f'{SKINS}/skins_index.json', SKINS_INDEX_SHA256),
                 ('skin_labels', f'{SKINS}/skin_labels.json', SKIN_LABELS_SHA256),
                 ('epic_attributes', f'{SKINS}/labels/epic_texture_attributes.json', EPIC_ATTR_SHA256))
        out.append(R('mh_skins', 'mh', f'{SKINS}/**', 'pinset:skins', SERVER_RENDER,
                     unless=tuple(p for _, p, _ in fixed) + (f'{SKINS}/labels/**',)))
        out += [R('mh_' + n, 'mh', p, h, SERVER_RENDER) for n, p, h in fixed]
    if 'redness' in parts:
        out.append(R('mh_redness', 'mh', 'mh/redness/redness_regions_v1.json', REDNESS_SHA256, SERVER_RENDER))
    if 'env' in parts:              # P3's drawable-only manifest folder (the coordinator's ruling of 17 Nov, (a)-(c))
        out += [R('env_manifest', 'data', ENV_MANIFEST, 'pinset:env', SERVER_RENDER, check=env_manifest_check),
                R('env_subset', 'data', ENV_SUBSET, 'pinset:env', SERVER_RENDER, check=env_subset_check),
                R('env_maps', 'data', f'{ENV_MAPS}/*.npy', 'pinset:env', SERVER_RENDER, check=env_map_check)]
    if 'hair' in parts:
        out += [R(f'mh_hair_{s}_{x}', 'mh', f'mh/hair/{s}.{x}', 'pinset:hair', SERVER_RENDER)
                for s in OWN_STYLES for x in ('npz', 'json')]
        out.append(R('mh_hair_catalogue', 'mh', 'mh/hair/catalogue.json', 'pinset:hair', SERVER_RENDER,
                     check=lash_rule_check))
        out.append(R('mh_hair_manifest', 'mh', f'mh/hair/{HAIR_MANIFEST}', 'pinset:hair', SERVER_RENDER,
                     check=hair_manifest_check_of(styles_doc() if styles is None else styles)))
    if 'vendor' in parts:
        out.append(R('vendor', 'vendor', 'vendor/**', 'pinset:vendor', SERVER_RENDER))
    if 'template' in parts:             # patch 5: the mh01 character folder's loaded files, from that folder only
        out.append(R('mh_template', 'mh', f'{TEMPLATE}/**', 'pinset:template', SERVER_RENDER,
                     src_roots=(TEMPLATE_SRC,)))
    return out


# Patch 5 (the coordinator's R2): the code the mh template load imports (patch 5's audit of one real
# mh_run.load_head, list (b)) that no rule above covers. Exact paths, server and render boxes only (mh_topology.py holds
# UV tables measured on mh01). harness/difflocks_import.py is not one: bundle_guard's DENY refuses it, and the four
# modules that use it import it lazily, so the load never imports it.
TEMPLATE_CODE = ('h1/groom.py', 'h1/hairfit.py', 'h1c/coilgen.py', 'h1c/groom_coil.py', 'h1c/measure_coil.py',
                 'harness/hairtools.py', 'mh_hair/mh_brows.py', 'mh_hair/mh_groom.py', 'mh_hair/mh_lashes.py',
                 'mh_hair/mh_manifest.py', 'mh_hair/mh_scalp.py', 'mh_hair/mh_strands.py', 'mh_hair/mh_topology.py',
                 'mh_hair2/mh_run.py', 'mh_hair2/mh_store.py')
CODE_ROOTS = ('scene_server', 'runner', 'design/primitives/api.json', 'design/primitives/dsl.py',
              'design/primitives/proto', 'design/primitives/serverlib', 'design/primitives/e2_face',
              'design/primitives/frozen', 'design/primitives/v2_checks/front_measures.json', 'mh_hair2/styles2.json', 'mh_character', 'mh_look',
              'mh_makeup', 'mh_garment', 'mh_beard', 'mh_env', 'mh_trial/blender', 'mh_trial/ue', 'mh_trial/scale',
              'mh_trial/e2e', 'mh_trial/pilot', 'mh_trial/trial_spec.py', 'harness/envrender.py',
              'harness/sceneinfo.py', 'photoreal/photostyle.py') + TEMPLATE_CODE
# Run profiles (the coordinator's SHOULD 5): a non-DRYRUN stage, and load_stage, need exactly the profile's
# parts (full may add hair once P17's B10 manifest is pinned; r3a never ships hair). Patch 5: r3a ships the
# converter (vendor: the pinned zip and its manifest; the box-side converter step installs it) and the mh template
# (template); full ships the template too.
PROFILES = {'r3a': ('authority', 'lib_core', 'skins', 'redness', 'env', 'vendor', 'template', 'eyes', 'mh_settings'),
            'full': ('authority', 'lib_core', 'skins', 'redness', 'env', 'vendor', 'template', 'eyes', 'mh_settings')}
OPTIONAL_PARTS = {'r3a': (), 'full': ('hair',)}
REQUIRED_PARTS = PROFILES['full']
PARTS = REQUIRED_PARTS + ('hair',)
PART_PREFIX = {'authority': 'mh/authority/', 'lib_core': 'mh/lib/', 'skins': f'{SKINS}/', 'redness': 'mh/redness/',
               'env': 'data/env/', 'vendor': 'vendor/', 'eyes': f'{EYES}/', 'mh_settings': 'code/', 'hair': 'mh/hair/',
               'template': f'{TEMPLATE}/'}


# --------------------------------------------------------------------------------------------------- helpers
def sha_text(t):
    return hashlib.sha256(t.encode('utf-8')).hexdigest()


def git(*args, binary=False, inp=None):
    r = subprocess.run(['git', '-C', ROOT, *args], capture_output=True, input=inp, text=not binary,
                       env=dict(os.environ, GIT_OPTIONAL_LOCKS='0'))
    if r.returncode != 0:
        err = r.stderr if not binary else r.stderr.decode('utf-8', 'replace')
        raise SystemExit(f'git {args[0]}: {err.strip()[:300]}')
    return r.stdout


def prereg_blocks(text):
    """{name: [lines]} of the fenced blocks that follow a 'pins: NAME' line; a repeated name is refused."""
    out = {}
    for m in re.finditer(r'^pins: (\w+)\s*\n```\n(.*?)\n```', text, re.M | re.S):
        if m.group(1) in out:
            raise SystemExit(f'"pins: {m.group(1)}" appears twice')
        out[m.group(1)] = [ln for ln in m.group(2).splitlines() if ln.strip()]
    return out


def part_pins(text):
    """{part: pin-set sha256} of the PREREG's PINSETS block. 'TBD' rows are allowed in the draft and pin nothing."""
    blocks = prereg_blocks(text)
    if 'PINSETS' not in blocks:
        raise SystemExit('the PREREG has no "pins: PINSETS" block')
    out = {}
    for ln in blocks['PINSETS']:
        sp = ln.split()
        if len(sp) != 2 or sp[1] not in PARTS or not (BG.HEX64.fullmatch(sp[0]) or sp[0] == 'TBD'):
            raise SystemExit(f'PINSETS: not a "sha256-or-TBD  part" row: {ln[:80]!r}')
        if sp[1] in out:
            raise SystemExit(f'PINSETS: {sp[1]} is pinned twice')
        out[sp[1]] = None if sp[0] == 'TBD' else sp[0]
    return out


def _mh_settings_rows(want_sha, profile=None):
    """{code/<repo path>: (src, sha256)} of MH_SETTINGS_DIR/SHA256SUMS, whose own sha256 is the PREREG's mh_settings
    pin. It must list exactly MH_SETTINGS (sha256sum's text form; a leading './' is allowed); the rows are the
    profile's settings_of() files (r3a: three)."""
    p = os.path.join(MH_SETTINGS_DIR, 'SHA256SUMS')
    if not os.path.isfile(p) or os.path.islink(p) or BG.sha_file(p) != want_sha:
        raise SystemExit(f'part mh_settings: its SHA256SUMS is missing or is not the pinned {want_sha[:16]}')
    with open(p, encoding='utf-8') as f:
        text = f.read()
    got = {}
    for ln in text.splitlines():
        if not ln.strip():
            continue
        m = re.fullmatch(r'([0-9a-f]{64})  (?:\./)?([^\s].*)', ln)
        if not m or m.group(2) in got:
            raise SystemExit('part mh_settings: SHA256SUMS holds a line that is not "sha256  path", or a path twice')
        got[m.group(2)] = m.group(1)
    if sorted(got) != sorted(MH_SETTINGS):
        raise SystemExit('part mh_settings: SHA256SUMS does not list exactly the four settings files')
    return {f'code/{rel}': (os.path.join(MH_SETTINGS_DIR, rel), got[rel]) for rel in settings_of(profile)}


def eyes_prim():
    """scene_server/prim/eyes.py of this tree (pure: hashlib, json, math, os), loaded once by its path; it is
    self-pinned. Tests set EYES_PRIM."""
    global EYES_PRIM
    if EYES_PRIM is None:
        import importlib.util
        spec = importlib.util.spec_from_file_location('m1v2_prim_eyes', os.path.join(ROOT, EYES_PRIM_REL))
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        EYES_PRIM = m
    return EYES_PRIM


def eyes_index_problem(rows, index):
    """NIT 7: the eyes pin-set against its own index, so a stale pin-set fails here, not on the box at call
    time. rows: {box: sha256} of the pin-set; index: the bytes of its index row. The index must be the one the server
    pins (prim/eyes.py INDEX_SHA256) and list exactly the server's pattern names, each with a 64-hex sha256; the
    pin-set must be exactly the index plus <EYES>/<name>/<the server's pattern file> for each name, each with the
    index's sha256 (P10's steps point the server's patterns_dir at <MH_LIB>/eyes/patterns). None, or the problem; no
    name is printed."""
    E = eyes_prim()
    if hashlib.sha256(index).hexdigest() != E.INDEX_SHA256:
        return 'its eyes_index.json is not the one the server pins (prim/eyes.py INDEX_SHA256)'
    try:
        var = json.loads(index.decode('utf-8')).get('variants')
    except (ValueError, UnicodeDecodeError, AttributeError):
        var = None
    if not isinstance(var, dict) or sorted(var) != sorted(E.PATTERNS):
        return "its eyes_index.json does not list exactly the server's pattern names"
    want = {}
    for i, n in enumerate(sorted(var)):
        h = var[n].get('sha256') if isinstance(var[n], dict) else None
        if not isinstance(h, str) or not BG.HEX64.fullmatch(h):
            return f'its eyes_index.json has no sha256 for pattern #{i}'
        want[f'{EYES}/{n}/{E.PATTERN_FILE}'] = h
    got = {b: h for b, h in rows.items() if b != EYES_INDEX}
    if sorted(got) != sorted(want):
        return f"its pattern rows are not exactly the index's {len(want)} pattern files ({len(got)} rows)"
    bad = sum(1 for b in want if got[b] != want[b])
    if bad:
        return f"{bad} pattern row(s) differ from the index's sha256"
    return None


def _pinned_bytes(src, want):
    """The bytes of a pin-set source, which must hash to its row."""
    with open(src, 'rb') as f:
        data = f.read()
    if hashlib.sha256(data).hexdigest() != want:
        raise SystemExit('the source is not its pin-set row (sha256)')
    return data


def read_pinset(part, want_sha, d=None, profile=None):
    """{box path: (src, sha256)} of a part's pin-set file (JSON on D:) whose own sha256 is the PREREG's pin (the
    mh_settings part: MH_SETTINGS_DIR/SHA256SUMS). Every source must pass bundle_guard.source_problem(); the eyes part
    must hold its index and the pattern files it lists, with its sha256s (eyes_index_problem)."""
    if part not in PARTS:
        raise SystemExit(f'{part!r} is not a part of {PARTS}')
    if want_sha is None:
        raise SystemExit(f'part {part}: its pin-set is TBD in the PREREG (a part with no pin is refused; Q5)')
    if part == 'mh_settings':
        out = _mh_settings_rows(want_sha, profile)
    else:
        p = os.path.join(d or PINSET_DIR, f'{part}.json')
        if not os.path.isfile(p) or BG.sha_file(p) != want_sha:
            raise SystemExit(f'part {part}: the pin-set file is missing or is not the pinned {want_sha[:16]}')
        doc = _json_of(p)
        if not isinstance(doc, dict) or doc.get('format') != PINSET_FORMAT or doc.get('part') != part or \
                not isinstance(doc.get('files'), list) or not doc['files']:
            raise SystemExit(f'part {part}: the pin-set is not a non-empty {PINSET_FORMAT} of this part')
        out = {}
        for i, f in enumerate(doc['files']):
            box, src, sha = (f.get(k) if isinstance(f, dict) else None for k in ('box', 'src', 'sha256'))
            if BG.path_problem(box) or not str(box).startswith(PART_PREFIX[part]) or not isinstance(src, str) or \
                    not os.path.isabs(src) or not isinstance(sha, str) or not BG.HEX64.fullmatch(sha) or box in out:
                raise SystemExit(f'part {part}: pin-set row {i} is not a {{box under {PART_PREFIX[part]}, absolute '
                                 f'src, sha256}} row, or repeats a box path')
            out[box] = (src, sha)
    for i, box in enumerate(sorted(out)):
        bad = BG.source_problem(out[box][0])
        if bad:
            raise SystemExit(f'part {part}: pin-set row {i} (sorted): {bad}')
        if part == 'template' and not BG.under_roots(out[box][0], (TEMPLATE_SRC,)):
            raise SystemExit(f'part template: pin-set row {i} (sorted): its source lies outside the {TEMPLATE_CHAR} '
                             'folder on D:')
    if part == 'eyes':
        if EYES_INDEX not in out or len(out) < 2:
            raise SystemExit(f'part eyes: the eyes pin-set must hold {EYES_INDEX} and the pattern files it pins')
        try:
            index = _pinned_bytes(*out[EYES_INDEX])
        except (OSError, SystemExit) as x:
            raise SystemExit(f'part eyes: its index cannot be read as pinned ({str(x)[:80] or type(x).__name__})')
        bad = eyes_index_problem({b: h for b, (_, h) in out.items()}, index)
        if bad:
            raise SystemExit(f'part eyes: {bad}')
    return out


def make_pinset(part, spec_path, d=None):
    """Write <d or PINSET_DIR>/<part>.json from a spec, a JSON object {box path: absolute source path}, hashing every
    source. Prints the pin-set's sha256 (the PREREG's PINSETS row) and its file count, never a name. Refused: an
    unknown part (and mh_settings, whose pin is its own SHA256SUMS on D:), a folder off D:, an existing pin-set (never
    overwritten), a box path outside the part's folder or on the deny list, a source that is not an absolute path to
    a regular file (no link) or fails bundle_guard.source_problem(), a MetaHuman (mh/) source off D:, a template
    source outside TEMPLATE_SRC (patch 5), an eyes pin-set without its index or not exactly the pattern files it lists
    (eyes_index_problem)."""
    if part not in PARTS or part == 'mh_settings':
        raise SystemExit(f'pinset: {part!r} is not a part of {PARTS} with a pin-set file (mh_settings is pinned by '
                         f'its own SHA256SUMS on D:)')
    d = d or PINSET_DIR
    if not BG.under_roots(d):
        raise SystemExit('pinset: pin-sets live on D: (their sources are MetaHuman data)')
    out = os.path.join(d, f'{part}.json')
    if os.path.lexists(out):
        raise SystemExit(f'pinset: {part}.json exists; a pin-set is never overwritten (move it aside first)')
    spec = _json_of(spec_path)
    if not isinstance(spec, dict) or not spec:
        raise SystemExit('pinset: the spec is not a non-empty {box path: source path} object')
    if part == 'eyes' and (EYES_INDEX not in spec or len(spec) < 2):
        raise SystemExit(f'pinset: the eyes pin-set must hold {EYES_INDEX} and the pattern files it pins')
    rows = []
    for i, box in enumerate(sorted(spec)):
        src = spec[box]
        if BG.path_problem(box) or not box.startswith(PART_PREFIX[part]) or BG.denied(box):
            raise SystemExit(f'pinset: spec row {i} is not a box path under {PART_PREFIX[part]} (or it is denied)')
        if not isinstance(src, str) or not os.path.isabs(src):
            raise SystemExit(f'pinset: spec row {i}: the source is not an absolute path to a regular file')
        bad = BG.source_problem(src)                 # by name only, before the file is touched
        if bad:
            raise SystemExit(f'pinset: spec row {i}: {bad}')
        if os.path.islink(src) or not os.path.isfile(src):
            raise SystemExit(f'pinset: spec row {i}: the source is not an absolute path to a regular file')
        if box.startswith(BG.MH_PREFIX) and not BG.under_roots(src):
            raise SystemExit(f'pinset: spec row {i}: a MetaHuman source is not on D:')
        if part == 'template' and not BG.under_roots(src, (TEMPLATE_SRC,)):
            raise SystemExit(f'pinset: spec row {i}: a template source lies outside the {TEMPLATE_CHAR} folder on D:')
        rows.append({'box': box, 'src': src, 'sha256': BG.sha_file(src)})
    if part == 'eyes':
        got = {r['box']: r['sha256'] for r in rows}
        try:
            index = _pinned_bytes(spec[EYES_INDEX], got[EYES_INDEX])
        except (OSError, SystemExit) as x:
            raise SystemExit(f'pinset: the eyes index cannot be read as hashed ({str(x)[:80] or type(x).__name__})')
        bad = eyes_index_problem(got, index)
        if bad:
            raise SystemExit(f'pinset: {bad}')
    os.makedirs(d, exist_ok=True)
    with open(out, 'x') as f:
        json.dump({'format': PINSET_FORMAT, 'part': part, 'files': rows}, f, indent=1)
    h = BG.sha_file(out)
    print('@@PINSET@@', json.dumps({'part': part, 'files': len(rows), 'sha256': h}))
    return h


class _HashReader:
    def __init__(self, f, keep=False):
        self.f, self.h, self.buf = f, hashlib.sha256(), ([] if keep else None)

    def read(self, n=-1):
        b = self.f.read(n)
        self.h.update(b)
        if self.buf is not None:
            self.buf.append(b)
        return b


def _ti(name, size, mode=0o644):
    ti = tarfile.TarInfo(name)
    ti.size, ti.mode, ti.mtime, ti.uid, ti.gid, ti.uname, ti.gname = size, mode, 0, 0, 0, '', ''
    return ti


def build_part_tar(part, rows, out, keep=()):
    """<part>.tar of the pin-set's files: each source is hashed as it is read into the archive and must equal its
    pin, and the opened file must be a regular file with one link (NIT 5); any fault removes the partial archive.
    Returns (the plan entries, {box: the archived bytes} for the boxes in keep: the files whose rule has a content
    check)."""
    plan, content = [], {}
    tmp = out + '.tmp'
    try:
        with tarfile.open(tmp, 'w', format=tarfile.PAX_FORMAT) as t:
            for box in sorted(rows):
                src, sha = rows[box]
                if not os.path.isfile(src):
                    raise SystemExit(f'part {part}: {BG.label(box)}: the source is not a regular file')
                with open(src, 'rb') as f:
                    st = os.fstat(f.fileno())
                    if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1:       # NIT 5: again, on the opened file
                        raise SystemExit(f'part {part}: {BG.label(box)}: the source is not a regular file with '
                                         f'one link')
                    size = st.st_size
                    hr = _HashReader(f, keep=box in keep)
                    t.addfile(_ti(box, size), hr)
                if hr.h.hexdigest() != sha:
                    raise SystemExit(f'part {part}: {BG.label(box)}: sha256 is not its pin-set row')
                if hr.buf is not None:
                    content[box] = b''.join(hr.buf)
                plan.append({'box': box, 'sha256': sha, 'src': src, 'via': out})
        os.replace(tmp, out)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return plan, content


def code_files(commit, dry, profile=None):
    """{tracked path: (bytes, mode)} at commit (DRYRUN: HEAD's tracked list, the working tree's bytes) of the paths
    the code rules of profile allow (and the deny list does not refuse); in a code '**' rule's folder, only .py and
    .json files (the R3a help tree: every file, checked by help_text). The MH_SETTINGS files never go in code.tar, even
    while they are tracked. A tracked link under the roots is refused. check_plan checks every collected path again."""
    extra = tuple(x for x in PROFILE_CODE.get(profile, ()) if not any(x == r or x.startswith(r + '/') for r in CODE_ROOTS))
    ls = git('ls-tree', '-r', '-z', commit, '--', *(CODE_ROOTS + extra))      # (the help tree is under proto/)
    rs = rules((), profile=profile)
    want, mode = [], {}
    for rec in ls.split('\0'):
        if not rec:
            continue
        meta, path = rec.split('\t', 1)
        m, typ, _ = meta.split()
        box = 'code/' + path
        if path in MH_SETTINGS or BG.path_problem(box) or BG.denied(box):
            continue
        hit = BG.matching_rules(rs, box)
        if not hit or (hit[0].check is code_text and code_text(None, box)):     # a '**' folder: .py and .json only
            continue
        if typ != 'blob' or m not in ('100644', '100755'):
            raise SystemExit(f'code: {path} is a tracked {m} {typ}, not a plain file')
        want.append(path)
        mode[path] = 0o755 if m == '100755' else 0o644
    if dry:
        out = {}
        for p in want:
            with open(os.path.join(ROOT, p), 'rb') as f:
                out[p] = (f.read(), mode[p])
        return out
    raw = git('cat-file', '--batch', binary=True, inp=''.join(f'{commit}:{p}\n' for p in want).encode())
    out, i = {}, 0
    for p in want:
        j = raw.index(b'\n', i)
        hdr = raw[i:j].decode().split()
        if len(hdr) != 3 or hdr[1] != 'blob':
            raise SystemExit(f'code: git cat-file gave no blob for {p}')
        n = int(hdr[2])
        out[p] = (raw[j + 1:j + 1 + n], mode[p])
        i = j + 1 + n + 1
    return out


def git_pins(commit, paths):
    """{box path: sha256 of the blob at commit}: read again, apart from the archive's bytes."""
    raw = git('cat-file', '--batch', binary=True, inp=''.join(f'{commit}:{p}\n' for p in paths).encode())
    out, i = {}, 0
    for p in paths:
        j = raw.index(b'\n', i)
        hdr = raw[i:j].decode().split()
        if len(hdr) != 3 or hdr[1] != 'blob':
            out['code/' + p] = None
            i = j + 1
            continue
        n = int(hdr[2])
        out['code/' + p] = hashlib.sha256(raw[j + 1:j + 1 + n]).hexdigest()
        i = j + 1 + n + 1
    return out


def check_styles(doc=None):
    """OWN_STYLES are exactly the styles styles2.json (doc: the staged commit's) marks coil or p1."""
    doc = styles_doc() if doc is None else doc
    own = sorted(n for n, v in doc['styles'].items()
                 if ((v.get('params') or {}).get('source') or {}).get('kind') in OWN_KINDS)
    if sorted(OWN_STYLES) != own:
        raise SystemExit('OWN_STYLES is not the set of styles2.json\'s coil and p1 styles')


def blob_at(cid, rel):
    """The bytes of rel at commit cid, or None when the commit holds no such file."""
    raw = git('cat-file', '--batch', binary=True, inp=f'{cid}:{rel}\n'.encode())
    hdr, _, rest = raw.partition(b'\n')
    sp = hdr.decode('utf-8', 'replace').split()
    if len(sp) != 3 or sp[1] != 'blob':
        return None
    return rest[:int(sp[2])]


def self_pinned():
    """(repo path, the running file) of every laptop module that decides what is sent: this script, bundle_guard.py,
    TS14's licence_guard.py (bundle_guard loads it from this tree only), hdri_rule.py (the env check), prim/env.py and
    prim/hdri_manifest.py (the env part's pin and parser; PS1) and scene_server/prim/eyes.py (the eyes index
    check). NIT 6 of the final check, 16 Nov."""
    return ((SELF_REL, os.path.abspath(__file__)), (GUARD_REL, os.path.abspath(BG.__file__)),
            (LICENCE_REL, os.path.join(ROOT, LICENCE_REL)), (HDRI_REL, os.path.join(ROOT, HDRI_REL)),
            (ENV_PRIM_REL, os.path.join(ROOT, ENV_PRIM_REL)), (HMF_REL, os.path.join(ROOT, HMF_REL)),
            (EYES_PRIM_REL, os.path.join(ROOT, EYES_PRIM_REL)))


def self_pin(cid):
    """SHOULD 4: every self_pinned() file must be its blob at the staged commit, and the commit must hold
    the side script the box runs; otherwise nothing is staged or sent."""
    for rel, path in self_pinned():
        b = blob_at(cid, rel)
        try:
            running = BG.sha_file(path)
        except OSError:
            running = None
        if b is None or running is None or hashlib.sha256(b).hexdigest() != running:
            raise SystemExit(f'self-pin: the running {rel} is not its blob at {cid[:12]}: nothing is staged or sent')
    if blob_at(cid, SIDE_REL) is None:
        raise SystemExit(f'self-pin: {cid[:12]} holds no {SIDE_REL}: nothing is staged or sent')


def prereg_at(cid):
    """The PREREG text at commit cid."""
    return git('show', f'{cid}:{PREREG_REL}')


def profile_check(profile, parts):
    """A sendable stage holds exactly its run profile's parts (and only the profile's optional ones besides)."""
    if profile not in PROFILES:
        raise SystemExit(f'the run profile {profile!r} is not one of {sorted(PROFILES)}')
    need, may, got = set(PROFILES[profile]), set(OPTIONAL_PARTS.get(profile, ())), set(parts)
    if not need <= got or not got <= need | may:
        raise SystemExit(f'the {profile} profile needs exactly the parts {PROFILES[profile]}'
                         + (f' (it may add {OPTIONAL_PARTS[profile]})' if may else '') + f'; got {tuple(parts)}')


# --------------------------------------------------------------------------------------------------- stage
def stage(commit, parts=None, stage_dir=None, pinset_dir=None, prereg_text=None, profile='r3a'):
    """Everything the box gets, built and checked on the laptop; nothing is sent. Refused (SystemExit), with nothing
    left in the stage folder: an unregistered PREREG or a failed self-pin (except DRYRUN), a part with no pin, a
    source that fails source_problem() or TS14, parts that are not the run profile's (except DRYRUN), any pin-set or
    code fault, a refusal by either guard."""
    dry = commit == 'DRYRUN'
    if parts is None:
        if profile not in PROFILES:
            raise SystemExit(f'the run profile {profile!r} is not one of {sorted(PROFILES)}')
        parts = PROFILES[profile]
    parts = tuple(parts)
    if any(p not in PARTS for p in parts) or len(set(parts)) != len(parts):
        raise SystemExit(f'parts are names of {PARTS}, each once')
    cid = git('rev-parse', 'HEAD' if dry else f'{commit}^{{commit}}').strip()
    if prereg_text is None and dry:
        p = os.path.join(ROOT, PREREG_REL)
        if not os.path.isfile(p):
            raise SystemExit(f'DRYRUN: {PREREG_REL} is not in the tree; give the draft with --prereg PATH')
        with open(p, encoding='utf-8') as f:
            prereg_text = f.read()
    elif prereg_text is None:
        prereg_text = prereg_at(cid)
    if not dry:
        if PREREG_SHA256 is None or sha_text(prereg_text) != PREREG_SHA256:
            raise SystemExit('the PREREG is not the registered one (PREREG_SHA256 is unset or differs): nothing is '
                             'staged')
        self_pin(cid)
    pp = part_pins(prereg_text)
    rowsets = {p: read_pinset(p, pp.get(p), pinset_dir, profile) for p in parts}   # every pin and source first
    if not dry:
        profile_check(profile, parts)
    sdoc = styles_doc(None if dry else cid)
    check_styles(sdoc)
    sd = (stage_dir or STAGE) + ('_dryrun' if dry else '')
    if not BG.under_roots(sd):
        raise SystemExit('the stage folder must be on D: (it holds MetaHuman data)')
    if os.path.exists(os.path.join(sd, 'stage.json')):
        raise SystemExit(f'{sd} already holds a stage: nothing is overwritten (move it aside first)')
    src_items = [(rowsets[p][b][0], b) for p in parts for b in sorted(rowsets[p])]
    if src_items:                                     # TS14 on every source (its licensed roots, names and bytes)
        ok, text = BG.licence_verdict(src_items)
        print('the pin-set sources: ' + text, flush=True)
        if not ok:
            raise SystemExit('stage refused by the licence guard on a source: nothing is staged')
    rs = rules(parts, sdoc, profile)
    created, made = [], not os.path.isdir(sd)
    try:
        os.makedirs(sd, exist_ok=True)
        files = code_files(cid, dry, None if dry else profile)
        help_sha = None if dry else r3a_help_check(files, profile)
        pins = {'git': git_pins(cid, sorted(files))}
        plan, content = [], {}
        code_tar = os.path.join(sd, 'code.tar')
        created += [code_tar, code_tar + '.tmp']
        with tarfile.open(code_tar + '.tmp', 'w', format=tarfile.PAX_FORMAT) as t:
            for p in sorted(files):
                data, mode = files[p]
                t.addfile(_ti('code/' + p, len(data), mode), io.BytesIO(data))
                plan.append({'box': 'code/' + p, 'sha256': hashlib.sha256(data).hexdigest(),
                             'src': f'git:{cid}:{p}', 'via': code_tar})
                content['code/' + p] = data
        os.replace(code_tar + '.tmp', code_tar)
        uploads = ['code.tar']
        for part in parts:
            rows = rowsets[part]
            pins['pinset:' + part] = {b: s for b, (_, s) in rows.items()}
            out = os.path.join(sd, f'{part}.tar')
            created += [out, out + '.tmp']
            keep = {b for b in rows if any(r.check is not None for r in BG.matching_rules(rs, b))}
            pl, ct = build_part_tar(part, rows, out, keep)
            plan += pl
            content.update(ct)
            uploads.append(f'{part}.tar')
        r3a_check(plan, profile)
        v = BG.check_plan(plan, rs, ROLE, pins, content=content, deny=deny_of(profile))
        print(BG.verdict_text(v), flush=True)
        if not v['ok']:
            raise SystemExit('stage refused by the bundle guard: nothing may be sent')
        sums = BG.sums_text({e['box']: e['sha256'] for e in plan})
        created.append(os.path.join(sd, 'SHA256SUMS'))
        with open(os.path.join(sd, 'SHA256SUMS'), 'w') as f:
            f.write(sums)
        uploads.append('SHA256SUMS')
        ok, text = BG.licence_verdict([(os.path.join(sd, u), f'{W}/upload/{u}') for u in uploads])
        print(text, flush=True)
        if not ok:
            raise SystemExit('stage refused by the licence guard: nothing may be sent')
        created.append(os.path.join(sd, 'plan.json'))
        with open(os.path.join(sd, 'plan.json'), 'w') as f:
            json.dump({'plan': plan, 'pins': pins}, f)
        rec = {'what': 'M1 box v2 stage', 'commit': cid, 'dryrun': dry, 'prereg_sha256': sha_text(prereg_text),
               'profile': None if dry else profile, 'role': ROLE, 'parts': list(parts), 'files': len(plan),
               'bundle_guard': BG.VERSION, 'uploads': {u: BG.sha_file(os.path.join(sd, u)) for u in uploads},
               'plan_sha256': BG.sha_file(os.path.join(sd, 'plan.json')), 'r3a_help_manifest_sha256': help_sha,
               'staged_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
        created.append(os.path.join(sd, 'stage.json'))
        with open(os.path.join(sd, 'stage.json'), 'w') as f:
            json.dump(rec, f, indent=1)
    except BaseException:                             # NIT 4: a refusal leaves nothing staged
        for f in created:
            if os.path.lexists(f):
                os.remove(f)
        if made:
            try:
                os.rmdir(sd)
            except OSError:
                pass
        raise
    print('@@STAGE_OK@@', json.dumps({k: rec[k] for k in ('commit', 'dryrun', 'files', 'parts')}), flush=True)
    return rec


def tar_members(path, keep=()):
    """({member name: sha256}, {name: bytes} for the names in keep) of a tar read as a stream: nothing is unpacked.
    Refused: a member that is not a regular file, an ill-formed or a repeated name."""
    got, kept = {}, {}
    with open(path, 'rb') as f, tarfile.open(fileobj=f, mode='r|') as t:
        for m in t:
            if not m.isreg():
                raise SystemExit(f'{os.path.basename(path)}: a member is not a regular file: nothing is sent')
            if BG.path_problem(m.name) or m.name in got:
                raise SystemExit(f'{os.path.basename(path)}: a member name is ill-formed or repeated: nothing is sent')
            h, buf = hashlib.sha256(), ([] if m.name in keep else None)
            r = t.extractfile(m)
            for b in iter(lambda: r.read(BG.CHUNK), b''):
                h.update(b)
                if buf is not None:
                    buf.append(b)
            got[m.name] = h.hexdigest()
            if buf is not None:
                kept[m.name] = b''.join(buf)
    return got, kept


def load_stage(stage_dir=None, pinset_dir=None):
    """The staged files, checked again from the bytes that will be sent (MUST 2); stage.json and plan.json
    are not trusted:
      1. the stage is not a DRYRUN; its PREREG is the registered one, and so is the PREREG blob at its commit; the
         running script and guard are their blobs at that commit (self-pin);
      2. its parts are its run profile's, and the uploads are exactly code.tar, one tar per part and SHA256SUMS, each
         hashing as recorded; plan.json is the recorded one;
      3. the pins are derived again: git blobs at the commit, and the pin-sets of that PREREG (sources checked again);
         plan.json must be exactly the plan they give;
      4. every tar is streamed (never unpacked): regular members only, whose names and sha256s are exactly the derived
         rows for that tar;
    then the bundle guard (content checks on the streamed bytes), SHA256SUMS == the plan, and TS14 on every upload."""
    sd = stage_dir or STAGE
    rec = _json_of(os.path.join(sd, 'stage.json'))
    if not isinstance(rec, dict) or rec.get('dryrun') is not False:
        raise SystemExit('a DRYRUN stage is never sent')
    if PREREG_SHA256 is None or rec.get('prereg_sha256') != PREREG_SHA256:
        raise SystemExit('the stage was not made under the registered PREREG: nothing is sent')
    cid = rec.get('commit')
    if not isinstance(cid, str) or not re.fullmatch(r'[0-9a-f]{40}', cid) or \
            git('rev-parse', f'{cid}^{{commit}}').strip() != cid:
        raise SystemExit('the staged commit is not a commit of this repository: nothing is sent')
    text = prereg_at(cid)
    if sha_text(text) != PREREG_SHA256:
        raise SystemExit('the PREREG at the staged commit is not the registered one: nothing is sent')
    self_pin(cid)
    parts = tuple(rec.get('parts') or ())
    if any(p not in PARTS for p in parts) or len(set(parts)) != len(parts):
        raise SystemExit('the staged parts are not names of PARTS, each once: nothing is sent')
    profile_check(rec.get('profile'), parts)
    want = ['code.tar'] + [f'{p}.tar' for p in parts] + ['SHA256SUMS']
    ups = rec.get('uploads')
    if not isinstance(ups, dict) or sorted(ups) != sorted(want):
        raise SystemExit('the uploads are not exactly code.tar, one tar per part and SHA256SUMS: nothing is sent')
    for u in want:
        p = os.path.join(sd, u)
        if not os.path.isfile(p) or os.path.islink(p) or BG.sha_file(p) != ups[u]:
            raise SystemExit(f'{u} changed after stage: nothing is sent')
    if BG.sha_file(os.path.join(sd, 'plan.json')) != rec.get('plan_sha256'):
        raise SystemExit('plan.json is not the staged one')
    pj = _json_of(os.path.join(sd, 'plan.json'))
    files = code_files(cid, False, rec.get('profile'))
    if r3a_help_check(files, rec.get('profile')) != rec.get('r3a_help_manifest_sha256'):
        raise SystemExit('the stage records another R3a help tree manifest than the pinned one: nothing is sent')
    pins = {'git': git_pins(cid, sorted(files))}
    rows = {'code.tar': {'code/' + p: (f'git:{cid}:{p}', hashlib.sha256(d).hexdigest())
                         for p, (d, _m) in files.items()}}
    pp = part_pins(text)
    for part in parts:
        r = read_pinset(part, pp.get(part), pinset_dir, rec.get('profile'))
        pins['pinset:' + part] = {b: s for b, (_, s) in r.items()}
        rows[f'{part}.tar'] = r
    derived = [{'box': b, 'sha256': s, 'src': src, 'via': os.path.join(sd, u)}
               for u, r in rows.items() for b, (src, s) in sorted(r.items())]
    plan = pj.get('plan') if isinstance(pj, dict) else None
    try:
        same = sorted(plan, key=lambda e: e['box']) == sorted(derived, key=lambda e: e['box'])
    except (TypeError, KeyError):
        same = False
    if not same:
        raise SystemExit('plan.json is not the plan derived again from the commit and the pin-sets: nothing is sent')
    rs = rules(parts, styles_doc(cid), rec.get('profile'))
    content = {}
    for u, r in rows.items():
        keep = {b for b in r if any(x.check is not None for x in BG.matching_rules(rs, b))}
        got, kept = tar_members(os.path.join(sd, u), keep)
        if got != {b: s for b, (_, s) in r.items()}:
            raise SystemExit(f'{u}: its members are not exactly the derived rows (name and sha256): nothing is sent')
        content.update(kept)
    r3a_check(derived, rec.get('profile'))
    v = BG.check_plan(derived, rs, ROLE, pins, content=content, deny=deny_of(rec.get('profile')))
    if not v['ok']:
        print(BG.verdict_text(v), flush=True)
        raise SystemExit('the staged plan is refused by the bundle guard: nothing is sent')
    want_sums = BG.sums_text({e['box']: e['sha256'] for e in derived})
    with open(os.path.join(sd, 'SHA256SUMS')) as f:
        if f.read() != want_sums:
            raise SystemExit('SHA256SUMS is not the staged plan: nothing is sent')
    ok, text = BG.licence_verdict([(os.path.join(sd, u), f'{W}/upload/{u}') for u in want])
    print(text, flush=True)
    if not ok:
        raise SystemExit('the staged files are refused by the licence guard: nothing is sent')
    return sd, rec


# --------------------------------------------------------------------------------------------------- box
def registered():
    if PREREG_SHA256 is None:
        raise SystemExit('the M1 box v2 PREREG is not registered: no box (the coordinator registers it first)')


def env_vb():
    """The vastbox files of this session: ENV_VB, or a box round's own when all three of VB_OVERRIDE are set (absolute
    paths outside the repository; runner/box_round.py stage_m1, L1a F2). Some but not all set: refused."""
    got = {k: os.environ.get(k) or None for k in VB_OVERRIDE}
    if not any(got.values()):
        return dict(ENV_VB)
    if not all(got.values()):
        raise SystemExit(f'set all of {VB_OVERRIDE} or none: no box call')
    root = os.path.realpath(ROOT)
    for k, v in got.items():
        real = os.path.realpath(v)
        if not os.path.isabs(v) or real == root or real.startswith(root + os.sep):
            raise SystemExit(f'{k} must be an absolute path outside the repository: no box call')
    return {'VASTBOX_STATE': got['M1V2_VASTBOX_STATE'], 'VASTBOX_LOG': got['M1V2_VASTBOX_LOG'],
            'VASTBOX_JOURNAL': got['M1V2_VASTBOX_JOURNAL']}


def box_state():
    """This session's vastbox state (its JSON file), or {}."""
    try:
        with open(env_vb()['VASTBOX_STATE']) as f:
            st = json.load(f)
    except (OSError, ValueError):
        return {}
    return st if isinstance(st, dict) else {}


def need_vastbox():
    """VB, when the box-rental tool is there; else a clear stop (bench/vastbox.py is not in this repository)."""
    if not os.path.isfile(VB):
        raise SystemExit('needs bench/vastbox.py (the box-rental tool), which this repository does not ship')
    return VB


def vb(*args, timeout=None, check=True, capture=False):
    e = dict(os.environ, **env_vb())
    r = subprocess.run([sys.executable, '-I', need_vastbox(), *args], env=e, timeout=timeout, text=True,
                       capture_output=capture, stdin=subprocess.DEVNULL)
    if check and r.returncode != 0:
        raise SystemExit(f'vastbox {args[0]} failed ({r.returncode})' + (f': {(r.stdout + r.stderr)[-600:]}'
                                                                          if capture else ''))
    return r


def ssh(cmd, timeout=900, check=True):
    r = vb('ssh', cmd, '--timeout', str(timeout), check=False, capture=True)
    out = r.stdout + r.stderr
    if check and r.returncode != 0:
        print(out[-3000:])
        raise SystemExit(f'box command failed ({r.returncode})')
    return out


def put(local, name, sha):
    """One upload: hashed again right before it is sent (a file changed after the check is refused), then sent by
    vastbox put, whose licence guard runs again (exit 5 stops everything). The only sending path of this script."""
    if BG.sha_file(local) != sha:
        raise SystemExit(f'{name} changed after the check: nothing more is sent')
    vb('put', local, f'{W}/upload/{name}', '--limit-kbps', LIM)


def upload_cmd(u, h, w=W):
    """The box command for one upload u (a fixed name: code.tar, <part>.tar or SHA256SUMS): its sha256 must be h before
    it is used; a mismatch removes it and fails. A tar is then unpacked into w and removed."""
    fin = (f'tar xf {u} -C {w} --no-same-owner --no-same-permissions && rm -f {u}' if u.endswith('.tar') else
           f'mv {u} {w}/{u}')
    return (f'set -e; cd {w}/upload; h=$(sha256sum {u} | cut -c1-64); if [ "$h" != {h} ]; then rm -f {u}; '
            f'echo UPLOAD_BAD {u}; exit 1; fi; {fin}; echo {h} > {w}/ready/{u}; echo UPLOAD_OK {u}')


def push(stage_dir=None):
    """Every staged upload, after load_stage's checks; each archive's sha256 is checked on the box before it is
    unpacked into W, then it is removed (the box-side TS14 check then reads the unpacked files)."""
    registered()
    sd, rec = load_stage(stage_dir)
    ssh(f'mkdir -p {W}/upload {W}/ready', timeout=60)
    for u, h in rec['uploads'].items():
        put(os.path.join(sd, u), u, h)
        print(ssh(upload_cmd(u, h), timeout=1800).strip()[-200:], flush=True)
    print('@@PUSHED@@', len(rec['uploads']))


def verify(stage_dir=None):
    """The box-side check (m1_box_v2_side.py check) against the staged SHA256SUMS's sha256. It passes only when the
    box command exits 0 (ssh's check) and its last line is exactly '@@BOX_CHECK_OK@@ <n> files', n the number of
    SHA256SUMS rows."""
    sd = stage_dir or STAGE
    rec = _json_of(os.path.join(sd, 'stage.json'))
    want = (rec.get('uploads') or {}).get('SHA256SUMS') if isinstance(rec, dict) else None
    p = os.path.join(sd, 'SHA256SUMS')
    if not isinstance(want, str) or not BG.HEX64.fullmatch(want) or not os.path.isfile(p) or BG.sha_file(p) != want:
        raise SystemExit('the staged SHA256SUMS is missing or changed: no box step runs')
    with open(p, encoding='utf-8') as f:
        n = len(BG.read_sums(f.read()))
    out = ssh(f'cd {W} && python3 -I -B {W}/code/{SIDE_REL} check {W} {want} 2>&1', timeout=3600)
    print(out[-4000:])
    if out.rstrip('\n').rsplit('\n', 1)[-1] != f'@@BOX_CHECK_OK@@ {n} files':
        raise SystemExit('the box-side check did not pass: no box step runs')
    return out


def extend(arg):
    """vastbox `extend N` sets the deadline to now + N minutes, so it can shorten it (L1a F2): refused when now + N
    is not later than the recorded deadline; afterwards the deadline is read back and must be later than before and
    about now + N. N is at most DEADLINE_MIN (the on-box timer stays at 90 minutes or less from now)."""
    try:
        n = float(arg)
    except (TypeError, ValueError):
        raise SystemExit(f'extend N: N is minutes, not {arg!r}') from None
    if not 0 < n <= DEADLINE_MIN:
        raise SystemExit(f'extend N: N is in (0, {DEADLINE_MIN}] minutes')
    st = box_state()
    before = st.get('deadline')
    if not st.get('id') or st.get('deleted') or not isinstance(before, (int, float)):
        raise SystemExit('extend: no live box recorded: nothing sent')
    now = time.time()
    if now + n * 60 <= before:
        raise SystemExit(f'extend {arg}: the deadline is {(before - now) / 60:.1f} min away already; now + {n:g} min '
                         'would shorten it: refused, nothing sent')
    vb('extend', f'{n:g}')
    after = box_state().get('deadline')
    if not isinstance(after, (int, float)) or after < before or after < now + n * 60 - 60:
        raise SystemExit(f'extend: the deadline read back ({after}) is not later than before ({before}) or not now + '
                         f'{n:g} min: CHECK THE BOX')
    print(f'deadline {(after - time.time()) / 60:.1f} min from now (it was {(before - now) / 60:.1f})', flush=True)
    return after


def fetch():
    """W/out as out.tgz to FETCH (D:), its sha256 taken on the box and compared with the laptop copy's (L1a F2); a
    mismatch keeps nothing. Never over an earlier fetch."""
    dest = os.path.join(FETCH, 'out.tgz')
    if os.path.exists(dest):
        raise SystemExit(f'{FETCH} already holds a fetch: nothing is overwritten')
    os.makedirs(FETCH, exist_ok=True)
    ssh(f'cd {W} && tar czf {W}/out.tgz out', timeout=600)
    lines = ssh(f'sha256sum {W}/out.tgz | cut -c1-64', timeout=600).strip().splitlines()
    want = lines[-1].strip() if lines else ''
    if not BG.HEX64.fullmatch(want):
        raise SystemExit('fetch: the box gave no sha256 for out.tgz: nothing fetched')
    part = dest + '.part'
    if os.path.lexists(part):
        os.remove(part)
    vb('get', f'{W}/out.tgz', part)
    got = BG.sha_file(part) if os.path.isfile(part) else None
    if got != want:
        if os.path.lexists(part):
            os.remove(part)
        raise SystemExit(f'fetch: the copy\'s sha256 {str(got)[:16]} is not the box\'s {want[:16]}: nothing kept')
    os.replace(part, dest)
    with open(dest + '.sha256', 'w') as f:
        f.write(f'{want}  out.tgz\n')
    print('@@FETCHED@@', want, flush=True)
    return dest, want


def finish():
    """vastbox delete and status, then the cost from the state (L1a F2): the live price, the billed minutes and USD.
    A delete that is not confirmed (delete's exit, or the state not deleted) is refused loudly."""
    r = vb('delete', check=False)
    vb('status', check=False)
    st = box_state()
    print(f"COST box {st.get('id')}: USD {float(st.get('dph') or 0):.3f}/h ({st.get('dph_kind')}); billed "
          f"{st.get('billed_min')} min -> USD {st.get('billed_usd')}; deleted {st.get('deleted')}", flush=True)
    if r.returncode != 0 or st.get('deleted') is not True or st.get('delete_unconfirmed'):
        raise SystemExit(f"!!! box {st.get('id')}: DELETE NOT CONFIRMED (delete exit {r.returncode}): it may be "
                         'billing; run finish again and CHECK THE VAST CONSOLE !!!')
    return st


def step(name):
    if name not in BOX_STEPS:
        raise SystemExit(f'box step {name!r} is not registered (registered: {BOX_STEPS})')
    verify()
    if name == 'check':
        return
    print(ssh(f'python3 -I -B {W}/code/{SIDE_REL} {name}', timeout=3000, check=False)[-6000:])


def main(argv):
    ap = argparse.ArgumentParser(prog='m1_box_v2.py')
    ap.add_argument('what')
    ap.add_argument('arg', nargs='?')
    ap.add_argument('spec', nargs='?')
    ap.add_argument('--parts', default=None)
    ap.add_argument('--profile', default='r3a')
    ap.add_argument('--prereg', default=None)
    ap.add_argument('--ruling', default=None, help='the coordinator\'s ruling for this box step (box verbs)')
    a = ap.parse_args(argv[1:])
    w = a.what
    if w in BOX_VERBS:
        if not isinstance(a.ruling, str) or len(a.ruling.strip()) < 8:
            raise SystemExit(f'{w} reaches Vast or the box: it needs --ruling TEXT (the coordinator\'s ruling for this '
                             'step, at least 8 characters); nothing done')
        print(f'@@RULING@@ {w}: {a.ruling.strip()[:300]}', flush=True)
    if w == 'pinset':
        make_pinset(a.arg or '', a.spec or '')
    elif w == 'stage':
        parts = None if a.parts is None else tuple(p for p in a.parts.split(',') if p)
        text = None
        if a.prereg is not None:
            if a.arg != 'DRYRUN':
                raise SystemExit('--prereg is for DRYRUN only: a real stage reads the PREREG at its commit')
            with open(a.prereg, encoding='utf-8') as f:
                text = f.read()
        stage(a.arg or '', parts, prereg_text=text, profile=a.profile)
    elif w == 'check':
        load_stage()
        print('@@CHECK_OK@@')
    elif w == 'create':                         # foreground; never wrapped in `timeout`
        registered()
        load_stage()
        vb('create', '--gpu', GPU, '--max-dph', MAX_DPH, '--disk', DISK_GB, '--deadline-min', str(DEADLINE_MIN),
           '--label', f'chargen-m1v2-{ROLE}')
    elif w in ('status', 'delete'):
        vb(w)
    elif w == 'extend':
        extend(a.arg)
    elif w == 'smi':
        print(ssh('date -u +%T; nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu,power.draw '
                  '--format=csv,noheader', timeout=60))
    elif w == 'push':
        push()
    elif w == 'verify':
        verify()
    elif w == 'run':
        step(a.arg or '')
    elif w == 'log':
        print(ssh(f'tail -n 60 {W}/out/logs/{a.arg}.log', timeout=60, check=False))
    elif w == 'fetch':
        fetch()
    elif w == 'finish':
        finish()
    else:
        print(__doc__)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
