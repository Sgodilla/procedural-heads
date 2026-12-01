"""Build the drawable HDRI manifest and its frozen subset (P3). LAPTOP ONLY: the trusted
side. Reads P2's serverlib.hdri_rule (drawable_ids(), drawable(), catalogue(); JSON only, no image is opened) and mh_env's
pinned frozen set (env_stats.load_frozen); writes, into a new folder:
  hdri_manifest.json   the drawable rows (scene_server/prim/hdri_manifest.py: the schema, canonical JSON)
  hdri_stats_subset.json + maps/<md5>_256x128.npy   the frozen set's entries and maps of those rows only, unchanged
  SHA256SUMS           every file above
then checks what it wrote: the manifest loads at its own sha256 and its subset checks (maps included); its sources
are today's pins (frozen set, catalogue, hdri_rule.py, H3 registration and list, people detector); the manifest's
ids are drawable_ids()'s keys and each row's class is drawable_ids()'s; drawable(id, md5) accepts every row; each
subset entry is the full set's entry in canonical JSON and each map the full set's map byte for byte; env_stats
loads the subset at its sha256 and takes it as its strict set.

  python3 -I -B scene_server/tools/build_hdri_manifest.py <new out folder>        (the folder must not exist)

Prints counts and sha256s only: never an HDRI id, a group name or a reason an id is not drawable.
"""
import hashlib
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SS = os.path.dirname(HERE)
ROOT = os.path.dirname(SS)
for p in (os.path.join(ROOT, 'design', 'primitives'), os.path.join(ROOT, 'mh_env'), SS):
    if p not in sys.path:
        sys.path.insert(0, p)

from serverlib import hdri_rule as HR  # noqa: E402
import env_stats as S  # noqa: E402
import env_meter as EM  # noqa: E402
from prim import hdri_manifest as HM  # noqa: E402

MANIFEST_NAME = 'hdri_manifest.json'


def sha_file(p):
    return HM.sha256_file(p)


def read_bytes(p):
    with open(p, 'rb') as f:
        return f.read()


def sources(fz):
    """The pins the manifest is built from (shas only): a manifest whose sources differ from these is stale."""
    rule_py = os.path.join(ROOT, 'design', 'primitives', 'serverlib', 'hdri_rule.py')
    return {'frozen_sha256': fz['sha256'], 'catalogue_sha256': sha_file(HR.CATALOGUE),
            'hdri_rule_sha256': sha_file(rule_py), 'h3_registration_sha256': HR.H3_REGISTRATION_SHA256,
            'h3_list_sha256': HR.H3_LIST_SHA256, 'people_detect_sha256': HR.PEOPLE_DETECT_SHA256}


def build(out):
    if os.path.lexists(out):
        raise SystemExit('the out folder exists: the builder writes a new folder only')
    assert HM.STATS_VERSION == EM.STATS_VERSION and (HM.MAP_W, HM.MAP_H) == (EM.MAP_W, EM.MAP_H)
    assert HM.stats_key('0' * 32) == EM.stats_key('0' * 32)
    assert HM.map_name('0' * 32) == os.path.basename(EM.map_path('', '0' * 32))
    drawable = HR.drawable_ids()
    if not drawable:
        raise SystemExit('drawable_ids() is empty: the H3 reserve or the people rule cannot be checked (fail closed)')
    fz = S.load_frozen()                                    # the pinned full set (FROZEN_SHA256)
    assert fz['sha256'] == S.FROZEN_SHA256 == HR.FROZEN_STATS_SHA256
    cat = HR.catalogue()
    if not cat:
        raise SystemExit("mh_env's catalogue is not readable")
    by_id = {}
    for k, e in fz['stats'].items():
        if k.startswith(HM.STATS_VERSION + '|md5:'):
            by_id.setdefault(e.get('hdri_id'), []).append(e)
    rows, entries, bad = [], {}, {'no_frozen_entry': 0, 'two_frozen_entries': 0, 'drawable_refuses_md5': 0,
                                  'id_form': 0, 'map_sha': 0}
    for hid in sorted(drawable):
        es = by_id.get(hid) or []
        if len(es) != 1:
            bad['no_frozen_entry' if not es else 'two_frozen_entries'] += 1
            continue
        e = es[0]
        if not HR.drawable(hid, md5=e['md5'])[0]:
            bad['drawable_refuses_md5'] += 1
            continue
        if not HM.ID_RE.fullmatch(hid):
            bad['id_form'] += 1
            continue
        if sha_file(S.frozen_map_path(e['md5'])) != e['map_sha256']:
            bad['map_sha'] += 1
            continue
        c = cat.get(hid) or {}
        wb = c.get('whitebalance_k')
        rows.append({'id': hid, 'class': drawable[hid], 'md5': e['md5'], 'files_hash': c.get('files_hash'),
                     'whitebalance_k': float(wb) if isinstance(wb, (int, float)) and not isinstance(wb, bool) else None,
                     'map_sha256': e['map_sha256'], 'entry_sha256': HM.sha256_bytes(HM.canonical(e))})
        entries[HM.stats_key(e['md5'])] = e
    if any(bad.values()):
        raise SystemExit(f'drawable ids the builder cannot row (counts): {bad}')
    tmp = out + '.partial'
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(os.path.join(tmp, HM.MAPS_DIR))
    sub = {'meta': dict(fz['meta'], subset_of=fz['sha256'], manifest_rows=len(rows)), 'stats': entries}
    sub_raw = HM.canonical(sub)
    with open(os.path.join(tmp, HM.SUBSET_NAME), 'wb') as f:
        f.write(sub_raw)
    for r in rows:
        shutil.copyfile(S.frozen_map_path(r['md5']), os.path.join(tmp, HM.MAPS_DIR, HM.map_name(r['md5'])))
    mfst = {'schema': HM.SCHEMA, 'n': len(rows), 'rows': rows,
           'subset': {'file': HM.SUBSET_NAME, 'sha256': HM.sha256_bytes(sub_raw)},
           'sources': sources(fz),
           'builder': {'path': 'scene_server/tools/build_hdri_manifest.py', 'sha256': sha_file(os.path.abspath(__file__))}}
    mfst_raw = HM.canonical(mfst)
    with open(os.path.join(tmp, MANIFEST_NAME), 'wb') as f:
        f.write(mfst_raw)
    files = [MANIFEST_NAME, HM.SUBSET_NAME] + [f'{HM.MAPS_DIR}/{HM.map_name(r["md5"])}' for r in rows]
    with open(os.path.join(tmp, HM.SUMS_NAME), 'w') as f:
        for rel in files:
            f.write(f'{sha_file(os.path.join(tmp, rel))}  {rel}\n')
    os.rename(tmp, out)
    return HM.sha256_bytes(mfst_raw), check(out, HM.sha256_bytes(mfst_raw), fz, drawable)


def check(out, mfst_sha, fz=None, drawable=None):
    """The checks of the module docstring on a built folder; returns the counts it prints."""
    fz = fz or S.load_frozen()
    drawable = drawable if drawable is not None else HR.drawable_ids()
    m = HM.load(os.path.join(out, MANIFEST_NAME), mfst_sha)
    sub_p = HM.check_subset(m, out, maps=True)
    assert m.sources == sources(fz), 'the manifest was built from other pins (stale: build it again and re-pin)'
    assert list(m.ids) == sorted(drawable), 'the manifest ids are not drawable_ids()'
    assert all(m.rows[h]['class'] == drawable[h] for h in m.ids), 'a manifest class is not drawable_ids()'
    assert all(HR.drawable(h, md5=m.rows[h]['md5'])[0] for h in m.ids), 'drawable() refuses a manifest row'
    with open(sub_p, 'rb') as f:
        sub = json.loads(f.read())
    for h in m.ids:
        k = HM.stats_key(m.rows[h]['md5'])
        assert HM.canonical(sub['stats'][k]) == HM.canonical(fz['stats'][k]), 'a subset entry is not the full set'
        a = read_bytes(os.path.join(out, HM.MAPS_DIR, HM.map_name(m.rows[h]['md5'])))
        assert a == read_bytes(S.frozen_map_path(m.rows[h]['md5'])), 'a subset map is not the full set'
    fz_sub = S.load_frozen(sub_p, m.subset['sha256'])
    S.set_strict(fz_sub, m.subset['sha256'])
    try:
        n_strict = sum(1 for h in m.ids if S.stats_for_md5(m.rows[h]['md5'])[1] == 'frozen')
    finally:
        S.set_strict(None)
    with open(os.path.join(out, HM.SUMS_NAME)) as f:
        listed = [x.split('  ', 1)[1].strip() for x in f]
    assert sorted(listed) == sorted([MANIFEST_NAME, HM.SUBSET_NAME]
                                    + [f'{HM.MAPS_DIR}/{HM.map_name(m.rows[h]["md5"])}' for h in m.ids])
    by_class = {}
    for h in m.ids:
        by_class[m.rows[h]['class']] = by_class.get(m.rows[h]['class'], 0) + 1
    return {'rows': len(m.ids), 'by_class': dict(sorted(by_class.items())), 'manifest_sha256': mfst_sha,
            'subset_sha256': m.subset['sha256'], 'maps': len(m.ids), 'strict_reads': n_strict,
            'whitebalance_k_null': sum(1 for h in m.ids if m.rows[h]['whitebalance_k'] is None),
            'files_hash_null': sum(1 for h in m.ids if m.rows[h]['files_hash'] is None),
            'sha256sums_sha256': sha_file(os.path.join(out, HM.SUMS_NAME))}


def main(argv):
    if len(argv) != 1:
        raise SystemExit(__doc__)
    sha, counts = build(os.path.abspath(argv[0]))
    print(json.dumps(counts, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
