"""Per-step timing, export sizes, failures and retries of the Creator batch; what a character library would cost.
Plain Python (no Unreal, no numpy needed). chargen mh_trial, widened trial, 2026-11-10.

  python3 -I mh_trial/ue/timing.py --ue-out out/mh_trial/ue_out [--only-kinds base,swap]      # after the fetch
ue/mh_generate.py calls write_character() after every character and write_summary() at the end of a run, so the files
exist on the box too; this script rebuilds them from the records (record.json per character).

Why: the user's cost question is whether Epic's cloud is needed only for a LIBRARY of a few hundred to about two
thousand characters, with the 40,000 identities then recombined locally. Library price = characters x minutes per
character x USD per editor hour, so the trial must measure minutes per character, by step, with the failure rate.

Per character -> <ue_out>/<id>/timing.json
  steps        seconds by step, from the per-call record (every Creator call is logged with its duration):
               local_edits (create, coefficients, face state, skin settings), rig_request (cloud), texture_request
               (cloud; one entry per request, 4K and 8K apart), assembly (UE Cine build), export_dcc, export_dna,
               export_geometry_fbx, export_materials, manifest
  requests     every cloud request on its own: tool, resolution, attempt, ok, seconds, error text (shortened)
  retries, retry_wait_s, failures
  work_s       sum of all call durations; active_s = work_s + retry waits; span_s = first call start to last call end
  export       bytes and file counts on disk per export folder (dcc, dna, fbx, materials, baked, dcc_8k) and in total
Summary -> <ue_out>/timing_summary.json and timing_summary.md
  per step: n, median, p90, max seconds; minutes per character (median, p90); cloud failure and retry rates; export
  size per character; what one library character costs in minutes with / without the steps a library does not need
  session: time of the sign-in request, first and last successful cloud call, the longest stretch the signed-in
  session was seen to stay valid, and every failure whose text looks like an authentication problem
"""
import argparse
import json
import math
import os
import re
import time

STEP_OF = [('local_edits', ('mh.create_character', 'mh.try_add_object_to_edit', 'mh.blend_presets', 'mh.mix_coefficients',
                            'mh.get_face_model_coefficients', 'mh.set_face_model_coefficients', 'mh.commit_face_state',
                            'mh.commit_skin_settings', 'mh.remove_object_to_edit')),
           ('rig_request', ('mh.request_auto_rigging',)), ('texture_request', ('mh.request_texture_sources',)),
           ('assembly', ('mh.build_meta_human',)), ('export_dcc', ('mh.export_dcc',)), ('export_dna', ('mh.export_dna',)),
           ('export_geometry_fbx', ('mh.export_geometry',)), ('export_materials', ('mh.export_materials',)),
           ('manifest', ('trial.manifest',))]
STEPS = [s for s, _ in STEP_OF] + ['other']
CLOUD_STEPS = ('rig_request', 'texture_request')
EXPORT_DIRS = ('dcc', 'dna', 'fbx', 'materials', 'baked', 'dcc_8k')
LIBRARY_STEPS = ('local_edits', 'rig_request', 'texture_request', 'export_dcc', 'export_dna')     # what a library export needs
AUTH_RE = re.compile(r'(?i)auth|log.?in|logged|sign.?in|token|expired|unauthor|\b401\b|\b403\b|\bEOS\b|credential')


def step_of(tool):
    for step, names in STEP_OF:
        if any(tool.startswith(n) for n in names):
            return step
    return 'other'


def dir_stats(path):
    n = b = 0
    for r, _d, fs in os.walk(path):
        for f in fs:
            try:
                b += os.path.getsize(os.path.join(r, f))
                n += 1
            except OSError:
                pass
    return {'files': n, 'bytes': b}


def character_timing(rec, cdir=None):
    """Timing dict of one character from its record (ue/mh_generate.py Record)."""
    calls = [c for c in rec.get('calls', []) if not c.get('dry')]
    steps = {s: {'calls': 0, 'ok': 0, 'failed': 0, 'seconds': 0.0, 'seconds_failed': 0.0} for s in STEPS}
    requests, failures, retry_wait = [], [], 0.0
    for c in calls:
        s = step_of(c['tool'])
        d = float(c.get('dur_s') or 0.0)
        st = steps[s]
        st['calls'] += 1
        if c.get('ok'):
            st['ok'] += 1
            st['seconds'] += d
        else:
            st['failed'] += 1
            st['seconds_failed'] += d
            failures.append({'tool': c['tool'], 'attempt': c.get('attempt', 1), 't0': c.get('t0'), 'dur_s': d,
                             'error': str(c.get('error'))[:240], 'auth_like': bool(AUTH_RE.search(str(c.get('error'))))})
        retry_wait += float(c.get('retry_wait_s') or 0.0)
        if s in CLOUD_STEPS:
            requests.append({'step': s, 'tool': c['tool'],
                             'resolution': (c.get('args') or {}).get('resolution') if s == 'texture_request' else None,
                             'attempt': c.get('attempt', 1), 'ok': bool(c.get('ok')), 'dur_s': d, 't0': c.get('t0'),
                             't0_epoch': c.get('t0_epoch'), 'error': None if c.get('ok') else str(c.get('error'))[:240]})
    for st in steps.values():
        st['seconds'], st['seconds_failed'] = round(st['seconds'], 2), round(st['seconds_failed'], 2)
    work = sum(float(c.get('dur_s') or 0.0) for c in calls)
    ep = [(c['t0_epoch'], c['t0_epoch'] + float(c.get('dur_s') or 0.0)) for c in calls if c.get('t0_epoch')]
    out = {'id': rec.get('id'), 'kind': (rec.get('spec') or {}).get('kind'), 'sessions': len(rec.get('sessions', [])),
           'steps': steps, 'requests': requests, 'retries': sum(1 for c in calls if int(c.get('attempt') or 1) > 1),
           'retry_wait_s': round(retry_wait, 2), 'failures': failures, 'work_s': round(work, 1),
           'active_s': round(work + retry_wait, 1), 'span_s': round(max(e for _s, e in ep) - min(s for s, _e in ep), 1) if ep else None,
           'library_s': round(sum(steps[s]['seconds'] + steps[s]['seconds_failed'] for s in LIBRARY_STEPS) + retry_wait, 1),
           'finished': any(c['tool'].startswith('trial.manifest') and c.get('ok') for c in calls)}
    if cdir and os.path.isdir(cdir):
        ex = {d: dir_stats(os.path.join(cdir, d)) for d in EXPORT_DIRS if os.path.isdir(os.path.join(cdir, d))}
        out['export'] = dict(ex, total={'files': sum(x['files'] for x in ex.values()), 'bytes': sum(x['bytes'] for x in ex.values())})
    return out


def write_character(cdir, rec=None):
    rec = rec if rec is not None else json.load(open(os.path.join(cdir, 'record.json')))
    t = character_timing(rec, cdir)
    tmp = os.path.join(cdir, 'timing.json.tmp')
    json.dump(t, open(tmp, 'w'), indent=1)
    os.replace(tmp, os.path.join(cdir, 'timing.json'))
    return t


def pct(v, q):
    """Linear-interpolated percentile of a non-empty list (q in 0..100)."""
    v = sorted(v)
    if len(v) == 1:
        return v[0]
    x = (len(v) - 1) * q / 100.0
    lo = int(math.floor(x))
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (x - lo)


def stat(v, nd=1):
    v = [float(x) for x in v]
    return {'n': len(v), 'median': round(pct(v, 50), nd), 'p90': round(pct(v, 90), nd), 'max': round(max(v), nd)} if v else {'n': 0}


def session_facts(ts, signin=None, checks=None):
    """How long the signed-in editor session was seen to work, from the cloud requests of every character."""
    reqs = sorted((r for t in ts for r in t['requests'] if r.get('t0_epoch')), key=lambda r: r['t0_epoch'])
    ok = [r for r in reqs if r['ok']]
    out = {'signin_request_epoch': (signin or {}).get('t_request'), 'cloud_requests': len(reqs), 'cloud_ok': len(ok)}
    if ok:
        first, last = ok[0]['t0_epoch'], ok[-1]['t0_epoch'] + ok[-1]['dur_s']
        gaps = [b['t0_epoch'] - (a['t0_epoch'] + a['dur_s']) for a, b in zip(ok, ok[1:])]
        out.update(first_ok=time.strftime('%Y-%m-%dT%H:%M:%S', time.localtime(first)),
                   last_ok=time.strftime('%Y-%m-%dT%H:%M:%S', time.localtime(last)),
                   valid_for_at_least_h=round((last - (out['signin_request_epoch'] or first)) / 3600.0, 2),
                   longest_idle_gap_between_ok_min=round(max(gaps) / 60.0, 1) if gaps else 0.0)
    out['auth_like_failures'] = [dict(id=t['id'], **{k: f[k] for k in ('tool', 't0', 'error')})
                                 for t in ts for f in t['failures'] if f['auth_like']]
    out['second_sign_in_needed'] = ('yes: authentication-like failures were logged' if out['auth_like_failures'] else
                                    ('not within the hours above' if ok else 'unknown (no successful cloud call)'))
    if checks:
        out['session_checks'] = checks
    return out


def summarise(ue_out, kinds=None):
    ts = []
    for cid in sorted(os.listdir(ue_out)):
        cdir = os.path.join(ue_out, cid)
        if os.path.exists(os.path.join(cdir, 'record.json')):
            t = write_character(cdir)
            if not kinds or t.get('kind') in kinds:
                ts.append(t)
    if not ts:
        raise SystemExit(f'no record.json under {ue_out}')
    done = [t for t in ts if t['finished']]
    S = {'characters': len(ts), 'finished': len(done), 'ids': [t['id'] for t in ts], 'steps': {}}
    for s in STEPS:
        v = [t['steps'][s]['seconds'] for t in done if t['steps'][s]['ok']]
        S['steps'][s] = dict(stat(v), calls=sum(t['steps'][s]['calls'] for t in ts), failed=sum(t['steps'][s]['failed'] for t in ts))
    one = [r for t in ts for r in t['requests']]
    S['requests'] = {}
    for key in sorted({(r['step'], str(r['resolution'])) for r in one}):
        v = [r for r in one if (r['step'], str(r['resolution'])) == key]
        S['requests'][key[0] if key[1] == 'None' else f'{key[0]} {key[1]}'] = dict(stat([r['dur_s'] for r in v if r['ok']]), attempts=len(v),
                                                  failed=sum(1 for r in v if not r['ok']),
                                                  failure_rate=round(sum(1 for r in v if not r['ok']) / len(v), 3))
    S['minutes_per_character'] = {k: {q: round(x / 60.0, 2) if q != 'n' else x for q, x in stat([t[f] for t in done]).items()}
                                  for k, f in (('all_trial_steps', 'active_s'), ('library_steps_only', 'library_s'))}
    S['library_steps'] = list(LIBRARY_STEPS)
    S['retries'] = sum(t['retries'] for t in ts)
    S['retry_wait_min'] = round(sum(t['retry_wait_s'] for t in ts) / 60.0, 1)
    S['failures'] = [dict(id=t['id'], **f) for t in ts for f in t['failures']]
    ex = [t['export']['total']['bytes'] for t in done if t.get('export')]
    S['export_gb_per_character'] = {k: (round(v / 1e9, 3) if k != 'n' else v) for k, v in stat(ex, 0).items()} if ex else {'n': 0}
    S['export_gb_by_folder'] = {d: round(pct([t['export'][d]['bytes'] for t in done if t.get('export') and d in t['export']], 50) / 1e9, 3)
                                for d in EXPORT_DIRS if any(t.get('export') and d in t['export'] for t in done)}
    sj = os.path.join(ue_out, 'signin.json')
    cj = os.path.join(ue_out, 'session_checks.json')
    S['session'] = session_facts(ts, json.load(open(sj)) if os.path.exists(sj) else None, json.load(open(cj)) if os.path.exists(cj) else None)
    m = S['minutes_per_character']['library_steps_only']
    if m.get('n'):
        S['library_price'] = {n: {'editor_hours_median': round(n * m['median'] / 60.0, 1), 'editor_hours_p90': round(n * m['p90'] / 60.0, 1)}
                              for n in (300, 1000, 2000)}
    json.dump(S, open(os.path.join(ue_out, 'timing_summary.json'), 'w'), indent=1)
    L = [f"# Creator batch timing: {S['finished']} of {S['characters']} characters finished", '',
         '| step | n | median s | p90 s | max s | calls | failed |', '|---|---|---|---|---|---|---|']
    for s in STEPS:
        x = S['steps'][s]
        if x['calls']:
            L.append(f"| {s} | {x['n']} | {x.get('median', '-')} | {x.get('p90', '-')} | {x.get('max', '-')} | {x['calls']} | {x['failed']} |")
    L += ['', '| cloud request | ok n | median s | p90 s | max s | attempts | failed | failure rate |', '|---|---|---|---|---|---|---|---|']
    for k, x in S['requests'].items():
        L.append(f"| {k} | {x['n']} | {x.get('median', '-')} | {x.get('p90', '-')} | {x.get('max', '-')} | {x['attempts']} | {x['failed']} | {x['failure_rate']} |")
    L += ['', '| minutes per character | n | median | p90 | max |', '|---|---|---|---|---|']
    for k, x in S['minutes_per_character'].items():
        L.append(f"| {k.replace('_', ' ')} | {x.get('n', 0)} | {x.get('median', '-')} | {x.get('p90', '-')} | {x.get('max', '-')} |")
    L += ['', f"Library steps: {', '.join(LIBRARY_STEPS)} (no assembly, FBX or material dump).",
          f"Retries: {S['retries']}; time waiting between attempts: {S['retry_wait_min']} min; failures logged: {len(S['failures'])}.",
          f"Export size per character (median): {S['export_gb_per_character'].get('median', '-')} GB; by folder: {S['export_gb_by_folder']}."]
    if S.get('library_price'):
        L += ['', '| library size | editor hours (median pace) | editor hours (p90 pace) |', '|---|---|---|'] + \
             [f"| {n} | {x['editor_hours_median']} | {x['editor_hours_p90']} |" for n, x in S['library_price'].items()]
    se = S['session']
    L += ['', '## Signed-in session', '', f"Cloud requests: {se['cloud_ok']} ok of {se['cloud_requests']}. First ok {se.get('first_ok', '-')}, "
          f"last ok {se.get('last_ok', '-')}: the session was seen to stay valid for at least {se.get('valid_for_at_least_h', '-')} h "
          f"(longest idle gap between successful requests {se.get('longest_idle_gap_between_ok_min', '-')} min).",
          f"Second sign-in needed: {se['second_sign_in_needed']}."]
    for c in se.get('session_checks', []):
        L.append(f"Session check at {c.get('t')}: {c.get('outcome')} after {c.get('elapsed_s')} s ({c.get('editor', 'first editor')}).")
    open(os.path.join(ue_out, 'timing_summary.md'), 'w').write('\n'.join(L) + '\n')
    return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ue-out', required=True)
    ap.add_argument('--only-kinds', default='', help='comma list of character kinds (base, swap, blend_a, ...)')
    a = ap.parse_args()
    S = summarise(a.ue_out, {x for x in a.only_kinds.split(',') if x} or None)
    m = S['minutes_per_character']
    print('@@TIMING@@', S['finished'], 'of', S['characters'], 'finished; minutes per character (median / p90):',
          m['all_trial_steps'].get('median'), '/', m['all_trial_steps'].get('p90'), '; library steps only:',
          m['library_steps_only'].get('median'), '/', m['library_steps_only'].get('p90'))


if __name__ == '__main__':
    main()
