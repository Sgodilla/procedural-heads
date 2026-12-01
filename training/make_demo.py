"""train1 Round A: a tiny FAKE run in the live page's format, so the page can be built before a real run exists.
Every number is invented (state "fake"); the pictures and the cells are real ones of the rehearsal export
(ra_reh1/dev): the photo is a held-out person's first reference photo, build.jpg is a picture of the SCRIPTED build of
that person (an early one for the first checkpoint, the last one for the second), trace.txt is the scripted cells.
Place ids are masked (placemask.py); a person is used only if the place check passes and no person word (placemask.LABEL_WORD) is in its text.
  python3 -I make_demo.py [OUT_DIR]      default /data/chargen_data/agent_tmp/live/train/_demo"""
import json, math, os, random, shutil, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import telemetry as TL, placemask as PM

SRC = '/data/chargen_data/agent_tmp/r3b/export_out/ra_reh1/dev'
OUT = sys.argv[1] if len(sys.argv) > 1 else '/data/chargen_data/agent_tmp/live/train/_demo'
assert os.path.basename(OUT) == '_demo' and not os.path.exists(OUT), 'the demo folder exists: remove it by hand first'
rnd = random.Random(20261125)
T0 = time.time() - 20 * 300 - 900                  # a run that started about two hours ago, one step every 5 minutes
STEPS, PER, CK = 20, 10, (10, 20)
USD_H = 0.64
at = lambda step: T0 + 600 + step * 300


def cells_of(rec):
    """The cells of a record as text, one block per cell, with what the scene printed (first lines)."""
    out, k = [], 0
    for t in rec['turns']:
        if t['role'] == 'user':
            continue
        for c in t['calls']:
            k += 1
            code = c['args'].get('code') if c['name'] == 'python' else 'submit(' + json.dumps(c['args']) + ')'
            note = (t.get('content') or '').strip()
            res = c['result']['text'].strip().splitlines()
            out.append(f'--- cell {k}' + (f'   (the model said: {note})' if note else '') + '\n' + (code or '').rstrip() + '\n'
                       + '\n'.join('  > ' + ln for ln in res[:6]) + (f'\n  > ... {len(res) - 6} more lines' if len(res) > 6 else '')
                       + (f'\n  > [{len(c["result"]["images"])} picture(s) shown to the model]' if c['result']['images'] else ''))
    return out


def main():
    rows = [json.loads(l) for l in open(SRC + '/val.jsonl')]
    full = [r for r in rows if r['kind'] == 'full' and not r.get('recovery')]
    people, used = [], set()
    for r in sorted(full, key=lambda r: r['person_id']):
        if r['person_id'] in used:
            continue
        cells = cells_of(r)
        text = '\n\n'.join(cells)
        ok, why = PM.person_check(r['person_id'], [text])
        mk = PM.Masker()
        masked = mk(text)
        photos = [x for x in r['turns'][0]['content'] if x.get('type') == 'image']
        own = [im for t in r['turns'] if t['role'] != 'user' for c in t['calls'] for im in c['result']['images']]
        left = [i for i in PM.HDRI if len(i) > 3 and ('"' + i + '"') in masked]
        if not ok or PM.LABEL_WORD.search(masked) or left or len(own) < 4 or not photos:
            continue
        people.append((r, masked, photos, own, why))
        used.add(r['person_id'])
        if len(people) == 2:
            break
    assert len(people) == 2, 'two people that pass the checks were not found'
    os.makedirs(OUT)
    tele = TL.Tele(OUT)
    counts = {'train': {'rows': 17415, 'full_builds': 3100, 'short_tasks': 14315, 'tokens': 103700000, 'trained_tokens': 6100000, 'longest_row_tokens': 15146},
              'val': {'rows': 394, 'full_builds': 0, 'short_tasks': 394, 'tokens': 1590000, 'trained_tokens': 41000, 'longest_row_tokens': 4410},
              'dev': {'rows': 265, 'full_builds': 83, 'short_tasks': 182, 'tokens': 1966639, 'trained_tokens': 152710, 'longest_row_tokens': 15146}}
    tele.run(run='_demo', fake=True, note='A made-up run for building the page. Every number is invented; the pictures are scripted builds, not a model\'s.',
             started_at=TL.now(T0), base_model='LiquidAI/LFM3-VL-2B', start_weights='fresh LoRA (rank 64) on the base model',
             data=counts, plan={'epochs': 2, 'total_steps': STEPS, 'steps_per_epoch': PER, 'eval_every': 5, 'batch': 8,
                                'batch_note': 'one row at a time, 8 rows per optimizer step', 'lr': 1e-4, 'lr_curve': 'cosine with warm-up',
                                'held_out_checks_at': [5, 10, 15, 20], 'checkpoints_at': list(CK), 'usd_stop_line': 20.0, 'usd_target': [8, 12]},
             machine={'gpu': 'NVIDIA GeForce RTX 5090', 'usd_per_hour': USD_H, 'billing_started_at': TL.now(T0)},
             sample_people=[p[0]['person_id'] for p in people],
             reference={'name': 'v3 (the model before this one)', 'held_out_loss': 0.098, 'look_and_fix': '80 of 81', 'live_builds_handed_in': '37 of 38',
                        'note': 'v3 was trained and tested on the older data format; its loss is not on the same rows'},
             state='fake', doing='training')
    ev = lambda step, note, level='info': tele.event(note, level, TL.now(at(step)))
    tele.event('Run _demo: reading the data.', t=TL.now(T0))
    tele.event('Data read: 17,415 training rows (3,100 full builds, 14,315 short tasks), 659 held-out rows. No row was cut or left out; the longest has 15,146 tokens (limit 16,000).', t=TL.now(T0 + 240))
    tele.event('Training starts: 20 steps in 2 epochs; held-out loss before: 0.731.', t=TL.now(T0 + 600))
    # ---- 20 fake steps
    for s in range(1, STEPS + 1):
        loss = 0.09 + 0.64 * math.exp(-s / 3.2) + rnd.uniform(-0.012, 0.012)
        lr = 1e-4 * (s / 2 if s < 2 else 0.5 * (1 + math.cos(math.pi * (s - 2) / (STEPS - 2))))
        share = s in (11, 12, 13)                   # the checks of the first checkpoint share the card
        tele.metric(t=TL.now(at(s)), step=s, epoch=round(s / PER, 3), loss=round(loss, 5), lr=round(lr, 8), grad_norm=round(0.9 * math.exp(-s / 6) + 0.25 + rnd.uniform(-0.04, 0.04), 4),
                    tokens_per_s=round((5200 if share else 7600) + rnd.uniform(-300, 300)), gpu_mem_gb=round(23.9 if s > 2 else 21.4, 2), elapsed_s=s * 300,
                    eta_s=(STEPS - s) * 300, usd_so_far=round((at(s) - T0) / 3600 * USD_H, 3),
                    loss_full_builds=round(loss * 1.08, 5), loss_short_tasks=round(loss * 0.86, 5), rows=8, step_seconds=300.0, sharing_card=share)
    # ---- 2 fake evaluations (after step 10 and after step 20), each: held-out loss, next-step tests, the live check
    kinds = ['camera_edit', 'cannot_do', 'env_edit', 'expr_change', 'expr_set', 'mixed_part', 'not_found', 'plain_words', 'relative_change', 'style_and_colour']
    tele.check('eval.jsonl', t=TL.now(T0 + 560), step=0, set='dev', metric='held-out loss, all rows', value=0.7312, n=265, unit='loss', better='lower', model='untrained',
               detail={'trained_tokens': 152710, 'token_accuracy': 0.8431, 'by_kind': {'full': {'loss': 0.741, 'rows': 83}, 'short': {'loss': 0.668, 'rows': 182}}, 'by_task_kind': {}})
    for step, q in ((10, 0), (20, 1)):
        t = TL.now(at(step) + 200)
        l = (0.1187, 0.0994)[q]
        tele.check('eval.jsonl', t=t, step=step, set='dev', metric='held-out loss, all rows', value=l, n=265, unit='loss', better='lower', model='this run',
                   detail={'trained_tokens': 152710, 'token_accuracy': (0.9612, 0.9689)[q], 'by_kind': {'full': {'loss': round(l * 1.05, 4), 'rows': 83}, 'short': {'loss': round(l * 0.7, 4), 'rows': 182}},
                           'by_task_kind': {k: {'loss': round(l * rnd.uniform(0.5, 1.2), 4), 'rows': 12 + i} for i, k in enumerate(kinds)}})
        tele.check('eval.jsonl', t=t, step=step, set='val', metric='held-out loss, all rows', value=round(l * 0.72, 4), n=394, unit='loss', better='lower', model='this run',
                   detail={'trained_tokens': 41000, 'token_accuracy': (0.971, 0.977)[q], 'by_kind': {'short': {'loss': round(l * 0.72, 4), 'rows': 394}}, 'by_task_kind': {}})
        by = {k: {'right': r, 'n': 10} for k, r in zip(kinds, ((8, 6, 9, 7, 8, 7, 9, 8, 7, 9), (10, 9, 10, 9, 10, 9, 10, 10, 9, 10))[q])}
        tele.check('eval.jsonl', t=t, step=step, set='dev', metric='short tasks done right', value=round(sum(b['right'] for b in by.values()) / 100, 3), n=100, unit='share', better='higher',
                   model='this run', detail={'what': 'the model writes the next cell of a held-out short task; right = the same calls with the same values as the script', 'by_task_kind': by})
        fx = ((14, 18), (17, 18))[q]
        tele.check('eval.jsonl', t=t, step=step, set='dev', metric='look-and-fix: fault repaired', value=round(fx[0] / fx[1], 3), n=fx[1], unit='share', better='higher', model='this run',
                   detail={'what': 'a fault is planted in a build; after the look picture the model must write the repair', 'reference_v3': '80 of 81 (older format)',
                           'by_fault': {'framing': {'right': (3, 4)[q], 'n': 4}, 'hair_colour': {'right': (4, 5)[q], 'n': 5}, 'light_side': {'right': (3, 4)[q], 'n': 5}, 'yaw': {'right': 4, 'n': 4}},
                           'false_alarms': {'n_looks': 60, 'said_something_wrong': (4, 1)[q]}})
        t2 = TL.now(at(step) + 1500)
        per, gaps = {}, []
        for i, (r, masked, photos, own, why) in enumerate(people):
            pid = r['person_id']
            start, end = (0.74, 0.69)[i], ((0.66, 0.52), (0.71, 0.55))[i][q]
            fin = not (q == 0 and i == 1)
            res = {'fake': True, 'person': pid, 'step': step, 'finished': fin, 'ended': 'handed in' if fin else 'ran out of render budget; nothing was handed in',
                   'cells_run': (11, 14)[q] + i, 'cells_failed': (2, 0)[q], 'renders_used': (17, 12)[q] + i, 'render_budget': 24,
                   'front_gap_mm': {'start': start, 'end': end, 'what': 'mean distance between the face points of the build and of the true head, front view, after scaling; smaller is closer; start = doing nothing'},
                   'light_match': {'same_side': bool(q or not i), 'photo_key_side': 'left', 'build_key_side': 'left' if (q or not i) else 'right',
                                   'what': 'the side the key light is read on, photo against the final picture'},
                   'refused_measures': {'met': 1 + i, 'handled': (i, 1 + i)[q], 'what': 'a measure refused the photo; handled = the next cell goes on without its numbers and does not repeat the same call'},
                   'read_out_used': bool(q), 'expression_reset': bool(q), 'seconds': (410, 365)[q] + 20 * i, 'place_check': why, 'photos': len(photos)}
            d = os.path.join(OUT, 'samples', f'step_{step}', pid)
            os.makedirs(d)
            shutil.copyfile(f'{SRC}/images/{photos[0]["sha256"]}.jpg', d + '/photo.jpg')
            pic = own[len(own) // 3] if q == 0 else own[-1]
            shutil.copyfile(f'{SRC}/images/{pic["sha256"]}.jpg', d + '/build.jpg')
            cells = masked.split('\n\n--- cell ')
            keep = cells if q else cells[:max(3, len(cells) * 2 // 3)]
            with open(d + '/trace.txt', 'w') as f:
                f.write('FAKE SAMPLE: these are the scripted cells of this person, not a model\'s. Place names are masked.\n\n' + '\n\n--- cell '.join(keep) + '\n')
            TL.write_json(d + '/result.json', res)
            per[pid] = {'finished': fin, 'gap_start': start, 'gap_end': end}
            gaps.append((start, end))
        nfin = sum(p['finished'] for p in per.values())
        row = dict(t=t2, step=step, set='live', model='this run')
        tele.check('eval.jsonl', **row, metric='live builds handed in', value=nfin / 2, n=2, unit='share', better='higher',
                   detail={'what': 'the model drives the scene on the fixed held-out people from their photos', 'reference_v3': '37 of 38 (older format, other people)', 'per_person': per})
        tele.check('eval.jsonl', **row, metric='live: cells that ran', value=(0.846, 1.0)[q], n=(26, 29)[q], unit='share', better='higher', detail={'failed': (4, 0)[q]})
        tele.check('eval.jsonl', **row, metric='live: front-view gap to the true head, mm', value=round(sum(e for _, e in gaps) / 2, 3), n=2, unit='mm', better='lower',
                   detail={'at_start': round(sum(s for s, _ in gaps) / 2, 3), 'at_end': round(sum(e for _, e in gaps) / 2, 3), 'what': 'mean over the people; start = doing nothing',
                           'reference': {'doing nothing': 0.72, 'the scripted build': 0.57}})
        tele.check('eval.jsonl', **row, metric='live: light on the same side as the photo', value=(0.5, 1.0)[q], n=2, unit='share', better='higher', detail={})
        tele.check('eval.jsonl', **row, metric='live: refused measures handled', value=(0.333, 1.0)[q], n=3, unit='share', better='higher', detail={})
        ev(step, f'Checkpoint saved at step {step} (epoch {step / PER:.2f}). Its tests and the live builds on the fixed people start now.')
        tele.event(f'Held-out check at step {step}: loss {l:.3f} (the best so far).', t=t)
        tele.event(f'Checkpoint of step {step}: tests and live builds done ({nfin} of 2 people handed in a build).', 'info' if nfin == 2 else 'warn', t2)
    tele.event('Sync: the training machine did not answer for 6 minutes; the files came through on the next try. Training itself was not touched.', 'warn', TL.now(at(13)))
    tele.event('Epoch 1 of 2 done at step 10; its adapter is saved.', t=TL.now(at(10) + 260))
    tele.event('Training done: 20 steps in 1.7 h; best held-out loss 0.099 at step 20. The final evaluation follows.', t=TL.now(at(20) + 300))
    lines = sorted(TL.read_jsonl(OUT + '/events.jsonl'), key=lambda r: r['t'])
    with open(OUT + '/events.jsonl', 'w') as f:
        f.write(''.join(json.dumps(r) + '\n' for r in lines))
    tele.run(state='fake', doing='final evaluation', best={'held_out_loss': 0.0994, 'step': 20},
             progress={'step': STEPS, 'total_steps': STEPS, 'epoch': 2.0, 'last_step_at': TL.now(at(STEPS)), 'eta_s': 0, 'usd_so_far': round((at(STEPS) - T0) / 3600 * USD_H, 3)},
             sync={'last_pull_at': TL.now(), 'last_pull_ok': True, 'pulls_failed_in_a_row': 0})
    # ---- the checks of this folder: no place id, no person word, every file there
    bad = []
    for root, _dirs, files in os.walk(OUT):
        for fn in files:
            if fn.endswith('.jpg'):
                continue
            txt = open(os.path.join(root, fn)).read()
            mk = PM.Masker(); mk.learn(txt)
            ids = set(mk.named) | {w for w in PM.Masker.WORDY_SET if w in txt}
            if ids:
                bad.append((fn, 'place id', len(ids)))
            m = PM.LABEL_WORD.search(txt)
            if m:
                bad.append((fn, 'person word', m.group(0)))
    print('people', [p[0]['person_id'] for p in people], 'files', sum(len(f) for _, _, f in os.walk(OUT)), 'problems', bad or 'none')
    assert not bad


if __name__ == '__main__':
    main()
