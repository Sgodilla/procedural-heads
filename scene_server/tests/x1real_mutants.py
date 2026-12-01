"""Mutants of X1-real's harness (P9): each mutant is one text replacement in a copy of x1real.py; its
fast tests (x1real_test.py: FAST below; synthetic, no real data) run in a FRESH process with the mutant loaded as
module x1real. A mutant is killed only by a failed assertion (a test FAIL); an error, a crash or a timeout is
reported as 'error' and is NOT a kill (the false-kill trap: leftover files, TypeErrors). Every mutant must be killed.
m01-m30: the builder's first round; r01-r12: the reviewer's 12 (rv_p9/rv_mutants.py, re-anchored on the fixed code,
same mutation); m31-m70: the review fix round, one per new check; m71-m73: the 17 Nov fallback ruling;
k01-k10: the v2 final check's mutants (rv_mut.py), re-anchored; m74-m110: v4 (MU1, MU2, SH1-SH3, N1-N4, the box mount).

    cd procedural-heads && nice -n 19 ~/venvs/chargen-model/bin/python -I -B scene_server/tests/x1real_mutants.py [-k ID[,ID...]]
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

TESTS = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(TESTS))
SRC = os.path.join(TESTS, 'x1real.py')
FAST = ['Seeds', 'ScrubTest', 'ExpectedFile', 'Report', 'Matchers', 'Placement', 'Faults']

MUTANTS = [
    ('m01', 'seeds: sha256 domain dropped', "SEED_DOMAIN = b'chargen x1real v1|'", "SEED_DOMAIN = b''"),
    ('m02', 'E01: any pupil text', 'if name in PEY.REFUSED_ROWS and t == PEY.PUPIL_REFUSAL:',
     'if name in PEY.REFUSED_ROWS:'),
    ('m03', 'E06: no text compare', "                if str(e) == t:\n                    row = 'E06'",
     "                if True:\n                    row = 'E06'"),
    ('m04', 'E07: any render refusal', '            if exp == t:\n                row = \'E08\'',
     '            if exp is not None:\n                row = \'E08\''),
    ('m05', 'E09: any extra real note', 'if want is not None and want in nr2:\n            nr2.remove(want)',
     'if nr2:\n            want = nr2.pop()'),
    ('m06', 'E10: any BOX_WORDS note', "x.endswith(box) and x[:-len(box)] in nr2:", "x.endswith(box):"),
    ('m07', 'E11: export not recomputed', "if a.get('ok') == M['SD'].export_text(sd) and", "if True and"),
    ('m08', 'E04: prefix only', "                got == commit_expect", "                got.startswith(COMMIT_NOTE)"),
    ('m09', 'end: status and flags not compared', "for key in ('status', 'shown', 'changed', 'refused', 'ok'):",
     "for key in ():"),
    ('m10', 'state not compared', "diff = sorted(k for k in a if a[k] != b.get(k))", "diff = []"),
    ('m11', 'rebuild digests not compared', "    if keys:\n        seq.record([('UNEXPLAINED', {'what': 'rebuild "
     "digests differ'", "    if False:\n        seq.record([('UNEXPLAINED', {'what': 'rebuild digests differ'"),
    ('m12', 'eps in the replay-form fields', "REPLAY_FORM = ('render_s',", "REPLAY_FORM = ('eps', 'render_s',"),
    ('m13', 'scrub off', "        return self.re.sub(lambda m: self.tag(m.group(0)), s)", "        return s"),
    ('m14', 'report passes failures', "('too few sequences', len(done) < min_seq), ('unexplained', bool(fails)),",
     "('too few sequences', False), ('unexplained', False),"),
    ('m15', 'S58 wb not checked', "if sh.get('wb') != wb or sh.get('kelvin_applied') != wb['kelvin_applied']:",
     "if False:"),
    ('m16', 'S56 held not checked', "                    if sh.get('held') != self.prev[1]:", "                    if False:"),
    ('m17', 'E13 not recomputed', "if cx.sim.server.sim.face_note(cx.sim.server) == ns[i]:", "if True:"),
    ('m18', 'commit undo unexpected but accepted', "        else:\n            out.append(('UNEXPLAINED', {'what': "
     "'commit-time undo without its note'", "        elif False:\n            out.append(('UNEXPLAINED', {'what': "
     "'commit-time undo without its note'"),
    ('m19', 'rebuild in the live process accepted', "if rb.get('pid') == os.getpid():", "if False:"),
    ('m20', 'replies not compared', "    if a != b:\n        row = None", "    if False:\n        row = None"),
    ('m21', 'plans draw zoom', "SESSION_OPS = ('render', 'show', 'find', 'budget')",
     "SESSION_OPS = ('render', 'show', 'find', 'budget', 'zoom')"),
    ('m22', 'eps not checked', "if float(sh['eps']) != float(EM.draw_eps(random.Random(seed))):", "if False:"),
    ('m23', 'void share not checked', "('void share above 5 %', out['void_share'] > 0.05)",
     "('void share above 5 %', False)"),
    ('m24', 'hdri ids from a set (hash order)', "'hdri_ids': sorted(hdri_ids)", "'hdri_ids': list(set(hdri_ids))"),
    ('m25', 'a void hides earlier diffs', "    fails += [r['index'] for r in void if r.get('unexplained_before_void')]",
     "    fails += []"),
    ('m26', 'E18: any spec_of render refusal', "                    if t == e.agent_text:\n                        row, via = 'E18'",
     "                    if True:\n                        row, via = 'E18'"),
    ('m27', 'real data allowed off D:', "        return laptop_d() and rp.startswith('/data/') and os.stat(q).st_dev == "
     "os.stat(D_ROOT).st_dev", "        return True"),
    ('m30', 'E19: any parts diff', "if k == 'parts' and subkeys(x, y) == ['camera']:", "if k == 'parts':"),
    ('m29', '--box allowed on the laptop', "            if laptop_d() else []", "            if False else []"),
    ('m28', 'EINVAL voids a sequence', "IO_ERRNOS = (5, 12, 19, 28, 116)", "IO_ERRNOS = (5, 12, 16, 19, 22, 28, 116)"),
    # ---- the reviewer's 12 (rv_p9/rv_mutants.py), same mutations on the fixed code
    ('r01', 'E12: any face.adjust refusal explained',
     "            if isinstance(exp, str) and exp == t:            # review M4: the guard texts only, exactly",
     "            if True:"),
    ('r02', 'E05: any env.add_light refusal explained',
     "        elif name == 'env.add_light' and new_slot_kw is not None:\n",
     "        elif name == 'env.add_light':\n            row = 'E05'\n        elif False:\n"),
    ('r03', 'E14: any unbuilt-control refusal text', "                if str(e) == t:\n                    row = 'E14'",
     "                if True:\n                    row = 'E14'"),
    ('r04', 'E15: any face.start_from refusal text',
     "        elif name == 'face.start_from' and t == f'face: {F.NO_START_TEXT}; the call changed nothing':",
     "        elif name == 'face.start_from':"),
    ('r05', 'E03: find replies not recomputed', "            if a.get('ok') == ra and b.get('ok') == rs_:",
     "            if True:"),
    ('r06', 'E02: set_hdri reply not recomputed',
     "            if row_m is not None and a.get('ok') == PE.set_hdri_result(row_m, wb_rule.valid_kelvin):",
     "            if True:"),
    ('r07', 'Sim2 refused / real accepted not flagged',
     "    if es and not er:\n        out.append(('UNEXPLAINED', {'what': 'Sim2 refused, real accepted'",
     "    if es and not er:\n        return out\n        out.append(('UNEXPLAINED', {'what': 'Sim2 refused, real accepted'"),
    ('r08', 'W-8 never compared', "        if (ev.w_digest, ev.key) != (b.live.w_digest, b.live.key):",
     "        if False:"),
    ('r09', 'E11 show: neither side recomputed',
     "            if a.get('ok') == show_face_edits(sd, True) and b.get('ok') == show_face_edits(sd, False):",
     "            if True:"),
    ('r10', 'live shot: bust_edge raised not flagged', "            if (sh.get('bust_edge') or {}).get('raised'):",
     "            if False:"),
    ('r11', 'rebuild child unpinned accepted', "    if rb.get('pins'):", "    if False:"),
    ('r12', 'report: tool floor, S56 floor, unknown rows dropped',
     "('tools below the floor', bool(low)),\n        ('S56 below the floor', chk.get('s56', 0) < args.floor_s56), "
     "('unknown rows', bool(out['unknown_rows'])),", "\n       "),
    # ---- the review fix round
    ('m31', 'M1: a build fault voids', "        genuine = [f for f in new if genuine_fault(f, details)]",
     "        genuine = list(new)"),
    ('m32', 'M1: a void drops the diffs before it', "            self.settled = before + len(build)",
     "            self.settled = 0"),
    ('m33', 'M1: an escaped PermissionError voids',
     "    if isinstance(e, OSError) and not isinstance(e, PermissionError) and e.errno in IO_ERRNOS:",
     "    if isinstance(e, OSError) and e.errno is not None:"),
    ('m34', 'M2: rebuild_core lets an exception escape',
     "    except Exception as e:                       # noqa: BLE001  (review M2: never a crash, never a silent void)",
     "    except ZeroDivisionError as e:"),
    ('m35', 'M2: any rebuild error with a genuine fault voids',
     "        cited = [f for f in genuine if f.get('ref') and f'(ref {f[\"ref\"]})' in err]", "        cited = genuine"),
    ('m36', 'M2: every rebuild error voids',
     "        if rb.get('infra_cause'):\n            raise Void(f'infrastructure fault in the rebuild ({rb[\"infra_cause\"]})',",
     "        if True:\n            raise Void(f'infrastructure fault in the rebuild ({rb.get(\"infra_cause\")})',"),
    ('m37', 'M2: any dead child is infrastructure', "    if m:\n        out['infra_cause'] = 'child:' + m.group(1)[:40]",
     "    if True:\n        out['infra_cause'] = 'child:'"),
    ('m38', 'M2: a rebuild infra fault never voids', "    if genuine:\n        raise Void(f'infrastructure fault in the rebuild",
     "    if False:\n        raise Void(f'infrastructure fault in the rebuild"),
    ('m39', 'M3: any failed start is explained',
     "        explained = self.events['UNEXPLAINED'] == u0 and self.events['E04'] > e0",
     "        explained = self.events['UNEXPLAINED'] == u0"),
    ('m40', 'M3: an unexplained start refusal passes',
     "    fails += [r['index'] for r in started if r.get('n_unexplained') or not start_of(r).get('explained')]",
     "    fails += []"),
    ('m41', 'M3: pool start refusals uncapped', "('pool start refusals above 0', sr['pool'] > 0),",
     "('pool start refusals above 0', False),"),
    ('m42', 'M3: person start refusals uncapped',
     "('person start refusals above 1 %', sr['person'] > START_PERSON_CAP * len(done)),",
     "('person start refusals above 1 %', False),"),
    ('m43', 'M4: the generic face text is E12 again',
     "        return ('internal failure', type(e).__name__)", "        return f'the face could not be evaluated ({type(e).__name__}'"),
    ('m44', 'M5: the lane command drops run', "os.path.abspath(__file__), 'run'] + list(args.argv_run)",
     "os.path.abspath(__file__)] + list(args.argv_run)"),
    ('m45', 'M6: rows, not distinct sequences', "    uniq = list(by.values())", "    uniq = rows"),
    ('m46', 'M6: conflicting duplicates accepted', "            if outcome(by[key]) != outcome(r):", "            if False:"),
    ('m47', 'S1: (ref N) without d', r"    return re.escape(text) + r' \(ref d[0-9]+\)'",
     r"    return re.escape(text) + r' \(ref d?[0-9]*\)'"),
    ('m48', 'S2: a skipped camera leg passes', "             or r['checks'].get('camera_leg_skipped', 0))]",
     "             )]"),
    ('m49', 'S3: the Sim2 show reply not recomputed', " and b.get('ok') == show_face_edits(sd, False):", ":"),
    ('m50', 'S5: no stop on consecutive voids', "    if run_bad >= CONSECUTIVE_VOIDS:", "    if False:"),
    ('m51', 'S5: no stop above the void cap', "    if n_void > void_cap:", "    if False:"),
    ('m52', 'S5: --box without a deadline', "    if args.box and not args.deadline_s:", "    if False:"),
    ('m53', 'S6: mixed provenance passes', "('mixed provenance', len(provs) != 1 or provs[0] == 'null'),",
     "('mixed provenance', False),"),
    ('m54', 'S6: a DRAFT list passes', "    if 'DRAFT' in str(d.get('status')) or 'FINAL' not in str(d.get('status')):",
     "    if False:"),
    ('m55', 'S6: a PENDING row passes', "for r in d.get('rows', ()) if 'PENDING' in json.dumps(r)]",
     "for r in d.get('rows', ()) if False]"),
    ('m56', 'S7: blocked label opens pass', "('blocked label opens', opens > 0),", "('blocked label opens', False),"),
    ('m57', 'S8: any draw kind', "    if not isinstance(mfst, dict) or mfst.get('kind') != 'r3a_dev':",
     "    if not isinstance(mfst, dict):"),
    ('m58', 'S8: gen000-gen049 ids pass', "    if any(GEN_TEST_ID_RE.search(i) for i in ids):", "    if False:"),
    ('m59', 'N1: dof.use dropped within one tier', "    if not isinstance(camera, dict) or tier == other_tier:",
     "    if not isinstance(camera, dict):"),
    ('m60', 'N2: any mix refusal is E16', "        elif name == 'face.mix_region' and t == B.mix_refusal_text():",
     "        elif name == 'face.mix_region':"),
    ('m61', 'N3: empty digests pass', "        empty = [k for k in DIGEST_NOT_NONE if d.get(k) is None]",
     "        empty = []"),
    ('m62', 'N4: no placement check before making folders',
     "    bad = placement_problems(args)             # review N4: before anything is made", "    bad = []"),
    ('m63', 'N5: a counted report without a minimum',
     "            raise X1Error('report --counted needs --min-sequences')", "            min_seq = 1"),
    ('m64', 'N6: void reasons lose the kind', "str(r.get('void_kind') or r['void'])[:80]",
     "str(r['void']).split(':')[0][:60]"),
    ('m65', 'S7: rows without the label hook pass', "('rows without the label hook', unhooked > 0),",
     "('rows without the label hook', False),"),
    ('m66', 'N3: the digest key set unchecked', "        if sorted(d) != sorted(DIGEST_KEYS):", "        if False:"),
    ('m67', 'box: an unset CHARGEN_BOX_TEMPLATE passes', "    if not tpl:\n        out.append(", "    if False:\n        out.append("),
    ('m68', 'box: another template passes', "    elif args.template != tpl:", "    elif False:"),
    ('m69', 'box: no profile check', "    if not os.environ.get('BLENDER_USER_RESOURCES'):", "    if False:"),
    ('m70', 'box: run skips the box checks', "    bad += box_problems(args)", "    bad += []"),
    # the 17 Nov ruling: the studio-rig fallback for screening runs only
    ('m71', 'report: a counted fallback passes', "        ('a counted sequence took the studio-rig fallback', bool(fb_counted)),",
     "        ('a counted sequence took the studio-rig fallback', False),"),
    ('m72', 'start: the fallback ignores the sequence', "if not r.get('ok') and st['kind'] == 'person' and self.start_fallback:",
     "if not r.get('ok') and st['kind'] == 'person':"),
    ('m73', 'run_one: a counted run keeps the fallback', "seq = Sequence(plan, cfg, None, start_fallback=not counted)",
     "seq = Sequence(plan, cfg, None, start_fallback=True)"),
    # ---- the v2 final check's mutants (rv_mut.py k01-k10), same mutations re-anchored on v4
    ('k01', 'end: internal errors unchecked', "        if side.server.internal_errors:\n", "        if False:\n"),
    ('k02', 'live blocked label opens zeroed',
     "    row['blocked_label_opens'] = {'live': n_new - (rb_opens if in_proc else 0),",
     "    row['blocked_label_opens'] = {'live': 0,"),
    ('k03', 'an accepted call\'s diffs go to the fault', "self.settled if er else self.events['UNEXPLAINED'],",
     "self.settled,"),
    ('k04', 'final_shot always set', "                self.final_shot = self.shots.n['records'] > r0",
     "                self.final_shot = True"),
    ('k05', 'Sim2 replay unchecked', "        if not same:\n", "        if False:\n"),
    ('k06', 'canonical parse unchecked', "        if SD.parse_program(text) != rs.server.doc.program(SD.CHAR_NS):",
     "        if False:"),
    ('k07', 'rebuild program and scene key unchecked', "    for k in ('program', 'scene_key'):", "    for k in ():"),
    ('k08', 'a cited ref matches by prefix', "f'(ref {f[\"ref\"]})' in err]", "f'(ref {f[\"ref\"]}' in err]"),
    ('k09', 'a hookless rebuild child passes', "    if rb is not None and not in_proc and rb.get('label_hook') is False:",
     "    if False:"),
    ('k10', 'another closed list passes', "('another closed list', bool(p9_bad)),", "('another closed list', False),"),
    # ---- v4 (the v2 final check's rulings): MU1, MU2, SH1-SH3, N1-N4, the box mount
    ('m74', 'SH1: every render_failed voids', "    return k != 'render_failed' or render_infra_cause(fault_text(f, details))",
     "    return True"),
    ('m75', 'SH1: any render detail is an allowed cause', "    return bool(RENDER_INFRA_RE.search(str(text or '')))",
     "    return True"),
    ('m76', 'SH1: the worker detail unread', "            return f'{it.get(\"detail\", \"\")} {it.get(\"worker_detail\", \"\")}'",
     "            return str(it.get('detail', ''))"),
    ('m77', 'SH1: the rebuild drops the worker detail', "            f['infra_text'] = fault_text(f, details)[:3000]",
     "            pass"),
    ('m78', 'SH1: an escaped render_failed always voids',
     "        if e.kind == 'render_failed' and not render_infra_cause(f'{e} {e.detail}'):", "        if False:"),
    ('m79', 'SH1: render_failed voids uncounted',
     "    rf_voids = sum(1 for r in void if str(r.get('void_kind') or '').endswith('infra:render_failed'))",
     "    rf_voids = 0"),
    ('m80', 'SH1: the rebuild voids any render_failed', "    genuine = [f for f in flt if genuine_fault(f)]",
     "    genuine = [f for f in flt if f.get('kind') in INFRA_KINDS]"),
    ('m81', 'SH1: a real render fault named a build fault',
     "            what = 'real render fault' if f.get('kind') == 'render_failed' else 'real build fault'",
     "            what = 'real build fault'"),
    ('m82', 'SH2: the parent ignores a failed lane', "    return 0 if rcs and all(c == 0 for c in rcs) else 1",
     "    return 0"),
    ('m83', 'SH2: the report ignores lane markers', "('lane markers', bool(lanes_bad)),", "('lane markers', False),"),
    ('m84', 'SH2: any stop reason passes', "            elif ends[key].get('stop') not in LANE_STOPS_OK:",
     "            elif False:"),
    ('m85', 'SH2: a lane\'s row count unchecked', "            elif int(ends[key].get('rows', -1)) != n_rows.get(key, 0):",
     "            elif False:"),
    ('m86', 'SH2: rows without a start marker pass',
     "        if key not in starts:\n            bad['rows without a lane start marker'] += n",
     "        if key not in starts:\n            pass"),
    ('m87', 'SH2: a lane without its end marker passes',
     "            elif key not in ends:\n                bad['a lane without its end marker'] += 1",
     "            elif key not in ends:\n                pass"),
    ('m88', 'SH2: a lane that never started passes',
     "            if key not in starts:\n                bad['a lane that never started'] += 1",
     "            if key not in starts:\n                pass"),
    ('m89', 'N1: start refusals never stop a lane',
     "    return f'{run_sr} start refusals in a row' if run_sr >= START_REFUSALS_IN_A_ROW else None", "    return None"),
    ('m90', 'SH3: mixed module shas pass', "    mod_mixed = sorted(p for p, hs in mod_shas.items() if len(hs) > 1)",
     "    mod_mixed = []"),
    ('m91', 'SH3: rows without a module map pass', "('mixed module provenance', bool(mod_mixed) or mod_missing > 0),",
     "('mixed module provenance', bool(mod_mixed)),"),
    ('m92', 'SH3: a live/rebuild module clash passes',
     "    mod_mixed += sorted({p for r in uniq for p in (r.get('modules_conflict') or ())} - set(mod_mixed))",
     "    mod_mixed += []"),
    ('m93', 'SH3: module_map skips Sim2\'s design/', "        if not p.startswith(root) or RR.label_kind(p) or not os.path.isfile(p):",
     "        if not p.startswith(root) or '/design/' in p or RR.label_kind(p) or not os.path.isfile(p):"),
    ('m94', 'SH3: api.json and the cheatsheet unhashed', "PROV_EXTRA = ('design/primitives/api.json', 'design/primitives/cheatsheet.txt')",
     "PROV_EXTRA = ()"),
    ('m95', 'MU1: fallback rows are sequences', "    done = [r for r in uniq if not r.get('void') and not start_of(r)]",
     "    done = [r for r in uniq if not r.get('void') and not r.get('start_refused')]"),
    ('m96', 'MU1: a fallback row is no start refusal',
     "    if (r.get('checks') or {}).get('start_env_fallback'):\n        return {", "    if False:\n        return {"),
    ('m97', 'MU1: a fallback row always explained', "'explained': bool(r.get('start_fallback_explained')), 'fallback': True}",
     "'explained': True, 'fallback': True}"),
    ('m98', 'MU1: the fallback\'s explained unrecorded', "            self.fallback_explained = explained      # MU1",
     "            pass      # MU1"),
    ('m99', 'MU2: no half-delta retry', "                    half = s56_half(c)", "                    half = None"),
    ('m100', 'MU2: the retry keeps the full delta', "    kw = dict(kw, delta_mm=_r(float(kw['delta_mm']) / 2))",
     "    kw = dict(kw)"),
    ('m101', 'MU2: the S56 edits drawn as any face edit',
     "                {'kind': 's56', 'role': 'edit1', 'calls': self.s56_face(), 'ok': True},",
     "                {'kind': 's56', 'role': 'edit1', 'calls': self.face()[:1], 'ok': True},"),
    ('m102', 'MU2: a block that never moved counted', "                if moved:\n                    self.checks['s56_block_moved'] += 1",
     "                if True:\n                    self.checks['s56_block_moved'] += 1"),
    ('m103', 'MU2: no budget top-up for the S56 renders',
     "            if c['kind'] == 'final' or c.get('role') in ('render1', 'render2'):", "            if c['kind'] == 'final':"),
    ('m104', 'N2: settled before the end diffs',
     "        self.settled = self.events['UNEXPLAINED']            # v2 final check N2", "        pass            # N2"),
    ('m105', 'N3: the child cause anywhere in the tail', "CHILD_INFRA_RE.match(last_exception_line(tail))",
     "CHILD_INFRA_RE.search(str(tail or ''))"),
    ('m106', 'N4: E04/E18 causes uncounted', "                self.checks[f'{row.lower()}_{det[\"via\"]}'] += 1",
     "                pass"),
    ('m107', 'N4: every E04 a light check',
     "out.append(('E04', {'via': 'light_check' if isinstance(commit_expect, re.Pattern) else 'spec_of'}))",
     "out.append(('E04', {'via': 'light_check'}))"),
    ('m108', 'N4: E18 spec_of named a light check', "                        row, via = 'E18', 'spec_of'",
     "                        row, via = 'E18', 'light_check'"),
    ('m109', 'box: /data existing is the laptop test', "    return os.path.ismount(LAPTOP_MOUNT)",
     "    return os.path.isdir(LAPTOP_MOUNT)"),
    ('m110', 'box: real data on a box\'s plain /data folder', "        return laptop_d() and rp.startswith('/data/')",
     "        return rp.startswith('/data/')"),
]

RUNNER = r'''
import importlib.util, os, sys, unittest
sys.path.insert(0, {tests!r})
spec = importlib.util.spec_from_file_location('x1real', {mut!r})
m = importlib.util.module_from_spec(spec)
sys.modules['x1real'] = m
spec.loader.exec_module(m)
import x1real_test
suite = unittest.defaultTestLoader.loadTestsFromNames({names!r}, x1real_test)
r = unittest.TextTestRunner(verbosity=0).run(suite)
print('X1MUT', len(r.failures), len(r.errors), r.testsRun)
'''


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    only = set(argv[argv.index('-k') + 1].split(',')) if '-k' in argv else None
    with open(SRC, encoding='utf-8') as f:
        src = f.read()
    d = tempfile.mkdtemp(prefix='x1mut-')
    res = []
    try:
        for mid, what, old, new in MUTANTS:
            if only and mid not in only:
                continue
            if src.count(old) != 1:
                res.append({'id': mid, 'what': what, 'result': 'anchor missing'})
                continue
            md = os.path.join(d, mid)
            os.mkdir(md)
            mut = os.path.join(md, 'x1real.py')
            with open(mut, 'w', encoding='utf-8') as f:
                f.write(src.replace(old, new))
            code = RUNNER.format(tests=TESTS, mut=mut, names=FAST)
            env = dict(os.environ, X1REAL_ROOT=ROOT, PYTHONHASHSEED=str(len(res) + 1))
            try:
                p = subprocess.run([sys.executable, '-I', '-B', '-W', 'ignore', '-c', code], capture_output=True,
                                   text=True, timeout=600, env=env, cwd=md)
                m = re.search(r'X1MUT (\d+) (\d+) (\d+)', p.stdout)
                if m is None:
                    r = 'error (no result)'
                elif int(m.group(1)) > 0:
                    r = 'killed' + (f' (+{m.group(2)} errors)' if int(m.group(2)) else '')
                elif int(m.group(2)) > 0:
                    r = 'error only'
                else:
                    r = 'SURVIVED'
            except subprocess.TimeoutExpired:
                r = 'timeout'
            res.append({'id': mid, 'what': what, 'result': r})
            print(mid, r, '-', what, flush=True)
    finally:
        shutil.rmtree(d, ignore_errors=True)
    n_kill = sum(1 for x in res if x['result'].startswith('killed'))
    print(json.dumps({'mutants': len(res), 'killed_by_assertion': n_kill,
                      'not_killed': [x['id'] for x in res if not x['result'].startswith('killed')]}))
    return 0 if n_kill == len(res) else 1


if __name__ == '__main__':
    sys.exit(main())
