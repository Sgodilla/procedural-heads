"""R2g-a's mutant run (R3a task families and the oracle's stated() history patch): each mutant edits one source file
in place, runs one test file in a fresh `python -I -B` process, and is restored byte-exact (sha256 checked) before
the next. Kills are counted by reason: 'assertion' (failures and no errors: the only kill that counts), 'error',
'mixed', 'crash' or 'survived'. Before and after every mutant the tree's `git status --porcelain
--untracked-files=all` must be the same (no leftover file can fake a kill), the temp folder must hold nothing new, and
each test file must pass unmutated first. No subTest anywhere (run_tests.py drops them).

    nice -n 19 ~/venvs/chargen-model/bin/python -I -B design/primitives/r2/tests/families_r3a_mutants.py \\
        --tmp /var/tmp/<ext4 folder> --out <result.json> [--only ID,...]
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
TREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))     # the worktree root
R2 = 'design/primitives/r2/'
TF, TO = R2 + 'tests/test_families_r3a.py', R2 + 'tests/test_oracle_r2.py'
FR, OR = R2 + 'families_r3a.py', R2 + 'oracle_r2.py'
SUMMARY_RE = re.compile(r'^(OK|FAILED)( \((.*)\))?$', re.M)

MUTANTS = [
    # ---- seeds and the mix (PREREG)
    ('salt_ignored', FR, "'\\x00'.join([SALT if salt is None else salt] + [str(p) for p in parts])",
     "'\\x00'.join(['R3a'] + [str(p) for p in parts])", TF, 'the salt does not reach the seeds'),
    ('seed_truncated', FR, "    rng = random.Random(int.from_bytes(h, 'big'))",
     "    rng = random.Random(int.from_bytes(h[:2], 'big'))", TF, 'a 16-bit seed instead of the sha256 bytes'),
    ('mix_train_moved', FR, "    ('face_delta', None, None, 7, 1, 3),\n    ('skin_edit', None, None, 6, 1, 2),",
     "    ('face_delta', None, None, 8, 1, 3),\n    ('skin_edit', None, None, 5, 1, 2),", TF,
     'one train row moved between families (same total)'),
    ('mix_spares_moved', FR, "    ('face_delta', None, None, 7, 1, 3),\n    ('skin_edit', None, None, 6, 1, 2),",
     "    ('face_delta', None, None, 7, 2, 3),\n    ('skin_edit', None, None, 6, 0, 2),", TF,
     'one spare moved between families'),
    ('mix_test_moved', FR, "    ('face_delta', None, None, 7, 1, 3),\n    ('skin_edit', None, None, 6, 1, 2),",
     "    ('face_delta', None, None, 7, 1, 4),\n    ('skin_edit', None, None, 6, 1, 1),", TF,
     'one test row moved between families'),
    # ---- scope
    ('s11_wrapper_off', FR,
     "    if name in S11_REFUSED and not (XS.ON and name in EXPR_ARGS):       # cg.expr is served with expressions on\n"
     "        return f'{name}: S11-refused (O23)'",
     "    if False:\n        return f'{name}: S11-refused (O23)'", TF,
     'gap 2: R3a\'s own check stops naming the S11 ops (O23)'),
    ('unserved_drawn', FR, "FEATURES = tuple(f for f in FAM.DELTA_BOUND if f in SERVED_FACE)",
     "FEATURES = tuple(f for f in FAM.DELTA_BOUND if f'face.adjust_{f}' not in S11_REFUSED)", TF,
     'S1: the controls the R3a server does not build are drawn'),
    ('unserved_allowed', FR,
     "    if isinstance(name, str) and name.startswith('face.adjust_') and name[len('face.adjust_'):] not in "
     "SERVED_FACE:", "    if False:", TF, 'S1: an unserved face control passes R3a\'s check'),
    ('yaw_band_wide', FR, "    ('camera.set_view', 'yaw_deg'): (-24, 24, 0, 4),",
     "    ('camera.set_view', 'yaw_deg'): (-40, 40, 0, 4),", TF, 'Q9: camera yaw beyond 25 deg'),
    ('clamp_opposite_sign', FR, "                    r, rt = draw_delta(rng, f, 0.40, 0.85, s)",
     "                    r, rt = draw_delta(rng, f, 0.40, 0.85, -s)", TF,
     'the clamp variant goes the other way (it would never clamp)'),
    ('plain_same_sign', FR, "                r, rt = draw_delta(rng, f, 0.3, 0.85, -s)",
     "                r, rt = draw_delta(rng, f, 0.3, 0.85, s)", TF,
     'plain undo_replace: the replacement goes the same way as the planted edit'),
    ('fix_value_in_text', FR, "                   planted=None, instruction=FIX_TEMPLATES[t],",
     "                   planted=None, instruction=FIX_TEMPLATES[t][:-1] + f' ({w:+.1f} mm).',", TF,
     'fix_traceback states its value in the instruction'),
    # ---- static checks
    ('stated_check_off', FR,
     "            if not stated_ok(v, seen, row.get('plain')):\n"
     "                out.append(f'{row[\"id\"]}: {a}={v} is not stated')",
     "            if False:\n                out.append(f'{row[\"id\"]}: {a}={v} is not stated')", TF,
     'a number the instruction does not state passes'),
    ('r1_check_off', FR,
     "    for t in texts + [row['id'], row['template']]:\n        if r1_hits(t):\n"
     "            out.append(f'{row[\"id\"]}: R-1 words')",
     "    for t in texts + [row['id'], row['template']]:\n        if False:\n"
     "            out.append(f'{row[\"id\"]}: R-1 words')", TF, 'R-1 words in a row pass'),
    ('r1_no_casefold', FR, "if t.casefold() in R1_WORDS", "if t in R1_WORDS", TF,
     'M2: an upper-case R-1 word (Older, Presets) passes'),
    ('r1_split_keeps_underscores', FR, "R1_SPLIT = re.compile(r'[^A-Za-z]+')", "R1_SPLIT = re.compile(r'\\W+')", TF,
     'M2/N1: an underscored word (patchy_young) passes'),
    ('nested_check_off', FR,
     "        return [k for k in x if k in NESTED_KEYS] + [h for v in x.values() for h in nested_key_hits(v)]",
     "        return []", TF, 'AW13: a nested feature key passes'),
    # ---- groom builder, people, guard
    ('groom_any_value', FR, "    if groom_builder != GROOM_BUILDER:", "    if groom_builder is None:", TF,
     'Q7: any groom_builder value is accepted'),
    ('avoid_ignored', FR, "            if prompt_key(row) in avoid:", "            if False:", TF,
     'a train prompt may equal a test prompt'),
    ('avoid_not_required', FR, "        avoid, avoid_sha = test_keys(avoid)", "        avoid, avoid_sha = set(), None", TF,
     'train builds without the test prompts'),
    ('guard_skipped', FR, "            why = guard(source, auth, start, d['states'])", "            why = None", TF,
     'Q2: the shared guard is never asked'),
    ('guard_first_state_only', FR, "    for st in states:\n        if not all(n.startswith('face.adjust_')",
     "    for st in states[:1]:\n        if not all(n.startswith('face.adjust_')", TF,
     'the guard sees only the first planned face state'),
    ('guard_ok_ignored', FR, "        if not r['ok']:\n            return r['code']",
     "        if False:\n            return r['code']", TF, 'a refused plan is kept'),
    ('precheck_keys_unchecked', FR,
     "    if not (isinstance(r, dict) and set(r) == set(PRECHECK_KEYS) and type(r['ok']) is bool",
     "    if not (isinstance(r, dict) and type(r['ok']) is bool", TF, 'a precheck reply with other keys is read'),
    ('precheck_ok_code_unlinked', FR, " and r['ok'] == (r['code'] == '')", "", TF,
     'ok and the refusal code may disagree'),
    ('invalid_stops_split', FR, "    except BuildError as e:\n        return {'why': 'invalid', 'text': unpid(e, pid)}",
     "    except BuildError as e:\n        raise", TF, 'M1: one person\'s bad start stops the split'),
    ('invalid_not_counted', FR, "            fr['start_invalid'] += int(got['why'] == 'invalid')",
     "            fr['start_invalid'] += 0", TF, 'M1: refused starts are not counted per family'),
    ('spare_from_the_end', FR,
     "            pid = spare_q.pop(0)\n            got = get_start(source, pid, blk['block'])",
     "            pid = spare_q.pop()\n            got = get_start(source, pid, blk['block'])", TF,
     'a refused person is replaced by the last spare, not the next'),
    ('ref_not_ref1', FR, "b['block_dirs'][block], ref=START_REF)", "b['block_dirs'][block], ref='ref2')", TF,
     'Q10: the start\'s camera rows are not ref1\'s'),
    ('bind_unchecked', FR,
     "    if not (isinstance(b, dict) and set(b) == set(BIND_KEYS) and isinstance(b['block_dirs'], dict)):",
     "    if not isinstance(b, dict):", TF, 'a binding without the gates or block folders is used'),
    ('block_range_unchecked', FR, "        if k is None or not blk['lo'] <= k <= blk['hi']:",
     "        if k is None:", TF, 'a person outside the ledger block is accepted from the source'),
    ('skin_not_required', FR, "SKIN_REQUIRED = ('skin.set_texture', 'skin.set_tone')", "SKIN_REQUIRED = ()", TF,
     'AW13: a full target without explicit skin rows passes'),
    ('start_layout_off', FR,
     "        return [f'the setup is not the {len(skin)} skin rows, the sclera row, the {len(LOOKS_ROWS)} hair and "
     "iris '\n                f'rows, the env rows and the 4 camera rows, in order']", "        pass", TF,
     'AW13 / P26a: a start without its 10 skin rows, or out of order, passes'),
    ('skin_rows_three_regions', FR, "+ ('skin.set_redness',) * len(T.REDNESS_REGIONS)",
     "+ ('skin.set_redness',) * 3", TF, 'M1: the v1 layout (3 redness rows) instead of r3a_target\'s'),
    ('face_row_allowed', FR, "        if n.startswith(('face.', 'doc.')) or n == START_FACE_OP:",
     "        if n == START_FACE_OP:", TF, 'the face as a setup row is not named as such'),
    ('regions_unchecked', FR, "    if regions != redness_regions():", "    if False:", TF,
     'M1: redness rows of other regions, or out of order, pass'),
    ('setup_sha_unchecked', FR, "    if start['setup_sha256'] != setup_sha(start['setup']):", "    if False:", TF,
     'a setup that is not the one its sha names passes'),
    ('registry_unchecked', FR,
     "            and set(reg[pid]) == set(REGISTRY_KEYS) and reg[pid]['block'] == block\n",
     "            and True\n", TF, 'a registry entry of another block or shape passes'),
    ('registry_recipe_unchecked', FR,
     " and reg[pid]['recipe_sha256'] == start['recipe_sha256']):", "):", TF,
     'a registry entry of another recipe passes'),
    ('face_id_unchecked', FR, "            and face['id'] == pid and hex64(face['sha256'])):",
     "            and hex64(face['sha256'])):", TF, 'a start whose face is another person\'s passes'),
    ('block_unchecked', FR, "    if start['person_id'] != pid or start['block'] != block:",
     "    if start['person_id'] != pid:", TF, 'a start of another block passes'),
    ('start_r1_off', FR,
     "        raise StartR1(f'{pid}: R-1 words in the start')\n    return start\n\n\ndef check_full_start",
     "        pass\n    return start\n\n\ndef check_full_start", TF, 'R-1 words in a small start pass'),
    ('start_r1_not_counted', FR, "            fr['start_r1_refused'] += int(got['why'] == 'r1')",
     "            fr['start_r1_refused'] += 0", TF, 'R-1 start refusals are not counted per family'),
    ('licence_unchecked', FR, "    if start['licence_tag'] != M.LICENCE_TAG:", "    if False:", TF,
     'a start with another licence tag passes'),
    ('meta_shas_unchecked', FR, "        if meta.get(k, start[k]) != start[k]:", "        if False:", TF,
     'meta and the start may name different face states or recipes'),
    ('markers_unchecked', FR, "    for k in ('person_id',) + M.MARKER_KEYS:", "    for k in ('person_id',):", TF,
     'R-2: a start whose meta lacks the R3a markers passes'),
    ('start_sha_unchecked', FR,
     "    if not isinstance(got, tuple) or sha_of(got[0]) != row['start_sha256']:",
     "    if not isinstance(got, tuple):", TF, 'a start that changed since the draw is used'),
    ('small_image_allowed', FR,
     "    if spec['kind'] == 'small' and (spec.get('refs') or '\"image\"' in canon(spec['opening'])):",
     "    if False:", TF, 'P26a: a small task hands out an image'),
    ('meta_not_projected', FR, "    out = {k: meta[k] for k in R.SPEC_META if k in meta}", "    out = dict(meta)", TF,
     'S5: the source\'s whole meta goes into the spec'),
    # ---- specs and the system text
    ('spec_keys_unchecked', FR,
     "    if extra:\n        raise BuildError(f'spec keys {extra} are not the runner\\'s SPEC_KEYS')",
     "    if False:\n        raise BuildError(f'spec keys {extra} are not the runner\\'s SPEC_KEYS')", TF,
     'a new top-level spec key is not refused here'),
    ('spec_r1_off', FR, "        raise BuildError(f'{spec[\"task_id\"]}: R-1 words in the spec')", "        pass", TF,
     'R-1 words in a spec\'s texts pass'),
    ('opening_no_context', FR,
     "            [{'context': PL.render_calls([{'name': 'python', 'args': {'code': h['cell']}}])} "
     "for h in row['history']] +",
     "            [] +", TF, 'the planted history never runs'),
    ('system_edit_twice_ok', FR, "        if n != 1:\n            raise ValueError(f'system edit",
     "        if n < 1:\n            raise ValueError(f'system edit", TF, 'a system edit that matches twice passes'),
    ('system_preset_kept', FR,
     "'cg.find(kind, query, page=1) -> ids. kinds: hair_style hdri skin. A long hdri listing",
     "'cg.find(kind, query, page=1) -> ids. kinds: hair_style hdri skin preset. A long hdri listing", TF,
     'Q6: find kind preset stays in the R3a text'),
    ('system_r1_scan_off', FR, "    if hits:\n        raise BuildError(f'{SYSTEM_FILE}: R-1 tokens",
     "    if False:\n        raise BuildError(f'{SYSTEM_FILE}: R-1 tokens", TF,
     'M2: the system text\'s token R-1 scan is gone'),
    ('full_ref1_any_view', FR, "        if r['image_id'] != f'ref{k}' or (k == 1 and r['view'] != 'front'):",
     "        if r['image_id'] != f'ref{k}':", TF, 'Q10: ref1 need not be the front reference'),
    # ---- the family check
    ('check_reads_the_row', FR, "    got = dict(c['args'])\n    base = served_defaults(name)",
     "    got = dict(want)\n    base = served_defaults(name)", TF,
     "the check reads the row's values, not the logged call's"),
    ('tolerance_loose', FR, "    return min(0.01, 0.5 * 10 ** -dp) if dp else 0.01", "    return 0.5", TF,
     'a value 0.3 off passes'),
    ('merge_off', FR, "        base = dict(base, **before.get(slot_key(name, want), {}))", "        base = dict(base)",
     TF, 'arguments left out do not keep their values in the check'),
    ('defaults_off', FR, "    base = served_defaults(name)\n    if name.split", "    base = {}\n    if name.split", TF,
     'N4: a call that passes a served default does not match'),
    ('light_name_compared', FR, "IGNORED_ARGS = {'env.add_light': ('name',)}", "IGNORED_ARGS = {}", TF,
     'N4: a light\'s name is compared'),
    ('setup_unchecked', FR, "    elif canon(setup[1 + len(start['setup']):]) != canon(spec['setup']):",
     "    elif False:", TF,
     'the setup the server ran is not compared'),
    ('scope_unchecked', FR,
     "            why = None if c['name'] in ('doc.undo', 'doc.restore') else r3a_op_problem(c['name'], c['args'])",
     "            why = None", TF, 'S1 (i): a primitive R3a refuses passes in model turns'),
    ('reads_unchecked', FR, "            why = read_problem(c['name'], c['args'])", "            why = None", TF,
     'S1 (i): a read R3a refuses (a refused measure, find preset) passes'),
    ('find_preset_allowed', FR, "R1_FIND_KINDS = ('preset',)", "R1_FIND_KINDS = ()", TF,
     'S1: find(kind=preset), whose reply names presets, is not a problem'),
    ('refused_measure_allowed', FR,
     "        return None if name in served_measures() else \\\n"
     "            f'{name}: refused in R3a (registry status {measure_status()[name]!r}, not built)'",
     "        return None", TF, 'S1: a measure the registry does not mark built is not a problem'),
    ('reads_count_as_edits', FR,
     "    return name.split('.', 1)[0] in PRIM_NS or name in ('doc.undo', 'doc.restore')",
     "    return name.split('.', 1)[0] in PRIM_NS or name.startswith(('doc.', 'find', 'measure.'))", TF,
     'S1: served reads are treated as state changes'),
    ('undo_turn_unchecked', FR, "            if u['turn'] != n_ctx:", "            if False:", TF,
     'R-5: the instructed undo may come in any turn'),
    ('undo_order_flipped', FR, "            if edits and model.index(u) > model.index(edits[0]):",
     "            if edits and model.index(u) < model.index(edits[0]):", TF, 'the undo must come after the edit'),
    ('undo_count_unchecked', FR,
     "        if len(undos) != 1:\n            out.append(f'{len(undos)} doc.undo calls, not 1')\n        else:",
     "        if not undos:\n            out.append(f'{len(undos)} doc.undo calls, not 1')\n        else:", TF,
     'two undos pass'),
    ('undo_in_edit_tasks', FR,
     "    else:\n        if undos:\n            out.append(f'{len(undos)} doc.undo calls in a task",
     "    else:\n        if False:\n            out.append(f'{len(undos)} doc.undo calls in a task", TF,
     'an undo in a task without an instructed undo passes'),
    ('restore_allowed', FR,
     "            elif c['name'] == 'doc.restore':\n                probs.append(f'turn {turn}: doc.restore')",
     "            elif c['name'] == 'doc.restore':\n                pass", TF, 'a doc.restore passes'),
    ('planted_unchecked', FR, "            out.append('the planted history did not land as written')",
     "            pass", TF,
     'the planted history need not land'),
    ('keep_gone_unchecked', FR, "            out.append('the kept edit is gone')", "            pass", TF,
     'keep: the kept edit may be gone'),
    ('fix_ctx_unchecked', FR, "            out.append('the planted failing cell changed something')",
     "            pass", TF,
     'fix_traceback: the failing cell may change the character'),
    ('clamp_sum_loose', FR, "abs(s) > FAM.DELTA_BOUND[f] + SUM_SLACK_MM:", "abs(s) > 2 * FAM.DELTA_BOUND[f]:", TF,
     'a summed face delta over the bound is not a clamp'),
    ('clamp_range_off', FR, "                    out.append(f'{c[\"name\"]}.{a} {v} is clamped to its range')",
     "                    pass", TF, 'a value outside the api range is not a clamp'),
    # ---- the oracle's stated() history patch (R2h-a's oracle_r2.py, test_oracle_r2.py's TestSmallHistory)
    # ---- v2: full targets (S2, part 3 v2), precheck stop codes, kept rows (S4), the nits, kelvin
    ('full_start_not_pool', FR, "    if start['face'] != pool_face():",
     "    if not isinstance(start['face'], dict):", TF,
     'S2: a full start whose face is not T-START\'s pooled mean passes'),
    ('table_meta_unchecked', FR, "        table.check_meta(row, copy.deepcopy(rel['meta']))\n", "", TF,
     'part 3: the table row\'s meta cross-check is skipped'),
    ('table_refs_unchecked', FR,
     "        raise BuildError(f'{pid}: the table row\\'s refs are not the released refs')", "        pass", TF,
     'part 3: a table row with other refs passes'),
    ('table_character_unchecked', FR,
     "    if rows_problems(ch) or any(c['name'] not in CHARACTER_OPS for c in ch):", "    if rows_problems(ch):", TF,
     'part 3: a table row whose character carries face rows passes'),
    ('table_face_unchecked', FR, " and face.get('face_id') == pid\n", "\n", TF,
     'part 3: a table row of another face id passes'),
    ('stop_codes_redrawn', FR, "    if r['code'] in STOP_CODES:\n        raise BuildError(f'precheck_adjust stops",
     "    if False:\n        raise BuildError(f'precheck_adjust stops", TF,
     'part 3: a STOP_CODES precheck reply is redrawn like a guard refusal'),
    ('max_attempts_stops_split', FR, "            continue\n        fr['rows'] += 1",
     "            break\n        fr['rows'] += 1", TF, 'S4: MAX_ATTEMPTS on one row stops the whole split'),
    ('kept_spares_first', FR,
     "        mine = sorted((g for g in got if (g[1], g[2]) == (kind, key)), key=lambda g: g[3])",
     "        mine = sorted((g for g in got if (g[1], g[2]) == (kind, key)), key=lambda g: (not g[4], g[3]))", TF,
     'S4: spares are used before the listed rows'),
    ('kept_overfilled', FR, "        chosen = [g for g in mine if outcomes[g[0]] == 'kept'][:want]",
     "        chosen = [g for g in mine if outcomes[g[0]] == 'kept']", TF, 'S4: a family keeps more than its count'),
    ('kept_stop_spreads', FR, "'stopped': len(chosen) < want,\n",
     "'stopped': len(chosen) < want or any(v['stopped'] for v in report['small'].values()),\n", TF,
     'S4: one family running out stops the families after it'),
    ('clamp_text_any_size', FR,
     "            t = rng.choice((0, 1, 2) if variant != 'clamp' or abs(r) < abs(w) else (1, 2))",
     "            t = rng.choice((0, 1, 2))", TF, 'N2: "too much" with a larger replacement'),
    ('replay_turns_not_cells', FR, "        k = (c['turn'], c.get('cell'))", "        k = (c['turn'], None)", TF,
     'N5: replay counts turns, not the server\'s cells'),
    ('undo_keeps_cell_edits', FR, "                    live = live[:-n]\n                mine = []",
     "                    live = live[:-n]", TF, 'N5: an undo inside a cell keeps that cell\'s earlier edits'),
    ('kelvin_wb_not_drawn', FR,
     "                ('camera.set_white_balance', 'kelvin'), ('camera.set_ev_offset', 'ev'))",
     "                ('camera.set_ev_offset', 'ev'),)", TF, 'kelvin: the white balance temperature is not drawn'),
    ('kelvin_light_not_drawn', FR,
     "             ('env.add_light', 'colour_k'), ('env.set_grey_world', 'level'))",
     "             ('env.set_grey_world', 'level'),)", TF, 'kelvin: a light\'s colour temperature is not drawn'),
    # ---- the reviewer's survivors that are one-file source edits (system_text_age_word: in-memory, rv_mutants)
    ('rv_keep_guard_without_planted', FR,
     "                states.append([(hcall, {'delta_mm': w}), (ecall, {'delta_mm': v2})])",
     "                states.append([(ecall, {'delta_mm': v2})])", TF,
     'review: keep\'s second face state drops the kept planted delta'),
    ('rv_fix_text_check_off', FR,
     "            out.append(f'{row[\"id\"]}: fix_traceback states its value in the instruction')",
     "            pass", TF,
     'review: the static check that fix_traceback never states its value is gone'),
    # ---- v2 rebase (P26a part 3 on main): the real APIs
    ('setup_sha_own_form', FR, "        return target_module().setup_sha256(setup)", "        return sha_of(setup)", TF,
     'the setup hash is not r3a_target.setup_sha256 (NaN passes)'),
    ('control_not_a_stop', FR, "STOP_CODES = ('args', 'max_ops', 'library', 'error', 'control')",
     "STOP_CODES = ('args', 'max_ops', 'library', 'error')", TF, 'a control refusal is not a stop'),
    ('source_stop_swallowed', FR, "    except SourceStop:\n        raise\n    except StartR1 as e:",
     "    except StartR1 as e:", TF, 'a stopped block refuses one person instead of stopping the build'),
    ('full_source_stop_swallowed', FR,
     "        except SourceStop:\n            raise\n        except (BuildError,)", "        except (BuildError,)", TF,
     'a stopped block refuses one full-episode person instead of stopping the build'),
    ('block_stopped_passes', FR, "        except self.T.BlockStopped as e:\n            raise SourceStop(",
     "        except KeyError as e:\n            raise SourceStop(", TF,
     'BlockStopped reaches the build as a person\'s TargetError'),
    ('authority_error_stops', FR,
     "        except (self.S.SmallStartError, self.T.F.R3aFaceError) as e:\n            raise BuildError(f'{start.get(",
     "        except KeyError as e:\n            raise BuildError(f'{start.get(", TF,
     'small_start_authority\'s refusal of one start stops the build'),
    ('release_without_refs', FR,
     "        return self._go(bundle, rec, copy.deepcopy(self.released[pid]),",
     "        return self._go(bundle, rec, [],", TF, 'release_bundle gets no refs'),
    ('pool_not_passed', FR, "        face = self._go(self.T.start_face_ref, self.pool_rec, pgate,",
     "        face = self._go(self.T.start_face_ref, None, pgate,", TF,
     'start_face_ref without T-START\'s record'),
    ('o_history_ignored', OR, "    seen = [text] + (cells if fam in HISTORY_FAMILIES else [])", "    seen = [text]", TO,
     'Q3: a planted history cell never states a value'),
    ('o_undo_reads_history', OR, "HISTORY_FAMILIES = ('instructed_edit',)",
     "HISTORY_FAMILIES = ('instructed_edit', 'undo_replace')", TO,
     'undo_replace takes its new value from the edit it undoes'),
    ('o_keep_reads_history', OR, "HISTORY_FAMILIES = ('instructed_edit',)",
     "HISTORY_FAMILIES = ('instructed_edit', 'keep')", TO, 'N3: keep reads its number from the planted history'),
    ('o_results_read', OR, "        return [c['cell'] for c in h]",
     "        return [c['cell'] + ' ' + str(c.get('result', '')) for c in h]", TO, 'a cell\'s result states a value'),
    ('o_malformed_accepted', OR,
     "    raise ValueError(f'small task {task.get(\"id\")}: a malformed history (a cell\\'s code, or a list of "
     "{{cell, ...}})')",
     "    return []", TO, 'a malformed history is read as none'),
    # ---- people() as ruled 17 Nov (P26a part 3b: n from the mix, spares up to n_spares(n), spares_short)
    ('small_n_use_n', FR, "    lst, spares, pinfo = people_of(source, 'small', blk, SMALL_N[split])",
     "    lst, spares, pinfo = people_of(source, 'small', blk, blk['use_n'])", TF,
     "people('small') asks for the ledger's use_n, not the mix's n"),
    ('spares_short_unchecked', FR, "len(sp) > cap or got['spares_short'] != cap - len(sp) or",
     "len(sp) > cap or", TF, 'a spares_short that is not n_spares(n) - spares passes'),
    ('spare_cap_unchecked', FR, "    if len(lst) != n or len(sp) > cap or", "    if len(lst) != n or", TF,
     'more than n_spares(n) spares pass'),
    ('counts_unchecked', FR, "    if not counts_only(info):", "    if False:", TF,
     "people()'s extra keys reach the report unchecked"),
    ('counts_take_bools', FR, "    return isinstance(x, int) and not isinstance(x, bool) and x >= 0",
     "    return isinstance(x, int) and x >= 0", TF, 'a bool passes as a count'),
    ('train_person_replaced', FR, "            if split == 'train':\n                break",
     "            if False:\n                break", TF, 'a refused train person is replaced'),
    ('dropped_unrecorded', FR, "            report['dropped'].setdefault(key, []).append(i)\n", "", TF,
     'a dropped train row is not recorded'),
    ('spare_rows_ignored', FR, "    made = spare_rows(len(spares)) if split == 'train' else None",
     "    made = spare_rows(30) if split == 'train' else None", TF, 'short spares do not cut the spare rows'),
    ('static_spare_people_ignored', FR,
     "    made = spare_rows(sum(r[4] for r in R3A_MIX) if spare_people is None else spare_people) \\",
     "    made = spare_rows(sum(r[4] for r in R3A_MIX)) \\", TF, 'static_problems ignores the short spares'),
    ('spare_rows_dhondt', FR, "        got[max(sps, key=lambda x: x[1] / (2 * got[x[0]] + 1))[0]] += 1",
     "        got[max(sps, key=lambda x: x[1] / (got[x[0]] + 1))[0]] += 1", TF,
     'spare rows by another rule (D\'Hondt)'),
    ('spare_rows_uncapped', FR, "or not isinstance(n_people, int) or not 0 <= n_people <= total:",
     "or not isinstance(n_people, int) or not 0 <= n_people:", TF,
     'more spare people than spare rows pass'),
    ('test_drop_allowed', FR, "    if split != 'train' and dropped:\n", "    if False:\n", TF,
     'dropped rows pass in the test split'),
    ('source_people_no_table', FR,
     "            return self.T.people(kind, d, n, self.bind['gate'], self.bind['ledger'], table=table)",
     "            return self.T.people(kind, d, n, self.bind['gate'], self.bind['ledger'], table=None)", TF,
     "P26aSource.people drops the target table"),
    ('source_people_unwrapped', FR, "        except self.refused as e:\n            raise SourceStop(f'people(",
     "        except self.T.BlockStopped as e:\n            raise SourceStop(f'people(", TF,
     "a refusal of people() is not a SourceStop"),
    ('full_n_use_n', FR, "    lst, spares, pinfo = people_of(source, 'full', blk, n_all, table=table)",
     "    lst, spares, pinfo = people_of(source, 'full', blk, blk['use_n'], table=table)", TF,
     "people('full') asks for the ledger's use_n, not FULL_SPLITS n + spare_n"),
    ('full_no_spares', FR, "    out, queue, spare_q = [], list(lst), list(spares)",
     "    out, queue, spare_q = [], list(lst), []", TF, "people()'s spares do not replace a refused full person"),
    ('list_and_spares_mixed', FR, "    order, sp_order = list(lst), (list(spares) if split == 'train' else [])",
     "    order, sp_order = (list(lst)[1:] + list(spares)[:1], list(lst)[:1] + list(spares)[1:]) "
     "if split == 'train' and spares else (list(lst), [])", TF, 'train: a spare person takes a listed row'),
    ('people_report_bare', FR,
     "'people': {'n': SMALL_N[split], 'listed': len(lst), 'spares': len(spares), **pinfo},",
     "'people': {'n': SMALL_N[split], 'listed': len(lst), 'spares': len(spares)},", TF,
     "the report drops people()'s spares_short and skip counts"),
    # ---- the full spec's refs (P24c f1): image_sha256 and shot = the image_id
    ('spec_ref_no_sha', FR, "SPEC_REF_KEYS = ('image_id', 'view', 'size', 'file', 'image_sha256')",
     "SPEC_REF_KEYS = ('image_id', 'view', 'size', 'file')", TF, 'a full spec ref without image_sha256'),
    ('spec_ref_no_shot', FR, "    out = [dict({x: copy.deepcopy(r[x]) for x in SPEC_REF_KEYS}, shot=r['image_id']) for r in rel['refs']]",
     "    out = [{x: copy.deepcopy(r[x]) for x in SPEC_REF_KEYS} for r in rel['refs']]", TF,
     'a full spec ref without its shot label'),
    ('spec_ref_shot_object', FR, "    out = [dict({x: copy.deepcopy(r[x]) for x in SPEC_REF_KEYS}, shot=r['image_id']) for r in rel['refs']]",
     "    out = [dict({x: copy.deepcopy(r[x]) for x in SPEC_REF_KEYS}, shot={'label': r['image_id']}) for r in rel['refs']]", TF,
     'a full spec ref with a shot object (P24c f1 refuses one in r3a)'),
    # ---- the trusted start: start_seed, finish_spec's whole-spec check, turn -1 in family_check
    ('seed_salt_moved', FR, "    h = hashlib.sha256('\\x00'.join([SALT, 'start_seed', task_id]).encode()).digest()",
     "    h = hashlib.sha256('\\x00'.join([SALT, 'start', task_id]).encode()).digest()", TF,
     'start_seed from other sha256 input'),
    ('seed_little_endian', FR, "    return int.from_bytes(h[:START_SEED_BYTES], 'big')",
     "    return int.from_bytes(h[:START_SEED_BYTES], 'little')", TF, 'start_seed read little-endian'),
    ('strip_back', FR, "    probs = E.spec_problems(spec)            # the whole spec",
     "    probs = E.spec_problems({k: v for k, v in spec.items() if k != 'start_seed'})  # the whole spec", TF,
     "the runner's spec_problems no longer sees start_seed (the strip back after P24c)"),
    ('full_seed_unchecked', FR, "    if spec.get('kind') == 'full' and not u64(spec.get('start_seed')):",
     "    if False:", TF, 'a full spec without a good start_seed passes'),
    ('small_seed_allowed', FR, "    if spec.get('kind') != 'full' and 'start_seed' in spec:", "    if False:", TF,
     'a small spec with start_seed passes'),
    ('u64_takes_bool', FR, "    return isinstance(x, int) and not isinstance(x, bool) and 0 <= x < 2 ** (",
     "    return isinstance(x, int) and 0 <= x < 2 ** (", TF, 'a bool passes as start_seed'),
    ('u64_uncapped', FR, "and 0 <= x < 2 ** (8 * START_SEED_BYTES)", "and 0 <= x", TF,
     'a start_seed of 2^64 or more passes'),
    ('small_setup_has_start', FR,
     "            'setup': [{'name': r['call'], 'args': {a: v for a, v in r['args']}} for r in row['start_rows']],",
     "            'setup': copy.deepcopy(start['setup']) + [{'name': r['call'], 'args': {a: v for a, v in r['args']}}"
     " for r in row['start_rows']],", TF, "a small spec carries the person's start rows again"),
    ('full_setup_rows', FR, "'form': 'code', 'refs': out, 'setup': [],",
     "'form': 'code', 'refs': out, 'setup': [{'name': 'skin.set_texture', 'args': {'index': 0}}],", TF,
     'a full spec carries a start row'),
    ('full_start_takes_rows', FR, "    if not isinstance(start, dict) or set(start) != set(FULL_START_KEYS):",
     "    if not isinstance(start, dict) or not set(FULL_START_KEYS) <= set(start):", TF,
     'a full start with rows passes'),
    ('start_entry_no_seed', FR, "            'start': {'face': dict(start['face']), 'seed': seed}}",
     "            'start': {'face': dict(start['face'])}}", TF, "the full output entry's start drops the seed"),
    ('report_seeds_missing', FR, "        report['start_seeds'][ep['spec']['task_id']] = ep['spec']['start_seed']\n",
     "", TF, "generate_full's report drops the start seeds"),
    ('face_row_optional', FR, "    if not setup or setup[0]['name'] != START_FACE_OP:", "    if False:", TF,
     'turn -1 without the start-face row passes'),
    ('start_rows_unchecked', FR, "    elif canon(setup[1:1 + len(start['setup'])]) != canon(start['setup']):",
     "    elif False:", TF, "turn -1 with other start rows passes"),
    ('check_start_sha_unchecked', FR, "    if not isinstance(start, dict) or sha_of(start) != row.get('start_sha256'):",
     "    if not isinstance(start, dict):", TF, 'a start the row was not drawn on passes'),
    # ---- the release patch (main 5bc72a6): meta.block
    ('start_meta_block_unchecked', FR, "    if start['meta'].get('block') != block:\n", "    if False:\n", TF,
     "a start whose meta names another block, or none, passes"),
    ('table_meta_block_unchecked', FR,
     "    if not (isinstance(blk, str) and blk and rel['meta'].get('block') == blk):", "    if False:", TF,
     "a released target of another block than its table's passes"),
    ('table_block_none_matches', FR, "    if not (isinstance(blk, str) and blk and rel['meta'].get('block') == blk):",
     "    if not (rel['meta'].get('block') == blk):", TF, "a table without a block passes a meta without one"),
    # ---- P26b items: the dev split, the full spares, the coverage check, select_kept's outcomes, the light
    ('dev_want_is_test', FR, "    return {'train': n, 'test': n_test, 'dev': DEV_SMALL_N}[split]",
     "    return {'train': n, 'test': n_test, 'dev': n_test}[split]", TF, 'dev draws the test counts'),
    ('cover_dev_sum_off', FR,
     "    if SPLITS['dev']['block'] != FULL_SPLITS['dev']['block'] or sm + cap(sm) + fu + cap(fu) > "
     "SPLITS['dev']['use_n']:",
     "    if False:", TF, 'a dev list over use_n 20 passes'),
    ('cover_full_off', FR, "        if blk['n'] + blk['spare_n'] > blk['use_n']:", "        if False:", TF,
     'full people over the ledger list pass'),
    ('cover_small_off', FR, "        if rows > blk['use_n']:", "        if False:", TF,
     'small people over the ledger list pass'),
    ('cover_generate_unchecked', FR, "        raise BuildError('; '.join(probs))\n    seen = set()",
     "        pass\n    seen = set()", TF, 'generate ignores the coverage check'),
    ('cover_full_unchecked', FR, "        raise BuildError('; '.join(probs))\n    blk = FULL_SPLITS[split]",
     "        pass\n    blk = FULL_SPLITS[split]", TF, 'generate_full ignores the coverage check'),
    ('full_no_spare_slots', FR, "    n_all = blk['n'] + blk['spare_n']", "    n_all = blk['n']", TF,
     'the train list has no spare full episodes'),
    ('full_spare_unmarked', FR, "        ep.update(split=split, index=len(out), spare=len(out) >= blk['n'])",
     "        ep.update(split=split, index=len(out), spare=False)", TF, 'spare full episodes are not marked spare'),
    ('outcome_empty_reason', FR, "            if v.startswith(p) and v[len(p):].strip():",
     "            if v.startswith(p):", TF, 'refused: with no reason is an outcome'),
    ('outcomes_extra_ok', FR, "    if not isinstance(outcomes, dict) or set(outcomes) != set(ids):",
     "    if not isinstance(outcomes, dict) or not set(ids) <= set(outcomes):", TF,
     'outcomes for other ids pass'),
    ('outcome_values_unchecked', FR, "    if bad:\n        raise BuildError(f'not an outcome",
     "    if False:\n        raise BuildError(f'not an outcome", TF, 'any outcome value passes'),
    ('void_counts_kept', FR, "        chosen = [g for g in mine if outcomes[g[0]] == 'kept'][:want]",
     "        chosen = [g for g in mine if outcome_kind(outcomes[g[0]]) in ('kept', 'void')][:want]", TF,
     'a void episode is kept'),
    ('full_want_all_slots', FR,
     "        plan.append(('full', FULL_FAMILY, FULL_SPLITS[split]['n'], FULL_SPLITS[split]['n']))",
     "        plan.append(('full', FULL_FAMILY, FULL_SPLITS[split]['n'] + FULL_SPLITS[split]['spare_n'], "
     "FULL_SPLITS[split]['n']))", TF, 'the spare full episodes are kept too'),
    ('spare_mark_unchecked', FR,
     "        if any(g[4] != (spare_from is not None and g[3] >= spare_from) for g in mine):",
     "        if False:", TF, 'an item marked against its place passes'),
    ('person_twice_ok', FR, "        if len(set(pids)) != len(pids):\n            raise BuildError(f'a person in two",
     "        if False:\n            raise BuildError(f'a person in two", TF, 'a person in two items of a kind passes'),
    ('kept_in_list_order', FR,
     "        mine = sorted((g for g in got if (g[1], g[2]) == (kind, key)), key=lambda g: g[3])",
     "        mine = [g for g in got if (g[1], g[2]) == (kind, key)]", TF, 'kept by list order, not index order'),
    ('repeated_index_ok', FR, "        if len({g[3] for g in mine}) != len(mine):", "        if False:", TF,
     'two items of a key at one index pass'),
    ('light_form_unchecked', FR, "    if not (isinstance(light, str) and LIGHT_RE.fullmatch(light)):",
     "    if not isinstance(light, str):", TF, "a light not in find_norm's form passes"),
    ('light_r1_off', FR, "    if r1_hits(light):\n        raise BuildError(f'{pid}: R-1 words in the light class')",
     "    if False:\n        raise BuildError(f'{pid}: R-1 words in the light class')", TF,
     'R-1 words in the light pass'),
    ('light_text_dropped', FR, "'the same way ({light} light). Budget: {budget} renders.')",
     "'the same way. Budget: {budget} renders.')", TF, 'the full text names no light'),
    ('hdri_ids_none', FR, "c.get('name') == 'env.set_hdri'\n", "c.get('name') == 'env.set_hdrx'\n", TF,
     "no HDRI id is read from the table row"),
    # release_bundle (P26b's runner/r3a_light; coordinator 17 Nov): the marked seam and the missing-module stop
    ('bundle_seam_ignored', FR, "        bundle = self.release_bundle or light_module().release_bundle\n",
     "        bundle = light_module().release_bundle\n", TF, "full_target ignores the test seam"),
    ('light_file_unchecked', FR, "        if not os.path.isfile(os.path.join(ROOT, LIGHT_FILE)):\n",
     "        if False:\n", TF, "no r3a_light in the tree is not a SourceStop"),
    ('bundle_is_release_target', FR, "        bundle = self.release_bundle or light_module().release_bundle\n",
     "        bundle = self.T.release_target\n", TF, "full_target calls release_target (no light)"),
    # the table's shot is the record's shot name for the ref (P26b's blocker)
    ('table_shot_from_release', FR, "        want.append({'ref': ref, 'shot': shot, 'view': r['view'],",
     "        want.append({'ref': ref, 'shot': r['shot'], 'view': r['view'],", TF,
     "the table's shot is compared with the released shot"),
    ('ref_both_sides_unchecked', FR, "        if r['image_id'] != ref or r['shot'] != ref:\n", "        if False:\n",
     TF, "a released ref need not name the record's ref"),
    ('ref_shot_side_unchecked', FR, "        if r['image_id'] != ref or r['shot'] != ref:\n",
     "        if r['image_id'] != ref:\n", TF, "a released ref's shot may be the shot name"),
    ('record_shots_are_refs', FR,
     "        self.shots[pid] = RefShots((s.get('ref'), s.get('shot')) if isinstance(s, dict)",
     "        self.shots[pid] = RefShots((s.get('ref'), s.get('ref')) if isinstance(s, dict)", TF,
     "the source hands out the ref names as shot names"),
    ('shots_from_the_release', FR, "                              ref_shots=source.ref_shots(pid))\n",
     "                              ref_shots=[(r['image_id'], r['shot']) for r in rel['refs']])\n", TF,
     "generate_full takes the shots from the release, not the record"),
    # session.zoom out of R3a (coordinator 17 Nov, from P9's X1-real design)
    ('zoom_read_served', FR, "R3A_OUT_READS = ('zoom',)\n", "R3A_OUT_READS = ()\n", TF, 'zoom is a served read again'),
    ('zoom_read_check_off', FR, "    if name in R3A_OUT_READS:\n", "    if False:\n", TF,
     'read_problem lets zoom through'),
    ('sys_zoom_kept', FR, "'cg.show(*images)\\n'),          # zoom: out of R3a",
     "'cg.show(*images); cg.zoom(image, part)\\n'),          # zoom: out of R3a", TF,
     'the R3a system text names zoom'),
    # ---- v3 (the v2 final check): M1 (a) plus a guard; S1; N2; N3
    ('served_any_status', FR, "    return tuple(sorted(m for m, s in measure_status().items() if s == 'built'))",
     "    return tuple(sorted(m for m, s in measure_status().items() if s != 'refused_r3a'))", TF,
     "M1: a pending measure counts as served (the v2 notion)"),
    ('system_guard_off', FR, "    if unserved:\n        raise BuildError(f'{SYSTEM_FILE}: offers measures",
     "    if False:\n        raise BuildError(f'{SYSTEM_FILE}: offers measures", TF,
     "M1: system_r3a() passes a text offering a measure that is not built"),
    ('cut_face_points_back', FR, "    ('cg.measure.face_points(image)', 'cg.measure.compare_shape(refs, renders)'),\n", '',
     TF, 'M1: face_points and compare_edit stay in the system text'),
    ('cut_expression_back', FR, "    ('cg.measure.expression(image)', '\\n<tools>'),\n", '', TF,
     'M1: expression, skin_detail and segment stay in the system text'),
    ('edit_compare_edit_back', FR,
     "    (' To check an edit, compare_edit two renders of one shot.', ''),      # compare_edit: pending (M1)\n",
     '', TF, "M1: the rules still tell the model to compare_edit"),
    ('sys_ears_edit_moved', FR, "     '# Flush on one region (cheeks, nose, chin, forehead, ears)'),",
     "     '# Flush on one region (cheeks, nose, chin, forehead and ears)'),", TF,
     'N2: the generator moves the system text (the sha256 pin)'),
    ('avoid_count_unchecked', FR, "    if len(keys) != want or len(set(keys)) != want:", "    if False:", TF,
     'S1: a partial or empty test list is taken'),
    ('avoid_distinct_unchecked', FR, "    if len(keys) != want or len(set(keys)) != want:",
     "    if len(keys) != want:", TF, 'S1: a test list with repeated keys is taken'),
    ('avoid_empty_allowed', FR, "    if len(keys) != want or len(set(keys)) != want:",
     "    if keys and (len(keys) != want or len(set(keys)) != want):", TF, 'S1: an empty test list is taken'),
    ('avoid_split_unchecked', FR, "        if any(r.get('split') != 'test' for r in avoid):", "        if False:", TF,
     'S1: a row that is not a test row is taken'),
    ('avoid_bare_set_back', FR, "    want = SMALL_N['test']\n    if isinstance(avoid, dict):",
     "    want = SMALL_N['test']\n    if isinstance(avoid, (set, frozenset)):\n        return set(avoid), None\n"
     "    if isinstance(avoid, dict):", TF, "S1: v2's bare key set (empty, partial or whole) is taken"),
    ('avoid_dict_keys_loose', FR, "        if set(avoid) != {'sha256', 'keys'} or not (", "        if not (", TF,
     'S1: a {sha256, keys} with other keys is taken'),
    ('avoid_sha_unchecked', FR,
     "                isinstance(avoid['sha256'], str) and HEX64.fullmatch(avoid['sha256'])",
     "                isinstance(avoid['sha256'], str)", TF, "S1: the test list's sha256 is not checked"),
    ('avoid_other_splits_ok', FR, "    elif avoid is not None:\n        raise BuildError('avoid is for the train split only')",
     "    elif False:\n        raise BuildError('avoid is for the train split only')", TF,
     'S1: a test or dev build takes an avoid set'),
    ('repeat_redraw_off', FR, "            if split == 'test' and prompt_key(row) in seen:", "            if False:", TF,
     'S1: a test draw repeating an earlier test prompt is kept'),
    ('static_repeat_unchecked', FR,
     "    if split == 'test' and len({prompt_key(r) for r in rows}) != len(rows):", "    if False:", TF,
     'S1: static_problems passes a test list with a repeated prompt key'),
    ('report_avoid_missing', FR,
     "                        'avoid': None if avoid_sha is None else {'test_sha256': avoid_sha, 'keys': len(avoid)}}",
     "                        'avoid': None}", TF, "S1: the train report does not name the test list it avoided"),
    # ---- help_r3a (the third patch: r2ga_help_r3a.patch)
    ('h_tree_age_word', 'design/primitives/proto/chargen_r3a/skin.py',
     'Skin texture set (153 indices of the 2K library).',
     'Skin texture set (153 indices of the 2K library; older skin reads darker).',
     'design/primitives/r2/tests/test_help_r3a.py', 'S3: an age word in the R3a help text'),
    ('h_tree_iris_op_back', 'design/primitives/proto/chargen_r3a/eyes.py', 'def set_sclera_brightness(',
     "def set_iris_melanin(*, od550=KEEP):\n    return _call('eyes.set_iris_melanin', od550=od550)\n\n\n"
     "def set_sclera_brightness(", 'design/primitives/r2/tests/test_help_r3a.py', 'S3: an iris op listed in help'),
    ('h_tree_signature_moved', 'design/primitives/proto/chargen_r3a/skills/light.py',
     'def shot(yaw_deg=0.0, pitch_deg=3.0,',
     'def shot(yaw_deg=0.0, pitch_deg=0.0,', 'design/primitives/r2/tests/test_help_r3a.py',
     'condition 1: a kept function changes its signature'),
    ('h_tree_find_kinds', 'design/primitives/proto/chargen_r3a/_session.py', 'kind: hair_style hdri skin"""',
     'kind: hair_style hdri skin preset"""', 'design/primitives/r2/tests/test_help_r3a.py',
     'S3: find kind preset listed in help'),
    ('h_edit_count_loose', 'design/primitives/r2/help_r3a.py', '    if seg.count(old) != 1:',
     '    if seg.count(old) < 1:', 'design/primitives/r2/tests/test_help_r3a.py',
     'condition 2: an edit that matches twice is applied to both'),
    ('h_stray_ignored', 'design/primitives/r2/help_r3a.py',
     "    probs += [f'stray {p}' for p in sorted(set(got) - set(want))]\n", '',
     'design/primitives/r2/tests/test_help_r3a.py', 'condition 2: a stray file passes the rebuild check'),
    ('h_keep_everything', 'design/primitives/r2/help_r3a.py', '        if name not in keep:\n', '        if False:\n',
     'design/primitives/r2/tests/test_help_r3a.py', 'S3: the unserved functions stay in the view'),
    ('h_no_header', 'design/primitives/r2/help_r3a.py', '            text = text.replace(h, HEADER_NEW)',
     '            pass', 'design/primitives/r2/tests/test_help_r3a.py',
     'the view still says proto_build generated it'),
    ('h_zoom_def_kept', 'design/primitives/r2/help_r3a.py', "DROP_FUNCS = {'_session.py': ('zoom',)}",
     "DROP_FUNCS = {'_session.py': ()}", 'design/primitives/r2/tests/test_help_r3a.py',
     'session.zoom stays in the R3a library'),
    ('h_drop_named_lax', 'design/primitives/r2/help_r3a.py',
     "    if missing:\n        raise ValueError(f'{path}: DROP_FUNCS names no function {missing}')\n", '',
     'design/primitives/r2/tests/test_help_r3a.py', 'DROP_FUNCS naming no function passes'),
    ('h_tree_zoom_listed', 'design/primitives/proto/chargen_r3a/__init__.py',
     'Session:    cg.refs cg.render cg.show cg.find cg.budget',
     'Session:    cg.refs cg.render cg.show cg.zoom cg.find cg.budget', 'design/primitives/r2/tests/test_help_r3a.py',
     'the R3a tree lists zoom again'),
    # Python cells only in R3a
    ('h_undo_script_kept', 'design/primitives/r2/help_r3a.py',
     "    ('doc.py', 'undo', 'Undo the last n cells (or scripts) that changed the character',\n"
     "     'Undo the last n cells that changed the character'),\n", '',
     'design/primitives/r2/tests/test_help_r3a.py', 'doc.undo still counts scripts'),
    ('h_show_script_kept', 'design/primitives/r2/help_r3a.py',
     "    ('_session.py', 'show', ' In a script they are saved to /work/out/.', ''),\n",
     "    ('_session.py', 'show', ' In a script they are saved to /work/out/.', ' In a script they are saved to /work/out/.'),\n",
     'design/primitives/r2/tests/test_help_r3a.py', 'show still names scripts'),
    ('h_tree_script_back', 'design/primitives/proto/chargen_r3a/doc.py',
     'Undo the last n cells that changed the character', 'Undo the last n cells (or scripts) that changed the character',
     'design/primitives/r2/tests/test_help_r3a.py', 'the R3a tree names scripts again'),
    # M1 (ruled 17 Nov: (a) plus a guard): the built measures only, and measures_problems, the pre-run check
    ('h_status_default_built', 'design/primitives/r2/help_r3a.py', "        out[k.value] = st[0].value if st else 'pending'",
     "        out[k.value] = st[0].value if st else 'built'", 'design/primitives/r2/tests/test_help_r3a.py', 'M1: a row without a status reads as built'),
    ('h_status_literal_loose', 'design/primitives/r2/help_r3a.py',
     "        if st and not (isinstance(st[0], ast.Constant) and st[0].value in STATUSES):",
     "        if st and not isinstance(st[0], ast.Constant):", 'design/primitives/r2/tests/test_help_r3a.py', 'M1: a status outside STATUSES is read'),
    ('h_check_status_loose', 'design/primitives/r2/help_r3a.py', "        elif status.get(m, 'pending') != 'built':",
     "        elif status.get(m, 'pending') == 'refused_r3a':", 'design/primitives/r2/tests/test_help_r3a.py',
     "M1: the check counts only refused_r3a (the v2 notion)"),
    ('h_check_system_skipped', 'design/primitives/r2/help_r3a.py', "            texts = {'system text': f.read()}",
     "            texts = {'system text': f.read()[:0]}", 'design/primitives/r2/tests/test_help_r3a.py', 'M1: the check does not read the system text'),
    ('h_check_tree_measure_py_only', 'design/primitives/r2/help_r3a.py',
     "        texts.update({f'chargen_r3a/{p}': b.decode('utf-8') for p, b in tree.items()})",
     "        texts.update({f'chargen_r3a/{p}': b.decode('utf-8') for p, b in tree.items() if p == 'measure.py'})",
     'design/primitives/r2/tests/test_help_r3a.py', "M1: the check reads only the tree's measure.py"),
    ('h_defs_ignored', 'design/primitives/r2/help_r3a.py', "    if measure_py is not None:\n", "    if False:\n", 'design/primitives/r2/tests/test_help_r3a.py',
     "M1: a def in the tree's measure.py offers nothing"),
    ('h_bare_names_ignored', 'design/primitives/r2/help_r3a.py',
     "    shorts = {m.split('.', 1)[1]: m for m in api if '_' in m.split('.', 1)[1]}", "    shorts = {}", 'design/primitives/r2/tests/test_help_r3a.py',
     'M1: a bare measure name (compare_edit) offers nothing'),
    ('h_unreadable_passes', 'design/primitives/r2/help_r3a.py', "        return [f'unreadable ({type(e).__name__}): {str(e)[:200]}']",
     "        return []", 'design/primitives/r2/tests/test_help_r3a.py', 'M1: an unreadable checkout passes the check'),
    ('h_unknown_offered_ok', 'design/primitives/r2/help_r3a.py',
     "        if m not in api:\n            probs.append(f'{m}: offered by {\", \".join(where)}, not an api.json measure')",
     "        if m not in api:\n            pass", 'design/primitives/r2/tests/test_help_r3a.py', 'M1: an offered name that is no api.json measure passes'),
    ('h_registry_extra_ok', 'design/primitives/r2/help_r3a.py',
     "    probs = [f'{m}: in the registry, not an api.json measure' for m in sorted(set(status) - set(api))]",
     "    probs = []", 'design/primitives/r2/tests/test_help_r3a.py', 'M1: a registry row that is no api.json measure passes'),
    ('h_cli_rc_zero', 'design/primitives/r2/help_r3a.py',
     "        print('\\n'.join(probs) or 'OK: every measure the R3a system text and help tree offer is built')\n"
     "        return 1 if probs else 0", "        print('\\n'.join(probs) or 'OK: every measure the R3a system text and help tree offer is built')\n"
     "        return 0", 'design/primitives/r2/tests/test_help_r3a.py', 'M1: --check-measures exits 0 on a problem'),
    ('h_ears_edit_dropped', 'design/primitives/r2/help_r3a.py',
     "    ('skin.py', 'set_redness', 'Flush on one region (cheeks, nose, chin, forehead)',\n"
     "     'Flush on one region (cheeks, nose, chin, forehead, ears)'),                 # N3: the enum serves ears too\n",
     '', 'design/primitives/r2/tests/test_help_r3a.py', "N3: the help text's region list drops ears"),
]


def sha(path):
    with open(path, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def git_status():
    r = subprocess.run(['git', '-C', TREE, 'status', '--porcelain', '--untracked-files=all'], capture_output=True,
                       text=True, env=dict(os.environ, GIT_OPTIONAL_LOCKS='0'), timeout=120)
    if r.returncode:
        raise RuntimeError(r.stderr)
    return r.stdout


def run_test(test, tmp, timeout=900):
    env = dict(os.environ, R2_TEST_TMP=tmp, TMPDIR=tmp, CHARGEN_LAPTOP='1')
    for k in ('R2_INPUTS', 'R2_INPUTS_PIN', 'R2_INPUTS_MODE', 'E7_INPUTS', 'PYTHONPATH', 'PYTHONHOME'):
        env.pop(k, None)
    t = time.time()
    r = subprocess.run(['nice', '-n', '19', sys.executable, '-I', '-B', os.path.join(TREE, test)],
                       capture_output=True, text=True, env=env, timeout=timeout, cwd=TREE)
    out = r.stdout + r.stderr
    m = SUMMARY_RE.findall(out)
    status, detail = (m[-1][0], m[-1][2]) if m else ('NONE', '')
    nf = int((re.search(r'failures=(\d+)', detail) or [0, 0])[1])
    ne = int((re.search(r'errors=(\d+)', detail) or [0, 0])[1])
    names = re.findall(r'^(FAIL|ERROR): (\w+)', out, re.M)
    return {'rc': r.returncode, 'status': status, 'failures': nf, 'errors': ne, 's': round(time.time() - t, 1),
            'killed_by': sorted({f'{k} {n}' for k, n in names}), 'tail': out[-1500:]}


def reason(res):
    if res['status'] == 'OK' and res['rc'] == 0:
        return 'survived'
    if res['failures'] and not res['errors']:
        return 'assertion'
    if res['errors'] and not res['failures']:
        return 'error'
    if res['failures'] and res['errors']:
        return 'mixed'
    return 'crash'


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--tmp', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--only', default='')
    a = ap.parse_args(argv)
    os.makedirs(a.tmp, exist_ok=True)
    only = set(x for x in a.only.split(',') if x)
    todo = [m for m in MUTANTS if not only or m[0] in only]
    ids = [m[0] for m in MUTANTS]
    if len(set(ids)) != len(ids):
        raise SystemExit('repeated mutant ids')
    base_status = git_status()
    tmp0 = sorted(os.listdir(a.tmp))
    rows, base = [], {}
    for test in sorted({m[4] for m in todo}):
        res = run_test(test, a.tmp)
        base[test] = {k: res[k] for k in ('rc', 'status', 's')}
        if res['status'] != 'OK' or res['rc']:
            raise SystemExit(f'baseline {test} is not green: {res["tail"]}')
    for mid, rel, old, new, test, what in todo:
        path = os.path.join(TREE, rel)
        with open(path, 'rb') as f:
            orig = f.read()
        h0 = hashlib.sha256(orig).hexdigest()
        text = orig.decode()
        if text.count(old) != 1:
            rows.append({'id': mid, 'file': rel, 'what': what, 'reason': 'not applied',
                         'why': f'the old text occurs {text.count(old)} times'})
            print(f'{mid:30s} NOT APPLIED ({text.count(old)} matches)', flush=True)
            continue
        try:
            with open(path, 'wb') as f:
                f.write(text.replace(old, new).encode())
            res = run_test(test, a.tmp)
        finally:
            with open(path, 'wb') as f:
                f.write(orig)
        if sha(path) != h0:
            raise SystemExit(f'{rel} was not restored byte-exact after {mid}')
        st = git_status()
        if st != base_status:
            raise SystemExit(f'the tree changed after {mid}:\n{st}')
        leftovers = sorted(set(os.listdir(a.tmp)) - set(tmp0))
        row = {'id': mid, 'file': rel, 'test': test, 'what': what, 'reason': reason(res), 'failures': res['failures'],
               'errors': res['errors'], 'rc': res['rc'], 's': res['s'], 'killed_by': res['killed_by'],
               'leftovers': leftovers}
        if row['reason'] != 'assertion':
            row['tail'] = res['tail']
        rows.append(row)
        print(f"{mid:30s} {row['reason']:10s} failures {res['failures']} errors {res['errors']} {res['s']} s",
              flush=True)
    summ = {'n': len(rows), 'by_reason': {}, 'baseline': base, 'restored_byte_exact': True,
            'tree_status_unchanged': True, 'leftover_free': all(not r.get('leftovers') for r in rows)}
    for r in rows:
        summ['by_reason'][r['reason']] = summ['by_reason'].get(r['reason'], 0) + 1
    with open(a.out, 'w') as f:
        json.dump({'summary': summ, 'rows': rows}, f, indent=1)
    print(json.dumps(summ, indent=1))
    return 0 if summ['by_reason'].get('assertion', 0) == len(rows) else 1


if __name__ == '__main__':
    sys.exit(main())
