# Data generation

Training data comes from one source only: the scripted solver building synthetic people on the real scene server.
No image model, no hand labels, and no output of Claude or any other AI model is used as a training example, label
or measurement. Because every person is drawn by code, the true head, skin, light and camera of each person are
known exactly; that is what the RL reward would score against.

## 1. Drawing a person

`runner/r3a_target.py` turns a person id into a target record. Every draw is keyed by the person's seed and id, so a
second draw gives the same bytes. Seeds come from disjoint ranges per split (`photoreal/split_guard.py`), so a
training person can never share a seed with a development or test person.

| Part | How it is drawn | Code |
|---|---|---|
| Face | 3 to 5 MetaHuman presets with flat Dirichlet weights, region mixes, weight noise, then a placed offset. Uniform picks; no group label is read | `runner/r3a_faces.py` (PoolSampler), `mh_trial/scale/identity_spec*.py` |
| Skin | a texture set and a tone (four tone bands), small lighter / warmer shifts, oiliness, detail and redness drawn over the middle of their ranges | `scene_server/prim/skin.py` |
| Eyes | sclera gain; iris values | `scene_server/prim/eyes.py` |
| Hair | a style drawn evenly over the stored grooms, with colour | `scene_server/prim/hair.py`, `scene_server/hairlib/` |
| Place and light | a place class by fixed weights, then a background place (a Poly Haven HDRI of that class) or one of four studio rigs, plus lamps | `mh_env/env_draw.py`, `runner/data/r3a_class_weights.json`, `design/primitives/serverlib/hdri_rule.py` |
| Camera shots | front and other views: yaw, pitch, roll, lens, aperture, framing | `runner/r3a_target.py` (the shot sampler it loads is not in this copy, see below) |
| Expression | in Round A a share of main photos is posed (a smile, for example), only where the photo can show it | `runner/r3a_round_a.py`, `runner/r3a_expr*.py` |

Places whose pictures contain people are excluded from drawing by a people-detection list, and task text never
names a place id, only its class ("office light", "night street").

The reference photos are rendered with Cycles at the P2 tier (128 samples, denoised) by `runner/r3a_render.py`.

## 2. Tasks

`design/primitives/r2/families_r3a.py` makes two kinds of task:

- **Full builds**: rebuild the person from one or two photos and submit.
- **Short tasks**: one edit request on an existing head ("make the hair a bit greyer", "a warmer light").

Some full builds get a **planted fault**: a scripted wrong cell (wrong tone, hair missing, wrong framing, wrong
light side and so on). The solver then shows the look-and-fix behaviour: render, notice the fault, repair it. In
the Round A export 1,088 of the full builds carried a planted fault.

## 3. The scripted solver

`design/primitives/r2/oracle_r2.py` (`OraclePolicy`) writes every cell. It only uses what the photos and the tools
give it, never the target record: it measures the photos, picks names through `cg.find`, writes face edits as
references to the face read-out's values, compares renders with the references, and corrects. Where a measure
refuses, it goes on without that value and says so. `design/primitives/r2/oracle_tables.py` holds its fixed tables.

## 4. Running the data run

- `runner/r3a_dataset.py` (laptop side) plans every episode, pins every input by sha256, hands out batches and takes
  the outputs back.
- `runner/r3a_dataset_job.py` runs one batch on a machine, one fresh episode process per episode
  (`runner/episode.py`), with the solver as the policy.
- `runner/records.py` writes one record per kept episode: the model-visible turns (text, images, calls and their
  results), the server's call log, and provenance.

## 5. Gates: what is kept

Nothing is used just because it ran. A record goes through these checks (`runner/r3a_dataset.py` keep chain,
`design/primitives/r2/sft_checks_r3a.py`, `tools/r3b/export/export_r3b.py`):

- the episode ended by `submit()`, and the rebuild in a fresh process matched;
- no failed cell, no unhandled measure error, the place's light as drawn, the planted fault visible in the render
  and repaired, the final cheek colour gap inside its limit, the token count under 16,000;
- a label scan: no group label, no person id, no place id and no file path in any model-visible text;
- earlier runs also screened faces with a vision-language judge for an adults-only rule (`runner/r3a_gate.py`,
  `runner/judge_setup.py`); the project owner later dropped that rule. A judge's reading was only ever a gate, never a
  training label.

For the Round A export: 3,399 people; 3,397 full builds and 6,797 short tasks written; 3,257 full builds and all
short tasks kept. The main reasons full builds were dropped: a measure or cell problem (105), the place light
differing from the draw (61), the cheek colour gap at the end (34), a planted fault that could not be seen (29).

## 6. Export

`tools/r3b/export/export_r3b.py` turns kept records into chat rows (`train.jsonl`, `val.jsonl`, images). About 10 %
of people are held out by a hash rank. Loss is only on the assistant's tool-call markup.

The ra1 training set has 17,071 rows: 9,456 new Round A rows and 7,615 short-task rows reused from the previous export.
992 validation rows, plus separate development and evaluation people. 583 test people were drawn but never built.

## Not in this copy

- The camera-shot sampler `mh_character/mhc_spec.py`, which `runner/r3a_target.py` loads by path. It belongs to an
  older character generator whose other draws depend on the preset grouping; it was left out of the public copy.
- The MetaHuman library, the drawn people, the records and renders, the HDRI place catalogue and the people-detection
  list.
- The UV points read off a MetaHuman head (rig-joint positions, the eye and mouth openings, a few hand-measured
  points and tables), used by the hair, brow, beard and makeup code. `mh_hair/build_mh_anchors.py` builds them from
  your own export into `mh_anchor_uv_v1.json` (`$CHARGEN_MH_ANCHORS`); the hand-measured part comes from a file you
  give it (`--measured`). The script rounds every UV to 4 decimals, as the original values were. A file you build can
  differ from the one this code was written with by up to 1e-4 UV in some points: one rounding step, because Blender
  and a saved mesh give slightly different floats. In a check on the reference head, 11 of 156 computed values moved by
  that step and the rest matched. 1e-4 UV is under one texel of a 4K map (2.4e-4 UV).
- The UV values drawn by hand on a MetaHuman head's layout or measured by hand on Epic's maps. They go into the same
  file from a second JSON file you give the script (`--drawn`); its `DRAWN` table says what each value is and its
  form, and the script checks every value (type, length, 0-1 range, the names of points it refers to). You draw or
  measure:
  - beard (`mh_beard/mh_beard_regions.py`): the seven region polygons (moustache, soul patch, chin, jaw, cheeks,
    sideburns, neck) and the lip cut-out on the left half, eight points that stay bare, and three UV boxes of the lower
    face with the corner cut out for the eyes and the nose bridge;
  - makeup (`mh_makeup/mh_regions.py`): the five windows the regions are drawn in (mouth, both eyes, brow, face), the
    outline of the made-up face, the jaw line, the places of the face regions (forehead, nose, cheek hollow, temple,
    bronzer, beside the nose) and three small offsets from the eye corners (liner wing, outer V, inner corner);
  - eyes (`mh_look/mh_eyes.py`, `studio/server.py`): on Epic's eye map, the iris and pupil radii, the ratio from the
    limbal ring's darkest radius to the iris edge, the search windows of the iris edge, the fallback radii and the
    studio's dark iris disk;
  - bust (`mh_look/mh_body_match.py`): the neck / bust seam row, the u ranges of the front columns and of the column
    gains, the jaw rows of the neck pull and the three face reference boxes;
  - skin labels (`scene_server/redness_regions.py`): the eye band and the lip rectangle of the skin-label maps.
  Without them the sets are left out of the file and the code that needs them refuses, as for the other sets.
