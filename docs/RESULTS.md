# Results

Status on 30 Nov 2026: two SFT runs are done (ra1 with the Round A tools, fv2 with the fitter tools). The 583-person
test set has **not** been scored. RL has **not** started. Every number below names what it measures; see [EVALUATION.md](EVALUATION.md) for the
definitions.

## SFT run ra1

LoRA rank 64, alpha 64; 2 passes over 17,071 training rows; one RTX 5090; USD 15.74 for the training machine. The data
run that made the rows cost USD 20.85 in rented machines.

### Held-out loss (token mean on assistant tool-call markup)

| Set | Untrained | Tuned |
|---|---|---|
| dev | 0.5385 | 0.0509 |
| val | 0.5579 | 0.0430 |

### Next-cell tests, 953 held-out eval turns

| Row | Untrained | Tuned |
|---|---|---|
| next cell right | 0.035 | 0.731 |
| ... full-build turns | | about 0.73 |
| ... short tasks | | about 0.99 |
| planted fault repaired | 0 of 45 | 42 of 45 |
| false alarms | 0.66 | 0.007 |
| refused measure handled as scripted | 0.26 | 0.76 |
| face read-out used where scripted | 0.27 | 0.99 |
| framing as scripted | 0.04 | 0.96 |
| expressions as scripted | 0 | 0.55 |

### Live builds (the model drives the real server, closed loop)

| People | Handed in | Front gap to the true face, mm (start head -> built head) |
|---|---|---|
| 10 development people | 10 of 10 | 1.304 -> 0.857 |
| 22 evaluation people | 22 of 22 | 1.155 -> 0.916; 18 of 22 closer than the start |

Two further evaluation people with very heavy hair could not be built on the 8 GB laptop (memory) and are not in the
22.

## How to read these numbers

- **Agreement, not quality.** "Next cell right" is agreement with the scripted solver. The model imitates the script
  and cannot beat it with SFT.
- **The front gap measures the recipe.** The face edits are references to the face read-out's values (see
  [ARCHITECTURE.md](ARCHITECTURE.md#where-the-face-numbers-come-from)). The checkpoint at step 1,067 of 4,268
  reached the same gap, so this number reflects the solver's read-out recipe more than the model's progress.
- About a fifth of builds get no face edit: the read-out refuses heads turned more than 20 degrees or smiling.
- Six depth controls are never edited from a front photo.
- Skin texture choice is weak.
- Shape numbers made before 25 Nov 2026 used a bad point set (about half teeth and mouth); the numbers here use the
  seen-face region.

## SFT run fv2 (the fitter tools)

This is a fresh LoRA on the base model with ra1's recipe: rank 64, alpha 64, lr 1e-4, accumulation 8, warm-up 0.05.
It ran one pass of 1,870 optimizer steps over 14,956 training rows on one rented RTX PRO 6000, taking 3.2 h of
training and about USD 4.4 by the run's own count.

The rows are every new full build made by the scripted solver with the fitter tools (`measure.face_fit`,
`face.set_shape`, `measure.hair`) on varied faces, plus ra1's short rows. The short rows were counted again under the
new system text. Scripts: `tools/fitter/varied_draw.py`, `tools/fitter/fv_select.py`, `tools/fitter/fv1_sft_prep.py`,
`training/go_fv2.sh`, `training/train.py --max-steps`.

| What is measured | On what | Untrained | Step 468 | Step 935 | Step 1,402 | Step 1,870 |
|---|---|---|---|---|---|---|
| Held-out loss | fixed 100-row dev sample | 0.4853 | 0.0567 | 0.0500 | 0.0488 | 0.0482 |
| Held-out loss | all 303 held-out rows | 0.5034 | | | | 0.0470 |
| Token accuracy | all 303 held-out rows | 0.894 | | | | 0.987 |

The next-cell tests and the live-build tests above were run on ra1, not on fv2.

## One real photo: Barack Obama

**This is the development example, not a held-out test.** Tools, rules and training data were changed after
earlier builds of this same portrait (listed below). The scores show one worked example. They do not show how the
system does on a face it was not developed on.

- **ra1** ran once on the 2012 official portrait and made no shape edit. No raw record of its likeness score was
  kept, so no score is given.
- **fv2** built him from the portrait alone and handed in at turn 15, with 1 tool error. Its system text was
  `design/primitives/r2/system_r3a_code.txt` as it is in this repository (sha256 `c883a496...`). It used its tools
  like this:
  - `measure.hair` read "tight-crop / close crop"; the model looked up the close-crop styles and grew `fade_4c`;
  - `measure.face_fit` detected the smile itself and left the mouth out of the fit;
  - the model set the full shape with `face.set_shape`, then the eyes and the rest.
- Skin was then painted from the photo by the studio app. This is a classical step, app only, never training data.
  The paint step fits only the camera and the expression to each photo and keeps the model's shape. It projects the
  portrait's pixels through the classical script's own fit of the portrait ([LIKENESS_FITTER.md](LIKENESS_FITTER.md))
  and puts that skin map on the model's head. This version of the paint step is not in this repository.
- ArcFace cosine (BGR input) against a second public-domain 2012 photo, which was never shown to the model and
  never used to paint. In the "posed" column the head's camera and expression are fitted to that photo; its shape
  is not.

| Head | Front view, no expression | Posed like the unseen photo |
|---|---|---|
| fv2 build with its own skin | 0.000 | -0.029 |
| fv2 build with photo skin | 0.350 | 0.311 |
| Classical studio script with photo skin, no model ([LIKENESS_FITTER.md](LIKENESS_FITTER.md)) | 0.388 | 0.340 |

Two real photos of him (the portrait against the unseen photo) score 0.701. The rough same-person line for this
recogniser is about 0.35.

Every score shown is the lowest value the true score can have, never a higher one. The scoring record keeps four
decimals, rounded, so a stored value s can come from any true value down to s - 0.00005; the shown value is that
lowest value cut down to three decimals. For example, the photo-skin front view's stored 0.3510 is shown as 0.350,
and the own-skin posed view's stored -0.0286 as -0.029.

- Against the line: the fv2 build with photo skin is at it from the front (0.350) and below it in the unseen photo's
  pose (0.311). The classical script is above it from the front (0.388) and below it in the unseen photo's pose
  (0.340).
- The likeness comes from the photo skin; the shape with its own skin scores 0.000 from the front and -0.029 in the
  unseen photo's pose.
- Known faults: the skin is lighter than his, and the hair is greyer than his.
- The first try of this run failed at the final scoring step because a file was missing on the rented machine (an
  infrastructure fault). It was run again, and the model took the same path both times.

### Changes made after a build of this portrait

- `measure.face_fit` judges each photo's expression itself. An earlier model build had passed the smiling portrait as
  a face at rest, which put the smile into the face shape. The policy was chosen on training people.
- fv2's training data: half of the Round A builds are noted the way a real upload is (capture facts and place not
  noted), and the scripted solver asks no colour compare when the light is not noted and lists the hair styles
  before it names one. An earlier model build of this portrait looped on a colour compare that refuses such photos
  and used catalogue names that do not exist (`design/primitives/r2/families_r3a.py`, `ROUND_A_UPLOAD`).
- `measure.hair` reads the hair's texture (tight, loose or none). An earlier model build of this portrait grew
  straight hair on him.
- `measure.hair` reads a close crop against longer tight hair, and the style listing states the size of the short
  tight styles. An earlier fv2 build of this portrait grew `short_4a`, a longer round style
  (`scene_server/measure/hair_read_body.py`). These two came after fv2 was trained: the build above ran the fv2 model
  unchanged with them.
- The classical script's hair-colour rule was changed after its first run on this portrait read his black-and-grey
  hair as light blond (hair melanin 0.05). The changed rule reads melanin 0.97 on the same photo
  ([LIKENESS_FITTER.md](LIKENESS_FITTER.md#development-on-this-portrait)).

### Set by hand

- The classical script's scored renders used half the render samples that their job maker wrote (128 to 64 for
  the photo-skin renders, 64 to 32 for the grey clay render), set by hand to save time. This changes only the render
  noise. The fv2 build's scored renders used the job maker's 128 samples.
- The studio viewer (the browser's 3D view) shows him with a hand-set hair groom, brow groom, hair colour and
  dark-brown iris texture (`studio/groom_pack.py`, `studio/server.py`). These are in the viewer only; no scored
  render uses them.

## Light on real photos

`measure.light` (`scene_server/measure/light.py`) undoes Blender's AgX tone curve before it fits the face's shading.
This project's renders are AgX images, so on them the reading is close: on an AgX render with a true key-to-fill
ratio of 3, it read 3.08. A camera JPEG has its own tone curve, and undoing AgX on it over-reads the contrast. On a
synthetic face image that was not an AgX render, a true key-to-fill ratio of 5 read as 50 (the measure's cap), and
the key's azimuth moved about 20 degrees to the side. So the light of a build made from a real photo is only roughly
right. Both tests ran on 1 Dec 2026.

## Not done yet

- Test-set score (583 held-out people drawn but never built).
- RL step 1 (sample 8 builds per person for 60 people, see if the best beats the script) and later steps.
