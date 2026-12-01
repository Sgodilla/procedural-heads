# procedural-heads

procedural-heads (the project's working name is chargen) builds photoreal synthetic human heads in Blender. It also
trains a small vision-language model to rebuild a head from a photo by writing code.

- **The heads.** Every synthetic person starts from Epic's MetaHuman heads and is changed by code: face shape, skin
  texture and tone, hair, eyes, expression, lights, camera and background place.
- **The scripted solver.** A scripted solver (the "oracle") rebuilds each synthetic person from its rendered photos.
  It does this by calling tools on a Blender scene server.
- **The model.** LFM3-VL-2B (LiquidAI) was fine-tuned with LoRA (SFT) to copy the solver's steps. It gets one or two
  photos and writes Python cells of `cg.*` tool calls. It looks at the renders and measurements the server sends
  back, and hands in a finished head.
- **RL.** Reinforcement learning is designed and its reward is written in code, but **RL has not started**.

This repository is the code. It contains no MetaHuman files, no data built from them, no trained weights and no
renders. The full pipeline does not run from this repository, even with MetaHuman assets you get yourself: some of
its files are missing (see "The pipeline, and why it does not run from here"). What you can do here is read the code
and run the unit tests.

## How the model and the tools work together

```
  photo(s) of a person
        |
        v
  +---------------------+   one Python cell of cg.* calls    +-------------------------------+
  |  LFM3-VL-2B + LoRA   | --------------------------------> |  scene server (episode proc.)  |
  |  (or the scripted    |                                    |   - cg.* library in a sandbox  |
  |   solver for data)   | <-------------------------------- |   - face authority (numpy)     |
  +---------------------+   printed text, measure tables,     |   - Blender 5.2.3 worker       |
        ^                   renders of the current head       |     (Cycles renders)           |
        |                                                     |   - measures (MediaPipe etc.)  |
        +---------------- next cell -------------------------+-------------------------------+
                                                                   |
                                                       submit(): the call log is rebuilt in
                                                       a fresh process and the final shots
                                                       are rendered
```

The model does not compute the face itself. Classical measuring tools on the server do the measuring:

- `measure.face_fit` fits a statistical head shape to the photo's face landmarks. It also reads each photo's
  expression and leaves a smiling mouth out of the fit.
- `measure.hair` reads the hair texture and, for tight hair, its length.
- `measure.skin_colour` measures the colour gap between the render and the photo.
- `measure.compare_shape` compares the render with the photo, feature by feature.

The model's job is to choose and order the tools, read their replies, and pass their outputs on to the next calls
(for example `cg.face.set_shape(weights=f["shape"]["weights"])`). It also has to recover when a tool refuses or a
step goes wrong. That is the design: an LLM driving classical tools.

A typical build with the current tools:

1. read the hair and look up a matching style;
2. fit the face shape and set it;
3. set the eyes and the skin (look, measure the colour gap, correct);
4. set the light and camera framing;
5. render and submit.

Details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), and [docs/FITTER.md](docs/FITTER.md) for the face and hair
tools.

## Results so far (SFT only; RL not started)

### First SFT run, ra1 (Round A tools)

LoRA rank 64, alpha 64, 2 passes over 17,071 training rows, all built by the scripted solver: 9,456 new rows from
the 3,399 synthetic people of the Round A data run, and 7,615 short-task rows reused from an earlier export. Training
ran on one rented RTX 5090. "Untrained" means the base LFM3-VL-2B with the same prompt. Details and caveats:
[docs/RESULTS.md](docs/RESULTS.md).

| What is measured | On what | Untrained | Tuned |
|---|---|---|---|
| Held-out loss | dev rows / val rows | 0.5385 / 0.5579 | 0.0509 / 0.0430 |
| Next cell right (same tool, same calls, same values within 1 %) | 953 held-out eval turns | 0.035 | 0.731 |
| Planted fault repaired at the next turn | 45 eval cases | 0 / 45 | 42 / 45 |
| False alarms (acts on a fault that is not there) | eval look turns | 0.66 | 0.007 |
| Refused measure handled as scripted | eval turns after a refusal | 0.26 | 0.76 |
| Face read-out tool used where scripted | eval turns | 0.27 | 0.99 |
| Framing set as scripted | eval turns | 0.04 | 0.96 |
| Expression set as scripted | eval turns | 0 | 0.55 |
| Live builds handed in (closed loop, real server) | 10 dev people / 22 eval people | n/a | 10 / 10, 22 / 22 |
| Front-view gap to the true face, mm (start head -> built head) | same 10 dev / 22 eval people | n/a | 1.304 -> 0.857 / 1.155 -> 0.916 (18 of 22 closer) |

Read these with the caveats:

- **The model copies the solver; it cannot beat it.** "Next cell right" measures agreement with the script, not the
  quality of the head.
- **The front-view gap measures the solver's recipe, not the model's progress.** The face edits are mostly values
  that a measuring tool computes and the model passes on by variable reference (see
  [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#where-the-face-numbers-come-from)). An early checkpoint (step 1,067 of
  4,268) reached the same gap.
- In ra1, about a fifth of builds got no face edit: the read-out tool refuses heads turned more than 20 degrees, and
  smiles.

### Second SFT run, fv2 (the fitter tools)

A fresh LoRA on the base model, with ra1's recipe (rank 64, lr 1e-4, accumulation 8). It ran one pass of 1,870 steps
over 14,956 rows: new full builds made with the fitter tools, plus ra1's short rows. Training ran on one rented RTX
PRO 6000 and took about USD 4.4 of machine time (the run's own count).

- Held-out loss on 303 rows: 0.5034 untrained -> 0.0470 tuned. Token accuracy: 0.894 -> 0.987.
- The next-cell and live-build tests in the table above were run on ra1, not on fv2.
- Recipe and scripts: `training/train.py` (with `--max-steps`), `training/go_fv2.sh`,
  `tools/fitter/fv1_sft_prep.py`, `tools/fitter/varied_draw.py`.

### One real photo: Barack Obama

Two public-domain 2012 US-government photos of Obama are used. The official White House portrait is the input; a
second photo is used only for scoring. No photo is included in this repository.

**Obama is the development example, not a held-out test:** tools, rules and training data were changed after earlier
builds of this portrait ([docs/RESULTS.md](docs/RESULTS.md#changes-made-after-a-build-of-this-portrait)).

- **ra1** ran once on the portrait and made no shape edit. Its score has no kept record, so it is not given.
- **fv2** built him from the 2012 portrait alone, and handed in at turn 15 with 1 tool error. What it did:
  1. `measure.hair` read "tight-crop / close crop". The model looked up the close-crop styles and grew `fade_4c`.
  2. `measure.face_fit` detected the smile itself (the tool judges expressions, not the model) and left the mouth
     out of the fit.
  3. The model then set the full face shape with `face.set_shape`, set the eyes, and went on.
- **Paint.** The studio app then paints skin from the photo. This is a classical step: it runs in the app only and
  is never training data.
- **Scores.** ArcFace cosine (BGR input) against an unseen 2012 photo. That photo was never shown to the model and
  never used to paint.

| Head or pair | Cosine |
|---|---|
| fv2 build with its own (library) skin, front view | 0.000 |
| fv2 build with photo skin, front view | 0.350 |
| fv2 build with photo skin, in the unseen photo's pose | 0.311 |
| Rough same-person line for this recogniser | about 0.35 |
| Two real photos of him | 0.701 |
| The classical studio script (no model; [docs/LIKENESS_FITTER.md](docs/LIKENESS_FITTER.md)), front view | 0.388 |
| The classical studio script, in the unseen photo's pose | 0.340 |

"Front view" is the head with no expression, seen from the front. Each score is the lowest value the true score can have, at three decimals (never a higher one).

What this means:

- The fv2 build with photo skin is at the same-person line from the front and below it in the unseen photo's pose.
  The classical script is above the line from the front and below it in the unseen photo's pose.
- The likeness the recogniser sees comes from the photo skin; the shape with its own skin scores 0.000 from the front.
- Known faults: the skin is lighter than his, and the hair is greyer than his.
- This is one person, one build, and the person the tools were developed on: a demo, not a benchmark.
- Not fixed in advance: the classical script's hair-colour rule was changed after its first run on this portrait read
  his hair as light blond; its scored renders used half the render samples their job maker set, cut by hand (this
  changes only the noise); and the studio viewer's hair, brows and iris for him are set by hand (the viewer is not
  scored).
- The first try of this exact run failed at the final scoring step because a file was missing on the rented machine
  (an infrastructure fault). It was run again; the model took the same path both times.

## What you need to run it

- **MetaHuman assets from Epic Games**, obtained by you under Epic's licence (the MetaHuman preset characters,
  exported, and the library files the code builds from them: rest meshes, DNA, textures, grooms). None are included.
  Without them only the pure-Python parts and their tests run. Every UV value the code uses that was read off a
  MetaHuman head, or drawn or measured by hand on its layout or on Epic's eye and skin maps, is not in this
  repository either: rig-joint positions, eye and mouth openings, hand-measured points and tables, beard and makeup
  outlines, windows and places, eye-map radii, the bust seam rows and boxes, the skin-label bands.
  `mh_hair/build_mh_anchors.py` builds them from your export into one file (`$CHARGEN_MH_ANCHORS`); the
  hand-measured and hand-drawn parts come from JSON files you give it (`--measured`, `--drawn`), and the script
  lists and checks what it needs. Without that file the code that needs it refuses. What the code does keep: the
  head mesh's vertex and face counts (to recognise it) and the edge-loop counts round the mouth and eye holes. The
  `blue_grey` iris preset is our own shader's parameters, fitted against one MetaHuman eye texture as a visual
  reference; no texture data is included (see [THIRD_PARTY.md](THIRD_PARTY.md)).
- **Blender 5.2.3** (the scene worker runs inside it; Cycles). Set `CHARGEN_BLENDER` to its binary. `measure.light`
  also reads Blender's AgX tone curve file from that install at run time (or from `CHARGEN_AGX_LUT`); without it
  only `measure.light` refuses.
- **A CUDA GPU** for rendering and for the model. Builds ran on an 8 GB RTX 4070 laptop. Training ran on one
  rented GPU: a 32 GB RTX 5090 for ra1, an RTX PRO 6000 for fv2.
- **The photo fitter's four files** (`fit_model_v2.npz`, `reader_calib_v1.npz`, `hair_read_v1.json`,
  `hair_len_v1.json`). They are built from MetaHuman renders, so they are not included. Build them with the scripts
  in `tools/fitter/` and your own MetaHuman access, and put them in `$CHARGEN_FITTER_DIR`. Until then
  `measure.face_fit` and `measure.hair` refuse with a "not built" message that names the script.
  See [docs/FITTER.md](docs/FITTER.md).
- **Python 3.12** in two environments: a tools environment (numpy 2.5, scipy, OpenCV, MediaPipe, onnxruntime) and a
  model environment (torch, transformers 5.22.1, peft 0.21.2, accelerate 1.15.0, tokenizers 0.23.3). See
  [config/chargen.env.example](config/chargen.env.example).
- The model: `LiquidAI/LFM3-VL-2B` at revision `71d8e745d97c224984e0f20412f532a5ce9dfd3e`.
- Background places come from Poly Haven HDRIs (CC0), fetched by id; ids are not listed in this repository.

## Quick start (no MetaHuman data needed)

This needs CPython 3.12 on Linux x86-64 (on Debian or Ubuntu, install the `python3.12-venv` package first).

```bash
git clone https://github.com/Sgodilla/procedural-heads.git && cd procedural-heads
python3.12 -m venv ~/venvs/ph && ~/venvs/ph/bin/pip install -r requirements.txt
python3 run_tests.py --python ~/venvs/ph/bin/python    # each test file in its own process
```

Run exactly so, as a new non-root user on a rented Ubuntu 24.04 server (Python 3.12, no LFM3 files, no torch, no
MetaHuman data, Blender or GPU), it gave on 1 Dec 2026: 164 test files, 3,147 tests, **2,031 passed, 0 failed,
1,116 skipped** (20 whole files skipped: 19 need the LFM3 tokenizer files, 1 needs Blender's `bpy`). The section
below has the full run.

## Tests

`run_tests.py` runs each test file in its own process with a temporary home folder, no GPU and no Blender, and
prints passed, failed and skipped counts, then the most common skip reasons. A test that needs something this
repository does not ship skips itself unless that input is present, and its skip reason names the input and where
the test looks for it (most use `testneeds.py`). `--json OUT` writes every skipped test with its reason. The runner
removes `CHARGEN_*` variables from the test environment (except `CHARGEN_BLENDER` and `CHARGEN_LFM3_MODEL`), so
through the runner a test finds its data only at the default paths; run a test file directly to point it elsewhere.

Result for this tree on 1 Dec 2026, on a rented Linux server (Ubuntu 24.04, run as a non-root user; a venv made
from `requirements-torch.txt` and the LFM3 files fetched with the `hf download` command below; no MetaHuman data,
Blender or GPU): 164 test files, 4,409 tests. **2,939 passed, 0 failed, 1,470 skipped**, no expected failures (one
whole file skipped: it needs Blender's `bpy`). The skip reasons, grouped by the input they name (the skipped file counts once):

| Skips | Input they need |
|---:|---|
| 323 | the MetaHuman library, and data built from it (face controls, start tables, fit prior) |
| 182 | the person-block ledger (`photoreal/block_ledger.json`) |
| 141 | the stored hair-style table (`mh_hair2/styles2.json`), most also the pinned HDRI place manifest |
| 78 | the measure service model files (MediaPipe) under `assets/` |
| 75 | the adults-only screen or judge, which were removed from the pipeline and are not shipped |
| 72 | the HDRI catalogue |
| 71 | the registration of the held-out view band (`design/primitives/serverlib/data/h3_reserve_registration.json`) |
| 71 | the shape calibration table (`scene_server/measure/data/shape_calibration_v1.json`, fitted on MetaHuman renders) |
| 60 | opt-in runs that start only when their variable is set (mutation runs, long passes) |
| 57 | the frozen licence list of the private files |
| 54 | a test folder under the data root (`$CHARGEN_TEST_TMP`) |
| 41 | Blender 5.2.3 (opt-in: `M0_BLENDER=1` or `RUNNER_BLENDER=1` and `$CHARGEN_BLENDER`) |
| 246 | 60 other inputs (Blender's `bpy`, the measure tools Python, private experiment files, ...), each named in its skip reason |

Thirteen of the skips depend on the machine, not on missing data: 7 tests in `runner/tests/box_round_test.py` and 1
in `runner/tests/m4_submit_test.py` compare this machine's numpy and OpenBLAS CPU kernels with those of the laptop
the rented boxes were checked against, so they run only on a machine with the same kernels; 4 namespace tests need
unprivileged user namespaces (`bwrap`, `unshare` and a subordinate id range), which that server's container does
not allow; one control test in `scene_server/box/tests/test_box_floor.py` skips when the process already runs under
a seccomp filter.

### Test environment

The tests need CPython 3.12 on Linux x86-64. Two files pin the versions of the full run:

- `requirements.txt`: numpy 2.5.4, Pillow 13.0.0, jinja2 3.1.6, MarkupSafe 3.0.4, tokenizers 0.23.3,
  huggingface_hub 2.4.0, PyYAML 6.0.3.
- `requirements-torch.txt`: the CPU builds of torch 2.11.0 and torchvision 0.26.0 from the PyTorch CPU index, then
  transformers 5.22.1, accelerate 1.15.0, peft 0.21.2, safetensors 0.8.0, psutil 7.2.2 and regex 2026.9.29.

numpy must be exactly 2.5.4 (the PyPI wheel, with its OpenBLAS 0.3.34.106.0): the face authority refuses any other
numpy or OpenBLAS build, and any Python other than 3.12, and 8 tests that check this refuse-rule fail on another
build.

The LFM3 tests read files of `LiquidAI/LFM3-VL-2B` at revision `71d8e745d97c224984e0f20412f532a5ce9dfd3e` from
`$CHARGEN_LFM3_MODEL` (default `~/models/lfm3-vl-2b`). They read no weights. Most need only `tokenizer.json` and
`chat_template.jinja`. The two processor tests in `design/primitives/r2/tests/test_sft_checks_r3a.py` need the 14
files that `design/primitives/r2/sft_image_count_r3a.py` pins: `chat_template.jinja`, `config.json`,
`configuration_lfm3.py`, `configuration_lfm3_vl.py`, `generation_config.json`, `image_processing_lfm3_vl.py`,
`lfm3_conv.py`, `modeling_lfm3.py`, `modeling_lfm3_vl.py`, `processing_lfm3_vl.py`, `processor_config.json`,
`tokenizer_config.json`, `tokenizer.json` and `video_processing_lfm3_vl.py` (the `.py` files are the model's own code,
loaded with `trust_remote_code`). One of the two also needs torch. Without these inputs the tests skip and name them.
To run the full set as above:

```bash
python3.12 -m venv ~/venvs/ph
~/venvs/ph/bin/pip install -r requirements-torch.txt    # includes requirements.txt
~/venvs/ph/bin/hf download LiquidAI/LFM3-VL-2B --revision 71d8e745d97c224984e0f20412f532a5ce9dfd3e \
    --exclude '*.safetensors' --local-dir ~/models/lfm3-vl-2b
CHARGEN_LFM3_MODEL=~/models/lfm3-vl-2b python3 run_tests.py --python ~/venvs/ph/bin/python
```

Keep `TMPDIR` short (the default `/tmp` is fine): the episode tests open a socket below the runner's temporary
folder, and a socket path may be at most 107 bytes. The runner removes that folder when it ends; `--keep-tmp`
keeps it.

## The pipeline, and why it does not run from here

The data and the model were made in this order: build the library from a MetaHuman export, draw people
(`runner/r3a_target.py`), let the scripted solver build them on the scene server (`runner/r3a_dataset_job.py`),
export the records to training rows (`tools/r3b/export/export_r3b.py` with
`--system design/primitives/r2/system_r3a_code.txt`), train (`training/train.py`), and run live builds with the
trained model (`training/live_job.py`). [docs/DATA_GENERATION.md](docs/DATA_GENERATION.md) and
[docs/TRAINING.md](docs/TRAINING.md) give the details.

This pipeline does not run end to end from this repository, even with MetaHuman access. These parts are missing:

- `mh_character/mhc_spec.py`, the camera-shot sampler that `runner/r3a_target.py` loads by path;
- `bench/vastbox.py`, the client that rents the GPU machines, which the box and training scripts call;
- a data folder you can set: 148 files of code, scripts and defaults in this repository (150 with this README and
  AGENTS.md) name the data root `/data/chargen_data` directly.

Read the steps as a record of how the data and the model were made. Use the repository as code to read, together
with the unit tests (see "Tests").

## Repository map

| Folder | What is in it |
|---|---|
| `scene_server/` | The scene server: episode process (`episode.py`), face authority and back end (`backend.py`), Blender worker (`worker.py`), parts builders (`prim/`), hair (`hairlib/`), expressions (`exprlib/`), measures (`measure/`), box helpers (`box/`), tests |
| `design/primitives/` | The tool API the model calls: `api.json`, the `cg.*` client library (`proto/chargen_r3a/`), the sandboxed kernel and proto server (`proto/`), the scripted solver and task families (`r2/`), shared rules (`serverlib/`), the face model library (`e2_face/`) |
| `runner/` | Episode runner, people drawing (`r3a_target.py`, `r3a_faces.py`), data-run job, records, submit and rebuild, rewards (`reward.py`, `reward_v3.py`), tests |
| `tools/r3b/export/` | Records to training rows (`export_r3b.py`); the trained system prompt is `design/primitives/r2/system_r3a_code.txt` (the `system_r3a_code.txt` in this folder is an older text, used only when `--system` is not given) |
| `tools/fitter/` | The photo fitter's builders and studies (fit model, reader calibration, hair read, varied-face draw, data-run selection) |
| `tools/rl0/` | Offline RL step-0 tools: truth packs, scoring of finished builds with reward v3 |
| `training/` | SFT trainer (`train.py`), next-cell evaluation (`evalgen.py`, `score_ra.py`), model server (`serve.py`), live builds (`live_job.py`), run scripts |
| `explorer/` | Local web page to browse training sets and watch runs (no data included) |
| `studio/` | Local 3D studio web app and the classical likeness fitter (`studio/likeness/`) |
| `mh_trial/`, `mh_hair/`, `mh_hair2/`, `mh_beard/`, `mh_look/`, `mh_env/`, `mh_makeup/`, `h1/`, `h1c/`, `hair/`, `harness/`, `photoreal/`, `r1_codeact/` | Helper modules from earlier project stages that the scene server and runner still import (MetaHuman import into Blender, grooms, eyes, environments, render style, the CodeAct episode) |
| `docs/` | Architecture, the fitter tools, data generation, training, evaluation, likeness fitter, results |

## Limitations

- Not runnable end to end, even with MetaHuman assets you obtain yourself: two files are missing and many paths are
  fixed (see "The pipeline, and why it does not run from here"). Several data files the code expects (the face
  read-out table, preset tables, the oracle's convention and noise tables, place lists) are not included because
  they are built from MetaHuman renders or name places. See [THIRD_PARTY.md](THIRD_PARTY.md).
- The code was written fast by AI coding agents (mostly Claude Code) under one person's direction; many comments
  point to an internal decision log that is not part of this repository.
- Older face-start code (the v1 and v2.1 start table and fit prior) uses one start pool of all library faces. Some
  numbers in its comments were measured on an earlier private version of that code.
- Only SFT has been done. The model imitates a script; the RL stage that could let it improve on the script has not
  started.
- The light measure is only roughly right on real photos: it undoes Blender's AgX tone curve, which over-reads the
  contrast of a camera image (see [RESULTS.md](docs/RESULTS.md#light-on-real-photos)).

## Licence

MIT for the code in this repository (see [LICENSE](LICENSE)). Third-party tools, models and assets keep their own
licences; MetaHuman and DiffLocks assets are not included. See [THIRD_PARTY.md](THIRD_PARTY.md).
