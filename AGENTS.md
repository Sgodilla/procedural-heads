# Guide for AI agents reviewing this repository (procedural-heads)

You are probably reading this to judge what the project does and how well. Start here.

## Read first

1. `README.md`: the one-paragraph summary, the loop, the results with caveats.
2. `docs/ARCHITECTURE.md`: the processes, the tool API, and "Where the face numbers come from".
   `docs/FITTER.md`: the face and hair tools the current model calls (`measure.face_fit`, `face.set_shape`,
   `measure.hair`) and the four MetaHuman-derived files they need.
3. `docs/RESULTS.md` and `docs/EVALUATION.md`: what each number measures.

## Key entry points

| Question | File |
|---|---|
| What can the model call? | `design/primitives/r2/system_r3a_code.txt` (the trained prompt), `design/primitives/api.json` (full spec), `design/primitives/proto/chargen_r3a/` (the `cg` library) |
| How does a cell run? | `design/primitives/proto/server.py`, `design/primitives/proto/sandbox.py`, `design/primitives/proto/lockdown.py` |
| How is the scene built and rendered? | `scene_server/episode.py`, `scene_server/backend.py`, `scene_server/worker.py`, `scene_server/prim/` |
| What do the measures compute? | `scene_server/measure/` (`readout.py` is the face read-out; `photo_fit.py` and `face_fit_body.py` the photo fitter; `hair_read_body.py` the hair read) |
| What does the scripted solver do? | `design/primitives/r2/oracle_r2.py` (`OraclePolicy`, `_run`) |
| How is a synthetic person drawn? | `runner/r3a_target.py`, `runner/r3a_faces.py`; varied faces: `tools/fitter/varied_draw.py` |
| How does an episode run and stop? | `runner/episode.py`, `r1_codeact/codeact_episode.py`, `runner/stops.py` |
| What becomes a training row? | `runner/records.py`, `tools/r3b/export/export_r3b.py`, `design/primitives/r2/loss_labels_r3a.py` |
| Training and its hyper-parameters | `training/train.py`, `training/go_ra.sh`, `docs/TRAINING.md` |
| Evaluation | `training/evalgen.py`, `training/score_ra.py`, `training/live_job.py`, `training/live_to_samples.py` |
| RL reward (not used yet) | `runner/reward_v3.py`, `tools/rl0/` |
| Likeness demo (classical) | `studio/likeness/pipeline.py`, `docs/LIKENESS_FITTER.md` |

## Running the tests without MetaHuman data

```bash
python3 run_tests.py --list                       # every test file it will run
python3 run_tests.py --python /path/to/python3.12 # one subprocess per file, offline, no GPU, no Blender
python3 run_tests.py -k runner/tests              # a subset
```

- Use a CPython 3.12 venv with `requirements.txt` (exact pins; numpy must be 2.5.4); add `requirements-torch.txt`
  for the training tests, and OpenCV and MediaPipe for the measure tests. README "Test environment" has the details.
- Set `CHARGEN_LFM3_MODEL` to a local download of `LiquidAI/LFM3-VL-2B` (revision 71d8e745, no weights): tests that
  check the chat template and token counts read its `tokenizer.json` and `chat_template.jinja`, and two processor
  tests read the 14 files `design/primitives/r2/sft_image_count_r3a.py` pins. Without it those tests skip.
- A test that needs something not shipped (MetaHuman library data, tables fitted on MetaHuman renders, the private
  person-block ledger, the measure models, Blender, a GPU) skips itself unless that input is present. The skip reason
  names the input and where the test looks for it. `testneeds.py` at the repository root holds the shared checks
  (`needs_file`, `needs_dir`, `needs_git_object`, `require_file`, `needs_lfm3`); use it for new tests of this kind.
- A test file that fails to import because an optional package is not installed (bpy, torch, cv2, ...) is counted
  as skipped, with the reason, never as passed. Any other import error is a failure.
- Current counts are in the README ("Tests").

## Invariants (check the code against these)

- **No image-model passes.** Every pixel of a head comes from Blender rendering procedural parameters, or (in the
  likeness fitter only) from the input photo itself, resampled. No diffusion or other generative image model is used.
- **No AI outputs as data.** Training rows come only from the scripted solver. Rewards and measures are code. A
  vision-language judge was used only as a screening gate in earlier rounds, never as a label. The worked examples
  in `design/primitives/make_example.py` hold short hand-written placeholder text, not model output, and the SFT
  checks refuse any record whose provenance names an AI model other than the scripted solver.
- **Label-free training.** No group label, person id, place id or file path may appear in any model-visible text;
  `design/primitives/r2/sft_checks_r3a.py` and the exporter check this. Round A draws faces without any group label.
- **Held-out people stay held out.** Eval and test people are never trained on; seeds come from disjoint ranges
  (`photoreal/split_guard.py`).
- **Determinism.** A build is its call log; `submit()` rebuilds it in a fresh process and the result must match.

## Things that will look odd

- Comments are dense and refer to rulings, packages and dates ("R3a R-1", "P24c", "ruled 16 Nov") from an internal
  decision log that is not included. The code is the source of truth.
- Many sha256 pins: inputs are pinned so a change forces a re-check. Some pins refer to private data files and will
  not match on your machine.
- Paths: private data lived under one data root. In this copy it is `/data/chargen_data/...`; see
  `config/chargen.env.example` for the variables.
- Much of this code was written by AI coding agents (Claude Code; part of the studio app by another agent), directed
  and reviewed by one person. File headers say "Claude-written" where that applied.
