# Evaluation

There are two kinds of test: next-cell tests on held-out records (open loop) and live builds (closed loop). Both run
the same chat format as training. Eval and test people are never trained on.

## 1. Next-cell tests (open loop)

`training/evalgen.py` gives the model the scripted conversation up to each scripted assistant turn (the solver's
earlier cells, the real tool replies and images) and asks for the next cell, greedy. `training/score_ra.py` scores it.

A turn is **right** when the model's cell:

- uses the same tool (`python` or `submit`) and parses;
- holds every scripted `cg` call with the scripted values (numbers within 1 %, any other expression identical);
- holds no other `cg` call;
- says something (a plain-text line) exactly where the script does.

Rows reported (each a share with its count):

| Row | What it counts |
|---|---|
| next cell right | every tested turn |
| short tasks done right | a short task counts when all its tested turns are right |
| look-and-fix: fault repaired | at the turn after a planted wrong cell, the repair call is there |
| look-and-fix: false alarms | look turns of builds with nothing planted, where the model still acts |
| after a refused measure | the turn after a reply holding `not_measured` goes on as scripted |
| read-out used | `measure.face_points` is called where the script calls it |
| off-centre photos: framing right | `set_framing` within 0.04 of the script where the photo is off-centre |
| expressions in full builds | cells where the script calls `cg.expr.*` |

`python3 -I training/score_ra.py --export DIR --selftest` checks the scorer itself on a perfect and a damaged fake
model, with no GPU.

What it measures: agreement with the script. A model that beats the script would score lower here.

## 2. Live builds (closed loop)

`training/live_job.py` runs the data run's own job (`runner/r3a_dataset_job.py`, unchanged) with the trained model as
the policy instead of the solver. The model's replies go out through a spool folder to the model server
(`training/serve.py`); the build itself runs offline in `unshare -n`. Live builds never become training data.

`training/live_to_samples.py` reads each finished build and reports:

- **handed in**: the build ended by `submit()` and rebuilt;
- **front gap, mm**: the built head (start head plus the sum of the face edits in the handed-in file) against the
  person's true head, front view, after a similarity fit, as a mean distance over the **seen face** region (head skin
  the photo can see; no teeth, mouth interior or eyeballs). The start head is "doing nothing";
- **light side**: the light measure on the photo and on the build.

Caveat on the gap: before 25 Nov 2026 the project measured these gaps on a point set that was mostly teeth and mouth
interior. All numbers in this repository's docs use the corrected seen-face region.

## 3. Offline reward scoring (for RL; not used in SFT)

`runner/reward_v3.py` scores one finished build once, at hand-in, from code only: the true mesh, the person's true
record and the build's call log. No AI output is read.

```
R = clip(sum_k W[k] * S_k - P_tokens - P_errors - P_expr, -1, R_MAX)    for a valid build
R = -1.2                                                               never handed in, rebuild failed or differed,
                                                                       a guard refusal, or over the token cap
```

| Term | Weight | Anchors |
|---|---|---|
| shape (seen-face gap, 3-D and front view) | 0.35 | start head = 0; a fit of the 23 controls to the true seen face = about 1 |
| skin | 0.20 | |
| hair | 0.15 | |
| light | 0.15 | |
| camera | 0.10 | |
| eyes | 0.05 | |

Penalties: tokens past 14,000 (hard fail at 16,000), more than two error cells, a wrong expression at hand-in. If the
95th-percentile 3-D distance gets worse than the start head's, the shape term is capped at 0.
`tools/rl0/` scores builds that already exist with this reward (`score_records.py`) and builds the truth packs
(`make_truth.py`). On the builds checked so far, the true head scores above the script, the script above the start
head, and every scripted cheat tried scores below the script.
