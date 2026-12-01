# Architecture

This page explains how one build runs: who writes the cells, where they run, and where every number comes from.
File names are relative to the repository root.

## Processes in one episode

```
 runner process (runner/episode.py, r1_codeact/codeact_episode.py)
   |  holds the conversation, asks the policy for the next cell, applies the stop rules
   |  policy = the scripted solver (design/primitives/r2/oracle_r2.py) or the model (training/serve.py over HTTP)
   |
   |  Unix socket, length-prefixed JSON frames (scene_server/wire.py)
   v
 episode process (scene_server/episode.py, loaded through runner/scene_proc.py)
   |  proto Server (design/primitives/proto/server.py): the tool API, argument checks, call log, undo
   |  BlenderBackend (scene_server/backend.py): the face authority and the parts document
   |  sandboxed kernel (design/primitives/proto/sandbox.py): runs the model's Python cell in a locked-down child
   |  measure service (scene_server/measure/service.py, run with the tools Python)
   |
   |  Unix socket, same frames
   v
 Blender worker (scene_server/worker.py inside Blender 5.2.3, -b --factory-startup)
      builds the head and its parts from specs, renders P0 (clay), P1 (32 samples) or P2 (128 samples) with Cycles
```

- One episode process and one Blender worker per episode; neither is reused.
- The worker is only a cache of the current document. The episode process is the authority: after every call it
  recomputes the face weights from the canonical face state, so a rebuild from the call log gives the same bytes.
- **Submit**: the call log becomes the character file. `runner/submit.py` rebuilds it in a fresh process and renders
  the final shots. A build counts only if the rebuild matches.

## The tool API the model sees

- The system prompt fv2 was trained with is `design/primitives/r2/system_r3a_code.txt` (the same bytes as the
  training export's copy); ra1 was trained with an earlier version of the same file, without the fitter calls
  (`measure.face_fit`, `face.set_shape`, `measure.hair`). It lists about 40 calls in families: `camera`, `env`, `eyes`,
  `face`, `hair`, `skin`, `expr`, `measure`, `doc`, plus `cg.find`, `cg.render`, `cg.show`, `cg.refs`.
- `tools/r3b/export/system_r3a_code.txt` has the same name but is an older text, without the expression and fitter
  calls: `export_r3b.py` uses it only when no `--system` is given.
- The model answers with one tool call per turn: `python(code)` (one cell, run in the sandbox, with `chargen`
  imported as `cg`) or `submit()`.
- The client library behind `cg` is `design/primitives/proto/chargen_r3a/`. The full API spec (argument ranges,
  defaults, notes) is `design/primitives/api.json`, built by `design/primitives/api_build.py`.
- The server sends back what the cell printed, the notes of each call (clamps, refusals) and the images passed to
  `cg.show()`.

## Sandbox

Model-written code never runs inside the server process. `design/primitives/proto/sandbox.py` starts each cell's
process with a fixed minimal environment, then `proto/lockdown.py` applies rlimits, no_new_privs, Landlock (read-only
everywhere except a work folder) and a seccomp filter (no sockets, no new processes, no exec). The harness checks
these from outside the child and refuses to run the episode if any is missing. On hosts without Landlock the episode
does not run.

## Measures

Measures are tools the model calls; they read a picture or the scene and print a table. They live in
`scene_server/measure/` and run in a separate process with the tools Python (MediaPipe, OpenCV).

| Call | What it prints | How |
|---|---|---|
| `measure.face_points` (the face read-out) | for each face control: `edit_mm` (the edit from the start head that brings the head nearest the photo) and `se_mm` | a linear map from MediaPipe's 468 face points (normalised) and the fitted head pose to the controls, fitted on renders of training-block people against their true meshes (`measure/readout.py`) |
| `measure.face_fit` (the photo fitter) | `shape.weights` (405 numbers for `face.set_shape`), each control's fitted mm, and per photo the yaw, the expression it read and the fit residual | a PCA head-shape model of the MetaHuman library fitted to MediaPipe's 478 landmarks on 1-3 photos, each photo with its own camera and expression; it reads each photo's expression itself and leaves a smiling mouth out (`measure/photo_fit.py`, `measure/face_fit_body.py`; see [FITTER.md](FITTER.md)) |
| `measure.hair` | one word for the hair-style look-up: `tight-crop`, `tight-longer`, `loose` or `none` | a softmax regression on texture statistics around the face, fitted on renders of training-block people (`measure/hair_read_body.py`) |
| `measure.compare_shape` | per feature: target, current and gap in mm, photo vs render | landmark distances on the reference and on a render of the same view |
| `measure.compare_colour`, `measure.skin_colour` | colour gaps (CIE L\*a\*b\*, dE2000) per region | skin regions from face landmarks |
| `measure.light` | key light azimuth and side contrast | shading on the face |
| `measure.camera_pose` | head yaw and pitch in the photo | pose fit on landmarks |

A measure refuses (prints `not_measured` with a reason) where it is not valid, for example the read-out on a face
turned more than 20 degrees or with an expression. Refusals are part of the training data: the solver goes on
without that row.

## Where the face numbers come from

The scripted solver does not write face numbers of its own. With the fitter tools (solver version fit.5, used for the
fv2 data), the face step is one `measure.face_fit` over the photos, then `cg.face.set_shape(weights=f["shape"]["weights"])`
in a cell of its own: the 405 weights are a reference to the tool's output, not typed numbers. A photo the fit
refuses (turned too far, or no face found) is dropped and the fit is called again. Then the solver reads the main
photo with `measure.face_points` (the next photo if the main one is refused) and, for each control that both tools
print, writes `cg.face.adjust_<control>(delta_mm=0.5 * (fp['<control>']['edit_mm'] - f['<control>']['fit_mm']))`:
the control moves half the way from the fit's value to the read-out's value (`READ_BLEND` in `oracle_r2.py`). If no
photo can be fitted, it writes the read-out's `edit_mm` as it is.

In the Round A tools (used for the ra1 data), the face step in `oracle_r2.py` is:

1. call `measure.face_points` on the main photo (or the next photo if the first is refused);
2. for each row it printed, write `cg.face.adjust_<control>(delta_mm=fp['<control>']['edit_mm'])`, a reference to the
   measured value, not a typed number;
3. read `measure.compare_shape` and, for controls the read-out did not set, step by
   `FACE_STEP * (s['<f>']['target_mm'] - s['<f>']['current_mm'])`, again as an expression of measured values.

The trained model copies this. So the shape a build reaches is set by the read-out instrument and the solver's
recipe; the model's job is to call the right tools in the right order, with the right references and arguments, and
to recover from refusals and planted faults. This is why the front-view gap is not a measure of the model's skill
(see [RESULTS.md](RESULTS.md)).

## The face model

- Faces are weights over the MetaHuman preset identities plus a placed offset basis (`design/primitives/e2_face/`,
  `scene_server/facelib.py`, `scene_server/placed_fit.py`). `mh_trial/scale/face_model.py` turns a face state into
  rest vertices.
- The 23 face controls (`face.adjust_<control>`, in mm) move named features through a fixed anchored basis.
- The start head of a Round A build is a pooled mean face. The people are drawn by `runner/r3a_faces.py` from uniform
  picks of the presets, with no group label used.
- Older code paths (`face.start_from` and `face.fit_measured`: the v2.1 start table in `start_table_v21.py` and the
  fit prior in `fit_prior_v21.py`) use one start pool of all library faces and one pooled prior. Round A refuses both
  calls.

## Parts

- Skin: a library of skin texture sets with tone, tone offset, oiliness, detail and redness controls
  (`scene_server/prim/skin*.py`).
- Hair: strand grooms grown on the head (`scene_server/hairlib/`, `scene_server/prim/hair_build.py`, `mh_hair*`, `h1*`).
- Eyes: iris melanin, pheomelanin, scatter, sclera brightness (`scene_server/prim/eyes*.py`, `mh_look/mh_eyes.py`).
- Environment: a background place (an HDRI, by class) or a studio light rig, plus added lamps (`scene_server/prim/env.py`,
  `mh_env/`). Place ids are never put in task text; tasks name a light class.
- Camera: view, framing, lens, aperture, exposure offset, white balance (`scene_server/prim/camera.py`).
- Expressions: an expression basis built from the MetaHuman rig (`scene_server/exprlib/`), set by `cg.expr.set` and
  `cg.expr.blink` as the last step when the photo shows one.

## Box and laptop modes

The same code runs on a laptop (one Blender at a time, under a lock, with GPU and memory guards) and on rented Linux
machines ("boxes"). `scene_server/box/` and `runner/box_*.py` hold the box side: slot keepers, environment scrubbing,
start scripts. `scene_server/bundle_guard.py` and `design/primitives/serverlib/licence_guard.py` refuse to send files
whose licence does not allow it. The rental client itself is not in this repository.
