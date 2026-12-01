# The photo fitter tools (measure.face_fit, face.set_shape, measure.hair)

These tools came in the "fitter round", after Round A. They are classical code that the model calls. The model
chooses the tools, reads their replies and passes their values on to the next calls, often by variable reference
(`cg.face.set_shape(weights=f["shape"]["weights"])`). It does not compute face shapes itself.

## measure.face_fit

`scene_server/measure/face_fit_body.py` wraps the photo fitter in `scene_server/measure/photo_fit.py`.

- **Points.** MediaPipe's 478 face landmarks are read on 1 to 3 photos with the frozen landmark reader
  (`scene_server/measure/mp.py`).
- **Shape model.** A PCA of the MetaHuman library's rest heads (K = 200 components; `tools/fitter/build_fit_model.py`).
  Each landmark sits on the head at fixed barycentric weights.
- **Solve.** Each photo gets its own camera and expression; one shape is shared by all photos. The solver is
  Gauss-Newton with a robust (Huber) loss and priors on the shape and the expression.
- **Expression.** The tool reads each photo's expression itself, from the landmarks alone (parted lips, a smile,
  closed lids; `scene_server/measure/expr_signal.py`). A photo with a smile or parted lips has its mouth points left
  out of the shape. The caller can claim a photo is at rest; when the read disagrees, the reply says the claim was
  overruled.
  - Why the tool decides: an earlier trained model (fv1) could not see expressions in its pictures. In its tests it
    got 4 of 10 face_fit cells right and 0 of 4 photos with an expression.
- **Refusals.** A photo turned past 60 degrees, or one where no face is found, is refused, never guessed.
- **Reply.**
  - `shape.weights`: 405 numbers, the argument of `face.set_shape`;
  - per face control, the fitted shape's reading in mm;
  - per photo, the fitted yaw, the expression read and the fit residual (median, in % of the eye distance);
  - landmark lists that the server draws into an overlay picture for the model to look at.

## face.set_shape

`face.set_shape(weights=...)` sets the whole face shape: 405 weights in the frozen weight space, measured from the
start head. It replaces an earlier shape and clears earlier face edits; `face.adjust_*` edits made after it apply on
top. The face stays a blend of the library's heads, so expressions and blinks still work. A shape that breaks the
mesh is refused by the face guards and changes nothing.

## measure.hair

`scene_server/measure/hair_read_body.py` reads the hair from one photo and returns one word, which the model copies
into `find(kind="hair_style", query=...)`:

- `tight-crop`: curly or coily, cut close to the scalp;
- `tight-longer`: curly or coily, longer;
- `loose`: straight or wavy;
- `none`: no scalp hair seen.

The read is a softmax regression on texture, high-pass and orientation statistics of the photo around the face. Its
constants were fitted on renders of TRAIN people only. On held-out dev and eval people:

- texture (tight, loose or none): 95.4 % right on 347 photos;
- length, for tight hair (close crop or longer): 97.6 % right on 170 photos.

A photo turned past 45 degrees, or one without a face, is refused.

Loose hair's length and every hair colour are not read. On synthetic people, a 4-group length read was barely better
than a constant guess.

## Varied faces for training

`tools/fitter/varied_draw.py` draws each training person's identity across the whole shape space, not just presets
plus 23 sliders:

- half the people are drawn from the library heads' own spread, with heavier tails;
- half are mixes of two library heads that are far apart.

Draws that fail the face guards, or that fall outside the library's own range, are redrawn. No label of any kind is
read or written. `tools/fitter/varied_block.py` and `tools/fitter/fv_select.py` turn the draws into a data-run block.

## Black frames

An all-black rendered frame is treated as an infrastructure fault. It is retried like a GPU out-of-memory error.
After the retries run out, the render is refused as an infrastructure fault
(`scene_server/backend.py`; test: `scene_server/tests/m1_item8_test.py`).

## The files these tools need (not included)

Four files are built from MetaHuman data, so they are not in this repository. The tools refuse with a "not built"
message that names the script to run. Build them with your own MetaHuman access and put them in `$CHARGEN_FITTER_DIR`
(see `config/chargen.env.example`). Each file is pinned by its sha256 prefix in the code, so a file you build yourself
needs its pin updated.

| File | Used by | Built by |
|---|---|---|
| `fit_model_v2.npz` | `measure.face_fit`, the varied draw | `tools/fitter/build_fit_model.py` (PCA of the library rest heads), `tools/fitter/build_shape_map.py` (the map to the 405 weights) |
| `reader_calib_v1.npz` | `measure.face_fit` | `tools/fitter/calibrate_bias.py`, then `tools/fitter/calibrate_oval_points.py` (where the reader puts its points on our own renders of known heads) |
| `hair_read_v1.json` | `measure.hair` (texture) | `tools/fitter/hair_read_eval.py` |
| `hair_len_v1.json` | `measure.hair` (tight-hair length) | `tools/fitter/hair_len_study.py` |

The other scripts in `tools/fitter/` are the studies and gates behind these choices (calibration, leave-one-out,
expression detection, rehearsal scoring). They are evaluation code: none of them makes training labels from a model.
