# Likeness fitter (classical)

The studio's likeness demo rebuilds one real person, Barack Obama, from his official 2012 White House portrait (a US
government work, public domain). It was built by a **classical fitter**: a statistical shape model fitted to face
landmarks, plus skin painted from the photo. **This page is about that classical script; no model is involved.** The
trained model's own build of him (the fv2 LoRA, using the fitter tools) is described in the README and in
[RESULTS.md](RESULTS.md). No photo is included in this repository.

**Obama is the example this script was developed on, not a held-out test** (see
[Development on this portrait](#development-on-this-portrait)).

Code: `studio/likeness/`. Entry point: `pipeline.py --front PHOTO --out DIR`.

## Steps

1. **Landmarks** (`photo_extract.py`): MediaPipe's 478 face landmarks (median over 9 test-time augmentations),
   blendshapes, head pose and the selfie segmentation of the photo.
2. **Shape model** (`build_pca.py`): PCA over the rest meshes of 1,194 MetaHuman library heads (the presets and
   mixes of them). A face is the mean plus `sum_k z_k * sigma_k * U_k` with `z ~ N(0, 1)`, which keeps fits inside the
   library's range.
3. **Fit** (`fit.py`, `lk_model.py`): on the front photo only, fit 200 PCA coefficients, expression weights and the
   camera (rotation, translation, focal length) so the model's landmark points land on the photo's. Prior strength:
   `--sigma 0.02`, `--expr-prior 10`. Other photos only get their own camera and expression; the shape stays frozen,
   so no shape information comes from them.
4. **Photo skin** (`texture.py`): every texel of the head's colour map is looked up in the photo through the fitted
   camera, with a depth test, a weight for how squarely the photo sees it, and a skin mask. The photo's low-frequency
   light is removed with a second-order spherical-harmonic fit; texels the photo cannot see take the mirrored texel
   or a library skin colour-matched to the photo. No image-generation model is used: every pixel is the photo's own,
   resampled.
5. **Hair, brows, iris** (`rules.py`): hair style by nearest silhouette measures against renders of every library
   style; hair and brow colour from a hair-colour lookup table; iris darkness from the iris/sclera brightness ratio.
6. **Render** (`lk_render.py`, inside Blender 5.2.3) and **score** (`score.py --front PHOTO --unseen PHOTO`: each
   render against the portrait and against a photo the fit never saw).

## Scores (ArcFace cosine similarity)

The scores use an ArcFace face-recognition model (InsightFace `buffalo_l`, `w600k_r50`; not included), with BGR input
(as the recogniser expects) and the largest face in each image. Higher means the recogniser sees the same person.

All rows are against a second public-domain 2012 photo of him, which the fitter never used for the shape or the skin.
"Posed like the unseen photo" means that the camera and the expression are fitted to that photo (`fit.py --pose`);
the shape stays the one fitted to the portrait. That pose fit's landmark error is 4.1 % of the eye distance.
Each score is the lowest value the true score can have, at three decimals (never a higher one).

| Render or pair | Cosine with the unseen photo |
|---|---|
| Two real photos of him (the portrait against the unseen photo) | 0.701 |
| Rough same-person line for this recogniser | about 0.35 |
| Classical fit with photo skin, front view, no expression | 0.388 |
| Classical fit with photo skin, posed like the unseen photo | 0.340 |
| The same head as grey clay (shape only), posed like the unseen photo | below 0 |

What this means:

- The front view (0.388) is above the rough same-person line. The posed render (0.340), the closer match to the
  unseen photo, is below it.
- **Almost all of it comes from the photo skin.** The same shape as grey clay scores below 0.
- Two earlier classical fits with library skin, a blend of about 20 presets ("Round A fit") and MetaHuman DNA sliders
  ("earlier DNA-slider fit"), were scored only against a different photo that is not public. No raw record of
  those scores was kept, so none is given.
- One person, two photos, and the person the script was developed on. This is a demo, not a benchmark.

## Settings of the scored renders

The scored renders were made with `lk_render.py` (Blender 5.2.3, Cycles on the CPU, 64 samples per pixel, its
studio light rig, no place). The sample counts were halved by hand from the job maker's (128 to 64; the clay render
64 to 32) to save time; they change only the render noise. The front view uses a square 1080 x 1080 camera straight in front of the head; the posed render uses
the camera fitted to the unseen photo. No value in the render job was typed in for this person: each one is fixed for
every photo or comes from a rule applied to the portrait. The rules themselves were developed on him (next section).
The script that wrote this render job and the script that scored it are not in this repository.

| Part | Value in the scored renders | Where it comes from |
|---|---|---|
| Shape | 200 PCA coefficients | fitted to the portrait's landmarks; fit settings fixed for every photo (`pipeline.py`) |
| Expression | none (front view); fitted to the unseen photo (posed render) | `fit.py` |
| Skin colour | the portrait's own pixels, de-lit | `texture.py` |
| Library skin under the paint | index 0, tone class `T2_medium` | rule: the portrait's skin lightness (L* 62.7; class limits L* 68 / 57 / 44) |
| Hair style | `twa_4c` | rule: nearest hair silhouette among the library styles (`fade_4c` came second) |
| Hair colour | melanin 0.97, redness 0.0, grey share 0.40 | rule: the hair-colour lookup on the portrait's hair (the later rule below) |
| Brow colour | melanin 0.97, redness 0.0 | rule: the darker pixels inside the photo's brow outlines |
| Iris | melanin 3.81 | rule: the iris / eye-white brightness ratio (0.088) on a fixed log-linear map |

Set by hand for this demo, in the studio viewer only (the browser's Three.js view, not the scored renders):

- `studio/groom_pack.py`: `OBAMA_BROW_PARAMS`, the brow groom that the viewer grows on every head it shows; the
  `obama_fade` style (hairline offsets, strands cut to 0.44 of their length, grey share 0.26), which is also the
  server's default style for a head without a likeness record; and one hair colour for every head (melanin 0.985,
  redness 0.10; only the grey share comes from the photo).
- `studio/server.py`: the viewer's dark-brown eye texture, darkened by hand.

`lk_render.py` does not use either file.

## Development on this portrait

Obama was the development example, not a held-out test:

- The script was built while its renders of him were being scored: first against a pair of photos that is not
  public, then against the public pair above.
- The hair-colour rule was changed after the first run on this portrait read his black-and-grey hair as light blond
  (melanin 0.05, grey share 0.02). The changed rule takes the pigment from the darkest 10 % of the hair pixels and
  counts a grey strand against those. The rerun read melanin 0.97 and grey share 0.40, and that is the scored head.
  `studio/likeness/rules.py` in this repository has the changed rule.

## Limits

- Needs the MetaHuman library meshes for the PCA and the head topology (not included), and two files built from
  them that are not included either: `studio/likeness/data/mh_mp_corresp.npz` (which head vertex each MediaPipe
  point sits on) and `studio/likeness/data/hair_table.json` (the silhouette measures of every library hair style,
  from the render job that `mkjob_hairtable.py` writes).
- Front photo only for shape. Depth is weakly constrained by one view.
- The photo skin carries the photo's own light and expression residue.
- The code of the earlier DNA-slider fit is not part of this repository; the studio shows only its saved result
  as a comparison head, read from the demo data folder (`CHARGEN_STUDIO_DEMO`, not included).
