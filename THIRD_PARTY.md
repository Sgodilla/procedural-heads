# Third-party software, models and assets

The code in this repository is MIT-licensed (see `LICENSE`). It depends on the software, models and assets below,
which keep their own licences. **No third-party asset, model weight or dataset is included in this repository**,
except the two fonts and the derived numbers and ported code listed under "Included" at the end.

## Not included: you must obtain these yourself

| Item | Used for | Licence / terms | In this repo? |
|---|---|---|---|
| **MetaHuman** preset characters and their exports (meshes, DNA, textures, grooms, rig) by Epic Games | the base heads, skin textures, hair grooms, the expression basis, and every library file built from them | Epic's MetaHuman and Unreal Engine licence terms | **No.** No MetaHuman file and no data derived from one (vertex arrays, bases, PCA models, identity tables, textures, grooms, preset metadata) is included |
| Unreal Engine 5.6+ with MetaHuman Creator | exporting the MetaHuman characters | Unreal Engine EULA | No |
| Blender 5.2.3's AgX view LUT (`datafiles/colormanagement/luts/AgX_Base_sRGB.cube`) | `measure.light` reads its neutral axis at run time from your own Blender install (`$CHARGEN_AGX_LUT`, or beside `$CHARGEN_BLENDER`) to undo the AgX view | GPL-3.0-or-later (as shipped with Blender) | No. Read at run time from your install; neither the file nor any value from it is included |
| Poly Hammer "Character DNA Pro" Blender extension | optional DNA import into Blender (`mh_trial/blender/ph_addon.py`) | GPL-3.0 (sold by Poly Hammer) | No |
| **DiffLocks** hairstyle dataset (CVPR 2025, Meshcapade / MPI) | optional research hair lane in the private pipeline | single-user, non-commercial research licence | **No.** Neither the data nor the importer that read it is included; `scene_server/hairlib/` keeps the code paths that refuse DiffLocks-derived grooms where they are not allowed |
| ICT FaceKit head (USC ICT) | the head used by some earlier harness tools | see its own licence | No |
| Poly Haven HDRIs | background places and their light | CC0 | No. Place ids are not listed in this repository |
| `LiquidAI/LFM3-VL-2B` (revision `71d8e745d97c224984e0f20412f532a5ce9dfd3e`) | the model that is fine-tuned | LFM Open License v1.0 | No weights; no trained adapters |
| InsightFace `buffalo_l` models (SCRFD detector, ArcFace `w600k_r50`) | face detection and the ArcFace likeness score | InsightFace model licence (non-commercial research) | No |
| MediaPipe Face Landmarker and selfie segmenter models | face landmarks and skin masks in the measures | Apache 2.0 | No |
| FairFace face photo dataset (Kärkkäinen and Joo, WACV 2021) | the hair silhouette warning bands: for each hair class, the 5th to 95th percentiles of three silhouette measures (`r_temple`, `r_ear`, `crown_h`), measured on near-frontal FairFace photos picked with SCRFD | CC BY 4.0 | No images. The percentile numbers are included (see "Included") |
| MPI, NeRSemble and Ava256 datasets | earlier experiments only (some comments mention them) | their own research licences | No |

## Software dependencies

| Package | Licence |
|---|---|
| Blender 5.2.3 (Cycles) | GPL-3.0-or-later as a whole (Blender 5.2.3's `license/license.md`); Cycles: Apache 2.0 |
| Python 3.12 | PSF |
| NumPy, SciPy | BSD-3-Clause |
| OpenCV | Apache 2.0 |
| MediaPipe | Apache 2.0 |
| onnxruntime | MIT |
| Pillow | MIT-CMU (HPND) |
| PyTorch | BSD-3-Clause |
| transformers, peft, accelerate, tokenizers, safetensors, huggingface_hub | Apache 2.0 |
| Jinja2 | BSD-3-Clause |

## Included

| File | Licence |
|---|---|
| `explorer/fonts/Archivo.ttf` | SIL Open Font License 1.1 (`explorer/fonts/OFL-Archivo.txt`) |
| `explorer/fonts/JetBrainsMono.ttf` | SIL Open Font License 1.1 (`explorer/fonts/OFL-JetBrainsMono.txt`) |
| `design/primitives/api.json` (`hair_check_targets`, built by `design/primitives/api_build.py`): percentile numbers measured on FairFace photos | CC BY 4.0 (FairFace, Kärkkäinen and Joo, WACV 2021); no FairFace image is included |
| `mh_trial/blender/sss_calib.py` (`legacy`): the polynomial that maps a surface albedo and the anisotropy to the random walk's single-scattering albedo, ported to Python from Cycles (`intern/cycles/kernel/integrator/subsurface_random_walk.h`, `subsurface_random_walk_remap`; the file credits Chiang, Kutz and Burley, SIGGRAPH 2016, and Wrenninge, Villemin and Hery for the method) | Apache 2.0 (Cycles, copyright Blender Foundation) |

The `blue_grey` iris preset (`mh_look/mh_eyes.py` `IRIS_PRESETS`, and the "blue-grey" eye colour row of the tool
text and the scripted solver) is our shader's parameters, fitted against one MetaHuman eye texture as a visual
reference; no texture data is included.
