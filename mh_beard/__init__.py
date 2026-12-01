"""mh_beard: procedural strand facial hair on a MetaHuman head in Blender 5.2 / Cycles. chargen, 2026-11-10.

The hair dataset (DiffLocks) has no beards and Epic's groom assets are not used, so facial hair is generated: stubble,
moustache, goatee, beards and sideburns, as tool calls an agent can make. Every call takes JSON parameters and returns
a JSON-able record; nothing here uses an image model. The geometry is numpy only (tested without Blender).

  step  tool call                                             file                  what it does
  1     mh_beard_regions.Regions(topo, V)                     mh_beard_regions.py   seven regions (moustache, soul patch,
        rg.weights(uv, X, params) / rg.vertex_weights(params)                       chin, jaw, cheeks, sideburns, neck),
                                                                                    drawn ONCE in UV on the shared topology;
                                                                                    soft edges, trims and noise in mm on the
                                                                                    character's own surface
  2     mh_beard.flow(topo, V, X, N, W, params)               mh_beard.py           growth direction over the regions
  3     mh_beard.style_params(name, over)                     styles.json           nine styles as parameter sets; a
                                                                                    character's colour, grey share and hair
                                                                                    type (curl family) laid over them
  4     mh_beard.grow(topo, V, params, scalp)                 mh_beard.py           roots, lengths, strand shapes, clumps,
                                                                                    curl (H1's overlay / H1c's helix), skin
                                                                                    clearance, contact with neck and chest
        mh_beard.build(topo, V, params, scene, scalp)                               the curves object, H1's hair material,
                                                                                    pigment and grey per strand, the binding
        mh_beard.update(obj, bind, V_posed, topo)                                   a new expression: hairs ride the skin
  5     mh_beard.shadow_weights(...) + mh_scalp.apply(..., attr='mh_beard_w', tag='mh_beard_')   the "5 o'clock shadow"
  6     scalp = mh_groom.scalp_region(ctx, ...) passed to grow / build              sideburns stop at the scalp's faces and
                                                                                    take the scalp hair's length there
  7     mh_beard_render.py (Blender), mh_beard_sheets.py                            region check on a character against its
                                                                                    own rig joints, style renders, expressions,
                                                                                    before / after sheets, the timing table
Shared pieces come from mh_hair (mh_topology: UV <-> surface, the scalp region; mh_strands: curves objects with H1's
hair material; mh_scalp: skin tints; mh_brows, mh_lashes, mh_groom for the summary rows), h1/hairfit.py (clump, curl
overlay, the bust's star profile and its follow-the-leader contact) and h1c/coilgen.py (the helix for short coily
hairs). box/ holds the helpers for the leased render box, test_mh_beard.py the numpy-only tests.

Rules kept here: no dataset hair, no Epic groom assets, no image model. MetaHuman data stays out of the repository
(D: drive or the box); renders are bulky and live on D:, out/mh_beard keeps the sheets and the small records.
"""
