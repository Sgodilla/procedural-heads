"""mh_makeup: procedural makeup on a MetaHuman head in Blender 5.2 / Cycles. chargen, 2026-11-10.

Makeup here is a stack of thin films on the skin material, each a tool call with JSON parameters, placed by regions
that are defined once in UV space for every MetaHuman (all heads share one topology and UV layout). Nothing uses an
image model, and nothing is painted by hand: an agent can call every step and read back what it did.

  step  tool call                                              file              what it does
  1     atlas = mh_regions.Atlas(topo, 2048)                    mh_regions.py     the regions: lips (vermilion = mouth
        atlas.mask('liner_upper', thickness_mm=1.2, wing_mm=6)                    ring 16), lids, lash lines, crease,
        atlas.names()                                                             under-eye, cheek, nose, forehead,
                                                                                  jaw, temple, brow; soft-edged images
  2     m = mh_makeup.measure(head, topo)                       mh_makeup.py      the head's own skin and lip colour
        mh_looks.tone(m['skin_rgb'])                            mh_looks.py       -> depth 0 (deep) .. 1 (light)
  3     rec, stack = mh_makeup.apply(head, look, atlas, m)      mh_makeup.py      products -> layers in the skin
        mh_makeup.set_layer(head, 'lipstick', opacity=0.6)                        material (one group node a layer:
        mh_makeup.layers_of(head); mh_makeup.remove(head)                         colour, both specular lobes, SSS,
                                                                                  pore fill, coat normal, flakes)
  4     mh_makeup.mascara(head, stack['mascara'], maps)         mh_makeup.py      lash cards darker, thicker, longer
        mh_brows.build(topo, V, BROW_TIDY ...)                  (mh_hair)         brow tidy; brow fill is a layer on
                                                                                  the same brow spine as the strands
  5     mh_makeup_render.py (Blender), mh_makeup_sheets.py                        renders, sheets, the timing table
        mh_regions_uv_check.py                                                    the regions over each head's own base
                                                                                  colour map (lip region against the
                                                                                  lip-coloured texels: numbers + sheet)
Products (mh_looks.PRODUCTS): foundation, concealer, powder, blush, bronzer, contour, highlighter, eyeshadow (lid,
crease, outer corner, lower, inner corner, brow bone; matte / satin / shimmer / metallic), eyeliner (upper with wing,
lower), kohl (waterline, tightline), mascara, brows (fill, tidy), lips (colour, liner, gloss; matte / satin / gloss).
Looks (mh_looks.LOOKS): none, natural, everyday, evening, red_lip, glam, grooming. A look is a dict of products;
mh_looks.merge(look, changes) makes a variant. Shade names (mh_looks.PALETTE, SKIN_RULES) follow the measured skin.

box/ holds the helpers for the leased render box (work folder /home/user/mh_makeup_work only); test_mh_makeup.py runs
with numpy alone. Rules kept here: MetaHuman maps and DNA stay out of the repository (D: drive or the box); the mask
images are our own drawings of the regions and hold no MetaHuman texture; renders with DiffLocks hair are for local
viewing only.
"""
