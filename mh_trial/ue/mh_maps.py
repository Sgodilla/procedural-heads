"""Texture-map file-name classifier for a MetaHuman character export (split out of the Unreal-side generator
script, which is not part of this public copy). Plain Python."""
import os

MAP_RULES = [                      # (key, substrings that must all appear, substrings that must not) on lower-case names
    ('basecolor', ['head', 'basecolor'], ['animated', 'cm1', 'cm2', 'cm3', 'delta']),
    ('basecolor', ['face', 'basecolor'], ['animated', 'delta']),
    ('normal', ['head', 'normal'], ['animated', 'wm1', 'wm2', 'wm3', 'lod', 'delta', 'micro']),
    ('normal', ['face', 'normal'], ['animated', 'lod', 'delta', 'micro']),
    ('srmf', ['head', 'smrf'], []), ('srmf', ['head', 'srmf'], []), ('srmf', ['face', 'srmf'], []), ('srmf', ['face', 'smrf'], []),
    ('basecolor', ['head_color_map'], []), ('basecolor', ['facecolor_main'], []),
    ('body_basecolor', ['body', 'basecolor'], ['animated']), ('body_normal', ['body', 'normal'], ['animated']),
    ('body_srmf', ['body', 'srmf'], []), ('body_srmf', ['body', 'smrf'], []),
    ('wm1_mask', ['wm1', 'msk'], []), ('wm2_mask', ['wm2', 'msk'], []), ('wm3_mask', ['wm3', 'msk'], []),
    ('wm1_mask', ['wm1', 'mask'], []), ('wm2_mask', ['wm2', 'mask'], []), ('wm3_mask', ['wm3', 'mask'], []),
    ('cavity', ['cavity'], ['body']),
    ('scatter', ['scatter'], ['body']),
    ('opacity', ['opacity'], ['body', 'eye', 'lash']),
    ('micro_normal', ['micro'], []),
    ('cm1', ['cm1'], []), ('cm2', ['cm2'], []), ('cm3', ['cm3'], []),
    ('wm1', ['wm1'], ['msk', 'mask']), ('wm2', ['wm2'], ['msk', 'mask']), ('wm3', ['wm3'], ['msk', 'mask']),
    # whole-head parts (widened trial). The lash rule comes first: 'Eyelashes_Color' also contains 'eye' and 'color',
    # and sorts before 'Eyes_Color', so without it the lash coverage map would be taken for the eye texture.
    ('lashes_color', ['eyelash'], ['normal']),
    ('eyes_color', ['eye', 'color'], ['lash']), ('eyes_normal', ['eye', 'normal'], ['lash']),
    ('teeth_color', ['teeth', 'color'], []), ('teeth_normal', ['teeth', 'normal'], []),
]


def classify(fn):
    n = os.path.basename(fn).lower()
    for key, need, avoid in MAP_RULES:
        if all(x in n for x in need) and not any(x in n for x in avoid):
            return key
    return None
