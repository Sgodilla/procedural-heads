# chargen skills: today's tools as short programs over the primitives

Draft, 2026-11-11, design/primitives/. Companion to SPEC.md (D10, D11), api.json, cheatsheet.txt.

## What a skill is (CodeAct revision, SPEC D1, D10)

- A skill is a plain Python function in a read-only module of the agent's library, `chargen/skills/<module>.py`
  (light, hair, grooming, makeup, wardrobe, eyes). The agent reads it with `cat /lib/chargen/skills/hair.py` or
  `help(hair_style)` and calls it after `from chargen.skills import hair_style`. `proto_build.py` generates the
  modules from the code blocks below (`proto/chargen/skills/`), so this file stays the one source.
- A skill calls primitives through the same library, and other skills. Every primitive it calls goes to the scene
  server and is logged. The call log, folded into the character document, is the character (SPEC D2). The skill's
  name is not stored, so a rebuild never depends on a skill's version.
- The agent may write its own helpers for one episode in `/work/helpers.py` (`import helpers`). `save_skill` and
  `docs` are no longer tools. The shipped library is fixed for tier 1.
- The first draft's limits on skills (one def, literal defaults, the AST whitelist of `run(code)`) went with the
  restricted language; OS isolation replaces them (SPEC D9). The skills below still meet them.
- Checked by `make_example.py`: every skill runs with its defaults against the prototype scene server (names,
  ranges, enums re-validated there): 2-11 primitive calls each, 0 clamps (`token_counts.json` `skills`). The worked
  episode calls `iris_for`, `hair_style` and `brows_for` with measured arguments.
- Defaults come from the code they replace (file:line on each). Where today's sampler DRAWS a value, the skill takes
  it as an argument and its default is the middle of the drawn range ("expected value"). The generator (D11) does
  not call skills: it writes the primitives directly with its drawn values. The skills are for the agent.

Coverage (measured, `coverage_check.py` -> coverage.json): the 335 trace files of the 11 Nov pilot and the
fix-round 1 and 2 arms hold 10,035 tool calls with 230 distinct argument paths. All 230 map to the API:
171 primitive arguments, 1 primitive argument after a unit conversion, 11 skill parameters, 26 WORLD settings,
4 generator-only calls and 17 bookkeeping fields. No value is out of range. To get there, the check forced
5 new primitives, 26 new arguments and 5 wider ranges into the draft (listed at the end). This proves
expressibility only. Render equality is E5/E11.

## The 12 shipped skills

### studio_light: the four light rigs of today's light.set

Module: `chargen/skills/light.py`.

Sources: mhc_spec.py:341-367 `light()`; harness/envrender.py:139-162 (studio: d = 0.9 m, size 0.4 m, grey world
0.35); mh_render.py:53 (studio key 17.1 W at 0.9 m). `rel` becomes watts by power_w = 17.1 x rel x (d / 0.9)^2
(inverse square, envrender.py:151). This conversion was checked on all 1,495 light.set calls of the 335 traces by
coverage_check.py: 4.99-49.95 W, all in range.

```python
def studio_light(rig="studio", cam_yaw_deg=0.0, side=1.0):
    env.clear_lights()
    y = cam_yaw_deg
    if rig == "studio":
        env.set_grey_world(level=0.35)
        for az, el, rel in [[40.0, 35.0, 1.0], [-55.0, 15.0, 0.35], [160.0, 40.0, 0.6]]:
            a = az + y
            if a > 180:
                a = a - 360
            if a < -180:
                a = a + 360
            env.add_light(kind="softbox", azimuth_deg=a, elevation_deg=el, distance_m=0.9, size_m=0.4, power_w=17.1 * rel)
    if rig == "hard":
        env.set_grey_world(level=0.08)
        env.add_light(kind="softbox", azimuth_deg=y + 50.0 * side, elevation_deg=32.0, distance_m=1.3, size_m=0.09,
                      power_w=17.1 * 1.4 * 1.3 * 1.3 / 0.81)
        env.add_light(kind="softbox", azimuth_deg=y - 60.0 * side, elevation_deg=5.0, distance_m=1.3, size_m=0.6,
                      power_w=17.1 * 0.14 * 1.3 * 1.3 / 0.81)
    if rig == "window":
        env.set_grey_world(level=0.14)
        env.add_light(kind="softbox", azimuth_deg=y - 65.0 * side, elevation_deg=12.0, distance_m=1.2, size_m=0.9,
                      power_w=17.1 * 1.6 * 1.2 * 1.2 / 0.81, gel_rgb=[1.0, 0.95, 0.88])
        env.add_light(kind="softbox", azimuth_deg=y + 100.0 * side, elevation_deg=0.0, distance_m=1.2, size_m=0.9,
                      power_w=17.1 * 0.2 * 1.2 * 1.2 / 0.81)
    if rig == "top":
        env.set_grey_world(level=0.18)
        env.add_light(kind="softbox", azimuth_deg=0.5 * y, elevation_deg=58.0, distance_m=1.1, size_m=0.5,
                      power_w=17.1 * 1.8 * 1.1 * 1.1 / 0.81)
        env.add_light(kind="softbox", azimuth_deg=y, elevation_deg=-30.0, distance_m=1.1, size_m=0.6,
                      power_w=17.1 * 0.25 * 1.1 * 1.1 / 0.81)
```

Equivalence notes (E5):
- `kind="softbox"` must be a square AREA light with no kind-specific aspect. env_draw's KINDS gives some kinds an
  aspect (the window kind is 1.4:1 in t3_incident_meter.py:113), so softbox has to be checked.
- `colour_k` is left at `white` (untinted), like the old rigs. The window's warm colour is a gel, not a blackbody.
- The hard, window and top rigs only wrap their azimuth inside the documented range. That held for every pilot draw
  (coverage.json light_rig_failures 0). If an az falls outside +-180 it is clamped and reported.
- With review 1 the old rigs survive only as this skill. The per-shot EV comes from the WORLD incident meter, not
  from the rig.

### shot: one of today's five shot set-ups (camera + light + expression)

Module: `chargen/skills/light.py`.

Sources: mhc_spec.py:333 CAMERA_BASE (85 mm, f/5.6, face_frac 0.36, face_y 0.45), :466-498 sample_shots.

```python
def shot(yaw_deg=0.0, pitch_deg=3.0, light="studio", light_yaw_deg=0.0, side=1.0, face_frac=0.36, face_y=0.45,
         dof=True, expression="neutral"):
    camera.set_lens(focal_mm=85.0)
    camera.set_aperture(fstop=5.6, dof=dof)
    camera.set_view(yaw_deg=yaw_deg, pitch_deg=pitch_deg, roll_deg=0.0)
    camera.set_framing(face_frac=face_frac, face_y=face_y)
    studio_light(rig=light, cam_yaw_deg=light_yaw_deg, side=side)
    if expression != "neutral":
        expr.set_preset(name=expression, intensity=1.0)
```

The pilot's s1 front: `shot()`. s2: `shot(yaw_deg=35.0, pitch_deg=5.0, light_yaw_deg=35.0, expression="smile_mild")`.
s3: `shot(yaw_deg=-35.0, pitch_deg=4.0, light="hard", light_yaw_deg=-35.0, expression=...)`. s5:
`shot(yaw_deg=y, pitch_deg=5.0, face_frac=0.6, face_y=0.5, dof=False, light_yaw_deg=y)`. Review 1 s.9 recommends
f/11-f/16 for HDRI close-ups; that is the generator's choice, not a change to this skill.

v3.3 (fix round, VERIFY1 P1): tier 1 is neutral-only until M6, and every expr.* call is refused with "expr.* is not
built yet: tier-1 tasks are neutral-only until M6 (SPEC v3.3 scope note)". So shot() calls expr.set_preset only when
expression != "neutral": `shot()` makes no expr.* call and passes, and `shot(expression="smile_mild")` is refused with
that text (its cell rolls back). The pilot's s2 and s3 set-ups wait for M6. Revisit this guard at M6. Test:
proto/tests/test_skills_neutral.py.

### hairline_for: hairline and thinning by stage

Module: `chargen/skills/hair.py`.

Source: mhc_spec.py:293-299 HAIRLINE (the sampler draws uniformly; the skill uses the middle of each range). The six
rows are numbered 0-5 by how far the front and the temples recede (stage 0: no recession, stage 5: the most).

```python
def hairline_for(stage=0):
    h = [-0.5, -0.5, 0.0, 0.0, 0.0, 0.0, 0.0]
    if stage == 1:
        h = [-0.5, 2.5, -4.0, 0.0, 0.0, 0.0, 0.0]
    if stage == 2:
        h = [2.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    if stage == 3:
        h = [5.5, 6.5, 0.0, 0.0, 0.0, 0.0, 0.175]
    if stage == 4:
        h = [5.5, 12.0, 0.0, 2.0, 0.2, 0.0, 0.0]
    if stage == 5:
        h = [10.0, 21.0, 0.0, 4.0, 0.55, 0.3, 0.0]
    hair.move_hairline(region="front", offset_mm=h[0])
    hair.move_hairline(region="temple", offset_mm=h[1])
    hair.move_hairline(region="sideburn", offset_mm=h[2])
    hair.move_hairline(region="peak", offset_mm=h[3])
    hair.thin(region="crown", share=h[4])
    hair.thin(region="top", share=h[5])
    hair.thin(region="all", share=h[6])
```

### hair_style: today's hair.place for a stored style

Module: `chargen/skills/hair.py`.

Sources: hair.place in the pilot passed `{}` for edge, baby, mottle, place and scalp_tint (coverage.json), so those
keep the primitives' defaults. Colour default = middle of the light-tone brown block (mhc_spec.py:289).

```python
def hair_style(style="mid_wavy", seed=0, stage=0, melanin=0.84, redness=0.32, grey_share=0.0):
    hair.grow_style(style=style, seed=seed)
    hairline_for(stage=stage)
    hair.set_colour(melanin=melanin, redness=redness, grey_share=grey_share)
```

Licence: 18 of the 28 stored styles are DiffLocks-NC (SPEC D12). `hair.grow_style` reports the licence of the
style it grows, and E3 decides whether own-code grows replace them.

### coily_style: own-licence coils, twists and braids

Module: `chargen/skills/hair.py`.

Sources: coilgen (3b-4c) and the P1 twist/braid generators (own code). The colour default is the deep-tone black
block (mhc_spec.py:292).

```python
def coily_style(kind="coils", curl_type="4b", length_mm=120.0, section_mm=12.0, stage=0, melanin=0.99, redness=0.11,
                grey_share=0.0):
    if kind == "twists":
        hair.grow_twists(length_mm=length_mm, section_mm=section_mm)
    if kind == "braids":
        hair.grow_braids(length_mm=length_mm, section_mm=section_mm)
    if kind == "coils":
        hair.grow_coily(curl_type=curl_type, length_mm=length_mm)
    hairline_for(stage=stage)
    hair.set_colour(melanin=melanin, redness=redness, grey_share=grey_share)
```

### brows_for: brow band by thickness and age, colour from the hair

Module: `chargen/skills/grooming.py`.

Sources: mhc_spec.py:95-97 BROW_BAND and BROW_AGE_DENSITY; :409-416 brow_colour (melanin + 0.05, same
redness, grey x 0.75). One band: `thickness` 0-1 runs over the span of mhc_spec's band values (head 7.0-9.5 mm,
arch 6.2-8.5 mm, tail 2.0-3.0 mm, density 215-255 hairs per cm2; the default 0 is the thin end).

```python
def brows_for(thickness=0.0, age="young", hair_melanin=0.84, hair_redness=0.32, hair_grey_share=0.0):
    t = min(1.0, max(0.0, thickness))
    brows.set_thickness(head_mm=round(7.0 + 2.5 * t, 2), arch_mm=round(6.2 + 2.3 * t, 2), tail_mm=round(2.0 + 1.0 * t, 2))
    d = 215.0 + 40.0 * t
    k = 1.0
    if age == "middle":
        k = 0.88
    if age == "old":
        k = 0.8
    brows.set_density(hairs_cm2=round(d * k, 1))
    brows.set_colour(melanin=min(0.995, hair_melanin + 0.05), redness=hair_redness, grey_share=0.75 * hair_grey_share)
```

### beard_style: a named beard, coloured from the hair

Module: `chargen/skills/grooming.py`.

Sources: mhc_spec.py:419-427 beard_colour (melanin + 0.03, redness + 0.03, grey 1.1 g + 0.03 capped at 0.95);
:580 the coily curl family for coily hair; mh_beard.py:84 blend over 14 mm.

```python
def beard_style(style="short_boxed", hair_melanin=0.84, hair_redness=0.32, hair_grey_share=0.0, coily=False):
    beard.grow_style(style=style)
    g = 0.0
    if hair_grey_share > 0:
        g = min(0.95, 1.1 * hair_grey_share + 0.03)
    beard.set_colour(melanin=min(0.995, hair_melanin + 0.03), redness=min(1.0, hair_redness + 0.03), grey_share=g)
    if coily:
        beard.set_curl(type="coily")
    beard.blend_sideburns(over_mm=14.0)
```

### clean_shaven: the beard shadow of a shaved face

Module: `chargen/skills/grooming.py`.

Sources: mhc_spec.py:118 BEARD_SHADOW_FIX1 (strength by the skin's baked stubble: None 0.5, Low 0.273, Medium and
High 0); :113-116 (reach 4 mm and blur 3 mm close the seams). The skill also grows the real 0.6 mm hairs of
`shaved_stubble` when `stubble_hairs=True`; the sampler v2 draws them with P = 0.5 (SHAVED_STUBBLE_P_V2,
mhc_spec.py:669).

```python
def clean_shaven(skin_stubble="None", stubble_hairs=True, hair_melanin=0.84, hair_redness=0.32, hair_grey_share=0.0):
    s = 0.0
    if skin_stubble == "None":
        s = 0.5
    if skin_stubble == "Low":
        s = 0.273
    if stubble_hairs:
        beard.grow_style(style="shaved_stubble")
    else:
        beard.grow_style(style="clean_shaven")
    beard.set_shadow(strength=s, reach_mm=4.0, blur_mm=3.0)
    g = 0.0
    if hair_grey_share > 0:
        g = min(0.95, 1.1 * hair_grey_share + 0.03)
    beard.set_colour(melanin=min(0.995, hair_melanin + 0.03), redness=min(1.0, hair_redness + 0.03), grey_share=g)
```

`cg.doc.show(domain="skin")` reports the skin texture's stubble label (skin_labels.csv epic_stubble). The agent
reads it there and does not guess it.

### sideburn_blend: join beard sideburns to the scalp hair

Module: `chargen/skills/grooming.py`.

Sources: mh_beard.py:84 (blend over 14 mm); mhc_spec.py:294 (a sideburn offset of -6..-2 mm).

```python
def sideburn_blend(over_mm=14.0, sideburn_mm=-4.0):
    hair.move_hairline(region="sideburn", offset_mm=sideburn_mm)
    beard.blend_sideburns(over_mm=over_mm)
```

### makeup_look: today's six makeup looks as product calls

Module: `chargen/skills/makeup.py`.

Sources: mh_looks.py:328-411 LOOKS (product values), :156-171 PRODUCTS (defaults), :415 BROW_TIDY; mhc_spec.py:191
(`everyday` foundation finish 0.3 in the pilot) and :598-602 (per-character blush and lip opacity x 0.8-1.2, wing
+ 0-2 mm, applied here as `blush_scale`, `lip_scale`, `wing_add_mm`).

```python
def makeup_look(look="natural", blush_scale=1.0, lip_scale=1.0, wing_add_mm=0.0):
    makeup.remove(product="all")
    if look == "natural":
        makeup.set_foundation(coverage=0.28, finish=0.62, pore_fill=0.08)
        makeup.set_concealer(coverage=0.42)
        makeup.set_blush(colour="blush_peach", opacity=0.16 * blush_scale, placement="apple")
        makeup.set_highlighter(opacity=0.04, shine=0.28, flake=0.2, regions=["cheekbone", "nose_bridge"])
        makeup.set_eyeshadow(part="lid", colour="shadow_skin_light", opacity=0.22)
        makeup.set_eyeshadow(part="crease", colour="shadow_taupe", opacity=0.16)
        makeup.set_eyeliner(colour="liner_brown", opacity=0.6, thickness_mm=0.5, start_share=0.3, inner_taper=0.6,
                            wing_mm=wing_add_mm)
        makeup.set_mascara(thickness=1.2, length=1.05, darken=0.7)
        makeup.fill_brows(opacity=0.16)
        makeup.set_lips(colour="lip_nude", opacity=0.5 * lip_scale, finish="satin")
    if look == "everyday":
        makeup.set_foundation(coverage=0.45, finish=0.3)
        makeup.set_concealer(coverage=0.6)
        makeup.set_powder(amount=0.4, region="t_zone")
        makeup.set_sculpt(kind="bronzer", opacity=0.14)
        makeup.set_blush(colour="blush_rose", opacity=0.26 * blush_scale, placement="apple")
        makeup.set_highlighter(opacity=0.06, shine=0.38, regions=["cheekbone", "nose_bridge", "cupid_bow"])
        makeup.set_eyeshadow(part="lid", colour="shadow_champagne", opacity=0.34, finish="shimmer")
        makeup.set_eyeshadow(part="crease", colour="shadow_taupe", opacity=0.34)
        makeup.set_eyeshadow(part="outer", colour="shadow_brown", opacity=0.3)
        makeup.set_eyeliner(colour="liner_black", opacity=0.85, thickness_mm=0.9, start_share=0.15, wing_mm=2.0 + wing_add_mm)
        makeup.set_mascara(thickness=1.5, length=1.12, darken=0.45)
        makeup.fill_brows(opacity=0.28)
        makeup.set_lips(colour="lip_rose", opacity=0.75 * lip_scale, finish="satin")
        makeup.set_lip_liner(opacity=0.3)
    if look == "evening":
        makeup.set_foundation(coverage=0.6, finish=0.4)
        makeup.set_concealer(coverage=0.7)
        makeup.set_powder(amount=0.5, region="t_zone")
        makeup.set_sculpt(kind="contour", opacity=0.22)
        makeup.set_blush(colour="blush_rose", opacity=0.2 * blush_scale, placement="cheekbone")
        makeup.set_highlighter(opacity=0.07, shine=0.45, regions=["cheekbone", "nose_bridge", "inner_corner"])
        makeup.set_eyeshadow(part="lid", colour="shadow_charcoal", opacity=0.8, finish="satin", size_mm=7.5)
        makeup.set_eyeshadow(part="crease", colour="shadow_brown", opacity=0.6, size_mm=3.0)
        makeup.set_eyeshadow(part="outer", colour="shadow_black", opacity=0.7, size_mm=6.5, lower_share=0.8)
        makeup.set_eyeshadow(part="lower", colour="shadow_charcoal", opacity=0.55, size_mm=3.5)
        makeup.set_eyeshadow(part="brow_bone", colour="highlight", opacity=0.18)
        makeup.set_eyeliner(colour="liner_black", opacity=0.95, thickness_mm=1.3, start_share=0.05,
                            wing_mm=3.0 + wing_add_mm, lower_thickness_mm=0.9, lower_start_share=0.2)
        makeup.set_kohl(lower=True, upper=True, opacity=0.9)
        makeup.set_mascara(thickness=1.8, length=1.2, darken=0.25)
        makeup.fill_brows(opacity=0.4)
        makeup.set_lips(colour="lip_nude", opacity=0.7 * lip_scale, finish="satin")
    if look == "red_lip":
        makeup.set_foundation(coverage=0.55, finish=0.3)
        makeup.set_concealer(coverage=0.65)
        makeup.set_powder(amount=0.6, region="face")
        makeup.set_blush(colour="blush_rose", opacity=0.14 * blush_scale, placement="apple")
        makeup.set_highlighter(opacity=0.05, shine=0.3, regions=["cheekbone", "cupid_bow"])
        makeup.set_eyeshadow(part="lid", colour="shadow_skin_light", opacity=0.3)
        makeup.set_eyeshadow(part="crease", colour="shadow_taupe", opacity=0.2)
        makeup.set_eyeliner(colour="liner_black", opacity=1.0, finish="liquid", thickness_mm=1.1, start_share=0.1,
                            wing_mm=5.0 + wing_add_mm)
        makeup.set_mascara(thickness=1.6, length=1.15, darken=0.3)
        makeup.fill_brows(opacity=0.35)
        makeup.set_lips(colour="lip_red", opacity=min(1.0, 0.97 * lip_scale), finish="matte")
        makeup.set_lip_liner(colour="lip_red_dark", opacity=0.55)
    if look == "glam":
        makeup.set_foundation(coverage=0.8, finish=0.35, pore_fill=0.25)
        makeup.set_concealer(coverage=0.85, regions=["under_eye", "around_nose", "chin"])
        makeup.set_powder(amount=0.7, region="face")
        makeup.set_sculpt(kind="bronzer", opacity=0.2)
        makeup.set_sculpt(kind="contour", opacity=0.34, regions=["cheek_hollow", "jaw", "temple", "nose_sides"])
        makeup.set_blush(colour="blush_bold", opacity=0.28 * blush_scale, placement="drape")
        makeup.set_highlighter(opacity=0.12, shine=0.65, flake=0.7,
                               regions=["cheekbone", "nose_bridge", "nose_tip", "cupid_bow", "inner_corner"])
        makeup.set_eyeshadow(part="lid", colour="shadow_gold", opacity=0.85, finish="metallic")
        makeup.set_eyeshadow(part="crease", colour="shadow_brown", opacity=0.6, size_mm=2.8)
        makeup.set_eyeshadow(part="outer", colour="shadow_plum", opacity=0.7, size_mm=6.5, lower_share=0.7)
        makeup.set_eyeshadow(part="lower", colour="shadow_brown", opacity=0.45)
        makeup.set_eyeshadow(part="brow_bone", colour="highlight", opacity=0.3, finish="shimmer")
        makeup.set_eyeliner(colour="liner_black", opacity=1.0, finish="liquid", thickness_mm=1.8, start_share=0.0,
                            wing_mm=8.0 + wing_add_mm, wing_angle_deg=30.0, lower_thickness_mm=0.8,
                            lower_start_share=0.35)
        makeup.set_kohl(lower=True, upper=False, opacity=0.9)
        makeup.set_mascara(thickness=2.1, length=1.35, darken=0.15)
        makeup.fill_brows(opacity=0.55, thickness_scale=1.05)
        brows.set_grooming(stray_share=0.0, stray_spread_mm=0.0, edge_soft=0.4, edge_soft_lower=0.2, angle_jitter_deg=6.0)
        makeup.set_lips(colour="lip_glam", opacity=min(1.0, 0.95 * lip_scale), finish="satin", overdraw_mm=0.6)
        makeup.set_lip_liner(colour="lip_glam_dark", opacity=0.7)
        makeup.set_lip_gloss(amount=0.9)
    if look == "grooming":
        makeup.set_concealer(coverage=0.35, regions=["under_eye", "around_nose"], shade="skin")
        brows.set_grooming(stray_share=0.0, stray_spread_mm=0.0, edge_soft=0.4, edge_soft_lower=0.2, angle_jitter_deg=6.0)
```

Equivalence notes: values are copied from mh_looks.py:328-411 as they stand. The product layer order is the one
mh_looks.resolve uses, whatever order the calls come in (one slot per product, SPEC D2). `everyday` uses finish
0.3, as the pilot did (LOOK_CHANGES). The wing in mh_looks is `wing_mm` plus the sampler's `wing_add_mm`, and the
skill reproduces that sum. Two looks with `brows.tidy` set BROW_TIDY through `brows.set_grooming`.

### top_for: a top with a neckline drawn from today's ranges

Module: `chargen/skills/wardrobe.py`.

Sources: mh_tops.py:108-111 (shape ranges: the middle of each), :114-117 DEFAULTS (fabric).

```python
def top_for(neckline="crew", colour="heather_grey", melange=0.14):
    if neckline == "crew":
        top.set_neckline(kind="crew", depth_mm=20.0, width_mm=55.0, side_mm=5.5, back_mm=5.0, binding_mm=11.0)
    if neckline == "scoop":
        top.set_neckline(kind="scoop", depth_mm=57.5, width_mm=72.5, side_mm=10.0, back_mm=10.0, binding_mm=7.0)
    if neckline == "v":
        top.set_neckline(kind="v", depth_mm=65.0, width_mm=51.0, side_mm=6.0, back_mm=5.0, binding_mm=7.5)
    if neckline == "tank":
        top.set_neckline(kind="tank", depth_mm=80.0, width_mm=58.0, strap_extra_mm=3.0, binding_mm=5.5)
    top.set_colour(name=colour, melange=melange)
    top.set_fabric(roughness=0.82, sheen=0.4, knit_period_mm=1.2, folds=0.6)
```

The fix1/v2 rule "no palette colour within CIEDE2000 15 of the skin" (mhc_spec.py:616-644) belongs to the
sampler. For the agent, `top.set_colour` returns `contrast_de2000` so the agent can apply the rule itself.

### iris_for: an iris colour class

Module: `chargen/skills/eyes.py`.

Sources: mh_look/mh_eyes.py:71-84 IRIS_PRESETS (melanin, pheo_share, scatter, scatter_power, ring_melanin) and
:92-104 IRIS_DEFAULTS (ring radius 0.45, limbal width 0.14, strength 0.6). The sampler jitters around these values
(coverage.json: od550 0.017-5.22). The skill gives the class centre.

```python
def iris_for(category="brown"):
    p = [1.9, 0.8, 2.0, 1.0, 0.6]
    if category == "dark_brown":
        p = [4.2, 0.75, 1.5, 1.0, 0.0]
    if category == "hazel":
        p = [0.75, 0.95, 2.2, 3.5, 1.6]
    if category == "amber":
        p = [0.95, 1.0, 3.0, 0.3, 0.3]
    if category == "green":
        p = [0.45, 1.0, 0.75, 4.0, 0.7]
    if category == "blue":
        p = [0.02, 0.5, 0.65, 4.0, 0.25]
    if category == "grey":
        p = [0.1, 0.9, 1.05, 3.6, 0.15]
    if category == "blue_grey":
        p = [0.195, 1.0, 0.316, 4.5, 0.0]
    eyes.set_iris_melanin(od550=p[0])
    eyes.set_iris_pheomelanin(share=p[1])
    eyes.set_iris_scatter(strength=p[2], power=p[3])
    eyes.set_iris_ring(od550=p[4], radius_share=0.45)
    eyes.set_limbal_ring(width_share=0.14, strength=0.6)
```

## The 20 old tools: WORLD, primitive or skill

| Old tool (pilot calls) | New home | Notes |
|---|---|---|
| head.import (200) | plumbing at episode start; face via `face.*` (agent) or `doc.load_face` (generator only) | import 12.96 s median (pilot); fast import 6.5 s (inventory) |
| stage.setup (200) | WORLD `stage_setup` | Cycles settings, device, colour pipeline |
| stage.meter (200) | WORLD `stage_meter` = analytic incident meter (review 1) | agent has `camera.set_ev_offset` only |
| look.exposure_rule (200) | REMOVED | it would darken dark faces twice under an honest meter (REVIEW1.md:77-78) |
| look.iris (200) | `eyes.*` (9 primitives) + skill `iris_for` | edge/pupil/ring softness constant in all 200: WORLD |
| look.eye_occlusion (200) | WORLD | fix-round arms vary it; never an agent action |
| look.eye_wet (200) | WORLD | |
| look.bust_match (200) | WORLD | |
| look.skin_dark (200) | WORLD | SSS and sheen rules for dark skin; T4 albedo question is in the risk register |
| look.cornea (0, off) | WORLD (off) | |
| lashes.apply (200) | `lashes.*` (4 primitives) | the sampler sets only length (no makeup) |
| hair.place (200) | `hair.*` (25) + skills `hair_style`, `hairline_for`, `coily_style` | ops in canonical order (SPEC D2, D5) |
| brows.build (200) | `brows.*` (10) + skill `brows_for` | `set_grooming` added for the makeup "tidy" |
| beard.build (48) | `beard.*` (12) + skills `beard_style`, `clean_shaven`, `sideburn_blend` | `shaved_stubble` and `sideburns` added to the style enum |
| makeup.apply (65) | `makeup.*` (15) + skill `makeup_look` | 4 makeup primitives added (highlighter, kohl, lip liner, lip gloss) |
| garment.top (200) | `top.*` (4) + skill `top_for` | 5 shape/fabric arguments added as advanced |
| expression.set (705) | `expr.set_preset` / `expr.set_control` | preset names = mhc_spec EXPRESSIONS |
| light.set (1,000) | `env.*` (5) + skill `studio_light` | rel -> W conversion above |
| camera.set (1,000) | `camera.*` (6) + skill `shot` | `dof` and `offset_x` added |
| render.frame (1,000) | `cg.render` + `cg.show` in the agent's session / submit's final shots | tiers P0-P2 (SPEC D3) |

## What the coverage check changed in the API (all in api_build.py, all labelled)

- New primitives (5): `brows.set_grooming`, `makeup.set_highlighter` (split from set_sculpt), `makeup.set_kohl`,
  `makeup.set_lip_liner`, `makeup.set_lip_gloss`.
- New arguments (26), most marked `advanced`. The cheat sheet hides advanced arguments behind `...`; `help()` and
  the module source show them:
  - foundation: pore_fill, neck_mm
  - concealer: regions, shade
  - powder: region
  - sculpt: regions
  - eyeshadow: size_mm, lower_share
  - eyeliner: lower_thickness_mm, opacity, finish, start_share, inner_taper, wing_angle_deg, lower_start_share
  - top neckline: side_mm, back_mm, strap_extra_mm, binding_mm
  - top fabric: knit_amp
  - camera: dof, offset_x
  - env.add_light: gel_rgb
  - hair.part: drop
  - hairline edge: keep_min
  - scalp shade: cool, mottle_between
  - the removed bool `lower` became `lower_thickness_mm`
- Wider ranges (5):
  - iris od550 0-4.5 -> 0-6 (pilot 5.22)
  - iris scatter strength 3.0 -> 4.0 (pilot 3.43)
  - neckline depth 90 -> 120 mm (tank 50-110)
  - mascara thickness 2.0 -> 2.5 (glam 2.1)
  - hair redness 0.05-0.95 -> 0-1 (fix arm 0.0)
- Defaults changed to the module's own (`auto`):
  - baby hair count (was 0; today 300 x 1.0)
  - beard curl radius and pitch (the family's)
  - eyeshadow finish (per part)
  - light colour `white`
- New `generator_only` calls (2): `doc.load_face`, `doc.set_seed`. They exist only on the generator's endpoint of
  the scene server; the agent's endpoint refuses them (error probe in example_trajectory.md).

## Not covered by this check (open, in SPEC risks and experiments)

- Render equality of skill vs old tool (E5 vertical slice, E11 re-derive equivalence). The softbox aspect, light
  colour, baby-hair count and part-drop paths are the first suspects.
- Sampler v2 draws that no trace holds yet:
  - the `draw200` specs in sampler_v2_2026-11-11 have no trace.json, so run the check on the first v2 pilot's traces;
  - every new path that run finds must be mapped before D11 is signed off.
- E3 (hair) may add op arguments; E9 may change what `measure.*` returns. Neither changes the skills above.
